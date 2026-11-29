//! Native Windows System Tray (notification area) icon with a custom synthesized constellation
//! icon, `TaskbarCreated` auto-recovery, left-click quick toggle, and right-click menu.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
use std::sync::{Arc, mpsc};
use std::thread::JoinHandle;

use anyhow::Result;
use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, WPARAM};
use windows::Win32::Graphics::Gdi::{
    BI_RGB, BITMAPINFO, BITMAPINFOHEADER, CreateBitmap, CreateDIBSection, DIB_RGB_COLORS, DeleteObject, HBITMAP,
};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::Shell::{
    NIF_ICON, NIF_MESSAGE, NIF_TIP, NIM_ADD, NIM_DELETE, NIM_MODIFY, NOTIFYICONDATAW, Shell_NotifyIconW,
};
use windows::Win32::UI::WindowsAndMessaging::{
    AppendMenuW, CreateIconIndirect, CreatePopupMenu, CreateWindowExW, DefWindowProcW, DestroyIcon, DestroyMenu,
    DestroyWindow, DispatchMessageW, GWLP_USERDATA, GetCursorPos, GetMessageW, GetWindowLongPtrW, HICON, ICONINFO,
    MF_CHECKED, MF_SEPARATOR, MF_STRING, MF_UNCHECKED, MSG, PostMessageW, PostQuitMessage, RegisterClassW,
    RegisterWindowMessageW, SetForegroundWindow, SetWindowLongPtrW, TPM_BOTTOMALIGN, TPM_LEFTALIGN, TPM_NONOTIFY,
    TPM_RETURNCMD, TPM_RIGHTBUTTON, TrackPopupMenuEx, TranslateMessage, WINDOW_EX_STYLE, WM_CLOSE, WM_CONTEXTMENU,
    WM_DESTROY, WM_LBUTTONDBLCLK, WM_LBUTTONUP, WM_NULL, WM_RBUTTONUP, WM_USER, WNDCLASSW, WS_OVERLAPPED,
};
use windows::core::{PCWSTR, w};

use super::startup;

const WM_TRAY: u32 = WM_USER + 1;
const WM_TRAY_UPDATE_TIP: u32 = WM_USER + 2;
const TRAY_UID: u32 = 0x4342_0001;

const CMD_TOGGLE_EXPLORER: u32 = 1001;
const CMD_RUN_WALLPAPER: u32 = 1002;
const CMD_REFRESH_SYNC: u32 = 1003;
const CMD_TOGGLE_AUTOSTART: u32 = 1004;
const CMD_QUIT: u32 = 1005;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrayAction {
    /// Left-click / primary menu item: toggle Explorer panel/window in wallpaper mode, or focus window.
    ToggleExplorer,
    /// Standalone window mode only: launch wallpaper mode and close the standalone window.
    SwitchToWallpaper,
    /// Trigger an immediate browser extension chat sync.
    RefreshSync,
    /// Toggle Windows startup autoboot.
    ToggleAutostart,
    /// Cleanly exit Chat Brain.
    Quit,
}

pub struct TrayIcon {
    hwnd: Arc<AtomicIsize>,
    suspended: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

struct TrayState {
    tx: mpsc::Sender<TrayAction>,
    wake: Arc<dyn Fn() + Send + Sync>,
    wallpaper_mode: Arc<AtomicBool>,
    suspended: Arc<AtomicBool>,
    taskbar_created_msg: u32,
    icon: HICON,
}

impl TrayIcon {
    /// Spawns the lightweight system tray icon thread. Clicking or choosing a menu item pushes a
    /// [`TrayAction`] onto `tx` and invokes `wake` to wake `winit`'s event loop immediately.
    pub fn start(
        tx: mpsc::Sender<TrayAction>,
        wake: Arc<dyn Fn() + Send + Sync>,
        wallpaper_mode: bool,
    ) -> Result<Self> {
        let hwnd_slot = Arc::new(AtomicIsize::new(0));
        let hwnd_bg = hwnd_slot.clone();
        let wp_flag = Arc::new(AtomicBool::new(wallpaper_mode));
        let suspended = Arc::new(AtomicBool::new(false));
        let suspended_bg = suspended.clone();

        let thread = std::thread::Builder::new()
            .name("chat-brain-tray".into())
            .spawn(move || run_tray_loop(hwnd_bg, tx, wake, wp_flag, suspended_bg))?;

        Ok(Self { hwnd: hwnd_slot, suspended, thread: Some(thread) })
    }

    /// Updates the system tray tooltip so the user can see when fullscreen game suspend is active.
    pub fn set_suspended(&self, suspended: bool) {
        if self.suspended.swap(suspended, Ordering::AcqRel) != suspended {
            let raw = self.hwnd.load(Ordering::Acquire);
            if raw != 0 {
                let hwnd = HWND(raw as *mut c_void);
                unsafe {
                    let _ = PostMessageW(Some(hwnd), WM_TRAY_UPDATE_TIP, WPARAM(0), LPARAM(0));
                }
            }
        }
    }
}

impl Drop for TrayIcon {
    fn drop(&mut self) {
        let raw = self.hwnd.load(Ordering::Acquire);
        if raw != 0 {
            let hwnd = HWND(raw as *mut c_void);
            unsafe {
                let _ = PostMessageW(Some(hwnd), WM_CLOSE, WPARAM(0), LPARAM(0));
            }
        }
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

fn run_tray_loop(
    hwnd_slot: Arc<AtomicIsize>,
    tx: mpsc::Sender<TrayAction>,
    wake: Arc<dyn Fn() + Send + Sync>,
    wallpaper_mode: Arc<AtomicBool>,
    suspended: Arc<AtomicBool>,
) {
    unsafe {
        let instance = GetModuleHandleW(None).unwrap_or_default();
        let class_name = w!("ChatBrain.TrayHost");
        let wc = WNDCLASSW {
            lpfnWndProc: Some(tray_wnd_proc),
            hInstance: instance.into(),
            lpszClassName: class_name,
            ..Default::default()
        };
        let _ = RegisterClassW(&wc);

        let Ok(hwnd) = CreateWindowExW(
            WINDOW_EX_STYLE(0),
            class_name,
            w!("Chat Brain Tray"),
            WS_OVERLAPPED,
            0,
            0,
            0,
            0,
            None,
            None,
            Some(instance.into()),
            None,
        ) else {
            return;
        };

        let taskbar_created_msg = RegisterWindowMessageW(w!("TaskbarCreated"));
        let icon = create_constellation_icon().unwrap_or_default();

        let state = Box::new(TrayState { tx, wake, wallpaper_mode, suspended, taskbar_created_msg, icon });
        let is_suspended = state.suspended.load(Ordering::Acquire);
        let state_ptr = Box::into_raw(state);
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, state_ptr as isize);
        hwnd_slot.store(hwnd.0 as isize, Ordering::Release);

        add_notify_icon(hwnd, icon, is_suspended);

        let mut msg = MSG::default();
        while GetMessageW(&mut msg, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }

        remove_notify_icon(hwnd);
        hwnd_slot.store(0, Ordering::Release);
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
        let state = Box::from_raw(state_ptr);
        if !state.icon.is_invalid() {
            let _ = DestroyIcon(state.icon);
        }
    }
}

fn tray_tooltip(suspended: bool) -> &'static str {
    if suspended { "Chat Brain — Suspended (fullscreen)" } else { "Chat Brain — 3D Memory Map" }
}

unsafe fn add_notify_icon(hwnd: HWND, icon: HICON, suspended: bool) {
    let mut nid = NOTIFYICONDATAW {
        cbSize: size_of::<NOTIFYICONDATAW>() as u32,
        hWnd: hwnd,
        uID: TRAY_UID,
        uFlags: NIF_MESSAGE | NIF_ICON | NIF_TIP,
        uCallbackMessage: WM_TRAY,
        hIcon: icon,
        ..Default::default()
    };
    for (dst, ch) in nid.szTip.iter_mut().zip(tray_tooltip(suspended).encode_utf16()) {
        *dst = ch;
    }
    let _ = unsafe { Shell_NotifyIconW(NIM_ADD, &nid) };
}

unsafe fn update_notify_tip(hwnd: HWND, suspended: bool) {
    let mut nid = NOTIFYICONDATAW {
        cbSize: size_of::<NOTIFYICONDATAW>() as u32,
        hWnd: hwnd,
        uID: TRAY_UID,
        uFlags: NIF_TIP,
        ..Default::default()
    };
    for (dst, ch) in nid.szTip.iter_mut().zip(tray_tooltip(suspended).encode_utf16()) {
        *dst = ch;
    }
    let _ = unsafe { Shell_NotifyIconW(NIM_MODIFY, &nid) };
}

unsafe fn remove_notify_icon(hwnd: HWND) {
    let nid = NOTIFYICONDATAW {
        cbSize: size_of::<NOTIFYICONDATAW>() as u32,
        hWnd: hwnd,
        uID: TRAY_UID,
        ..Default::default()
    };
    let _ = unsafe { Shell_NotifyIconW(NIM_DELETE, &nid) };
}

unsafe extern "system" fn tray_wnd_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    let ptr = unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) } as *mut TrayState;
    if !ptr.is_null() {
        let state = unsafe { &*ptr };
        if msg == state.taskbar_created_msg && state.taskbar_created_msg != 0 {
            unsafe { add_notify_icon(hwnd, state.icon, state.suspended.load(Ordering::Acquire)) };
            return LRESULT(0);
        }
        if msg == WM_TRAY_UPDATE_TIP {
            unsafe { update_notify_tip(hwnd, state.suspended.load(Ordering::Acquire)) };
            return LRESULT(0);
        }
        if msg == WM_TRAY {
            let event = (lparam.0 as u32) & 0xffff;
            match event {
                WM_LBUTTONUP | WM_LBUTTONDBLCLK => {
                    let _ = state.tx.send(TrayAction::ToggleExplorer);
                    (state.wake)();
                }
                WM_RBUTTONUP | WM_CONTEXTMENU => {
                    show_context_menu(hwnd, state);
                }
                _ => {}
            }
            return LRESULT(0);
        }
    }

    match msg {
        WM_CLOSE => {
            let _ = unsafe { DestroyWindow(hwnd) };
            LRESULT(0)
        }
        WM_DESTROY => {
            unsafe { PostQuitMessage(0) };
            LRESULT(0)
        }
        _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}

fn show_context_menu(hwnd: HWND, state: &TrayState) {
    unsafe {
        let Ok(menu) = CreatePopupMenu() else { return };
        let is_wp = state.wallpaper_mode.load(Ordering::Relaxed);
        let primary_label = if is_wp { w!("Toggle Explorer / Panel") } else { w!("Show Chat Brain") };
        let _ = AppendMenuW(menu, MF_STRING, CMD_TOGGLE_EXPLORER as usize, primary_label);
        if !is_wp {
            let _ = AppendMenuW(menu, MF_STRING, CMD_RUN_WALLPAPER as usize, w!("Run as Desktop Wallpaper"));
        }
        let _ = AppendMenuW(menu, MF_STRING, CMD_REFRESH_SYNC as usize, w!("Refresh Browser Chats"));
        let _ = AppendMenuW(menu, MF_SEPARATOR, 0, PCWSTR::null());

        let auto_flags = if startup::is_enabled() { MF_STRING | MF_CHECKED } else { MF_STRING | MF_UNCHECKED };
        let _ = AppendMenuW(menu, auto_flags, CMD_TOGGLE_AUTOSTART as usize, w!("Start Wallpaper with Windows"));
        let _ = AppendMenuW(menu, MF_SEPARATOR, 0, PCWSTR::null());
        let _ = AppendMenuW(menu, MF_STRING, CMD_QUIT as usize, w!("Quit Chat Brain"));

        let mut pt = POINT::default();
        let _ = GetCursorPos(&mut pt);
        let _ = SetForegroundWindow(hwnd);
        let cmd = TrackPopupMenuEx(
            menu,
            (TPM_LEFTALIGN | TPM_BOTTOMALIGN | TPM_RIGHTBUTTON | TPM_RETURNCMD | TPM_NONOTIFY).0,
            pt.x,
            pt.y,
            hwnd,
            None,
        );
        let _ = PostMessageW(Some(hwnd), WM_NULL, WPARAM(0), LPARAM(0));
        let _ = DestroyMenu(menu);

        let action = match cmd.0 as u32 {
            CMD_TOGGLE_EXPLORER => Some(TrayAction::ToggleExplorer),
            CMD_RUN_WALLPAPER => Some(TrayAction::SwitchToWallpaper),
            CMD_REFRESH_SYNC => Some(TrayAction::RefreshSync),
            CMD_TOGGLE_AUTOSTART => Some(TrayAction::ToggleAutostart),
            CMD_QUIT => Some(TrayAction::Quit),
            _ => None,
        };
        if let Some(action) = action {
            let _ = state.tx.send(action);
            (state.wake)();
        }
    }
}

/// Synthesizes a crisp 32×32 RGBA Win32 icon matching Chat Brain's obsidian constellation emblem.
fn create_constellation_icon() -> Option<HICON> {
    const SIZE: i32 = 32;
    let mut bgra = vec![0u8; (SIZE * SIZE * 4) as usize];

    let set_blend = |buf: &mut [u8], x: i32, y: i32, r: f32, g: f32, b: f32, a: f32| {
        if !(0..SIZE).contains(&x) || !(0..SIZE).contains(&y) || a <= 0.001 {
            return;
        }
        let idx = ((y * SIZE + x) * 4) as usize;
        let sa = a.clamp(0.0, 1.0);
        let da = f32::from(buf[idx + 3]) / 255.0;
        let out_a = sa + da * (1.0 - sa);
        if out_a <= 1e-4 {
            return;
        }
        let blend = |src: f32, dst_u8: u8| -> u8 {
            let dst = f32::from(dst_u8) / 255.0;
            (((src * sa + dst * da * (1.0 - sa)) / out_a).clamp(0.0, 1.0) * 255.0).round() as u8
        };
        buf[idx] = blend(b, buf[idx]);
        buf[idx + 1] = blend(g, buf[idx + 1]);
        buf[idx + 2] = blend(r, buf[idx + 2]);
        buf[idx + 3] = (out_a.clamp(0.0, 1.0) * 255.0).round() as u8;
    };

    // Rounded obsidian badge background + delicate luminous rim.
    let cx = 15.5f32;
    let cy = 15.5f32;
    for y in 0..SIZE {
        for x in 0..SIZE {
            let px = x as f32 - cx;
            let py = y as f32 - cy;
            // Rounded square SDF (half-size 14.0, corner radius 7.5).
            let qx = (px.abs() - 6.5).max(0.0);
            let qy = (py.abs() - 6.5).max(0.0);
            let sd = qx.hypot(qy) - 7.5;
            let fill_a = (0.7 - sd).clamp(0.0, 1.0);
            if fill_a > 0.0 {
                // Deep obsidian slate (#0d121d) with subtle rim sheen.
                set_blend(&mut bgra, x, y, 0.055, 0.075, 0.125, fill_a);
                let rim = (1.0 - (sd + 0.65).abs() * 1.1).clamp(0.0, 1.0);
                if rim > 0.0 {
                    set_blend(&mut bgra, x, y, 0.35, 0.82, 0.78, rim * 0.42);
                }
            }
        }
    }

    // 3-node constellation geometry (mirrors `paint_brand_mark`).
    let a = (8.0f32, 22.0f32);
    let b = (16.0f32, 8.5f32);
    let c = (24.0f32, 20.5f32);

    let draw_seg = |buf: &mut [u8], p0: (f32, f32), p1: (f32, f32), col: (f32, f32, f32), alpha: f32| {
        let dx = p1.0 - p0.0;
        let dy = p1.1 - p0.1;
        let len2 = (dx * dx + dy * dy).max(1e-4);
        for y in 0..SIZE {
            for x in 0..SIZE {
                let t = (((x as f32 - p0.0) * dx + (y as f32 - p0.1) * dy) / len2).clamp(0.0, 1.0);
                let d = (x as f32 - (p0.0 + dx * t)).hypot(y as f32 - (p0.1 + dy * t));
                let cov = (1.35 - d).clamp(0.0, 1.0);
                if cov > 0.0 {
                    set_blend(buf, x, y, col.0, col.1, col.2, cov * alpha);
                }
            }
        }
    };
    draw_seg(&mut bgra, a, b, (0.85, 0.90, 0.96), 0.55);
    draw_seg(&mut bgra, b, c, (0.85, 0.90, 0.96), 0.55);
    draw_seg(&mut bgra, a, c, (0.85, 0.90, 0.96), 0.34);

    let draw_dot = |buf: &mut [u8], center: (f32, f32), radius: f32, col: (f32, f32, f32)| {
        for y in 0..SIZE {
            for x in 0..SIZE {
                let d = (x as f32 - center.0).hypot(y as f32 - center.1);
                let glow = (-(d / (radius * 1.9)).powi(2)).exp() * 0.40;
                if glow > 0.01 {
                    set_blend(buf, x, y, col.0, col.1, col.2, glow);
                }
                let core = (radius + 0.5 - d).clamp(0.0, 1.0);
                if core > 0.0 {
                    set_blend(buf, x, y, col.0, col.1, col.2, core);
                }
            }
        }
    };
    draw_dot(&mut bgra, a, 3.1, (0.35, 0.82, 0.78)); // teal
    draw_dot(&mut bgra, c, 3.1, (0.35, 0.82, 0.78)); // teal
    draw_dot(&mut bgra, b, 3.5, (0.95, 0.72, 0.45)); // warm gold

    unsafe {
        let bmi = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: SIZE,
                biHeight: -SIZE, // top-down DIB
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut bits: *mut c_void = std::ptr::null_mut();
        let color_bmp: HBITMAP = CreateDIBSection(None, &bmi, DIB_RGB_COLORS, &mut bits, None, 0).ok()?;
        if bits.is_null() {
            let _ = DeleteObject(color_bmp.into());
            return None;
        }
        std::ptr::copy_nonoverlapping(bgra.as_ptr(), bits.cast::<u8>(), bgra.len());

        let mask_bmp: HBITMAP = CreateBitmap(SIZE, SIZE, 1, 1, None);
        let info = ICONINFO { fIcon: true.into(), xHotspot: 0, yHotspot: 0, hbmMask: mask_bmp, hbmColor: color_bmp };
        let icon = CreateIconIndirect(&info).ok();
        let _ = DeleteObject(color_bmp.into());
        let _ = DeleteObject(mask_bmp.into());
        icon
    }
}
