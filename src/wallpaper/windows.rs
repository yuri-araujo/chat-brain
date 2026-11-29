//! Explorer's undocumented wallpaper window hierarchy, session-wide shortcut, and
//! fullscreen / battery power awareness so animations pause automatically when unseen.

use std::cell::Cell;
use std::ffi::c_void;
use std::rc::Rc;
use std::time::{Duration, Instant};

use ::windows::Win32::Foundation::{COLORREF, ERROR_SUCCESS, GetLastError, HWND, LPARAM, POINT, RECT, SetLastError, WPARAM};
use ::windows::Win32::Graphics::Gdi::{
    ClientToScreen, GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromWindow,
};
use ::windows::Win32::System::Power::{GetSystemPowerStatus, SYSTEM_POWER_STATUS};
use ::windows::Win32::UI::Input::KeyboardAndMouse::{
    MOD_ALT, MOD_CONTROL, MOD_NOREPEAT, MOD_SHIFT, RegisterHotKey, SetFocus, UnregisterHotKey, VK_B,
};
use ::windows::Win32::UI::Shell::{
    QUNS_BUSY, QUNS_PRESENTATION_MODE, QUNS_RUNNING_D3D_FULL_SCREEN, SHQueryUserNotificationState,
};
use ::windows::Win32::UI::WindowsAndMessaging::*;
use ::windows::core::{PCWSTR, w};
use anyhow::{Context, Result, ensure};
use winit::event_loop::EventLoopBuilder;
use winit::platform::windows::EventLoopBuilderExtWindows;
use winit::raw_window_handle::{HasWindowHandle, RawWindowHandle};
use winit::window::Window;

pub(crate) const SHORTCUT: &str = "Ctrl+Alt+B";
const FALLBACK_SHORTCUT: &str = "Ctrl+Alt+Shift+B";
const HOTKEY_ID: i32 = 1;
const CHECK_INTERVAL: Duration = Duration::from_secs(2);
const SPAWN_WORKER: u32 = 0x052c;

pub(crate) struct Wallpaper {
    toggle: Rc<Cell<bool>>,
    /// The shortcut that actually registered (primary or fallback).
    pub(crate) shortcut: &'static str,
    hotkey_registered: bool,
    /// Attached to the desktop rather than shown as the explorer window.
    pub(crate) passive: bool,
    /// Attached above the hidden icon layer, taking mouse input.
    pub(crate) live: bool,
    /// Hidden and GPU-suspended while a fullscreen game or app covers the screen.
    pub(crate) suspended: bool,
    pub(crate) check_at: Instant,
    chrome: Option<Chrome>,
    host: Option<Host>,
    warned: bool,
}

impl Wallpaper {
    pub(crate) fn register(builder: &mut EventLoopBuilder<()>) -> Result<Self> {
        let toggle = Rc::new(Cell::new(false));
        let pending = toggle.clone();
        builder.with_msg_hook(move |msg: *const c_void| {
            // Winit passes a pointer to a live Win32 MSG for this call only.
            let msg = unsafe { &*msg.cast::<MSG>() };
            if msg.hwnd.is_invalid() && msg.message == WM_HOTKEY && msg.wParam.0 == HOTKEY_ID as usize {
                pending.set(true);
                return true;
            }
            false
        });
        // Try primary hotkey, then fallback if another app holds Ctrl+Alt+B.
        let (shortcut, hotkey_registered) = if unsafe {
            RegisterHotKey(None, HOTKEY_ID, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, VK_B.0.into())
        }
        .is_ok()
        {
            (SHORTCUT, true)
        } else if unsafe {
            RegisterHotKey(None, HOTKEY_ID, MOD_CONTROL | MOD_ALT | MOD_SHIFT | MOD_NOREPEAT, VK_B.0.into())
        }
        .is_ok()
        {
            eprintln!("{SHORTCUT} is already in use; registered {FALLBACK_SHORTCUT} instead.");
            (FALLBACK_SHORTCUT, true)
        } else {
            eprintln!("Could not register {SHORTCUT} or {FALLBACK_SHORTCUT}; continuing without global shortcut.");
            (SHORTCUT, false)
        };
        Ok(Self {
            toggle,
            shortcut,
            hotkey_registered,
            passive: true,
            live: false,
            suspended: false,
            check_at: Instant::now(),
            chrome: None,
            host: None,
            warned: false,
        })
    }

    pub(crate) fn take_toggle(&self) -> bool {
        self.toggle.replace(false)
    }

    /// Switches mode on the next loop iteration, as if the shortcut had been pressed.
    pub(crate) fn request_toggle(&self) {
        self.toggle.set(true);
    }

    pub(crate) fn window_destroyed(&mut self) {
        self.host = None;
        self.live = false;
        self.suspended = false;
        self.check_at = Instant::now();
    }

    pub(crate) fn enter(&mut self, window: &Window) -> Result<()> {
        let window = hwnd(window)?;
        self.chrome = Some(Chrome::read(window)?);
        let _ = unsafe { ShowWindow(window, SW_HIDE) };
        self.passive = true;
        self.live = false;
        self.suspended = false;
        self.check_at = Instant::now();
        Ok(())
    }

    pub(crate) fn explore(&mut self, window: &Window) -> Result<()> {
        let window = hwnd(window)?;
        if let Some(chrome) = self.chrome {
            let _ = unsafe { ShowWindow(window, SW_HIDE) };
            reparent(window, None)?;
            set_long(window, GWL_STYLE, chrome.style)?;
            set_long(window, GWL_EXSTYLE, chrome.ex_style)?;
            unsafe {
                SetWindowPos(window, Some(HWND_TOP), 0, 0, 0, 0,
                    SWP_FRAMECHANGED | SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE)?;
                SetWindowPlacement(window, &chrome.placement)?;
            }
        }
        unsafe {
            let _ = ShowWindow(window, SW_SHOW);
            // Best effort: Windows can deny foreground activation; clicking still works.
            let _ = SetForegroundWindow(window);
        }
        self.host = None;
        self.passive = false;
        self.live = false;
        self.suspended = false;
        Ok(())
    }

    /// Detaches and hides the wallpaper window prior to tearing down the View & DX12 device
    /// while a fullscreen game or app is active (zero Explorer input-queue attachment, zero GPU).
    pub(crate) fn suspend(&mut self, window: Option<&Window>) {
        self.check_at = Instant::now() + CHECK_INTERVAL;
        if let Some(window) = window
            && let Ok(window) = hwnd(window)
        {
            let _ = unsafe { ShowWindow(window, SW_HIDE) };
            let _ = reparent(window, None);
        }
        self.host = None;
        self.chrome = None;
        self.live = false;
        self.suspended = true;
    }

    /// Leaves passive/suspended wallpaper state when opening a fresh standalone Explorer window.
    pub(crate) fn reset_to_window(&mut self) {
        self.host = None;
        self.chrome = None;
        self.passive = false;
        self.live = false;
        self.suspended = false;
    }

    /// Advances the polling deadline without enumerating monitors or touching Explorer.
    pub(crate) fn defer_check(&mut self) {
        self.check_at = Instant::now() + CHECK_INTERVAL;
    }

    /// Places the window over `bounds` (`[x, y, width, height]` in virtual-desktop pixels),
    /// repairing the attachment if Explorer changed. With `allow_live` and the desktop
    /// icons hidden, the window goes above the icon layer and takes mouse input;
    /// otherwise it stays behind the icons, input-disabled. [`Self::live`] reports which.
    pub(crate) fn sync(&mut self, window: &Window, bounds: [i32; 4], allow_live: bool) {
        self.suspended = false;
        self.check_at = Instant::now() + CHECK_INTERVAL;
        match self.attach(window, bounds, allow_live) {
            Ok(changed) => {
                self.warned = false;
                if changed {
                    window.request_redraw();
                }
            }
            Err(error) => {
                self.host = None;
                self.live = false;
                if let Ok(window) = hwnd(window) {
                    let _ = unsafe { ShowWindow(window, SW_HIDE) };
                }
                if !self.warned {
                    eprintln!("Wallpaper unavailable; retrying. {} opens the explorer. {error:#}", self.shortcut);
                    self.warned = true;
                }
            }
        }
    }

    fn attach(&mut self, window: &Window, bounds: [i32; 4], allow_live: bool) -> Result<bool> {
        let window = hwnd(window)?;
        let host = match self.host {
            Some(host) if host.is_current() => host,
            _ => Host::find()?,
        };
        let live = allow_live && host.icons_hidden();
        let parent_window = if live { host.icons_parent } else { host.behind };
        let [x, y, width, height] = bounds;
        let desktop = RECT { left: x, top: y, right: x + width, bottom: y + height };
        let mut actual = RECT::default();
        unsafe { GetWindowRect(window, &mut actual)? };
        let already_attached = self.host == Some(host) && self.live == live && parent(window) == parent_window;
        let above = unsafe { GetWindow(window, GW_HWNDPREV) }.ok();
        let correctly_ordered = match (live, host.raised) {
            (true, _) => above.is_none(),
            (false, true) => above == Some(host.icons),
            (false, false) => true,
        };
        if already_attached && actual == desktop && correctly_ordered && unsafe { IsWindowVisible(window) }.as_bool() {
            return Ok(false);
        }

        if !already_attached {
            if self.chrome.is_none() {
                self.chrome = Some(Chrome::read(window)?);
            }
            let _ = unsafe { ShowWindow(window, SW_HIDE) };
            let mut style = WS_CHILD | WS_CLIPSIBLINGS;
            let mut extended = WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW;
            if !live {
                style |= WS_DISABLED;
            }
            if host.raised {
                // Raised desktop: content under Progman must be a layered child; behind
                // the icons it also has to let clicks fall through to them.
                // https://github.com/lively-community/lively/issues/2074
                extended |= WS_EX_LAYERED;
                if !live {
                    extended |= WS_EX_TRANSPARENT;
                }
            }
            set_long(window, GWL_STYLE, style.0)?;
            set_long(window, GWL_EXSTYLE, extended.0)?;
            reparent(window, Some(parent_window))?;
            if host.raised {
                unsafe { SetLayeredWindowAttributes(window, COLORREF(0), 255, LWA_ALPHA)? };
            }
        }

        let mut origin = POINT::default();
        ensure!(unsafe { ClientToScreen(parent_window, &mut origin) }.as_bool(), "mapping the wallpaper host's client area");
        let insert_after = match (live, host.raised) {
            (true, _) => HWND_TOP,
            // SetWindowPos places the window directly below `insert_after`.
            (false, true) => host.icons,
            (false, false) => HWND_BOTTOM,
        };
        unsafe {
            SetWindowPos(
                window, Some(insert_after),
                desktop.left - origin.x, desktop.top - origin.y, width, height,
                SWP_NOACTIVATE | SWP_FRAMECHANGED | SWP_SHOWWINDOW,
            )?;
        }
        self.host = Some(host);
        self.live = live;
        Ok(true)
    }

    /// Gives the live map keyboard focus so search and shortcuts work. Parenting into
    /// Explorer's window attaches our input queue to its thread, which permits this.
    pub(crate) fn focus(&self, window: &Window) {
        if self.live
            && let Ok(window) = hwnd(window)
        {
            let _ = unsafe { SetFocus(Some(window)) };
        }
    }

    /// Asks Explorer for its desktop context menu at `client` (physical pixels in the
    /// wallpaper window), so a plain right-click on the live map behaves as on the desktop.
    pub(crate) fn desktop_menu(&self, window: &Window, client: [f32; 2]) {
        let (Some(host), Ok(window)) = (self.host, hwnd(window)) else { return };
        let mut point = POINT { x: client[0] as i32, y: client[1] as i32 };
        if unsafe { ClientToScreen(window, &mut point) }.as_bool() {
            let packed = (u32::from(point.y as u16) << 16) | u32::from(point.x as u16);
            let _ = unsafe {
                PostMessageW(Some(host.icons), WM_CONTEXTMENU, WPARAM(host.icons.0 as usize), LPARAM(packed as i32 as isize))
            };
        }
    }
}

/// True when an exclusive D3D fullscreen game, borderless/windowed-fullscreen game,
/// or fullscreen presentation app is actively in the foreground.
pub(crate) fn is_fullscreen_busy() -> bool {
    let fg = unsafe { GetForegroundWindow() };
    if !fg.is_invalid() {
        // Never suspend because of our own process or Explorer's desktop / taskbar.
        if process_id(fg) == std::process::id() || is_shell_desktop_window(fg) {
            return false;
        }
    }
    // 1. Windows shell notification state catches exclusive D3D fullscreen and presentation mode.
    let quns = unsafe { SHQueryUserNotificationState() }.ok();
    if matches!(quns, Some(QUNS_RUNNING_D3D_FULL_SCREEN | QUNS_PRESENTATION_MODE)) {
        return true;
    }
    if matches!(quns, Some(QUNS_BUSY)) && !fg.is_invalid() {
        return true;
    }
    // 2. Fallback for borderless / windowed-fullscreen games (including on secondary monitors)
    // that cover an entire monitor.
    if fg.is_invalid() || !unsafe { IsWindowVisible(fg) }.as_bool() || unsafe { IsIconic(fg) }.as_bool() {
        return false;
    }
    let mut win_rect = RECT::default();
    if unsafe { GetWindowRect(fg, &mut win_rect) }.is_err() {
        return false;
    }
    let monitor = unsafe { MonitorFromWindow(fg, MONITOR_DEFAULTTONEAREST) };
    if monitor.is_invalid() {
        return false;
    }
    let mut info = MONITORINFO { cbSize: size_of::<MONITORINFO>() as u32, ..Default::default() };
    if !unsafe { GetMonitorInfoW(monitor, &mut info) }.as_bool() {
        return false;
    }
    let style = get_long(fg, GWL_STYLE);
    let ex_style = get_long(fg, GWL_EXSTYLE);
    let taskbar_visible = info.rcWork != info.rcMonitor;
    if !is_fullscreen_style(style, ex_style, taskbar_visible) {
        return false;
    }
    rect_covers_monitor(
        [win_rect.left, win_rect.top, win_rect.right, win_rect.bottom],
        [info.rcMonitor.left, info.rcMonitor.top, info.rcMonitor.right, info.rcMonitor.bottom],
    )
}

fn is_shell_desktop_window(window: HWND) -> bool {
    let mut buf = [0u16; 64];
    let len = unsafe { GetClassNameW(window, &mut buf) } as usize;
    if len == 0 {
        return false;
    }
    let class = String::from_utf16_lossy(&buf[..len.min(buf.len())]);
    matches!(class.as_str(), "Progman" | "WorkerW" | "Shell_TrayWnd" | "Shell_SecondaryTrayWnd")
}

fn is_fullscreen_style(style: u32, ex_style: u32, taskbar_visible: bool) -> bool {
    let is_child = (style & WS_CHILD.0) != 0;
    let is_tool = (ex_style & WS_EX_TOOLWINDOW.0) != 0;
    if is_child || is_tool {
        return false;
    }
    // When a taskbar is visible on this monitor, maximized desktop apps stop at `rcWork`
    // and never cover `rcMonitor`, so any window covering `rcMonitor` is truly fullscreen
    // even if a game engine leaves `WS_CAPTION` set. When the taskbar is auto-hidden or
    // absent (`rcWork == rcMonitor`), require a captionless style to avoid maximized apps.
    if taskbar_visible {
        return true;
    }
    (style & WS_CAPTION.0) != WS_CAPTION.0
}

fn rect_covers_monitor(win: [i32; 4], mon: [i32; 4]) -> bool {
    let mon_w = mon[2] - mon[0];
    let mon_h = mon[3] - mon[1];
    mon_w > 0 && mon_h > 0 && win[0] <= mon[0] && win[1] <= mon[1] && win[2] >= mon[2] && win[3] >= mon[3]
}

/// True when the system is currently running on battery power (`ACLineStatus == 0`).
pub(crate) fn is_on_battery() -> bool {
    let mut status = SYSTEM_POWER_STATUS::default();
    unsafe { GetSystemPowerStatus(&mut status) }.is_ok() && status.ACLineStatus == 0
}

impl Drop for Wallpaper {
    fn drop(&mut self) {
        if self.hotkey_registered {
            let _ = unsafe { UnregisterHotKey(None, HOTKEY_ID) };
        }
    }
}

#[derive(Clone, Copy)]
struct Chrome {
    style: u32,
    ex_style: u32,
    placement: WINDOWPLACEMENT,
}

impl Chrome {
    fn read(window: HWND) -> Result<Self> {
        let mut placement = WINDOWPLACEMENT { length: size_of::<WINDOWPLACEMENT>() as u32, ..Default::default() };
        unsafe { GetWindowPlacement(window, &mut placement)? };
        if placement.showCmd != SW_SHOWMAXIMIZED.0 as u32 {
            placement.showCmd = SW_SHOWNORMAL.0 as u32;
        }
        Ok(Self {
            style: get_long(window, GWL_STYLE) & !WS_VISIBLE.0,
            ex_style: get_long(window, GWL_EXSTYLE),
            placement,
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Host {
    progman: HWND,
    /// Explorer's raised-desktop layout, where the wallpaper and icons share Progman.
    raised: bool,
    /// Parent while behind the icons: Progman when raised, else the WorkerW behind them.
    behind: HWND,
    /// `SHELLDLL_DefView`, the icon layer.
    icons: HWND,
    /// Parent of the icon layer; the live map sits on top of the icons inside it.
    icons_parent: HWND,
}

impl Host {
    fn find() -> Result<Self> {
        let progman = unsafe { FindWindowW(w!("Progman"), PCWSTR::null()) }.context("finding Explorer's Progman")?;
        let raised = get_long(progman, GWL_EXSTYLE) & WS_EX_NOREDIRECTIONBITMAP.0 != 0;
        if let Some(host) = Self::lookup(progman, raised) {
            return Ok(host);
        }
        // Ask Explorer to separate the wallpaper from the icons. Cap the waits if it is busy.
        for phase in [0, 1] {
            let sent = unsafe {
                SendMessageTimeoutW(progman, SPAWN_WORKER, WPARAM(0xd), LPARAM(phase), SMTO_ABORTIFHUNG, 250, None)
            };
            ensure!(sent.0 != 0, "Explorer did not respond to the wallpaper host request");
        }
        Self::lookup(progman, raised).context("finding a WorkerW behind the desktop icons")
    }

    fn lookup(progman: HWND, raised: bool) -> Option<Self> {
        if raised {
            let icons = child(progman, w!("SHELLDLL_DefView"))?;
            unsafe { FindWindowExW(Some(progman), Some(icons), w!("WorkerW"), PCWSTR::null()) }.ok()?;
            return Some(Self { progman, raised, behind: progman, icons, icons_parent: progman });
        }

        struct Search {
            pid: u32,
            icons_parent: Option<HWND>,
            worker: Option<HWND>,
        }
        unsafe extern "system" fn find_worker(top: HWND, param: LPARAM) -> ::windows::core::BOOL {
            let search = unsafe { &mut *(param.0 as *mut Search) };
            if process_id(top) == search.pid && child(top, w!("SHELLDLL_DefView")).is_some() {
                search.icons_parent = Some(top);
                let mut after = top;
                while let Ok(worker) = unsafe { FindWindowExW(None, Some(after), w!("WorkerW"), PCWSTR::null()) } {
                    if process_id(worker) == search.pid && unsafe { IsWindowVisible(worker) }.as_bool() {
                        search.worker = Some(worker);
                        return false.into();
                    }
                    after = worker;
                }
            }
            true.into()
        }
        let mut search = Search { pid: process_id(progman), icons_parent: None, worker: None };
        // The callback runs synchronously and stops when it finds the host.
        let _ = unsafe { EnumWindows(Some(find_worker), LPARAM(&mut search as *mut Search as isize)) };
        let icons_parent = search.icons_parent?;
        let icons = child(icons_parent, w!("SHELLDLL_DefView"))?;
        Some(Self { progman, raised, behind: search.worker?, icons, icons_parent })
    }

    fn is_current(self) -> bool {
        unsafe { FindWindowW(w!("Progman"), PCWSTR::null()) }.ok() == Some(self.progman)
            && unsafe { IsWindowVisible(self.behind) }.as_bool()
            && child(self.icons_parent, w!("SHELLDLL_DefView")) == Some(self.icons)
            && (!self.raised
                || unsafe { FindWindowExW(Some(self.progman), Some(self.icons), w!("WorkerW"), PCWSTR::null()) }.is_ok())
    }

    /// "Show desktop icons" is off, so covering the icon layer hides nothing.
    fn icons_hidden(self) -> bool {
        child(self.icons, w!("SysListView32")).is_none_or(|list| !unsafe { IsWindowVisible(list) }.as_bool())
    }
}

fn process_id(window: HWND) -> u32 {
    let mut pid = 0;
    unsafe { GetWindowThreadProcessId(window, Some(&mut pid)) };
    pid
}

fn child(window: HWND, class: PCWSTR) -> Option<HWND> {
    unsafe { FindWindowExW(Some(window), None, class, PCWSTR::null()) }.ok()
}

fn hwnd(window: &Window) -> Result<HWND> {
    let RawWindowHandle::Win32(handle) = window.window_handle()?.as_raw() else {
        anyhow::bail!("expected a Win32 window");
    };
    Ok(HWND(handle.hwnd.get() as *mut c_void))
}

fn parent(window: HWND) -> HWND {
    unsafe { GetAncestor(window, GA_PARENT) }
}

fn reparent(window: HWND, target: Option<HWND>) -> Result<()> {
    let expected = target.unwrap_or_else(|| unsafe { GetDesktopWindow() });
    if parent(window) != expected {
        // SetParent can return NULL on success if there was no previous parent.
        let result = unsafe { SetParent(window, target) };
        if parent(window) != expected {
            result.context("reparenting the graph window")?;
            anyhow::bail!("the graph window did not move to its new parent");
        }
    }
    Ok(())
}

fn get_long(window: HWND, index: WINDOW_LONG_PTR_INDEX) -> u32 {
    unsafe { GetWindowLongPtrW(window, index) as u32 }
}

fn set_long(window: HWND, index: WINDOW_LONG_PTR_INDEX, value: u32) -> Result<()> {
    unsafe {
        SetLastError(ERROR_SUCCESS);
        if SetWindowLongPtrW(window, index, value as i32 as isize) == 0 && GetLastError() != ERROR_SUCCESS {
            return Err(::windows::core::Error::from_thread()).context("changing the graph window's style");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn borderless_fullscreen_style_distinguishes_games_from_maximized_apps() {
        // Typical borderless/windowed-fullscreen game (WS_POPUP | WS_VISIBLE).
        assert!(is_fullscreen_style((WS_POPUP | WS_VISIBLE).0, 0, false));
        // Borderless window with WS_BORDER only (no WS_DLGFRAME -> not full WS_CAPTION).
        assert!(is_fullscreen_style((WS_POPUP | WS_BORDER | WS_VISIBLE).0, 0, false));
        // With no visible taskbar (`rcWork == rcMonitor`), standard maximized apps are excluded.
        assert!(!is_fullscreen_style((WS_OVERLAPPEDWINDOW | WS_MAXIMIZE | WS_VISIBLE).0, 0, false));
        // With a visible taskbar, a game covering the full monitor over the taskbar still counts
        // even if its engine keeps `WS_CAPTION` set.
        assert!(is_fullscreen_style((WS_OVERLAPPEDWINDOW | WS_VISIBLE).0, 0, true));
        // Tool overlays and child windows must never trigger fullscreen suspend.
        assert!(!is_fullscreen_style(WS_POPUP.0, WS_EX_TOOLWINDOW.0, true));
        assert!(!is_fullscreen_style(WS_CHILD.0, 0, true));
    }

    #[test]
    fn rect_covers_monitor_handles_primary_and_secondary_displays() {
        let primary = [0, 0, 1920, 1080];
        assert!(rect_covers_monitor([0, 0, 1920, 1080], primary));
        assert!(rect_covers_monitor([-1, -1, 1921, 1081], primary));
        // Maximized window stopping above a 40px taskbar does not cover the full monitor.
        assert!(!rect_covers_monitor([-8, -8, 1928, 1048], primary));

        let secondary = [1920, 0, 4480, 1440];
        assert!(rect_covers_monitor([1920, 0, 4480, 1440], secondary));
        assert!(!rect_covers_monitor([1920, 0, 4480, 1400], secondary));
    }
}
