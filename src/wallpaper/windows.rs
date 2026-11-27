//! Explorer's undocumented wallpaper window hierarchy, session-wide shortcut, and
//! fullscreen / battery power awareness so animations pause automatically when unseen.

use std::cell::Cell;
use std::ffi::c_void;
use std::rc::Rc;
use std::time::{Duration, Instant};

use ::windows::Win32::Foundation::{COLORREF, ERROR_SUCCESS, GetLastError, HWND, LPARAM, POINT, RECT, SetLastError, WPARAM};
use ::windows::Win32::Graphics::Gdi::ClientToScreen;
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
        self.check_at = Instant::now();
    }

    pub(crate) fn enter(&mut self, window: &Window) -> Result<()> {
        let window = hwnd(window)?;
        self.chrome = Some(Chrome::read(window)?);
        let _ = unsafe { ShowWindow(window, SW_HIDE) };
        self.passive = true;
        self.live = false;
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
        Ok(())
    }

    /// Places the window over `bounds` (`[x, y, width, height]` in virtual-desktop pixels),
    /// repairing the attachment if Explorer changed. With `allow_live` and the desktop
    /// icons hidden, the window goes above the icon layer and takes mouse input;
    /// otherwise it stays behind the icons, input-disabled. [`Self::live`] reports which.
    pub(crate) fn sync(&mut self, window: &Window, bounds: [i32; 4], allow_live: bool) {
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

/// True when a fullscreen game, presentation, or D3D fullscreen app covers the desktop.
pub(crate) fn is_fullscreen_busy() -> bool {
    matches!(
        unsafe { SHQueryUserNotificationState() },
        Ok(QUNS_BUSY | QUNS_RUNNING_D3D_FULL_SCREEN | QUNS_PRESENTATION_MODE)
    )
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
