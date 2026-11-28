//! Windows logon auto-start management via `HKCU\Software\Microsoft\Windows\CurrentVersion\Run`.

use std::path::{Path, PathBuf};

use anyhow::Result;

/// Picks the best executable path to register for Windows Startup: uses `current_exe()`,
/// upgrading `target\debug\chat-brain.exe` to `target\release\chat-brain.exe` when available
/// so boot-time launches stay fast and silent without a console window.
pub fn preferred_exe_path() -> Result<PathBuf> {
    let exe = std::env::current_exe()?;
    if let Some(dir) = exe.parent()
        && dir.file_name().is_some_and(|n| n.eq_ignore_ascii_case("debug"))
        && let Some(target_dir) = dir.parent()
        && let Some(file_name) = exe.file_name()
    {
        let release = target_dir.join("release").join(file_name);
        if release.is_file() {
            return Ok(release);
        }
    }
    Ok(exe)
}

/// Formats the Windows Run registry command line for silent wallpaper startup.
pub fn startup_command(exe: &Path) -> String {
    format!("\"{}\" wallpaper", exe.display())
}

#[cfg(windows)]
mod imp {
    use anyhow::{Context, Result};
    use windows::Win32::Foundation::{ERROR_FILE_NOT_FOUND, ERROR_SUCCESS};
    use windows::Win32::System::Registry::{
        HKEY, HKEY_CURRENT_USER, KEY_READ, KEY_SET_VALUE, REG_SZ, REG_VALUE_TYPE, RegCloseKey, RegDeleteValueW,
        RegOpenKeyExW, RegQueryValueExW, RegSetValueExW,
    };
    use windows::core::{PCWSTR, w};

    use super::{preferred_exe_path, startup_command};

    const RUN_KEY: PCWSTR = w!("Software\\Microsoft\\Windows\\CurrentVersion\\Run");
    const VALUE_NAME: PCWSTR = w!("ChatBrain");

    struct KeyGuard(HKEY);

    impl Drop for KeyGuard {
        fn drop(&mut self) {
            unsafe {
                let _ = RegCloseKey(self.0);
            }
        }
    }

    pub fn is_enabled() -> bool {
        let mut hkey = HKEY::default();
        let status = unsafe { RegOpenKeyExW(HKEY_CURRENT_USER, RUN_KEY, Some(0), KEY_READ, &mut hkey) };
        if status != ERROR_SUCCESS {
            return false;
        }
        let _guard = KeyGuard(hkey);
        let mut kind = REG_VALUE_TYPE::default();
        let mut len = 0u32;
        let query = unsafe { RegQueryValueExW(hkey, VALUE_NAME, None, Some(&mut kind), None, Some(&mut len)) };
        query == ERROR_SUCCESS && len > 2
    }

    pub fn set_enabled(enabled: bool) -> Result<()> {
        let mut hkey = HKEY::default();
        let status = unsafe { RegOpenKeyExW(HKEY_CURRENT_USER, RUN_KEY, Some(0), KEY_SET_VALUE, &mut hkey) };
        if status != ERROR_SUCCESS {
            return Err(windows::core::Error::from(status)).context("opening HKCU Run startup registry key");
        }
        let _guard = KeyGuard(hkey);

        if enabled {
            let exe = preferred_exe_path().context("resolving chat-brain executable path")?;
            let cmd = startup_command(&exe);
            let wide: Vec<u16> = cmd.encode_utf16().chain(std::iter::once(0)).collect();
            let bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(wide.as_ptr().cast::<u8>(), wide.len() * std::mem::size_of::<u16>())
            };
            let res = unsafe { RegSetValueExW(hkey, VALUE_NAME, Some(0), REG_SZ, Some(bytes)) };
            if res != ERROR_SUCCESS {
                return Err(windows::core::Error::from(res)).context("writing ChatBrain startup registry entry");
            }
        } else {
            let res = unsafe { RegDeleteValueW(hkey, VALUE_NAME) };
            if res != ERROR_SUCCESS && res != ERROR_FILE_NOT_FOUND {
                return Err(windows::core::Error::from(res)).context("removing ChatBrain startup registry entry");
            }
        }
        Ok(())
    }
}

#[cfg(not(windows))]
mod imp {
    use anyhow::Result;

    pub fn is_enabled() -> bool {
        false
    }

    pub fn set_enabled(_enabled: bool) -> Result<()> {
        Ok(())
    }
}

/// True when `ChatBrain` is currently registered in Windows logon Startup.
pub fn is_enabled() -> bool {
    imp::is_enabled()
}

/// Registers or removes `ChatBrain` from Windows logon Startup.
pub fn set_enabled(enabled: bool) -> Result<()> {
    imp::set_enabled(enabled)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_quoted_wallpaper_startup_command() {
        let cmd = startup_command(Path::new(r"C:\Program Files\Chat Brain\chat-brain.exe"));
        assert_eq!(cmd, r#""C:\Program Files\Chat Brain\chat-brain.exe" wallpaper"#);
    }
}
