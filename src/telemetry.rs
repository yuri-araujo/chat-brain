//! Lightweight background system & per-process telemetry sampler for the top-right HUD widget:
//! - CPU total % and Chat Brain process CPU % (`GetSystemTimes` + `GetProcessTimes`)
//! - GPU total % and Chat Brain process GPU % (Windows PDH `\GPU Engine(*)\Utilization Percentage`)
//! - RAM total used / installed and Chat Brain process memory (`GlobalMemoryStatusEx` + `K32GetProcessMemoryInfo`)
//! - App storage footprint in GB relative to the host drive (`GetDiskFreeSpaceExW` + DB/model/exe walk)

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

const SAMPLE_INTERVAL: Duration = Duration::from_millis(1500);
const PRIME_DELAY: Duration = Duration::from_millis(550);
const STORAGE_REFRESH_INTERVAL: Duration = Duration::from_secs(30);

#[derive(Clone, Debug, Default)]
pub struct TelemetrySnapshot {
    pub ready: bool,
    pub cpu_total_pct: f32,
    pub cpu_app_pct: f32,
    pub cpu_cores: usize,
    pub gpu_available: bool,
    pub gpu_total_pct: f32,
    pub gpu_app_pct: f32,
    pub gpu_name: String,
    pub ram_used_bytes: u64,
    pub ram_total_bytes: u64,
    pub ram_app_bytes: u64,
    pub drive_label: String,
    pub drive_total_bytes: u64,
    pub drive_free_bytes: u64,
    pub app_storage_bytes: u64,
    pub db_bytes: u64,
    pub assets_bytes: u64,
    pub exe_bytes: u64,
}

struct Control {
    active: bool,
    stop: bool,
}

pub struct TelemetryMonitor {
    snapshot: Arc<Mutex<TelemetrySnapshot>>,
    control: Arc<(Mutex<Control>, Condvar)>,
}

impl TelemetryMonitor {
    pub fn start(db_path: PathBuf, model_dir: PathBuf, wake: Arc<dyn Fn() + Send + Sync>) -> Self {
        let cores = std::thread::available_parallelism().map(usize::from).unwrap_or(1);
        let initial = TelemetrySnapshot { cpu_cores: cores, ..TelemetrySnapshot::default() };
        let snapshot = Arc::new(Mutex::new(initial));
        // Start parked until an interactive frame explicitly activates the System Monitor HUD.
        let control = Arc::new((Mutex::new(Control { active: false, stop: false }), Condvar::new()));

        let snap_bg = snapshot.clone();
        let control_bg = control.clone();

        let _ = std::thread::Builder::new().name("chat-brain-telemetry".into()).spawn(move || {
            run_loop(db_path, model_dir, snap_bg, control_bg, wake);
        });

        Self { snapshot, control }
    }

    pub fn set_active(&self, active: bool) {
        let (lock, cv) = &*self.control;
        let mut ctrl = lock.lock().unwrap_or_else(|e| e.into_inner());
        if ctrl.active != active {
            ctrl.active = active;
            cv.notify_all();
        }
    }

    pub fn set_gpu_name(&self, name: String) {
        if let Ok(mut guard) = self.snapshot.lock() {
            guard.gpu_name = name;
        }
    }

    pub fn snapshot(&self) -> TelemetrySnapshot {
        self.snapshot.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

impl Drop for TelemetryMonitor {
    fn drop(&mut self) {
        let (lock, cv) = &*self.control;
        let mut ctrl = lock.lock().unwrap_or_else(|e| e.into_inner());
        ctrl.stop = true;
        cv.notify_all();
    }
}

fn run_loop(
    db_path: PathBuf,
    model_dir: PathBuf,
    snapshot: Arc<Mutex<TelemetrySnapshot>>,
    control: Arc<(Mutex<Control>, Condvar)>,
    wake: Arc<dyn Fn() + Send + Sync>,
) {
    let (lock, cv) = &*control;
    let mut sampler: Option<PlatformSampler> = None;
    let mut last_storage_scan: Option<Instant> = None;
    let mut cached_storage = StorageStats::default();

    loop {
        {
            let mut ctrl = lock.lock().unwrap_or_else(|e| e.into_inner());
            while !ctrl.active && !ctrl.stop {
                // Drop the PDH query handle while parked so idle / fullscreen-suspended /
                // Performance Mode holds zero performance-counter handles and zero wakeups.
                sampler = None;
                ctrl = cv.wait(ctrl).unwrap_or_else(|e| e.into_inner());
            }
            if ctrl.stop {
                break;
            }
        }

        if sampler.is_none() {
            let mut s = PlatformSampler::new();
            s.prime();
            sampler = Some(s);
            let ctrl = lock.lock().unwrap_or_else(|e| e.into_inner());
            let (ctrl, _) = cv.wait_timeout(ctrl, PRIME_DELAY).unwrap_or_else(|e| e.into_inner());
            if ctrl.stop {
                break;
            }
            if !ctrl.active {
                continue;
            }
        }

        let need_storage = last_storage_scan.is_none_or(|t| t.elapsed() >= STORAGE_REFRESH_INTERVAL);
        if need_storage {
            cached_storage = measure_storage(&db_path, &model_dir);
            last_storage_scan = Some(Instant::now());
        }

        if let Some(s) = sampler.as_mut() {
            let sample = s.sample();
            {
                let mut guard = snapshot.lock().unwrap_or_else(|e| e.into_inner());
                guard.ready = true;
                guard.cpu_total_pct = sample.cpu_total_pct;
                guard.cpu_app_pct = sample.cpu_app_pct;
                guard.gpu_available = sample.gpu_available;
                guard.gpu_total_pct = sample.gpu_total_pct;
                guard.gpu_app_pct = sample.gpu_app_pct;
                guard.ram_used_bytes = sample.ram_used_bytes;
                guard.ram_total_bytes = sample.ram_total_bytes;
                guard.ram_app_bytes = sample.ram_app_bytes;
                guard.drive_label = cached_storage.drive_label.clone();
                guard.drive_total_bytes = cached_storage.drive_total_bytes;
                guard.drive_free_bytes = cached_storage.drive_free_bytes;
                guard.app_storage_bytes = cached_storage.app_storage_bytes;
                guard.db_bytes = cached_storage.db_bytes;
                guard.assets_bytes = cached_storage.assets_bytes;
                guard.exe_bytes = cached_storage.exe_bytes;
            }
            wake();
        }

        let ctrl = lock.lock().unwrap_or_else(|e| e.into_inner());
        let (ctrl, _) = cv.wait_timeout(ctrl, SAMPLE_INTERVAL).unwrap_or_else(|e| e.into_inner());
        if ctrl.stop {
            break;
        }
    }
}

#[derive(Default)]
struct RawSample {
    cpu_total_pct: f32,
    cpu_app_pct: f32,
    gpu_available: bool,
    gpu_total_pct: f32,
    gpu_app_pct: f32,
    ram_used_bytes: u64,
    ram_total_bytes: u64,
    ram_app_bytes: u64,
}

#[derive(Default, Clone)]
struct StorageStats {
    drive_label: String,
    drive_total_bytes: u64,
    drive_free_bytes: u64,
    app_storage_bytes: u64,
    db_bytes: u64,
    assets_bytes: u64,
    exe_bytes: u64,
}

/// Parses a Windows PDH `\GPU Engine(*)\Utilization Percentage` instance string like
/// `pid_10484_luid_0x00000000_0x0000fdc8_phys_0_eng_0_engtype_3d` into `(pid, engine_key)`.
fn parse_gpu_engine_instance(name: &str) -> Option<(u32, &str)> {
    let rest = name.strip_prefix("pid_").or_else(|| name.strip_prefix("PID_"))?;
    let sep = rest.find('_')?;
    let pid: u32 = rest[..sep].parse().ok()?;
    let engine_key = &rest[sep + 1..];
    if engine_key.is_empty() {
        return None;
    }
    Some((pid, engine_key))
}

/// Computes Task-Manager-style `(total_gpu_pct, app_gpu_pct)` by summing utilization per GPU engine
/// across all processes (and for `my_pid`), then taking the peak engine utilization.
fn aggregate_gpu_samples<'a>(samples: impl IntoIterator<Item = (&'a str, f64)>, my_pid: u32) -> (f32, f32) {
    let mut sys_by_engine: HashMap<&'a str, f64> = HashMap::new();
    let mut app_by_engine: HashMap<&'a str, f64> = HashMap::new();
    for (name, val) in samples {
        if !val.is_finite() || val < 0.0 {
            continue;
        }
        if let Some((pid, engine)) = parse_gpu_engine_instance(name) {
            *sys_by_engine.entry(engine).or_insert(0.0) += val;
            if pid == my_pid {
                *app_by_engine.entry(engine).or_insert(0.0) += val;
            }
        }
    }
    let sys = sys_by_engine.into_values().fold(0.0f64, f64::max).clamp(0.0, 100.0) as f32;
    let app = app_by_engine.into_values().fold(0.0f64, f64::max).clamp(0.0, 100.0) as f32;
    (sys, app.min(sys.max(app)))
}

fn dir_size(path: &Path) -> u64 {
    let Ok(meta) = std::fs::metadata(path) else { return 0 };
    if meta.is_file() {
        return meta.len();
    }
    let mut total = 0u64;
    let Ok(entries) = std::fs::read_dir(path) else { return 0 };
    for entry in entries.flatten() {
        let p = entry.path();
        if let Ok(ft) = entry.file_type() {
            if ft.is_file() {
                total = total.saturating_add(entry.metadata().map_or(0, |m| m.len()));
            } else if ft.is_dir() {
                total = total.saturating_add(dir_size(&p));
            }
        }
    }
    total
}

fn file_len(path: &Path) -> u64 {
    std::fs::metadata(path).map_or(0, |m| m.len())
}

fn measure_storage(db_path: &Path, model_dir: &Path) -> StorageStats {
    // Database + SQLite WAL/SHM companion files.
    let mut db_bytes = file_len(db_path);
    if let Some(os) = db_path.as_os_str().to_str() {
        db_bytes = db_bytes.saturating_add(file_len(Path::new(&format!("{os}-wal"))));
        db_bytes = db_bytes.saturating_add(file_len(Path::new(&format!("{os}-shm"))));
    }

    // Model directory + bundled fonts (`assets/` parent if model_dir is `assets/models/<name>`).
    let assets_root = model_dir
        .parent()
        .and_then(|p| p.parent())
        .filter(|p| p.file_name().is_some_and(|n| n.eq_ignore_ascii_case("assets")))
        .unwrap_or(model_dir);
    let assets_bytes = dir_size(assets_root);

    let exe_bytes = std::env::current_exe().ok().map_or(0, |p| file_len(&p));
    let app_storage_bytes = db_bytes.saturating_add(assets_bytes).saturating_add(exe_bytes);

    let anchor = std::fs::canonicalize(db_path)
        .or_else(|_| std::env::current_exe())
        .unwrap_or_else(|_| db_path.to_path_buf());
    let (drive_label, drive_total_bytes, drive_free_bytes) = disk_space_for(&anchor);

    StorageStats {
        drive_label,
        drive_total_bytes,
        drive_free_bytes,
        app_storage_bytes,
        db_bytes,
        assets_bytes,
        exe_bytes,
    }
}

#[cfg(windows)]
fn disk_space_for(path: &Path) -> (String, u64, u64) {
    use windows::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
    use windows::core::PCWSTR;

    let raw = path.to_string_lossy();
    let trimmed = raw.strip_prefix(r"\\?\").unwrap_or(&raw);
    let (label, root) = if trimmed.len() >= 2 && trimmed.as_bytes()[1] == b':' {
        let drive = &trimmed[..2];
        (drive.to_uppercase(), format!("{drive}\\"))
    } else {
        ("Disk".to_owned(), path.parent().unwrap_or(path).to_string_lossy().into_owned())
    };
    let wide: Vec<u16> = root.encode_utf16().chain(std::iter::once(0)).collect();
    let mut free_avail = 0u64;
    let mut total = 0u64;
    let mut total_free = 0u64;
    let ok = unsafe {
        GetDiskFreeSpaceExW(PCWSTR(wide.as_ptr()), Some(&mut free_avail), Some(&mut total), Some(&mut total_free))
    }
    .is_ok();
    if ok { (label, total, total_free) } else { (label, 0, 0) }
}

#[cfg(not(windows))]
fn disk_space_for(_path: &Path) -> (String, u64, u64) {
    ("Disk".to_owned(), 0, 0)
}

#[cfg(windows)]
struct PlatformSampler {
    pid: u32,
    prev_sys_idle: u64,
    prev_sys_kernel: u64,
    prev_sys_user: u64,
    prev_proc_kernel: u64,
    prev_proc_user: u64,
    has_cpu_prev: bool,
    pdh_query: windows::Win32::System::Performance::PDH_HQUERY,
    pdh_gpu_counter: windows::Win32::System::Performance::PDH_HCOUNTER,
}

#[cfg(windows)]
impl PlatformSampler {
    fn new() -> Self {
        use windows::Win32::System::Performance::{
            PDH_HCOUNTER, PDH_HQUERY, PdhAddEnglishCounterW, PdhCloseQuery, PdhOpenQueryW,
        };
        use windows::core::w;

        let mut query = PDH_HQUERY::default();
        let mut counter = PDH_HCOUNTER::default();
        unsafe {
            if PdhOpenQueryW(None, 0, &mut query) == 0 {
                if PdhAddEnglishCounterW(query, w!("\\GPU Engine(*)\\Utilization Percentage"), 0, &mut counter) != 0 {
                    let _ = PdhCloseQuery(query);
                    query = PDH_HQUERY::default();
                    counter = PDH_HCOUNTER::default();
                }
            } else {
                query = PDH_HQUERY::default();
            }
        }
        Self {
            pid: std::process::id(),
            prev_sys_idle: 0,
            prev_sys_kernel: 0,
            prev_sys_user: 0,
            prev_proc_kernel: 0,
            prev_proc_user: 0,
            has_cpu_prev: false,
            pdh_query: query,
            pdh_gpu_counter: counter,
        }
    }

    fn prime(&mut self) {
        let _ = self.sample_cpu();
        if !self.pdh_query.is_invalid() {
            unsafe {
                let _ = windows::Win32::System::Performance::PdhCollectQueryData(self.pdh_query);
            }
        }
    }

    fn sample(&mut self) -> RawSample {
        let (cpu_total_pct, cpu_app_pct) = self.sample_cpu();
        let (gpu_available, gpu_total_pct, gpu_app_pct) = self.sample_gpu();
        let (ram_used_bytes, ram_total_bytes, ram_app_bytes) = self.sample_ram();
        RawSample {
            cpu_total_pct,
            cpu_app_pct,
            gpu_available,
            gpu_total_pct,
            gpu_app_pct,
            ram_used_bytes,
            ram_total_bytes,
            ram_app_bytes,
        }
    }

    fn sample_cpu(&mut self) -> (f32, f32) {
        use windows::Win32::Foundation::FILETIME;
        use windows::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes, GetSystemTimes};

        let ft_u64 = |ft: FILETIME| -> u64 { ((ft.dwHighDateTime as u64) << 32) | (ft.dwLowDateTime as u64) };

        let (mut idle, mut kernel, mut user) = (FILETIME::default(), FILETIME::default(), FILETIME::default());
        let (mut c, mut e, mut pk, mut pu) =
            (FILETIME::default(), FILETIME::default(), FILETIME::default(), FILETIME::default());
        let sys_ok = unsafe { GetSystemTimes(Some(&mut idle), Some(&mut kernel), Some(&mut user)) }.is_ok();
        let proc_ok =
            unsafe { GetProcessTimes(GetCurrentProcess(), &mut c, &mut e, &mut pk, &mut pu) }.is_ok();
        if !sys_ok || !proc_ok {
            return (0.0, 0.0);
        }

        let (si, sk, su) = (ft_u64(idle), ft_u64(kernel), ft_u64(user));
        let (p_k, p_u) = (ft_u64(pk), ft_u64(pu));
        if !self.has_cpu_prev {
            self.prev_sys_idle = si;
            self.prev_sys_kernel = sk;
            self.prev_sys_user = su;
            self.prev_proc_kernel = p_k;
            self.prev_proc_user = p_u;
            self.has_cpu_prev = true;
            return (0.0, 0.0);
        }

        let d_idle = si.saturating_sub(self.prev_sys_idle);
        let d_kernel = sk.saturating_sub(self.prev_sys_kernel);
        let d_user = su.saturating_sub(self.prev_sys_user);
        let d_proc = p_k.saturating_sub(self.prev_proc_kernel).saturating_add(p_u.saturating_sub(self.prev_proc_user));

        self.prev_sys_idle = si;
        self.prev_sys_kernel = sk;
        self.prev_sys_user = su;
        self.prev_proc_kernel = p_k;
        self.prev_proc_user = p_u;

        // `d_kernel` includes `d_idle`, so `total = d_kernel + d_user` spans all logical cores.
        let total = d_kernel.saturating_add(d_user);
        if total == 0 {
            return (0.0, 0.0);
        }
        let busy = total.saturating_sub(d_idle);
        let sys_pct = (busy as f64 / total as f64 * 100.0).clamp(0.0, 100.0) as f32;
        let app_pct = (d_proc as f64 / total as f64 * 100.0).clamp(0.0, 100.0) as f32;
        (sys_pct, app_pct)
    }

    fn sample_gpu(&mut self) -> (bool, f32, f32) {
        use windows::Win32::System::Performance::{
            PDH_FMT_COUNTERVALUE_ITEM_W, PDH_FMT_DOUBLE, PDH_MORE_DATA, PdhCollectQueryData,
            PdhGetFormattedCounterArrayW,
        };

        if self.pdh_query.is_invalid() || self.pdh_gpu_counter.is_invalid() {
            return (false, 0.0, 0.0);
        }
        unsafe {
            if PdhCollectQueryData(self.pdh_query) != 0 {
                return (false, 0.0, 0.0);
            }
            let mut buf_size = 0u32;
            let mut item_count = 0u32;
            let status = PdhGetFormattedCounterArrayW(
                self.pdh_gpu_counter,
                PDH_FMT_DOUBLE,
                &mut buf_size,
                &mut item_count,
                None,
            );
            if status != PDH_MORE_DATA || buf_size == 0 || item_count == 0 {
                return (true, 0.0, 0.0);
            }
            // Allocate properly aligned storage for `PDH_FMT_COUNTERVALUE_ITEM_W` array + trailing UTF-16 strings.
            let elem_size = size_of::<PDH_FMT_COUNTERVALUE_ITEM_W>();
            let cap = (buf_size as usize).div_ceil(elem_size);
            let mut buf: Vec<PDH_FMT_COUNTERVALUE_ITEM_W> = vec![PDH_FMT_COUNTERVALUE_ITEM_W::default(); cap];
            let status = PdhGetFormattedCounterArrayW(
                self.pdh_gpu_counter,
                PDH_FMT_DOUBLE,
                &mut buf_size,
                &mut item_count,
                Some(buf.as_mut_ptr()),
            );
            if status != 0 {
                return (false, 0.0, 0.0);
            }
            let count = (item_count as usize).min(buf.len());
            let mut pairs: Vec<(String, f64)> = Vec::with_capacity(count);
            for item in &buf[..count] {
                if item.FmtValue.CStatus == 0
                    && !item.szName.is_null()
                    && let Ok(name) = item.szName.to_string()
                {
                    pairs.push((name, item.FmtValue.Anonymous.doubleValue));
                }
            }
            let (sys, app) = aggregate_gpu_samples(pairs.iter().map(|(s, v)| (s.as_str(), *v)), self.pid);
            (true, sys, app)
        }
    }

    fn sample_ram(&self) -> (u64, u64, u64) {
        use windows::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX};
        use windows::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        use windows::Win32::System::Threading::GetCurrentProcess;

        let mut mem = MEMORYSTATUSEX { dwLength: size_of::<MEMORYSTATUSEX>() as u32, ..Default::default() };
        let (sys_used, sys_total) = if unsafe { GlobalMemoryStatusEx(&mut mem) }.is_ok() {
            (mem.ullTotalPhys.saturating_sub(mem.ullAvailPhys), mem.ullTotalPhys)
        } else {
            (0, 0)
        };

        let mut pmc = PROCESS_MEMORY_COUNTERS_EX {
            cb: size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32,
            ..Default::default()
        };
        let app_bytes = if unsafe {
            K32GetProcessMemoryInfo(
                GetCurrentProcess(),
                (&mut pmc as *mut PROCESS_MEMORY_COUNTERS_EX).cast(),
                size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32,
            )
        }
        .as_bool()
        {
            // WorkingSetSize reflects active physical RAM held by the app (closely aligned with Task Manager).
            pmc.WorkingSetSize as u64
        } else {
            0
        };

        (sys_used, sys_total, app_bytes)
    }
}

#[cfg(windows)]
impl Drop for PlatformSampler {
    fn drop(&mut self) {
        if !self.pdh_query.is_invalid() {
            unsafe {
                let _ = windows::Win32::System::Performance::PdhCloseQuery(self.pdh_query);
            }
        }
    }
}

#[cfg(not(windows))]
struct PlatformSampler;

#[cfg(not(windows))]
impl PlatformSampler {
    fn new() -> Self {
        Self
    }

    fn prime(&mut self) {}

    fn sample(&mut self) -> RawSample {
        RawSample::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_aggregates_windows_gpu_engine_samples() {
        let samples = [
            ("pid_100_luid_0x0_phys_0_eng_0_engtype_3d", 14.5),
            ("pid_200_luid_0x0_phys_0_eng_0_engtype_3d", 8.0),
            ("pid_200_luid_0x0_phys_0_eng_1_engtype_copy", 3.5),
            ("pid_300_luid_0x0_phys_0_eng_2_engtype_videodecode", 32.0),
        ];
        let (sys, app) = aggregate_gpu_samples(samples, 200);
        // Peak total engine is videodecode (32.0%); peak engine for pid 200 is 3d (8.0%).
        assert!((sys - 32.0).abs() < 1e-4, "sys = {sys}");
        assert!((app - 8.0).abs() < 1e-4, "app = {app}");
    }
}
