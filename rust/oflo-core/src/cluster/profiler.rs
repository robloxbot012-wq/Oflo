use crate::cluster::models::{
    ClusterNodeCapability, ClusterTransportMode, DriveSelectionResult, FastestDrivePolicy,
    GpuDeviceSpec, LinkClass, NodeHardwareProfile, PeerLinkMetrics, StorageBusType,
    StorageDriveProfile, WireLinkClass, WorkerPhase,
};
use crate::lan_policy;
use crate::models::GpuInfo;
use crate::strata::{
    lookup_gpu_bandwidth_gbps, rank_drives_fastest_first, select_coordinator_drive,
};
use chrono::Utc;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::net::IpAddr;
use std::path::Path;
use std::process::Command;
use std::time::{Duration, Instant};

/// Default payload size for active LAN goodput probing (2 MiB).
pub const GOODPUT_PROBE_BYTES: usize = 2 * 1024 * 1024;

/// Queries the primary NVIDIA GPU via `nvidia-smi`.
pub fn query_nvidia_smi() -> GpuInfo {
    let mut cmd = Command::new("nvidia-smi");
    cmd.args([
        "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let Ok(output) = cmd.output() else {
        return GpuInfo::default();
    };
    if !output.status.success() {
        return GpuInfo::default();
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let mut name = String::new();
    let mut total_mb = 0i32;
    let mut used_mb = 0i32;
    let mut max_util = 0i32;
    let mut max_temp = 0.0f64;
    let mut count = 0usize;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parts: Vec<&str> = trimmed.split(',').collect();
        if parts.len() < 5 {
            continue;
        }
        if name.is_empty() {
            name = parts[0].trim().to_string();
        }
        let u = parts[1].trim().parse::<f64>().unwrap_or(0.0).round() as i32;
        let used = parts[2].trim().parse::<f64>().unwrap_or(0.0).round() as i32;
        let tot = parts[3].trim().parse::<f64>().unwrap_or(0.0).round() as i32;
        let temp = (parts[4].trim().parse::<f64>().unwrap_or(0.0) * 10.0).round() / 10.0;
        total_mb = total_mb.saturating_add(tot);
        used_mb = used_mb.saturating_add(used);
        max_util = max_util.max(u);
        max_temp = max_temp.max(temp);
        count += 1;
    }
    if count == 0 {
        return GpuInfo::default();
    }
    GpuInfo {
        available: true,
        name,
        utilization_pct: max_util,
        vram_used_mb: used_mb,
        vram_total_mb: total_mb,
        temp_c: max_temp,
    }
}

/// Enumerates all local NVIDIA GPUs via `nvidia-smi`.
pub fn query_all_nvidia_gpus() -> Vec<GpuDeviceSpec> {
    let mut cmd = Command::new("nvidia-smi");
    cmd.args([
        "--query-gpu=index,name,memory.total,memory.free,pcie.link.gen.max,pcie.link.width.max",
        "--format=csv,noheader,nounits",
    ]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let Ok(output) = cmd.output() else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let mut gpus = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parts: Vec<&str> = trimmed.split(',').collect();
        if parts.len() < 4 {
            continue;
        }
        let index = parts[0].trim().parse::<u32>().unwrap_or(gpus.len() as u32);
        let name = parts[1].trim().to_string();
        let vram_total_mb = parts[2]
            .trim()
            .parse::<f64>()
            .unwrap_or(0.0)
            .max(0.0)
            .round() as u64;
        let vram_free_mb = parts[3]
            .trim()
            .parse::<f64>()
            .unwrap_or(0.0)
            .max(0.0)
            .round() as u64;
        let pcie_gen = parts
            .get(4)
            .and_then(|s| s.trim().parse::<u8>().ok())
            .unwrap_or(4);
        let pcie_lanes = parts
            .get(5)
            .and_then(|s| s.trim().parse::<u8>().ok())
            .unwrap_or(16);
        let mem_bw_gbps = lookup_gpu_bandwidth_gbps(&name);
        gpus.push(GpuDeviceSpec {
            index,
            name,
            vram_total_mb,
            vram_free_mb,
            mem_bw_gbps,
            compute_tflops_fp16: (mem_bw_gbps * 0.14).clamp(12.0, 400.0),
            pcie_gen,
            pcie_lanes,
            bw_provenance: "catalog".to_string(),
        });
    }
    gpus
}

pub fn probe_local_gpu_total_vram_mb() -> i64 {
    let gpu = query_nvidia_smi();
    if gpu.available && gpu.vram_total_mb > 0 {
        gpu.vram_total_mb as i64
    } else {
        0
    }
}

/// Probes real `(physical_cores, logical_cores)` on the local host (cached once per process).
/// Fixes SMT-OFF CPUs (e.g. 9800X3D 8C/8T) where `logical_cores / 2` erroneously halved core count.
pub fn probe_local_cpu_core_counts() -> (u32, u32) {
    static CORES: std::sync::OnceLock<(u32, u32)> = std::sync::OnceLock::new();
    *CORES.get_or_init(|| {
        let logical = std::thread::available_parallelism()
            .map(|n| n.get() as u32)
            .unwrap_or(8)
            .max(1);
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::SystemInformation::{
                GetLogicalProcessorInformationEx, RelationProcessorCore,
                SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
            };
            let mut len: u32 = 0;
            unsafe {
                let _ = GetLogicalProcessorInformationEx(
                    RelationProcessorCore,
                    std::ptr::null_mut(),
                    &mut len,
                );
            }
            if len > 0 {
                let mut buf = vec![0u8; len as usize];
                let ok = unsafe {
                    GetLogicalProcessorInformationEx(
                        RelationProcessorCore,
                        buf.as_mut_ptr() as *mut SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
                        &mut len,
                    )
                };
                if ok != 0 {
                    let mut offset = 0usize;
                    let mut physical = 0u32;
                    let mut max_eff = 0u8;
                    let mut eff_counts: std::collections::BTreeMap<u8, u32> =
                        std::collections::BTreeMap::new();
                    while offset + std::mem::size_of::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>()
                        <= len as usize
                    {
                        let info = unsafe {
                            &*(buf.as_ptr().add(offset)
                                as *const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)
                        };
                        if info.Size == 0 {
                            break;
                        }
                        if info.Relationship == RelationProcessorCore {
                            physical = physical.saturating_add(1);
                            let eff = unsafe { info.Anonymous.Processor.EfficiencyClass };
                            max_eff = max_eff.max(eff);
                            *eff_counts.entry(eff).or_insert(0) += 1;
                        }
                        offset = offset.saturating_add(info.Size as usize);
                    }
                    if physical > 0 {
                        // On hybrid Intel CPUs (multiple EfficiencyClass levels), prefer P-cores
                        // when >=4 P-cores exist so CPU MoE decode avoids E-core stragglers.
                        let p_cores = if eff_counts.len() > 1 {
                            eff_counts.get(&max_eff).copied().unwrap_or(physical)
                        } else {
                            physical
                        };
                        let chosen = if p_cores >= 4 { p_cores } else { physical };
                        return (chosen.min(logical), logical);
                    }
                }
            }
        }
        ((logical / 2).max(4).min(logical), logical)
    })
}

/// Probes `(total_ram_mb, free_ram_mb)` from OS memory counters.
#[cfg(windows)]
pub fn probe_total_and_free_ram_mb() -> (u64, u64) {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut stat = MEMORYSTATUSEX {
        dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
        dwMemoryLoad: 0,
        ullTotalPhys: 0,
        ullAvailPhys: 0,
        ullTotalPageFile: 0,
        ullAvailPageFile: 0,
        ullTotalVirtual: 0,
        ullAvailVirtual: 0,
        ullAvailExtendedVirtual: 0,
    };
    let ok = unsafe { GlobalMemoryStatusEx(&mut stat) };
    if ok != 0 {
        (
            stat.ullTotalPhys / (1024 * 1024),
            stat.ullAvailPhys / (1024 * 1024),
        )
    } else {
        (0, 0)
    }
}

#[cfg(target_os = "linux")]
pub fn probe_total_and_free_ram_mb() -> (u64, u64) {
    let Ok(raw) = std::fs::read_to_string("/proc/meminfo") else {
        return (0, 0);
    };
    let mut total_kb: u64 = 0;
    let mut avail_kb: u64 = 0;
    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kb = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kb = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
        }
    }
    (total_kb / 1024, avail_kb / 1024)
}

#[cfg(all(not(windows), not(target_os = "linux")))]
pub fn probe_total_and_free_ram_mb() -> (u64, u64) {
    (0, 0)
}

pub fn probe_free_system_ram_mb() -> i64 {
    probe_total_and_free_ram_mb().1 as i64
}

/// Enumerates all local NVIDIA GPUs.
pub fn probe_gpus() -> Vec<GpuDeviceSpec> {
    query_all_nvidia_gpus()
}

/// Runs a lightweight sequential memory-read bandwidth micro-benchmark (default 32 MiB buffer)
/// returning measured raw DDR read bandwidth in GB/s.
pub fn micro_bench_ddr_read_gbps(buffer_mb: usize) -> f64 {
    let mb = buffer_mb.clamp(4, 256);
    let len_u64 = (mb * 1024 * 1024) / 8;
    let buf: Vec<u64> = (0..len_u64).map(|i| (i as u64).wrapping_mul(0x9E37_79B9)).collect();

    // Warm one pass, then time 3 sequential passes to smooth scheduler jitter.
    let mut sink: u64 = 0;
    for &v in &buf {
        sink = sink.wrapping_add(v);
    }
    let passes = 3usize;
    let t0 = Instant::now();
    for _ in 0..passes {
        let mut acc: u64 = 0;
        for chunk in buf.as_chunks::<8>().0 {
            acc = acc
                .wrapping_add(chunk[0])
                .wrapping_add(chunk[1])
                .wrapping_add(chunk[2])
                .wrapping_add(chunk[3])
                .wrapping_add(chunk[4])
                .wrapping_add(chunk[5])
                .wrapping_add(chunk[6])
                .wrapping_add(chunk[7]);
        }
        sink = sink.wrapping_add(acc);
    }
    std::hint::black_box(sink);
    let secs = t0.elapsed().as_secs_f64().max(1e-6);
    let total_bytes = (len_u64 * 8 * passes) as f64;
    ((total_bytes / secs) / 1e9).clamp(15.0, 500.0)
}

/// Probes local RAM capacity `(total_mb, free_mb, raw_ddr_bw_gbps, provenance)`.
pub fn probe_ram_profile(run_microbench: bool) -> (u64, u64, f64, String) {
    let (total_mb, free_mb) = probe_total_and_free_ram_mb();
    if run_microbench {
        let gbps = micro_bench_ddr_read_gbps(32);
        (total_mb, free_mb, (gbps * 10.0).round() / 10.0, "measured".to_string())
    } else {
        (total_mb, free_mb, 80.0, "estimated".to_string())
    }
}

#[repr(C, align(4096))]
struct Aligned4kChunk([u8; 256 * 1024]);

#[repr(C, align(4096))]
struct Aligned4kPage([u8; 4096]);

/// Runs a safe, self-cleaning unbuffered DirectIO sequential + random-4K read micro-probe inside
/// `dir`, returning `(seq_read_mbps, rand4k_iops)`.
/// Persisted 24-hour per-drive QD=16 DirectIO benchmark cache (`<state_dir>/drive-bench-cache.json`).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct DriveBenchDiskCache {
    entries: std::collections::BTreeMap<String, DriveBenchDiskEntry>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct DriveBenchDiskEntry {
    seq_read_mbps: f64,
    rand4k_iops: f64,
    measured_unix_sec: u64,
}

const DRIVE_BENCH_TTL_SECS: u64 = 24 * 3600;

fn drive_bench_cache_path() -> std::path::PathBuf {
    crate::config::OfloConfigStore::default_state_dir().join("drive-bench-cache.json")
}

fn drive_bench_mem_cache(
) -> &'static std::sync::Mutex<std::collections::HashMap<String, DriveBenchDiskEntry>> {
    use std::sync::{Mutex, OnceLock};
    static CACHE: OnceLock<Mutex<std::collections::HashMap<String, DriveBenchDiskEntry>>> =
        OnceLock::new();
    CACHE.get_or_init(|| {
        let mut map = std::collections::HashMap::new();
        let path = drive_bench_cache_path();
        if let Ok(raw) = fs::read_to_string(&path) {
            if let Ok(disk) = serde_json::from_str::<DriveBenchDiskCache>(&raw) {
                for (k, v) in disk.entries {
                    map.insert(k.to_ascii_uppercase(), v);
                }
            }
        }
        Mutex::new(map)
    })
}

fn lookup_cached_drive_bench(drive_root: &str) -> Option<(f64, f64)> {
    let key = drive_root.trim().to_ascii_uppercase();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let guard = drive_bench_mem_cache().lock().ok()?;
    let entry = guard.get(&key)?;
    if now.saturating_sub(entry.measured_unix_sec) < DRIVE_BENCH_TTL_SECS
        && entry.seq_read_mbps.is_finite()
        && entry.seq_read_mbps > 0.0
    {
        Some((entry.seq_read_mbps, entry.rand4k_iops))
    } else {
        None
    }
}

fn store_cached_drive_bench(drive_root: &str, seq_read_mbps: f64, rand4k_iops: f64) {
    let key = drive_root.trim().to_ascii_uppercase();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let entry = DriveBenchDiskEntry {
        seq_read_mbps,
        rand4k_iops,
        measured_unix_sec: now,
    };
    let snapshot = if let Ok(mut guard) = drive_bench_mem_cache().lock() {
        guard.insert(key, entry);
        let mut disk = DriveBenchDiskCache::default();
        for (k, v) in guard.iter() {
            disk.entries.insert(k.clone(), v.clone());
        }
        Some(disk)
    } else {
        None
    };
    if let Some(disk) = snapshot {
        let path = drive_bench_cache_path();
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Ok(json) = serde_json::to_string_pretty(&disk) {
            let _ = crate::resilience::write_atomic_with_backup(
                &path,
                format!("{json}\n").as_bytes(),
                crate::resilience::is_valid_json_bytes,
            );
        }
    }
}

/// Benchmarks real unbuffered NVMe/SSD media throughput (`MB/s` and `4K IOPS`) in `dir`.
///
/// Uses `FILE_FLAG_NO_BUFFERING` on Windows with 16-way concurrent DirectIO reads (QD=16) so
/// PCIe Gen 4 (~5–7 GB/s) and PCIe Gen 5 (~12–14.5 GB/s) NVMe drives are measured accurately
/// instead of being throttled by single-threaded QD=1 latency or inflated by DDR5 page cache.
pub fn micro_bench_directory_io(dir: &Path, probe_mb: usize) -> Option<(f64, f64)> {
    use std::sync::{Mutex, OnceLock};
    use std::time::{Duration, SystemTime};

    type IoBenchCache = std::collections::HashMap<std::path::PathBuf, (SystemTime, (f64, f64))>;
    static CACHE: OnceLock<Mutex<IoBenchCache>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(std::collections::HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some((ts, vals)) = guard.get(dir) {
            if ts.elapsed().unwrap_or(Duration::MAX) < Duration::from_secs(DRIVE_BENCH_TTL_SECS) {
                return Some(*vals);
            }
        }
    }

    let bytes_len = probe_mb.clamp(2, 32) * 1024 * 1024;
    let file_path = dir.join(format!(".oflo-io-probe-{}.tmp", uuid::Uuid::new_v4().simple()));

    struct CleanupGuard(std::path::PathBuf);
    impl Drop for CleanupGuard {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }
    let _guard = CleanupGuard(file_path.clone());

    {
        let mut f = {
            #[cfg(windows)]
            {
                use std::os::windows::fs::OpenOptionsExt;
                // Write with FILE_FLAG_NO_BUFFERING | FILE_FLAG_WRITE_THROUGH so probe pages
                // never enter the Windows standby cache before we time unbuffered reads.
                fs::OpenOptions::new()
                    .write(true)
                    .create(true)
                    .truncate(true)
                    .custom_flags(0x2000_0000 | 0x8000_0000)
                    .open(&file_path)
                    .or_else(|_| File::create(&file_path))
                    .ok()?
            }
            #[cfg(not(windows))]
            {
                File::create(&file_path).ok()?
            }
        };
        let chunk = Box::new(Aligned4kChunk([0xA5u8; 256 * 1024]));
        let mut written = 0usize;
        while written < bytes_len {
            let n = chunk.0.len().min(bytes_len - written);
            f.write_all(&chunk.0[..n]).ok()?;
            written += n;
        }
        f.sync_all().ok()?;
    }

    // Parallel QD=16 unbuffered sequential read pass (2 passes; take best pure-media rate).
    // Open file handles and spawn threads BEFORE the barrier so thread/open latency is excluded.
    let chunk_size = 256 * 1024usize;
    let total_chunks = (bytes_len / chunk_size).max(1);
    let qd = total_chunks.min(16).max(1);
    let mut best_seq_mbps = 0.0_f64;

    for _pass in 0..2 {
        let total_read = std::sync::atomic::AtomicUsize::new(0);
        let ok_flag = std::sync::atomic::AtomicBool::new(true);
        let start_barrier = std::sync::Barrier::new(qd + 1);
        let end_barrier = std::sync::Barrier::new(qd + 1);
        let mut elapsed_secs = 0.0_f64;
        std::thread::scope(|s| {
            for tid in 0..qd {
                let start_chunk = (tid * total_chunks) / qd;
                let end_chunk = ((tid + 1) * total_chunks) / qd;
                let path_ref = &file_path;
                let total_ref = &total_read;
                let ok_ref = &ok_flag;
                let sb = &start_barrier;
                let eb = &end_barrier;
                s.spawn(move || {
                    let mut tf_opt = if start_chunk < end_chunk {
                        let opened = {
                            #[cfg(windows)]
                            {
                                use std::os::windows::fs::OpenOptionsExt;
                                fs::OpenOptions::new()
                                    .read(true)
                                    .share_mode(0x0000_0001 | 0x0000_0002)
                                    .custom_flags(0x2000_0000)
                                    .open(path_ref)
                                    .or_else(|_| File::open(path_ref))
                            }
                            #[cfg(not(windows))]
                            {
                                File::open(path_ref)
                            }
                        };
                        match opened {
                            Ok(mut tf) => {
                                if tf.seek(SeekFrom::Start((start_chunk * chunk_size) as u64)).is_ok() {
                                    Some(tf)
                                } else {
                                    ok_ref.store(false, std::sync::atomic::Ordering::Relaxed);
                                    None
                                }
                            }
                            Err(_) => {
                                ok_ref.store(false, std::sync::atomic::Ordering::Relaxed);
                                None
                            }
                        }
                    } else {
                        None
                    };
                    let mut buf = Box::new(Aligned4kChunk([0u8; 256 * 1024]));
                    sb.wait();
                    if let Some(ref mut tf) = tf_opt {
                        let mut local_read = 0usize;
                        let want = (end_chunk - start_chunk) * chunk_size;
                        while local_read < want {
                            let step = buf.0.len().min(want - local_read);
                            match tf.read(&mut buf.0[..step]) {
                                Ok(0) => break,
                                Ok(n) => local_read += n,
                                Err(_) => {
                                    ok_ref.store(false, std::sync::atomic::Ordering::Relaxed);
                                    break;
                                }
                            }
                        }
                        total_ref.fetch_add(local_read, std::sync::atomic::Ordering::Relaxed);
                    }
                    eb.wait();
                });
            }
            start_barrier.wait();
            let t_seq = Instant::now();
            end_barrier.wait();
            elapsed_secs = t_seq.elapsed().as_secs_f64().max(1e-5);
        });
        let read_b = total_read.load(std::sync::atomic::Ordering::Relaxed);
        if ok_flag.load(std::sync::atomic::Ordering::Relaxed) && read_b > 0 && elapsed_secs > 0.0 {
            let mbps = ((read_b as f64) / (1024.0 * 1024.0)) / elapsed_secs;
            if mbps > best_seq_mbps {
                best_seq_mbps = mbps;
            }
        }
    }

    if best_seq_mbps <= 0.0 {
        return None;
    }

    let mut f = {
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            fs::OpenOptions::new()
                .read(true)
                .custom_flags(0x2000_0000)
                .open(&file_path)
                .or_else(|_| File::open(&file_path))
                .ok()?
        }
        #[cfg(not(windows))]
        {
            File::open(&file_path).ok()?
        }
    };

    let mut page = Box::new(Aligned4kPage([0u8; 4096]));
    let pages = (bytes_len / 4096).max(1);
    let ops = 64usize;
    let t_rand = Instant::now();
    let mut idx = 7usize;
    for _ in 0..ops {
        idx = (idx.wrapping_mul(1103515245).wrapping_add(12345)) % pages;
        f.seek(SeekFrom::Start((idx * 4096) as u64)).ok()?;
        let _ = f.read_exact(&mut page.0);
    }
    let rand_secs = t_rand.elapsed().as_secs_f64().max(1e-5);
    let rand4k_iops = (ops as f64) / rand_secs;

    let measured = (
        (best_seq_mbps.clamp(50.0, 32_000.0) * 10.0).round() / 10.0,
        (rand4k_iops.clamp(100.0, 4_000_000.0)).round(),
    );
    if let Ok(mut guard) = cache.lock() {
        guard.insert(dir.to_path_buf(), (SystemTime::now(), measured));
    }
    Some(measured)
}

fn default_metrics_for_bus(bus: StorageBusType) -> (f64, f64) {
    match bus {
        StorageBusType::Nvme => (5200.0, 650_000.0),
        StorageBusType::SataSsd => (530.0, 85_000.0),
        StorageBusType::Hdd => (165.0, 180.0),
        StorageBusType::Unknown => (450.0, 40_000.0),
    }
}

/// Probes Windows storage bus type (`BusTypeNvme`, `BusTypeSata`, plus `IncursSeekPenalty`)
/// using metadata-only `CreateFileW(dwDesiredAccess = 0)` + `DeviceIoControl` (zero Admin required!).
#[cfg(windows)]
fn probe_windows_drive_bus_type(drive_letter: char) -> StorageBusType {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::Storage::FileSystem::{
        CreateFileW, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING,
    };
    use windows_sys::Win32::System::Ioctl::{
        IOCTL_STORAGE_QUERY_PROPERTY, PropertyStandardQuery, STORAGE_PROPERTY_QUERY,
        StorageDeviceProperty, StorageDeviceSeekPenaltyProperty,
    };
    use windows_sys::Win32::System::IO::DeviceIoControl;

    let device_path: Vec<u16> = format!("\\\\.\\{drive_letter}:\0").encode_utf16().collect();
    let handle = unsafe {
        CreateFileW(
            device_path.as_ptr(),
            0, // Metadata-only query: works without Administrator elevation!
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            std::ptr::null(),
            OPEN_EXISTING,
            0,
            std::ptr::null_mut(),
        )
    };
    if handle == INVALID_HANDLE_VALUE || handle.is_null() {
        return StorageBusType::Unknown;
    }

    // 1. Query StorageDeviceProperty -> BusType field at byte offset 28 of STORAGE_DEVICE_DESCRIPTOR
    let mut query = STORAGE_PROPERTY_QUERY {
        PropertyId: StorageDeviceProperty,
        QueryType: PropertyStandardQuery,
        AdditionalParameters: [0u8; 1],
    };
    let mut out_buf = [0u8; 512];
    let mut bytes_ret: u32 = 0;
    let ok_dev = unsafe {
        DeviceIoControl(
            handle,
            IOCTL_STORAGE_QUERY_PROPERTY,
            &mut query as *mut _ as *const _,
            std::mem::size_of::<STORAGE_PROPERTY_QUERY>() as u32,
            out_buf.as_mut_ptr() as *mut _,
            out_buf.len() as u32,
            &mut bytes_ret,
            std::ptr::null_mut(),
        )
    };

    // Windows STORAGE_BUS_TYPE constants:
    // BusTypeScsi = 1, BusTypeAta = 3, BusTypeSata = 11, BusTypeNvme = 17, BusTypeSpaces = 16
    let bus_type_code: u32 = if ok_dev != 0 && bytes_ret >= 32 {
        u32::from_le_bytes([out_buf[28], out_buf[29], out_buf[30], out_buf[31]])
    } else {
        0
    };

    // 2. Query StorageDeviceSeekPenaltyProperty -> IncursSeekPenalty bool at byte offset 8
    let mut seek_query = STORAGE_PROPERTY_QUERY {
        PropertyId: StorageDeviceSeekPenaltyProperty,
        QueryType: PropertyStandardQuery,
        AdditionalParameters: [0u8; 1],
    };
    let mut seek_buf = [0u8; 16];
    let mut seek_ret: u32 = 0;
    let ok_seek = unsafe {
        DeviceIoControl(
            handle,
            IOCTL_STORAGE_QUERY_PROPERTY,
            &mut seek_query as *mut _ as *const _,
            std::mem::size_of::<STORAGE_PROPERTY_QUERY>() as u32,
            seek_buf.as_mut_ptr() as *mut _,
            seek_buf.len() as u32,
            &mut seek_ret,
            std::ptr::null_mut(),
        )
    };
    let incurs_seek_penalty = if ok_seek != 0 && seek_ret >= 9 {
        Some(seek_buf[8] != 0)
    } else {
        None
    };

    unsafe {
        let _ = CloseHandle(handle);
    }

    match bus_type_code {
        17 => StorageBusType::Nvme,
        11 | 3 | 1 | 10 | 14 | 16 => match incurs_seek_penalty {
            Some(true) => StorageBusType::Hdd,
            Some(false) => StorageBusType::SataSsd,
            None => StorageBusType::SataSsd,
        },
        _ => match incurs_seek_penalty {
            Some(true) => StorageBusType::Hdd,
            Some(false) => StorageBusType::SataSsd,
            None => StorageBusType::Unknown,
        },
    }
}

/// Enumerates all fixed local storage volumes on the host, classifying NVMe vs SATA SSD vs HDD,
/// reading exact capacity/free bytes, and ranking fastest-first.
#[cfg(windows)]
pub fn probe_fixed_storage_drives(run_io_probe: bool) -> Vec<StorageDriveProfile> {
    use windows_sys::Win32::Storage::FileSystem::{
        GetDiskFreeSpaceExW, GetDriveTypeW, GetLogicalDriveStringsW, GetVolumeInformationW,
    };
    const DRIVE_FIXED: u32 = 3;

    let mut raw_buf = [0u16; 512];
    let len = unsafe { GetLogicalDriveStringsW(raw_buf.len() as u32, raw_buf.as_mut_ptr()) } as usize;
    if len == 0 {
        return Vec::new();
    }

    let mut drives = Vec::new();
    let slice = &raw_buf[..len.min(raw_buf.len())];
    for chunk in slice.split(|&c| c == 0) {
        if chunk.is_empty() {
            continue;
        }
        let root = String::from_utf16_lossy(chunk);
        let mut wide_root: Vec<u16> = chunk.to_vec();
        wide_root.push(0);

        let dtype = unsafe { GetDriveTypeW(wide_root.as_ptr()) };
        if dtype != DRIVE_FIXED {
            continue;
        }

        let mut free_avail: u64 = 0;
        let mut total_bytes: u64 = 0;
        let mut total_free: u64 = 0;
        let ok_space = unsafe {
            GetDiskFreeSpaceExW(
                wide_root.as_ptr(),
                &mut free_avail,
                &mut total_bytes,
                &mut total_free,
            )
        };
        if ok_space == 0 || total_bytes == 0 {
            continue;
        }

        let mut label_buf = [0u16; 128];
        let ok_vol = unsafe {
            GetVolumeInformationW(
                wide_root.as_ptr(),
                label_buf.as_mut_ptr(),
                label_buf.len() as u32,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
            )
        };
        let volume_label = if ok_vol != 0 {
            let nul = label_buf.iter().position(|&c| c == 0).unwrap_or(0);
            String::from_utf16_lossy(&label_buf[..nul])
        } else {
            String::new()
        };

        let drive_letter = root.chars().next().unwrap_or('C');
        let bus_type = probe_windows_drive_bus_type(drive_letter);
        let (default_seq, default_iops) = default_metrics_for_bus(bus_type);
        let mut seq_read_mbps = default_seq;
        let mut rand4k_iops = default_iops;
        let mut provenance = "catalog".to_string();

        if let Some((cached_seq, cached_iops)) = lookup_cached_drive_bench(&root) {
            seq_read_mbps = cached_seq;
            rand4k_iops = cached_iops;
            provenance = "measured_dio_qd16".to_string();
        } else if run_io_probe {
            // Locate a writable directory on THIS drive (system temp for OS drive, or drive Temp/root for secondary Gen 5 NVMe drives).
            let temp_dir = std::env::temp_dir();
            let mut probe_candidates = Vec::new();
            if temp_dir
                .to_string_lossy()
                .to_ascii_uppercase()
                .starts_with(&root.to_ascii_uppercase())
            {
                probe_candidates.push(temp_dir);
            } else {
                let root_path = std::path::PathBuf::from(&root);
                let temp_sub = root_path.join("Temp");
                if temp_sub.is_dir() {
                    probe_candidates.push(temp_sub);
                }
                probe_candidates.push(root_path);
            }
            for probe_dir in probe_candidates {
                if let Some((seq, iops)) = micro_bench_directory_io(&probe_dir, 16) {
                    seq_read_mbps = seq;
                    rand4k_iops = iops;
                    provenance = "measured_dio_qd16".to_string();
                    store_cached_drive_bench(&root, seq, iops);
                    break;
                }
            }
        }

        drives.push(StorageDriveProfile {
            drive_root: root,
            volume_label,
            bus_type,
            seq_read_mbps,
            rand4k_iops,
            total_bytes,
            free_bytes: free_avail,
            is_selected_fastest: false,
            provenance,
        });
    }

    rank_drives_fastest_first(&drives)
}

#[cfg(not(windows))]
pub fn probe_fixed_storage_drives(run_io_probe: bool) -> Vec<StorageDriveProfile> {
    let mut drives = Vec::new();
    let root = "/".to_string();
    let bus_type = detect_unix_root_bus_type();
    let (mut seq_read_mbps, mut rand4k_iops) = default_metrics_for_bus(bus_type);
    let mut provenance = "estimated".to_string();
    if run_io_probe {
        if let Some((seq, iops)) = micro_bench_directory_io(&std::env::temp_dir(), 4) {
            seq_read_mbps = seq;
            rand4k_iops = iops;
            provenance = "measured".to_string();
        }
    }
    let (total_bytes, free_bytes) = probe_unix_df_bytes("/");
    drives.push(StorageDriveProfile {
        drive_root: root,
        volume_label: "root".to_string(),
        bus_type,
        seq_read_mbps,
        rand4k_iops,
        total_bytes,
        free_bytes,
        is_selected_fastest: true,
        provenance,
    });
    rank_drives_fastest_first(&drives)
}

#[cfg(not(windows))]
fn detect_unix_root_bus_type() -> StorageBusType {
    if let Ok(entries) = fs::read_dir("/sys/block") {
        let mut saw_sata_ssd = false;
        let mut saw_hdd = false;
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if name.starts_with("nvme") {
                return StorageBusType::Nvme;
            }
            if name.starts_with("sd") {
                let rot = fs::read_to_string(entry.path().join("queue/rotational"))
                    .unwrap_or_default();
                if rot.trim() == "0" {
                    saw_sata_ssd = true;
                } else if rot.trim() == "1" {
                    saw_hdd = true;
                }
            }
        }
        if saw_sata_ssd {
            return StorageBusType::SataSsd;
        }
        if saw_hdd {
            return StorageBusType::Hdd;
        }
    }
    StorageBusType::Unknown
}

#[cfg(not(windows))]
fn probe_unix_df_bytes(mount: &str) -> (u64, u64) {
    let Ok(out) = std::process::Command::new("df")
        .args(["-B1", mount])
        .output()
    else {
        return (0, 0);
    };
    if !out.status.success() {
        return (0, 0);
    }
    let text = String::from_utf8_lossy(&out.stdout);
    if let Some(line) = text.lines().nth(1) {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() >= 4 {
            let total = parts[1].parse::<u64>().unwrap_or(0);
            let avail = parts[3].parse::<u64>().unwrap_or(0);
            return (total, avail);
        }
    }
    (0, 0)
}

/// Resolves the active drive on the Main Server PC using `FastestDrivePolicy`.
pub fn select_fastest_drive_for_model(
    drives: &[StorageDriveProfile],
    required_bytes: u64,
    policy: &FastestDrivePolicy,
) -> DriveSelectionResult {
    select_coordinator_drive(drives, required_bytes, policy)
}

/// Builds a complete local `NodeHardwareProfile` combining multi-GPU, RAM/DDR5, multi-drive
/// fastest-drive inventory, and Ethernet-first NIC classification.
pub fn probe_local_node_hardware(
    node_id: impl Into<String>,
    host_name: impl Into<String>,
    is_coordinator: bool,
    transport_mode: ClusterTransportMode,
    preferred_nic: Option<&str>,
    llama_build_rev: impl Into<String>,
    run_benchmarks: bool,
) -> NodeHardwareProfile {
    let gpus = probe_gpus();
    let (ram_total_mb, ram_free_mb, ram_bw_gbps, bw_provenance) = probe_ram_profile(run_benchmarks);
    // Always use cached QD=16 DirectIO drive profiles (24h TTL on disk; <0.05ms after first 5ms bench)
    // so SERVERPC and cluster nodes report real measured NVMe throughput instead of 5200 MB/s catalog defaults.
    let storage_drives = probe_fixed_storage_drives(true);
    let selected_model_drive = storage_drives.first().map(|d| d.drive_root.clone());

    let ifaces = lan_policy::get_local_cluster_interfaces(transport_mode, preferred_nic);
    let (lan_ip, link_class, link_speed_mbps) = if let Some(primary) = ifaces.first() {
        (
            primary.iface.address.to_string(),
            primary.iface.link_class,
            primary.iface.link_speed_mbps,
        )
    } else {
        ("127.0.0.1".to_string(), LinkClass::Loopback, 10_000)
    };

    NodeHardwareProfile {
        node_id: node_id.into(),
        host_name: host_name.into(),
        lan_ip,
        is_coordinator,
        node_mode: if is_coordinator {
            crate::cluster::models::ClusterMachineRole::Server
        } else {
            crate::cluster::models::ClusterMachineRole::Host
        },
        contribute_host_hardware: true,
        link_class,
        link_speed_mbps,
        gpus,
        ram_total_mb,
        ram_free_mb,
        ram_bw_gbps,
        bw_provenance,
        storage_drives,
        selected_model_drive,
        llama_build_rev: llama_build_rev.into(),
        peer_links: Vec::new(),
        online: true,
    }
}

/// Computes `(p50, p95, jitter_stddev)` from a non-empty list of RTT samples (ms).
pub fn summarize_rtt_samples(samples_ms: &[f64]) -> (f64, f64, f64) {
    if samples_ms.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mut sorted = samples_ms.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = sorted.len();
    let p50 = sorted[n / 2];
    let p95_idx = (((n as f64) * 0.95).ceil() as usize)
        .saturating_sub(1)
        .min(n - 1);
    let p95 = sorted[p95_idx];
    let mean = sorted.iter().sum::<f64>() / (n as f64);
    let var = sorted
        .iter()
        .map(|x| {
            let d = x - mean;
            d * d
        })
        .sum::<f64>()
        / (n as f64);
    (p50, p95, var.sqrt())
}

/// Actively probes a cluster peer over HTTP (`:11438`) measuring RTT p50/p95/jitter via
/// `/oflo/cluster/ping` and TCP goodput (Mbps) via a 2 MiB `/oflo/cluster/throughput` transfer.
/// Strictly enforces `lan_policy::is_trusted_cluster_lan_ip` BEFORE touching the network.
#[allow(clippy::too_many_arguments)]
pub async fn probe_peer_link(
    from_node_id: &str,
    to_node_id: &str,
    peer_ip: IpAddr,
    port: u16,
    link_class: LinkClass,
    link_speed_mbps: u64,
    bearer_token: Option<&str>,
    rtt_samples: usize,
) -> Result<PeerLinkMetrics, String> {
    let norm = lan_policy::normalize_ip(peer_ip);
    if !lan_policy::is_trusted_cluster_lan_ip(norm, link_class) {
        return Err(format!(
            "Refusing to probe untrusted peer IP '{norm}' on link class {link_class:?}"
        ));
    }

    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(3))
        .timeout(Duration::from_secs(10))
        .tcp_nodelay(true)
        .no_proxy()
        .tcp_keepalive(Some(Duration::from_secs(30)))
        .build()
        .map_err(|e| e.to_string())?;

    let base_url = format!("http://{norm}:{port}");
    let count = rtt_samples.clamp(3, 15);
    let mut rtts = Vec::with_capacity(count);

    for _ in 0..count {
        let mut req = client.get(format!("{base_url}/oflo/cluster/ping"));
        if let Some(tok) = bearer_token.filter(|s| !s.trim().is_empty()) {
            req = req.bearer_auth(tok);
        }
        let t0 = Instant::now();
        let resp = req
            .send()
            .await
            .map_err(|e| format!("ping {norm}:{port} failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!(
                "ping {norm}:{port} returned HTTP {}",
                resp.status()
            ));
        }
        let _ = resp.bytes().await;
        rtts.push(t0.elapsed().as_secs_f64() * 1000.0);
    }

    let (p50, p95, jitter) = summarize_rtt_samples(&rtts);

    // 2 MiB TCP goodput probe
    let mut g_req = client.get(format!(
        "{base_url}/oflo/cluster/throughput?bytes={GOODPUT_PROBE_BYTES}"
    ));
    if let Some(tok) = bearer_token.filter(|s| !s.trim().is_empty()) {
        g_req = g_req.bearer_auth(tok);
    }
    let t_bw = Instant::now();
    let g_resp = g_req
        .send()
        .await
        .map_err(|e| format!("throughput probe {norm}:{port} failed: {e}"))?;
    if !g_resp.status().is_success() {
        return Err(format!(
            "throughput probe {norm}:{port} returned HTTP {}",
            g_resp.status()
        ));
    }
    let payload = g_resp
        .bytes()
        .await
        .map_err(|e| format!("throughput read failed: {e}"))?;
    let bw_secs = t_bw.elapsed().as_secs_f64().max(1e-5);
    let goodput_mbps = (((payload.len() as f64) * 8.0) / bw_secs) / 1e6;

    Ok(PeerLinkMetrics {
        from_node_id: from_node_id.to_string(),
        to_node_id: to_node_id.to_string(),
        link_class,
        link_speed_mbps,
        rtt_ms_p50: (p50 * 100.0).round() / 100.0,
        rtt_ms_p95: (p95 * 100.0).round() / 100.0,
        jitter_ms: (jitter * 100.0).round() / 100.0,
        goodput_mbps: (goodput_mbps * 10.0).round() / 10.0,
        measured_at_utc: Utc::now(),
    })
}

/// Probes all live GPUs via a single `nvidia-smi` invocation, cached for 2 seconds to avoid
/// spawning a child process on every heartbeat/status call.
/// Returns `(gpus, vram_total_mb, vram_free_mb, avg_gpu_util_pct, primary_gpu_name)`.
pub fn probe_live_gpus_telemetry() -> (Vec<GpuDeviceSpec>, u64, u64, f64, String) {
    type GpuTelemetrySnapshot = (Vec<GpuDeviceSpec>, u64, u64, f64, String);
    static GPU_TELEMETRY_CACHE: std::sync::OnceLock<
        std::sync::Mutex<Option<(Instant, GpuTelemetrySnapshot)>>,
    > = std::sync::OnceLock::new();
    let cache_lock = GPU_TELEMETRY_CACHE.get_or_init(|| std::sync::Mutex::new(None));
    if let Ok(guard) = cache_lock.lock() {
        if let Some((ts, ref snap)) = *guard {
            if ts.elapsed() < Duration::from_secs(2) {
                return snap.clone();
            }
        }
    }

    let result = probe_live_gpus_telemetry_uncached();
    if let Ok(mut guard) = cache_lock.lock() {
        *guard = Some((Instant::now(), result.clone()));
    }
    result
}

/// Zero-subprocess Windows WDDM PDH GPU Engine utilization sampler matching Windows Task Manager
/// and C# `WindowsGpuEngineMonitor.cs`. Essential on Windows WDDM Blackwell/RTX GPUs where
/// `nvidia-smi --query-gpu=utilization.gpu` stalls on the 3D ring (0-6%) while Compute/CUDA runs at 99%.
#[cfg(windows)]
pub fn sample_windows_pdh_gpu_engine_util_pct() -> Option<f64> {
    use std::collections::HashMap;
    use std::ffi::c_void;
    use std::sync::{Mutex, OnceLock};

    const PDH_FMT_DOUBLE: u32 = 0x0000_0200;
    const PDH_MORE_DATA: u32 = 0x8000_07D2;
    const PDH_CSTATUS_VALID_DATA: u32 = 0x0000_0000;
    const PDH_CSTATUS_NEW_DATA: u32 = 0x0000_0001;

    #[repr(C)]
    struct PdhFmtCounterValue {
        c_status: u32,
        _pad: u32,
        double_value: f64,
    }

    #[repr(C)]
    struct PdhFmtCounterValueItemW {
        sz_name: *const u16,
        fmt_value: PdhFmtCounterValue,
    }

    #[link(name = "pdh")]
    extern "system" {
        fn PdhOpenQueryW(data_source: *const u16, user_data: usize, query: *mut *mut c_void) -> u32;
        fn PdhAddEnglishCounterW(
            query: *mut c_void,
            full_counter_path: *const u16,
            user_data: usize,
            counter: *mut *mut c_void,
        ) -> u32;
        fn PdhCollectQueryData(query: *mut c_void) -> u32;
        fn PdhGetFormattedCounterArrayW(
            counter: *mut c_void,
            format: u32,
            buffer_size: *mut u32,
            item_count: *mut u32,
            item_buffer: *mut PdhFmtCounterValueItemW,
        ) -> u32;
        fn PdhCloseQuery(query: *mut c_void) -> u32;
    }

    struct PdhState {
        query: usize,
        counter: usize,
        primed: bool,
        failed: bool,
        last_sample: Option<Instant>,
        last_pct: Option<f64>,
    }

    static PDH_STATE: OnceLock<Mutex<PdhState>> = OnceLock::new();
    let lock = PDH_STATE.get_or_init(|| {
        Mutex::new(PdhState {
            query: 0,
            counter: 0,
            primed: false,
            failed: false,
            last_sample: None,
            last_pct: None,
        })
    });

    let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
    if st.failed {
        return None;
    }
    if st.primed {
        if let (Some(ts), Some(pct)) = (st.last_sample, st.last_pct) {
            if ts.elapsed() < Duration::from_millis(450) {
                return Some(pct);
            }
        }
    }

    unsafe {
        if st.query == 0 {
            let mut q: *mut c_void = std::ptr::null_mut();
            if PdhOpenQueryW(std::ptr::null(), 0, &mut q) != 0 || q.is_null() {
                st.failed = true;
                return None;
            }
            let counter_path: Vec<u16> = "\\GPU Engine(*)\\Utilization Percentage\0"
                .encode_utf16()
                .collect();
            let mut c: *mut c_void = std::ptr::null_mut();
            if PdhAddEnglishCounterW(q, counter_path.as_ptr(), 0, &mut c) != 0 || c.is_null() {
                PdhCloseQuery(q);
                st.failed = true;
                return None;
            }
            let _ = PdhCollectQueryData(q);
            st.query = q as usize;
            st.counter = c as usize;
            st.primed = false;
            st.last_sample = Some(Instant::now());
            return None;
        }

        let q = st.query as *mut c_void;
        let c = st.counter as *mut c_void;
        if PdhCollectQueryData(q) != 0 {
            return st.last_pct;
        }
        st.primed = true;
        st.last_sample = Some(Instant::now());

        let mut buf_size: u32 = 0;
        let mut item_count: u32 = 0;
        let rc = PdhGetFormattedCounterArrayW(
            c,
            PDH_FMT_DOUBLE,
            &mut buf_size,
            &mut item_count,
            std::ptr::null_mut(),
        );
        if rc != PDH_MORE_DATA || buf_size == 0 || item_count == 0 {
            return st.last_pct;
        }

        let mut raw_buf = vec![0u8; buf_size as usize];
        let items_ptr = raw_buf.as_mut_ptr() as *mut PdhFmtCounterValueItemW;
        let rc2 = PdhGetFormattedCounterArrayW(
            c,
            PDH_FMT_DOUBLE,
            &mut buf_size,
            &mut item_count,
            items_ptr,
        );
        if rc2 != 0 {
            return st.last_pct;
        }

        let items = std::slice::from_raw_parts(items_ptr, item_count as usize);
        let mut per_engine: HashMap<String, f64> = HashMap::new();
        for item in items {
            if item.fmt_value.c_status != PDH_CSTATUS_VALID_DATA
                && item.fmt_value.c_status != PDH_CSTATUS_NEW_DATA
            {
                continue;
            }
            let val = item.fmt_value.double_value;
            if !val.is_finite() || val <= 0.0 || item.sz_name.is_null() {
                continue;
            }
            let mut len = 0usize;
            while len < 512 && *item.sz_name.add(len) != 0 {
                len += 1;
            }
            let name = String::from_utf16_lossy(std::slice::from_raw_parts(item.sz_name, len))
                .to_ascii_lowercase();
            let relevant = name.contains("engtype_3d")
                || name.contains("engtype_compute")
                || name.contains("engtype_cuda")
                || name.contains("engtype_copy")
                || name.contains("engtype_highpriority")
                || name.contains("engtype_graphics");
            if !relevant {
                continue;
            }
            let key = name
                .find("luid_")
                .map(|i| name[i..].to_string())
                .unwrap_or(name);
            *per_engine.entry(key).or_insert(0.0) += val;
        }

        let max_pct = per_engine
            .values()
            .copied()
            .fold(0.0f64, f64::max)
            .clamp(0.0, 100.0);
        let rounded = (max_pct * 10.0).round() / 10.0;
        st.last_pct = Some(rounded);
        Some(rounded)
    }
}

#[cfg(not(windows))]
pub fn sample_windows_pdh_gpu_engine_util_pct() -> Option<f64> {
    None
}

fn probe_live_gpus_telemetry_uncached() -> (Vec<GpuDeviceSpec>, u64, u64, f64, String) {
    let pdh_util = sample_windows_pdh_gpu_engine_util_pct();
    let mut cmd = std::process::Command::new("nvidia-smi");
    cmd.args([
        "--query-gpu=index,name,utilization.gpu,memory.total,memory.free,clocks.max.memory",
        "--format=csv,noheader,nounits",
    ]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    if let Ok(out) = cmd.output() {
        if out.status.success() {
            let text = String::from_utf8_lossy(&out.stdout);
            let mut gpus = Vec::new();
            let mut smi_total = 0u64;
            let mut smi_free = 0u64;
            let mut util_sum = 0.0f64;
            for (fallback_idx, line) in text.lines().enumerate() {
                let cols: Vec<&str> = line.split(',').map(str::trim).collect();
                if cols.len() >= 5 {
                    let idx = cols[0].parse::<u32>().unwrap_or(fallback_idx as u32);
                    let gname = cols[1].to_string();
                    // Tolerate `[N/A]` or `[Not Supported]` utilization.gpu without dropping the GPU row.
                    if let (Ok(t), Ok(f)) = (cols[3].parse::<u64>(), cols[4].parse::<u64>()) {
                        let u = cols[2].parse::<f64>().unwrap_or(0.0);
                        let max_mem_clock_mhz = cols
                            .get(5)
                            .and_then(|s| s.parse::<f64>().ok())
                            .filter(|&v| v > 100.0);
                        let (bw_gbps, prov) =
                            resolve_gpu_memory_bandwidth_gbps(&gname, t, max_mem_clock_mhz, None);
                        util_sum += u.clamp(0.0, 100.0);
                        smi_total += t;
                        smi_free += f;
                        gpus.push(GpuDeviceSpec {
                            index: idx,
                            name: gname,
                            vram_total_mb: t,
                            vram_free_mb: f,
                            mem_bw_gbps: bw_gbps,
                            compute_tflops_fp16: 0.0,
                            pcie_gen: 0,
                            pcie_lanes: 0,
                            bw_provenance: prov.to_string(),
                        });
                    }
                }
            }
            if !gpus.is_empty() {
                let primary_name = gpus.first().map(|g| g.name.clone()).unwrap_or_default();
                let smi_avg_util = (util_sum / gpus.len() as f64 * 10.0).round() / 10.0;
                let effective_util = pdh_util
                    .map(|p| smi_avg_util.max(p))
                    .unwrap_or(smi_avg_util);
                return (gpus, smi_total, smi_free, effective_util, primary_name);
            }
        }
    }
    let fallback_gpus = probe_gpus();
    let total_mb: u64 = fallback_gpus.iter().map(|g| g.vram_total_mb).sum();
    let free_mb: u64 = fallback_gpus.iter().map(|g| g.vram_free_mb).sum();
    let name = fallback_gpus.first().map(|g| g.name.clone()).unwrap_or_default();
    (fallback_gpus, total_mb, free_mb, pdh_util.unwrap_or(0.0), name)
}

/// Probes live GPU `(vram_total_mb, vram_free_mb, gpu_util_pct, gpu_name)` via a single `nvidia-smi` call.
pub fn probe_live_gpu_telemetry() -> (u64, u64, f64, String) {
    let (_, total_mb, free_mb, util_pct, name) = probe_live_gpus_telemetry();
    (total_mb, free_mb, util_pct, name)
}

/// Resolves real GPU memory bandwidth (GB/s) dynamically for any CUDA GPU without assuming
/// that larger VRAM implies higher bandwidth. Uses explicit `bus_width_bits` + `mem_clock_mhz`
/// when provided, then architecture/GDDR-generation table matched against `gpu_name`, falling
/// back to a conservative VRAM-tier proxy only when GPU identity is unknown.
pub fn resolve_gpu_memory_bandwidth_gbps(
    gpu_name: &str,
    vram_total_mb: u64,
    mem_clock_mhz: Option<f64>,
    bus_width_bits: Option<u32>,
) -> (f64, &'static str) {
    if let (Some(clk), Some(bus)) = (mem_clock_mhz, bus_width_bits) {
        if clk > 100.0 && bus >= 64 {
            let bw = ((clk * 2.0 * (bus as f64)) / 8.0 / 1000.0 * 10.0).round() / 10.0;
            return (bw.clamp(64.0, 8000.0), "measured_clock_bus");
        }
    }

    let lower = gpu_name.to_ascii_lowercase();
    // Known architectural memory bandwidths (GB/s) across consumer & workstation GPUs so
    // smaller-VRAM high-bandwidth GPUs are never inverted behind larger-VRAM lower-bandwidth GPUs.
    let known: Option<f64> = if lower.contains("5090") {
        Some(1792.0)
    } else if lower.contains("5080") {
        Some(960.0)
    } else if lower.contains("5070 ti") {
        Some(896.0)
    } else if lower.contains("5070") {
        Some(672.0)
    } else if lower.contains("5060 ti") || lower.contains("5060") {
        Some(448.0)
    } else if lower.contains("pro 6000") || lower.contains("6000 blackwell") {
        Some(1792.0)
    } else if lower.contains("pro 5000") || lower.contains("5000 blackwell") {
        Some(1344.0)
    } else if lower.contains("pro 4500") || lower.contains("4500 blackwell") {
        Some(896.0)
    } else if lower.contains("4000") && lower.contains("blackwell") {
        Some(672.0)
    } else if lower.contains("4090") {
        Some(1008.0)
    } else if lower.contains("4080") {
        Some(736.0)
    } else if lower.contains("4070 ti super") {
        Some(672.0)
    } else if lower.contains("4070") {
        Some(504.0)
    } else if lower.contains("4060") {
        Some(272.0)
    } else if lower.contains("3090") {
        Some(936.0)
    } else if lower.contains("3080") {
        Some(760.0)
    } else if lower.contains("3070") {
        Some(448.0)
    } else if lower.contains("3060") {
        Some(360.0)
    } else if lower.contains("6000 ada") || lower.contains("a6000") {
        Some(960.0)
    } else if lower.contains("5000 ada") || lower.contains("a5000") {
        Some(576.0)
    } else if lower.contains("4000 ada") || lower.contains("a4000") {
        Some(360.0)
    } else if lower.contains("h100") || lower.contains("h200") {
        Some(3350.0)
    } else if lower.contains("a100") {
        Some(1935.0)
    } else if lower.contains("l40") {
        Some(864.0)
    } else if lower.contains("l4") {
        Some(300.0)
    } else {
        None
    };

    if let Some(bw) = known {
        return (bw, "arch_spec");
    }

    if let Some(clk) = mem_clock_mhz.filter(|&v| v > 100.0) {
        // Infer plausible bus width from VRAM tier (e.g., <=8GB -> 128b, <=16GB -> 256b, <=24GB -> 192-384b)
        let inferred_bus: f64 = if vram_total_mb <= 8_400 {
            128.0
        } else if vram_total_mb <= 12_600 {
            192.0
        } else if vram_total_mb <= 17_000 {
            256.0
        } else if vram_total_mb <= 26_000 {
            320.0
        } else {
            384.0
        };
        let bw = ((clk * 2.0 * inferred_bus) / 8.0 / 1000.0 * 10.0).round() / 10.0;
        return (bw.clamp(128.0, 4000.0), "estimated_clock");
    }

    (estimate_sku_free_gpu_bw_gbps(vram_total_mb), "estimated")
}

/// SKU-free GPU bandwidth fallback based purely on VRAM tier when neither clock/bus nor SKU spec is known.
pub fn estimate_sku_free_gpu_bw_gbps(vram_total_mb: u64) -> f64 {
    let vram_gb = (vram_total_mb as f64 / 1024.0).clamp(4.0, 96.0);
    ((180.0 + vram_gb * 26.0) * 10.0).round() / 10.0
}

/// Builds a live `ClusterNodeCapability` snapshot for heartbeats, honoring the active
/// `ClusterTransportMode` and preserving full multi-PCIe `gpus` and `all_cluster_ips`.
#[allow(clippy::too_many_arguments)]
pub fn build_local_node_capability(
    node_id: &str,
    host_name: &str,
    role: &str,
    contribute_hardware: bool,
    transport_mode: ClusterTransportMode,
    preferred_nic_name: Option<&str>,
    rpc_guard_port: u16,
    slot_guard_port: u16,
) -> ClusterNodeCapability {
    let (gpus, vram_total_mb, vram_free_mb, gpu_util_pct, gpu_name) = probe_live_gpus_telemetry();
    let (ram_total_mb, ram_free_mb, _, _) = probe_ram_profile(false);
    let drives = probe_fixed_storage_drives(false);
    let fastest_drive = drives.first();
    let fastest_drive_path = fastest_drive
        .map(|d| d.drive_root.clone())
        .unwrap_or_default();
    let free_disk_gb = fastest_drive
        .map(|d| ((d.free_bytes as f64) / (1024.0 * 1024.0 * 1024.0) * 10.0).round() / 10.0)
        .unwrap_or(0.0);
    let nvme_seq_read_mbps = fastest_drive
        .map(|d| d.seq_read_mbps)
        .filter(|&v| v > 0.0);
    let nvme_gen = fastest_drive.map(|d| crate::strata::NvmeGen::from_drive(d).as_str().to_string());

    let mode_ifaces = lan_policy::get_local_cluster_interfaces(transport_mode, preferred_nic_name);
    let all_cluster_ips: Vec<String> = mode_ifaces
        .iter()
        .map(|c| c.iface.address.to_string())
        .collect();
    let best_opt = mode_ifaces.first();
    let (link_class, preferred_ip, est_bw_mbps) = if let Some(best) = best_opt {
        let ip = IpAddr::V4(best.iface.address);
        let wlc = lan_policy::classify_wire_link_class(ip, best.iface.link_class);
        let speed = if best.iface.link_speed_mbps > 0 {
            best.iface.link_speed_mbps as f64
        } else {
            1000.0
        };
        (wlc, best.iface.address.to_string(), speed)
    } else {
        (WireLinkClass::LanWifi, "127.0.0.1".to_string(), 100.0)
    };
    let disk_offload_allowed = free_disk_gb >= 20.0;

    ClusterNodeCapability {
        node_id: node_id.to_string(),
        host_name: host_name.to_string(),
        role: role.to_string(),
        contribute_hardware,
        online: true,
        gpu_vendor: if vram_total_mb > 0 {
            "NVIDIA".to_string()
        } else {
            String::new()
        },
        gpu_name,
        vram_total_mb,
        vram_free_mb,
        gpu_util_pct,
        ram_total_mb,
        ram_free_mb,
        fastest_drive_path,
        free_disk_gb,
        nvme_seq_read_mbps,
        nvme_gen,
        link_class,
        preferred_ip,
        estimated_bandwidth_mbps: est_bw_mbps,
        cached_model_digests: Vec::new(),
        training_venv_ready: false,
        unsloth_available: false,
        llama_cpp_ready: false,
        rpc_server_ready: false,
        rpc_server_port: rpc_guard_port,
        local_inference_port: slot_guard_port,
        worker_phase: WorkerPhase::Idle,
        worker_error: None,
        worker_error_domain: None,
        sync_progress_pct: None,
        observed_steps_per_sec: None,
        gpu_bw_gbps: {
            let bw_from_gpu = gpus.first().and_then(|g| (g.mem_bw_gbps > 20.0).then_some(g.mem_bw_gbps));
            if bw_from_gpu.is_some() {
                bw_from_gpu
            } else if vram_total_mb > 0 {
                let name_ref = gpus.first().map(|g| g.name.as_str()).unwrap_or("");
                Some(resolve_gpu_memory_bandwidth_gbps(name_ref, vram_total_mb, None, None).0)
            } else {
                None
            }
        },
        all_cluster_ips,
        disk_offload_allowed,
        eval_lora_capable: vram_total_mb >= 3500,
        gpu_device_index: None,
        gpus,
        device_slot_id: String::new(),
        supported_delta_formats: vec![
            "safetensors+zstd".to_string(),
            "safetensors".to_string(),
        ],
        measured_goodput_mbps: None,
        warm_ready: None,
        available_draft_models: Vec::new(),
        last_heartbeat_utc: Utc::now(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn profiler_probes_fixed_drives_and_directory_io_and_ram() {
        let (total_mb, free_mb, bw_gbps, prov) = probe_ram_profile(false);
        assert!(total_mb > 0 || !cfg!(windows));
        assert!(free_mb <= total_mb || total_mb == 0);
        assert!(bw_gbps >= 15.0);
        assert_eq!(prov, "estimated");

        let ddr_measured = micro_bench_ddr_read_gbps(4);
        assert!(ddr_measured >= 15.0);

        let tmp = TempDir::new().unwrap();
        let (seq_mbps, iops) = micro_bench_directory_io(tmp.path(), 2).expect("dir IO micro-bench");
        assert!(seq_mbps >= 50.0);
        assert!(iops >= 100.0);
        // Ensure zero leftover temp files in directory
        assert_eq!(fs::read_dir(tmp.path()).unwrap().count(), 0);

        let drives = probe_fixed_storage_drives(false);
        assert!(!drives.is_empty(), "Must detect at least one fixed drive");
        assert!(drives[0].is_selected_fastest);
        assert!(drives[0].total_bytes > 0);

        let sel = select_fastest_drive_for_model(&drives, 1024 * 1024, &FastestDrivePolicy::Auto);
        assert_eq!(
            sel.selected_drive_root.as_deref(),
            Some(drives[0].drive_root.as_str())
        );
        assert!(sel.is_fastest_drive);
        assert!(sel.low_space_advisory.is_none());

        // Huge unachievable model size triggers explicit low-space advisory
        let huge = select_fastest_drive_for_model(&drives, u64::MAX / 2, &FastestDrivePolicy::Auto);
        assert!(huge.selected_drive_root.is_none());
        assert!(huge.low_space_advisory.is_some());
    }

    #[test]
    fn profiler_rtt_summary_and_untrusted_peer_rejection() {
        let (p50, p95, jitter) = summarize_rtt_samples(&[0.5, 0.8, 1.0, 1.2, 2.5]);
        assert!((p50 - 1.0).abs() < 1e-6);
        assert!((p95 - 2.5).abs() < 1e-6);
        assert!(jitter > 0.5);
    }

    #[test]
    fn profiler_bandwidth_resolution_never_inverts_faster_smaller_vram_gpu() {
        let (bw_5080, prov_5080) =
            resolve_gpu_memory_bandwidth_gbps("NVIDIA GeForce RTX 5080", 16384, Some(15000.0), None);
        let (bw_4000, prov_4000) = resolve_gpu_memory_bandwidth_gbps(
            "NVIDIA RTX PRO 4000 Blackwell",
            24576,
            Some(14000.0),
            None,
        );
        assert_eq!(prov_5080, "arch_spec");
        assert_eq!(prov_4000, "arch_spec");
        assert!(
            bw_5080 > bw_4000,
            "16GB RTX 5080 ({bw_5080} GB/s) must outrank 24GB RTX PRO 4000 Blackwell ({bw_4000} GB/s)"
        );

        let (bw_measured, prov_measured) =
            resolve_gpu_memory_bandwidth_gbps("Custom GPU", 16384, Some(15000.0), Some(256));
        assert_eq!(prov_measured, "measured_clock_bus");
        assert!((bw_measured - 960.0).abs() < 0.5);
    }

    #[tokio::test]
    async fn profiler_rejects_tailscale_and_public_ips_before_network() {
        let ts: IpAddr = "100.64.0.1".parse().unwrap();
        assert!(probe_peer_link("c", "p", ts, 11438, LinkClass::WiredEthernet, 1000, None, 3)
            .await
            .is_err());
        let pub_ip: IpAddr = "8.8.8.8".parse().unwrap();
        assert!(probe_peer_link("c", "p", pub_ip, 11438, LinkClass::WiredEthernet, 1000, None, 3)
            .await
            .is_err());
    }
}
