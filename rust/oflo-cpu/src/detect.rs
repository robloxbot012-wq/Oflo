//! Runtime CPUID feature detection and unclamped physical-core topology discovery
//! (supporting >64 logical processors via Windows processor groups and Linux sysfs).

use std::sync::OnceLock;

/// CPU vendor identified via CPUID leaf 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CpuVendor {
    Amd,
    Intel,
    Other,
}

/// Active SIMD dispatch tier selected once at runtime via CPUID + OS XCR0 checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SimdTier {
    Scalar = 0,
    Avx2Fma = 1,
    Avx512 = 2,
    Avx512Vnni = 3,
}

/// Physical CPU core affinity descriptor discovered via Windows
/// `GetLogicalProcessorInformationEx(RelationProcessorCore)`, Linux sysfs
/// `/sys/devices/system/cpu/cpu*/topology`, or platform fallback.
///
/// Supports >64 logical processors across multiple Windows processor groups or Linux sockets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PhysicalCoreAffinity {
    /// Processor group index (0 on <=64 logical-processor hosts; 0..N on multi-group hosts).
    pub group: u16,
    /// Single-bit affinity mask targeting strictly the primary logical thread of this
    /// physical core within `group` (SMT sibling bits stripped).
    pub mask: usize,
    /// Core efficiency class (higher = faster P-core on hybrid CPUs; uniform on symmetric CPUs).
    pub efficiency_class: u8,
    /// Number of logical SMT threads sharing this physical core.
    pub smt_siblings: u32,
    /// Flat 0-based logical processor ID (`group * 64 + trailing_zeros(mask)` on 64-bit).
    pub logical_cpu_id: u32,
}

/// Runtime CPU capability & physical-core topology descriptor.
#[derive(Debug, Clone)]
pub struct CpuFeatures {
    pub avx512f: bool,
    pub avx512bw: bool,
    pub avx512vl: bool,
    pub avx512dq: bool,
    pub avx512vnni: bool,
    pub avx512vbmi: bool,
    pub avx512bf16: bool,
    pub avx2: bool,
    pub fma: bool,
    pub f16c: bool,
    /// True unclamped physical core count (supports >64 cores).
    pub physical_cores: usize,
    /// True unclamped logical thread count across all processor groups / sockets.
    pub logical_cores: usize,
    /// Per-physical-core OS thread affinity masks (within each core's processor group).
    pub physical_core_masks: Vec<usize>,
    /// Full group-aware per-physical-core affinity descriptors (supports >64 logical CPUs).
    pub physical_core_topology: Vec<PhysicalCoreAffinity>,
    pub vendor: CpuVendor,
    pub brand: String,
    pub tier: SimdTier,
}

impl CpuFeatures {
    /// True when full 512-bit integer + float AVX-512 + F16C paths are safe.
    #[inline]
    pub fn has_avx512_tile128(&self) -> bool {
        self.avx512f && self.avx512bw && self.avx512vl && self.f16c
    }

    /// True when AVX2 + FMA fallback microkernels are safe to run.
    #[inline]
    pub fn has_avx2_fma(&self) -> bool {
        self.avx2 && self.fma
    }

    /// Exact `oflo_tensor::ArchFamily` resolved once at runtime via CPUID.
    #[inline]
    pub fn arch_family(&self) -> oflo_tensor::ArchFamily {
        if self.has_avx512_tile128() {
            oflo_tensor::ArchFamily::CpuAvx512
        } else {
            oflo_tensor::ArchFamily::CpuAvx2
        }
    }

    /// Exact `OfloArchFamily` discriminant matching `oflo-tensor` and `oflo_abi.h`.
    #[inline]
    pub fn arch_family_code(&self) -> u8 {
        self.arch_family() as u8
    }
}

static PHYSICAL_CORE_TOPOLOGY: OnceLock<Vec<PhysicalCoreAffinity>> = OnceLock::new();
static DETECTED_FEATURES: OnceLock<CpuFeatures> = OnceLock::new();

/// Discovers every distinct physical CPU core across all processor groups / sockets,
/// picking strictly the lowest logical processor bit per physical core to eliminate SMT
/// execution-port contention. Unclamped (>64 logical processors supported).
pub fn query_physical_core_topology() -> &'static [PhysicalCoreAffinity] {
    PHYSICAL_CORE_TOPOLOGY.get_or_init(probe_physical_core_topology)
}

/// Returns the cached runtime CPU feature & physical core topology descriptor.
pub fn detect_cpu_features() -> &'static CpuFeatures {
    DETECTED_FEATURES.get_or_init(probe_cpu_features)
}

fn probe_cpu_features() -> CpuFeatures {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let (
        avx512f,
        avx512bw,
        avx512vl,
        avx512dq,
        avx512vnni,
        avx512vbmi,
        avx512bf16,
        avx2,
        fma,
        f16c,
        vendor,
        brand,
    ) = {
        let avx512f = std::arch::is_x86_feature_detected!("avx512f");
        let avx512bw = std::arch::is_x86_feature_detected!("avx512bw");
        let avx512vl = std::arch::is_x86_feature_detected!("avx512vl");
        let avx512dq = std::arch::is_x86_feature_detected!("avx512dq");
        let avx512vnni = std::arch::is_x86_feature_detected!("avx512vnni");
        let avx512vbmi = std::arch::is_x86_feature_detected!("avx512vbmi");
        let avx512bf16 = std::arch::is_x86_feature_detected!("avx512bf16");
        let avx2 = std::arch::is_x86_feature_detected!("avx2");
        let fma = std::arch::is_x86_feature_detected!("fma");
        let f16c = std::arch::is_x86_feature_detected!("f16c");
        let (vendor, brand) = probe_x86_vendor_and_brand();
        (
            avx512f, avx512bw, avx512vl, avx512dq, avx512vnni, avx512vbmi, avx512bf16, avx2, fma,
            f16c, vendor, brand,
        )
    };

    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let (
        avx512f,
        avx512bw,
        avx512vl,
        avx512dq,
        avx512vnni,
        avx512vbmi,
        avx512bf16,
        avx2,
        fma,
        f16c,
        vendor,
        brand,
    ) = (
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        CpuVendor::Other,
        String::from("non-x86"),
    );

    let physical_core_topology = query_physical_core_topology().to_vec();
    let physical_core_masks: Vec<usize> = physical_core_topology.iter().map(|c| c.mask).collect();
    let physical_cores = physical_core_topology.len().max(1);
    let logical_from_topo: usize = physical_core_topology
        .iter()
        .map(|c| c.smt_siblings.max(1) as usize)
        .sum();
    let logical_from_os = query_total_logical_processors();
    let logical_cores = logical_from_topo.max(logical_from_os).max(physical_cores);

    let tier = if avx512f && avx512bw && avx512vl && f16c && avx512vnni {
        SimdTier::Avx512Vnni
    } else if avx512f && avx512bw && avx512vl && f16c {
        SimdTier::Avx512
    } else if avx2 && fma {
        SimdTier::Avx2Fma
    } else {
        SimdTier::Scalar
    };

    CpuFeatures {
        avx512f,
        avx512bw,
        avx512vl,
        avx512dq,
        avx512vnni,
        avx512vbmi,
        avx512bf16,
        avx2,
        fma,
        f16c,
        physical_cores,
        logical_cores,
        physical_core_masks,
        physical_core_topology,
        vendor,
        brand,
        tier,
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn probe_x86_vendor_and_brand() -> (CpuVendor, String) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::__cpuid;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::__cpuid;

    let leaf0 = __cpuid(0);
    let mut vendor_bytes = [0u8; 12];
    vendor_bytes[0..4].copy_from_slice(&leaf0.ebx.to_le_bytes());
    vendor_bytes[4..8].copy_from_slice(&leaf0.edx.to_le_bytes());
    vendor_bytes[8..12].copy_from_slice(&leaf0.ecx.to_le_bytes());
    let vendor_str = std::str::from_utf8(&vendor_bytes).unwrap_or("");
    let vendor = match vendor_str {
        "AuthenticAMD" => CpuVendor::Amd,
        "GenuineIntel" => CpuVendor::Intel,
        _ => CpuVendor::Other,
    };

    let ext_max = __cpuid(0x8000_0000).eax;
    let brand = if ext_max >= 0x8000_0004 {
        let mut raw = [0u8; 48];
        for (i, leaf) in [0x8000_0002u32, 0x8000_0003, 0x8000_0004]
            .into_iter()
            .enumerate()
        {
            let r = __cpuid(leaf);
            let off = i * 16;
            raw[off..off + 4].copy_from_slice(&r.eax.to_le_bytes());
            raw[off + 4..off + 8].copy_from_slice(&r.ebx.to_le_bytes());
            raw[off + 8..off + 12].copy_from_slice(&r.ecx.to_le_bytes());
            raw[off + 12..off + 16].copy_from_slice(&r.edx.to_le_bytes());
        }
        let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
        String::from_utf8_lossy(&raw[..end]).trim().to_string()
    } else {
        vendor_str.to_string()
    };

    (vendor, brand)
}

#[cfg(any(windows, test))]
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct WinGroupAffinityLayout {
    mask: usize,
    group: u16,
    reserved: [u16; 3],
}

/// Pure parser for Windows `SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX` (`RelationProcessorCore`)
/// buffers spanning arbitrary processor groups (`group 0..N`, supporting >64 logical CPUs).
#[cfg(any(windows, test))]
pub(crate) fn parse_win_processor_core_records(bytes: &[u8]) -> Vec<PhysicalCoreAffinity> {
    const RELATION_PROCESSOR_CORE: u32 = 0;
    // Offset of Processor.GroupMask[0] inside SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX:
    //   0..4:  Relationship (u32)
    //   4..8:  Size (u32)
    //   8:     Processor.Flags (u8)
    //   9:     Processor.EfficiencyClass (u8)
    //   10..30: Processor.Reserved ([u8; 20])
    //   30..32: Processor.GroupCount (u16)
    //   32..:   Processor.GroupMask[GroupCount] (GROUP_AFFINITY)
    const GROUP_MASK_OFFSET: usize = 32;
    let ga_size = std::mem::size_of::<WinGroupAffinityLayout>();
    let bits_per_group = usize::BITS;

    let mut cores = Vec::new();
    let mut offset = 0usize;
    while offset + 8 <= bytes.len() {
        let relationship = u32::from_ne_bytes([
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ]);
        let rec_size = u32::from_ne_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        if rec_size < 8 || offset + rec_size > bytes.len() {
            break;
        }
        if relationship == RELATION_PROCESSOR_CORE && rec_size >= GROUP_MASK_OFFSET + ga_size {
            let efficiency_class = bytes[offset + 9];
            let group_count =
                u16::from_ne_bytes([bytes[offset + 30], bytes[offset + 31]]) as usize;
            let max_groups = (rec_size - GROUP_MASK_OFFSET) / ga_size;
            let count = group_count.min(max_groups);

            let mut total_siblings = 0u32;
            let mut primary: Option<(u16, usize)> = None;
            for gi in 0..count {
                let ga = unsafe {
                    std::ptr::read_unaligned(
                        bytes
                            .as_ptr()
                            .add(offset + GROUP_MASK_OFFSET + gi * ga_size)
                            as *const WinGroupAffinityLayout,
                    )
                };
                if ga.mask != 0 {
                    total_siblings = total_siblings.saturating_add(ga.mask.count_ones());
                    if primary.is_none() {
                        let primary_bit = ga.mask & ga.mask.wrapping_neg();
                        primary = Some((ga.group, primary_bit));
                    }
                }
            }
            if let Some((group, mask)) = primary {
                let bit_idx = mask.trailing_zeros();
                let logical_cpu_id = (group as u32)
                    .saturating_mul(bits_per_group)
                    .saturating_add(bit_idx);
                cores.push(PhysicalCoreAffinity {
                    group,
                    mask,
                    efficiency_class,
                    smt_siblings: total_siblings.max(1),
                    logical_cpu_id,
                });
            }
        }
        offset += rec_size;
    }

    // Prioritize highest EfficiencyClass (P-cores first on hybrid CPUs),
    // then ascending (group, mask) for deterministic cache-friendly ordering across groups.
    cores.sort_unstable_by(|a, b| {
        b.efficiency_class
            .cmp(&a.efficiency_class)
            .then_with(|| a.group.cmp(&b.group))
            .then_with(|| a.mask.cmp(&b.mask))
    });
    cores
}

/// Pure deduplicating parser for Linux sysfs `(logical_cpu, physical_package_id, core_id)` tuples.
/// Unclamped: handles arbitrary core counts (e.g. 96/128/256+ physical cores across multi-socket EPYC/Xeon).
#[cfg(any(target_os = "linux", test))]
pub(crate) fn parse_linux_sysfs_topology(
    entries: &[(u32, u32, u32)],
) -> Vec<PhysicalCoreAffinity> {
    use std::collections::BTreeMap;

    // Group all logical CPUs sharing (physical_package_id, core_id).
    let mut by_core: BTreeMap<(u32, u32), Vec<u32>> = BTreeMap::new();
    for &(cpu, pkg, core) in entries {
        by_core.entry((pkg, core)).or_default().push(cpu);
    }

    let bits_per_group = usize::BITS;
    let mut cores = Vec::with_capacity(by_core.len());
    for (_key, mut cpus) in by_core {
        cpus.sort_unstable();
        cpus.dedup();
        if let Some(&primary_cpu) = cpus.first() {
            let group = (primary_cpu / bits_per_group) as u16;
            let bit = primary_cpu % bits_per_group;
            cores.push(PhysicalCoreAffinity {
                group,
                mask: 1usize << bit,
                efficiency_class: 0,
                smt_siblings: cpus.len().max(1) as u32,
                logical_cpu_id: primary_cpu,
            });
        }
    }
    cores.sort_unstable_by_key(|c| c.logical_cpu_id);
    cores
}

#[cfg(windows)]
fn query_total_logical_processors() -> usize {
    const ALL_PROCESSOR_GROUPS: u16 = 0xFFFF;
    extern "system" {
        fn GetActiveProcessorCount(group_number: u16) -> u32;
    }
    let count = unsafe { GetActiveProcessorCount(ALL_PROCESSOR_GROUPS) } as usize;
    if count > 0 {
        count
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    }
}

#[cfg(not(windows))]
fn query_total_logical_processors() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

#[cfg(windows)]
fn probe_physical_core_topology() -> Vec<PhysicalCoreAffinity> {
    const RELATION_PROCESSOR_CORE: u32 = 0;

    extern "system" {
        fn GetLogicalProcessorInformationEx(
            relationship_type: u32,
            buffer: *mut u8,
            returned_length: *mut u32,
        ) -> i32;
    }

    let mut needed: u32 = 0;
    unsafe {
        let _ = GetLogicalProcessorInformationEx(
            RELATION_PROCESSOR_CORE,
            std::ptr::null_mut(),
            &mut needed,
        );
    }

    if needed as usize >= 32 + std::mem::size_of::<WinGroupAffinityLayout>() {
        // 8-byte aligned backing storage for safe GROUP_AFFINITY reads
        let words = (needed as usize).div_ceil(std::mem::size_of::<u64>());
        let mut aligned_buf = vec![0u64; words];
        let mut actual_bytes = (words * std::mem::size_of::<u64>()) as u32;
        let ok = unsafe {
            GetLogicalProcessorInformationEx(
                RELATION_PROCESSOR_CORE,
                aligned_buf.as_mut_ptr() as *mut u8,
                &mut actual_bytes,
            )
        };
        if ok != 0 {
            let valid_bytes = (actual_bytes as usize).min(words * std::mem::size_of::<u64>());
            let bytes = unsafe {
                std::slice::from_raw_parts(aligned_buf.as_ptr() as *const u8, valid_bytes)
            };
            let cores = parse_win_processor_core_records(bytes);
            if !cores.is_empty() {
                return cores;
            }
        }
    }

    fallback_physical_topology(query_total_logical_processors())
}

#[cfg(target_os = "linux")]
fn probe_physical_core_topology() -> Vec<PhysicalCoreAffinity> {
    use std::fs;
    use std::path::Path;

    let cpu_root = Path::new("/sys/devices/system/cpu");
    let mut entries: Vec<(u32, u32, u32)> = Vec::new();
    if let Ok(rd) = fs::read_dir(cpu_root) {
        for ent in rd.flatten() {
            let fname = ent.file_name();
            let Some(s) = fname.to_str() else { continue };
            let Some(rest) = s.strip_prefix("cpu") else {
                continue;
            };
            if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
                continue;
            }
            let Ok(cpu_id) = rest.parse::<u32>() else {
                continue;
            };
            // Skip offline CPUs when online file explicitly reads "0"
            let online_path = ent.path().join("online");
            if let Ok(online) = fs::read_to_string(&online_path) {
                if online.trim() == "0" {
                    continue;
                }
            }
            let topo = ent.path().join("topology");
            let pkg = fs::read_to_string(topo.join("physical_package_id"))
                .ok()
                .and_then(|v| v.trim().parse::<u32>().ok())
                .unwrap_or(0);
            if let Some(core) = fs::read_to_string(topo.join("core_id"))
                .ok()
                .and_then(|v| v.trim().parse::<u32>().ok())
            {
                entries.push((cpu_id, pkg, core));
            }
        }
    }
    let parsed = parse_linux_sysfs_topology(&entries);
    if !parsed.is_empty() {
        return parsed;
    }
    fallback_physical_topology(query_total_logical_processors())
}

#[cfg(not(any(windows, target_os = "linux")))]
fn probe_physical_core_topology() -> Vec<PhysicalCoreAffinity> {
    fallback_physical_topology(query_total_logical_processors())
}

/// Unclamped fallback generating distinct `(group, mask, logical_cpu_id)` entries even above 64 CPUs.
fn fallback_physical_topology(logical_cores: usize) -> Vec<PhysicalCoreAffinity> {
    let n = logical_cores.max(1);
    let bits_per_group = usize::BITS as usize;
    (0..n)
        .map(|i| PhysicalCoreAffinity {
            group: (i / bits_per_group) as u16,
            mask: 1usize << (i % bits_per_group),
            efficiency_class: 0,
            smt_siblings: 1,
            logical_cpu_id: i as u32,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn runtime_cpuid_detects_physical_cores_and_simd_tier() {
        let f = detect_cpu_features();
        assert!(f.physical_cores >= 1);
        assert!(f.logical_cores >= f.physical_cores);
        assert_eq!(f.physical_core_masks.len(), f.physical_cores);
        assert_eq!(f.physical_core_topology.len(), f.physical_cores);

        // Every physical core must have a distinct (group, single-bit mask) pair
        let mut seen = HashSet::new();
        for core in &f.physical_core_topology {
            assert_eq!(core.mask.count_ones(), 1);
            assert!(
                seen.insert((core.group, core.mask)),
                "duplicate physical core ({}, {:#x})",
                core.group,
                core.mask
            );
        }
        assert!(
            matches!(f.arch_family_code(), 5 | 10),
            "unexpected arch code {}",
            f.arch_family_code()
        );
    }

    #[test]
    fn detects_beyond_64_logical_processors_windows_multi_group_and_linux_sysfs() {
        // 1. Simulate a 96-physical-core / 192-logical-thread dual-socket/Threadripper host
        //    spanning 3 Windows processor groups (32 physical cores / 64 logical per group)!
        let ga_size = std::mem::size_of::<WinGroupAffinityLayout>();
        let rec_size = 32 + ga_size;
        let mut win_buf = Vec::with_capacity(96 * rec_size);
        for grp in 0u16..3u16 {
            for c in 0u32..32u32 {
                let mut rec = vec![0u8; rec_size];
                rec[0..4].copy_from_slice(&0u32.to_ne_bytes()); // RelationProcessorCore
                rec[4..8].copy_from_slice(&(rec_size as u32).to_ne_bytes());
                rec[9] = 0; // EfficiencyClass
                rec[30..32].copy_from_slice(&1u16.to_ne_bytes()); // GroupCount = 1
                // 2 SMT siblings per physical core: bits (2*c) and (2*c + 1)
                let smt_mask = (1usize << (2 * c)) | (1usize << (2 * c + 1));
                let ga = WinGroupAffinityLayout {
                    mask: smt_mask,
                    group: grp,
                    reserved: [0; 3],
                };
                unsafe {
                    std::ptr::write_unaligned(
                        rec.as_mut_ptr().add(32) as *mut WinGroupAffinityLayout,
                        ga,
                    );
                }
                win_buf.extend_from_slice(&rec);
            }
        }
        let win_cores = parse_win_processor_core_records(&win_buf);
        assert_eq!(win_cores.len(), 96, "must detect all 96 physical cores across 3 groups");
        let win_logical: u32 = win_cores.iter().map(|c| c.smt_siblings).sum();
        assert_eq!(win_logical, 192);
        assert_eq!(win_cores.iter().filter(|c| c.group == 0).count(), 32);
        assert_eq!(win_cores.iter().filter(|c| c.group == 1).count(), 32);
        assert_eq!(win_cores.iter().filter(|c| c.group == 2).count(), 32);
        assert!(win_cores.iter().all(|c| c.mask.count_ones() == 1));

        // 2. Simulate Linux sysfs for a dual-socket 128-physical / 256-logical EPYC host!
        let mut sysfs_entries = Vec::with_capacity(256);
        for pkg in 0u32..2u32 {
            for core in 0u32..64u32 {
                let cpu_primary = pkg * 64 + core;
                let cpu_smt = 128 + pkg * 64 + core;
                sysfs_entries.push((cpu_primary, pkg, core));
                sysfs_entries.push((cpu_smt, pkg, core));
            }
        }
        let linux_cores = parse_linux_sysfs_topology(&sysfs_entries);
        assert_eq!(linux_cores.len(), 128, "must detect all 128 physical cores on Linux sysfs");
        assert_eq!(
            linux_cores.iter().map(|c| c.smt_siblings).sum::<u32>(),
            256
        );
        assert_eq!(linux_cores[0].logical_cpu_id, 0);
        assert_eq!(linux_cores[127].logical_cpu_id, 127);
        assert_eq!(linux_cores[127].group, 1);
    }
}
