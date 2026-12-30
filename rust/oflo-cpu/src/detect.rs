//! Runtime x86_64 CPUID feature detection and physical core topology discovery
//! for AMD Ryzen 7 9800X3D (8 physical Zen 5 AVX-512 cores) and heterogeneous LAN peers.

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
    pub physical_cores: usize,
    pub logical_cores: usize,
    /// Per-physical-core OS thread affinity masks (one logical thread per physical core).
    pub physical_core_masks: Vec<usize>,
    pub vendor: CpuVendor,
    pub brand: String,
    pub tier: SimdTier,
}

impl CpuFeatures {
    /// True when full 512-bit Zen 5 / Skylake-X+ integer + float AVX-512 + F16C paths are safe.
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

static DETECTED_FEATURES: OnceLock<CpuFeatures> = OnceLock::new();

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

    let logical_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let physical_core_masks = detect_physical_core_masks(logical_cores);
    let physical_cores = physical_core_masks.len().max(1);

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

#[cfg(windows)]
fn detect_physical_core_masks(logical_cores: usize) -> Vec<usize> {
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SystemLogicalProcessorInformation {
        processor_mask: usize,
        relationship: u32,
        _pad: u32,
        union_data: [u64; 2],
    }

    const RELATION_PROCESSOR_CORE: u32 = 0;

    extern "system" {
        fn GetLogicalProcessorInformation(
            buffer: *mut SystemLogicalProcessorInformation,
            returned_length: *mut u32,
        ) -> i32;
    }

    let mut len_bytes: u32 = 0;
    unsafe {
        let _ = GetLogicalProcessorInformation(std::ptr::null_mut(), &mut len_bytes);
    }
    let elem_size = std::mem::size_of::<SystemLogicalProcessorInformation>();
    if len_bytes as usize >= elem_size {
        let count = (len_bytes as usize).div_ceil(elem_size);
        let mut buf = vec![
            SystemLogicalProcessorInformation {
                processor_mask: 0,
                relationship: 0,
                _pad: 0,
                union_data: [0; 2],
            };
            count
        ];
        let mut actual_bytes = (buf.len() * elem_size) as u32;
        let ok = unsafe { GetLogicalProcessorInformation(buf.as_mut_ptr(), &mut actual_bytes) };
        if ok != 0 {
            let valid = (actual_bytes as usize) / elem_size;
            let mut masks = Vec::new();
            for entry in &buf[..valid] {
                if entry.relationship == RELATION_PROCESSOR_CORE && entry.processor_mask != 0 {
                    // Pick the lowest logical bit of each physical core to prevent SMT contention
                    let primary_bit = entry.processor_mask & entry.processor_mask.wrapping_neg();
                    masks.push(primary_bit);
                }
            }
            if !masks.is_empty() {
                masks.sort_unstable();
                return masks;
            }
        }
    }

    fallback_core_masks(logical_cores)
}

#[cfg(not(windows))]
fn detect_physical_core_masks(logical_cores: usize) -> Vec<usize> {
    fallback_core_masks(logical_cores)
}

fn fallback_core_masks(logical_cores: usize) -> Vec<usize> {
    let n = logical_cores.clamp(1, usize::BITS as usize);
    (0..n).map(|i| 1usize << i).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_cpuid_detects_physical_cores_and_simd_tier() {
        let f = detect_cpu_features();
        assert!(f.physical_cores >= 1);
        assert!(f.logical_cores >= f.physical_cores);
        assert_eq!(f.physical_core_masks.len(), f.physical_cores);
        // Every physical core mask must be a distinct single-bit mask
        for (i, &m) in f.physical_core_masks.iter().enumerate() {
            assert_eq!(m.count_ones(), 1);
            for &other in &f.physical_core_masks[i + 1..] {
                assert_ne!(m, other);
            }
        }
        assert!(
            matches!(f.arch_family_code(), 5 | 10),
            "unexpected arch code {}",
            f.arch_family_code()
        );
    }
}
