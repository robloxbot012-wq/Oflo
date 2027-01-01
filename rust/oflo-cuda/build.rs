use std::env;
use std::fs;
use std::path::{Path, PathBuf};

fn main() {
    println!("cargo:rerun-if-env-changed=OFLO_FATBIN_DIR");
    println!("cargo:rerun-if-env-changed=OFLO_FATBIN_PATH");
    println!("cargo:rerun-if-env-changed=OFLO_CUDA_BUILD_DIR");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .unwrap_or(&manifest_dir);
    let build_time_cuda_dir = repo_root.join("cuda").join("build");

    // Track optional unified fatbin rebuilds if present at build time.
    println!(
        "cargo:rerun-if-changed={}",
        build_time_cuda_dir.join("oflo_kernels.fatbin").display()
    );

    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(explicit_dir) = env::var("OFLO_FATBIN_DIR") {
        let p = PathBuf::from(explicit_dir);
        if p.is_file() {
            candidates.push(p);
        } else {
            candidates.push(p.join("oflo_kernels.fatbin"));
        }
    }
    if let Ok(explicit) = env::var("OFLO_FATBIN_PATH") {
        candidates.push(PathBuf::from(explicit));
    }
    if let Ok(build_dir) = env::var("OFLO_CUDA_BUILD_DIR") {
        let d = PathBuf::from(build_dir);
        candidates.push(d.join("oflo_kernels.fatbin"));
        candidates.push(d.join("Release").join("oflo_kernels.fatbin"));
    }
    candidates.push(build_time_cuda_dir.join("oflo_kernels.fatbin"));
    candidates.push(
        build_time_cuda_dir
            .join("Release")
            .join("oflo_kernels.fatbin"),
    );
    candidates.push(repo_root.join("target").join("oflo_kernels.fatbin"));

    let found_unified = candidates.into_iter().find(|p| p.is_file());

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let generated = out_dir.join("embedded_fatbins.rs");

    // STRICT INVARIANT: Never bake developer/build-machine absolute filesystem paths into
    // compiled binaries. Runtime fatbin lookup resolves strictly via:
    // OFLO_FATBIN_DIR -> <exe_dir>/fatbins -> <exe_dir>/../fatbins -> embedded fallback -> CPU fallback.
    let content = match found_unified {
        Some(path) => {
            let escaped = path.to_string_lossy().replace('\\', "\\\\");
            format!(
                "pub const EMBEDDED_UNIFIED_FATBIN: Option<&'static [u8]> = Some(include_bytes!(\"{escaped}\"));\n"
            )
        }
        None => "pub const EMBEDDED_UNIFIED_FATBIN: Option<&'static [u8]> = None;\n".to_string(),
    };

    fs::write(&generated, content).expect("failed to write embedded_fatbins.rs");

    // STRICT INVARIANT: Never link cudart, cublas, cuda, llama, or ggml.
    // All CUDA Driver API calls load nvcuda.dll / libcuda.so.1 dynamically at runtime.
}
