use std::env;
use std::fs;
use std::path::{Path, PathBuf};

fn main() {
    println!("cargo:rerun-if-env-changed=OFLO_FATBIN_PATH");
    println!("cargo:rerun-if-env-changed=OFLO_CUDA_BUILD_DIR");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .unwrap_or(&manifest_dir);
    let cuda_dir = repo_root.join("cuda");
    let default_build_dir = cuda_dir.join("build");

    // Track kernel build outputs when present so rebuilding fatbins re-embeds them cleanly.
    println!(
        "cargo:rerun-if-changed={}",
        default_build_dir.join("oflo_kernels.fatbin").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        default_build_dir.join("oflo_common.fatbin").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        default_build_dir.join("oflo_sm120.fatbin").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        default_build_dir.join("oflo_sm100.fatbin").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        default_build_dir.join("oflo_sm8x.fatbin").display()
    );

    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(explicit) = env::var("OFLO_FATBIN_PATH") {
        candidates.push(PathBuf::from(explicit));
    }
    if let Ok(build_dir) = env::var("OFLO_CUDA_BUILD_DIR") {
        let d = PathBuf::from(build_dir);
        candidates.push(d.join("oflo_kernels.fatbin"));
        candidates.push(d.join("Release").join("oflo_kernels.fatbin"));
    }
    candidates.push(default_build_dir.join("oflo_kernels.fatbin"));
    candidates.push(default_build_dir.join("Release").join("oflo_kernels.fatbin"));
    candidates.push(repo_root.join("target").join("oflo_kernels.fatbin"));

    let found_unified = candidates.into_iter().find(|p| p.is_file());

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let generated = out_dir.join("embedded_fatbins.rs");

    let default_dir_escaped = default_build_dir.to_string_lossy().replace('\\', "\\\\");
    let content = match found_unified {
        Some(path) => {
            let escaped = path.to_string_lossy().replace('\\', "\\\\");
            format!(
                "pub const EMBEDDED_UNIFIED_FATBIN: Option<&'static [u8]> = Some(include_bytes!(\"{escaped}\"));\n\
                 pub const DEFAULT_CUDA_BUILD_DIR: &str = \"{default_dir_escaped}\";\n"
            )
        }
        None => format!(
            "pub const EMBEDDED_UNIFIED_FATBIN: Option<&'static [u8]> = None;\n\
             pub const DEFAULT_CUDA_BUILD_DIR: &str = \"{default_dir_escaped}\";\n"
        ),
    };

    fs::write(&generated, content).expect("failed to write embedded_fatbins.rs");

    // STRICT INVARIANT: Never link cudart, cublas, cuda, llama, or ggml.
    // All CUDA Driver API calls load nvcuda.dll / libcuda.so.1 dynamically at runtime.
}
