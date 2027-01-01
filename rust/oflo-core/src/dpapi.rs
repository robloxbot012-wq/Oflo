use crate::models::OfloSecrets;
use crate::resilience::{backup_path_for, strip_utf8_bom};
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::Path;

/// Encrypts arbitrary bytes using native Windows DPAPI (`CryptProtectData`, CurrentUser scope,
/// `CRYPTPROTECT_UI_FORBIDDEN`).
#[cfg(windows)]
pub fn protect_bytes(plaintext: &[u8]) -> io::Result<Vec<u8>> {
    use windows_sys::Win32::Foundation::LocalFree;
    use windows_sys::Win32::Security::Cryptography::{
        CryptProtectData, CRYPTPROTECT_UI_FORBIDDEN, CRYPT_INTEGER_BLOB,
    };

    let mut in_buf = plaintext.to_vec();
    let in_blob = CRYPT_INTEGER_BLOB {
        cbData: in_buf.len() as u32,
        pbData: if in_buf.is_empty() {
            std::ptr::null_mut()
        } else {
            in_buf.as_mut_ptr()
        },
    };
    let mut out_blob = CRYPT_INTEGER_BLOB {
        cbData: 0,
        pbData: std::ptr::null_mut(),
    };

    let ok = unsafe {
        CryptProtectData(
            &in_blob,
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null_mut(),
            std::ptr::null(),
            CRYPTPROTECT_UI_FORBIDDEN,
            &mut out_blob,
        )
    };

    if ok == 0 {
        return Err(io::Error::last_os_error());
    }

    let result = if out_blob.pbData.is_null() || out_blob.cbData == 0 {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(out_blob.pbData, out_blob.cbData as usize).to_vec() }
    };

    if !out_blob.pbData.is_null() {
        unsafe {
            LocalFree(out_blob.pbData as *mut core::ffi::c_void);
        }
    }

    Ok(result)
}

/// Decrypts bytes previously encrypted with `protect_bytes` using native Windows DPAPI
/// (`CryptUnprotectData`, CurrentUser scope, `CRYPTPROTECT_UI_FORBIDDEN`).
#[cfg(windows)]
pub fn unprotect_bytes(ciphertext: &[u8]) -> io::Result<Vec<u8>> {
    use windows_sys::Win32::Foundation::LocalFree;
    use windows_sys::Win32::Security::Cryptography::{
        CryptUnprotectData, CRYPTPROTECT_UI_FORBIDDEN, CRYPT_INTEGER_BLOB,
    };

    if ciphertext.is_empty() {
        return Ok(Vec::new());
    }

    let mut in_buf = ciphertext.to_vec();
    let in_blob = CRYPT_INTEGER_BLOB {
        cbData: in_buf.len() as u32,
        pbData: in_buf.as_mut_ptr(),
    };
    let mut out_blob = CRYPT_INTEGER_BLOB {
        cbData: 0,
        pbData: std::ptr::null_mut(),
    };

    let ok = unsafe {
        CryptUnprotectData(
            &in_blob,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null_mut(),
            std::ptr::null(),
            CRYPTPROTECT_UI_FORBIDDEN,
            &mut out_blob,
        )
    };

    if ok == 0 {
        return Err(io::Error::last_os_error());
    }

    let result = if out_blob.pbData.is_null() || out_blob.cbData == 0 {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(out_blob.pbData, out_blob.cbData as usize).to_vec() }
    };

    if !out_blob.pbData.is_null() {
        unsafe {
            LocalFree(out_blob.pbData as *mut core::ffi::c_void);
        }
    }

    Ok(result)
}

#[cfg(not(windows))]
pub fn protect_bytes(plaintext: &[u8]) -> io::Result<Vec<u8>> {
    Ok(plaintext.to_vec())
}

#[cfg(not(windows))]
pub fn unprotect_bytes(ciphertext: &[u8]) -> io::Result<Vec<u8>> {
    Ok(ciphertext.to_vec())
}

fn parse_secrets_bytes(encrypted: &[u8]) -> Option<OfloSecrets> {
    if encrypted.is_empty() {
        return None;
    }
    let plain = unprotect_bytes(encrypted).ok()?;
    let text = std::str::from_utf8(&plain).ok()?;
    serde_json::from_str::<OfloSecrets>(strip_utf8_bom(text)).ok()
}

pub fn load_secrets_file(path: &Path) -> OfloSecrets {
    for attempt in 0..4 {
        match fs::read(path) {
            Ok(encrypted) => {
                if let Some(parsed) = parse_secrets_bytes(&encrypted) {
                    return parsed;
                }
                break;
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => break,
            Err(_) if attempt < 3 => {
                std::thread::sleep(std::time::Duration::from_millis(25 * (attempt + 1) as u64));
            }
            Err(_) => break,
        }
    }

    let backup = backup_path_for(path);
    if backup.is_file() {
        if let Ok(bak_encrypted) = fs::read(&backup) {
            if let Some(parsed) = parse_secrets_bytes(&bak_encrypted) {
                return parsed;
            }
        }
    }
    OfloSecrets::default()
}

#[cfg(windows)]
fn atomic_replace_file(src: &Path, dst: &Path) -> io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::{
        MoveFileExW, MOVEFILE_REPLACE_EXISTING, MOVEFILE_WRITE_THROUGH,
    };

    let src_w: Vec<u16> = src.as_os_str().encode_wide().chain(Some(0)).collect();
    let dst_w: Vec<u16> = dst.as_os_str().encode_wide().chain(Some(0)).collect();

    for attempt in 0..4 {
        let ok = unsafe {
            MoveFileExW(
                src_w.as_ptr(),
                dst_w.as_ptr(),
                MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
            )
        };
        if ok != 0 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        if attempt < 3 {
            std::thread::sleep(std::time::Duration::from_millis(25 * (attempt + 1) as u64));
        } else {
            return Err(err);
        }
    }
    Ok(())
}

#[cfg(not(windows))]
fn atomic_replace_file(src: &Path, dst: &Path) -> io::Result<()> {
    fs::rename(src, dst)
}

pub fn save_secrets_file(path: &Path, secrets: &OfloSecrets) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let plain = serde_json::to_vec(secrets)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
    let encrypted = protect_bytes(&plain)?;
    let unique = format!(
        "{}.{}.{}.tmp",
        path.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("oflo-secrets.bin"),
        std::process::id(),
        uuid::Uuid::new_v4().simple()
    );
    let tmp = path
        .parent()
        .map(|p| p.join(&unique))
        .unwrap_or_else(|| std::path::PathBuf::from(&unique));
    {
        let mut opts = OpenOptions::new();
        opts.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts.open(&tmp)?;
        f.write_all(&encrypted)?;
        f.sync_data()?;
    }
    if let Err(err) = crate::path_guard::restrict_owner_only_file(&tmp) {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    if let Err(err) = atomic_replace_file(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    crate::path_guard::restrict_owner_only_file(path)?;

    let backup = backup_path_for(path);
    let bak_tmp_name = format!(
        "{}.{}.{}.tmp",
        backup
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("oflo-secrets.bin.bak"),
        std::process::id(),
        uuid::Uuid::new_v4().simple()
    );
    let bak_tmp = backup
        .parent()
        .map(|p| p.join(&bak_tmp_name))
        .unwrap_or_else(|| std::path::PathBuf::from(&bak_tmp_name));
    let bak_write = (|| -> io::Result<()> {
        let mut opts = OpenOptions::new();
        opts.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts.open(&bak_tmp)?;
        f.write_all(&encrypted)?;
        f.sync_data()?;
        crate::path_guard::restrict_owner_only_file(&bak_tmp)?;
        atomic_replace_file(&bak_tmp, &backup)?;
        crate::path_guard::restrict_owner_only_file(&backup)?;
        Ok(())
    })();
    if bak_write.is_err() {
        let _ = fs::remove_file(&bak_tmp);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_secrets_reads_legacy_pascal_case_without_wiping_paired_token() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("oflo-secrets.bin");
        let legacy = br#"{"HostAuthToken":"host_tok_1234567890abcdef1234567890abcdef","PairedHostToken":"pair_tok_fedcba0987654321fedcba0987654321"}"#;
        let enc = protect_bytes(legacy).unwrap();
        fs::write(&path, enc).unwrap();

        let loaded = load_secrets_file(&path);
        assert_eq!(
            loaded.host_auth_token,
            "host_tok_1234567890abcdef1234567890abcdef"
        );
        assert_eq!(
            loaded.paired_host_token,
            "pair_tok_fedcba0987654321fedcba0987654321"
        );

        // Atomic re-save preserves both tokens cleanly
        save_secrets_file(&path, &loaded).unwrap();
        let reloaded = load_secrets_file(&path);
        assert_eq!(reloaded, loaded);
    }

    #[test]
    fn dpapi_load_recovers_from_bak_and_preserves_extra_fields() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("oflo-secrets.bin");
        let raw_with_extra = br#"\xEF\xBB\xBF{"hostAuthToken":"host_tok_1234567890abcdef1234567890abcdef","pairedHostToken":"pair_tok_fedcba0987654321fedcba0987654321","futureSecret":"keep-me"}"#;
        let bom_json = &raw_with_extra[..];
        // Strip literal escape sequence above: construct real UTF-8 BOM + JSON bytes.
        let mut real_bom = vec![0xEF, 0xBB, 0xBF];
        real_bom.extend_from_slice(&bom_json[12..]);
        let enc = protect_bytes(&real_bom).unwrap();
        fs::write(&path, &enc).unwrap();

        let loaded = load_secrets_file(&path);
        assert_eq!(loaded.paired_host_token, "pair_tok_fedcba0987654321fedcba0987654321");
        assert_eq!(
            loaded.extra_fields.get("futureSecret").and_then(|v| v.as_str()),
            Some("keep-me")
        );

        save_secrets_file(&path, &loaded).unwrap();
        assert!(backup_path_for(&path).is_file());

        // Corrupt primary; must recover cleanly from .bak with paired_host_token & extra field intact.
        fs::write(&path, b"corrupt-bytes").unwrap();
        let recovered = load_secrets_file(&path);
        assert_eq!(recovered.paired_host_token, "pair_tok_fedcba0987654321fedcba0987654321");
        assert_eq!(
            recovered.extra_fields.get("futureSecret").and_then(|v| v.as_str()),
            Some("keep-me")
        );
    }
}
