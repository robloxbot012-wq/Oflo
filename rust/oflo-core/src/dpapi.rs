use crate::models::OfloSecrets;
use std::fs;
use std::io;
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

pub fn load_secrets_file(path: &Path) -> OfloSecrets {
    let Ok(encrypted) = fs::read(path) else {
        return OfloSecrets::default();
    };
    let Ok(plain) = unprotect_bytes(&encrypted) else {
        return OfloSecrets::default();
    };
    serde_json::from_slice(&plain).unwrap_or_default()
}

pub fn save_secrets_file(path: &Path, secrets: &OfloSecrets) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let plain = serde_json::to_vec(secrets)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
    let encrypted = protect_bytes(&plain)?;
    let tmp = path.with_extension("bin.tmp");
    fs::write(&tmp, &encrypted)?;
    if path.exists() {
        let _ = fs::remove_file(path);
    }
    fs::rename(&tmp, path)?;
    Ok(())
}
