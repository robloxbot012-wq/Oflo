//! Sensitive-path write denials and owner-only file permissions.

use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Component, Path, PathBuf};

/// Lexically resolves `.` and `..` segments without hitting the filesystem.
fn normalize_path_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::Prefix(p) => out.push(p.as_os_str()),
            Component::RootDir => out.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                let can_pop = matches!(out.components().next_back(), Some(Component::Normal(_)));
                if can_pop {
                    out.pop();
                } else if !out.has_root() {
                    out.push(comp.as_os_str());
                }
            }
            Component::Normal(seg) => out.push(seg),
        }
    }
    out
}

fn canonicalize_deepest_ancestor(path: &Path) -> Option<PathBuf> {
    let normalized = normalize_path_lexical(path);
    let mut cur = normalized.as_path();
    let mut tail = Vec::new();
    while !cur.exists() {
        let name = cur.file_name()?;
        tail.push(name.to_os_string());
        cur = cur.parent()?;
    }
    let mut canon = fs::canonicalize(cur).ok()?;
    for seg in tail.into_iter().rev() {
        canon.push(seg);
    }
    Some(canon)
}

fn strip_win_verbatim(s: &str) -> &str {
    s.strip_prefix(r"\\?\UNC\")
        .or_else(|| s.strip_prefix(r"\\?\"))
        .unwrap_or(s)
}

fn normalize_posix_leading_slash(raw: &str) -> Option<String> {
    if !raw.starts_with('/') || raw.starts_with("//") {
        return None;
    }
    let mut segs: Vec<&str> = Vec::new();
    for part in raw.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                segs.pop();
            }
            seg => segs.push(seg),
        }
    }
    Some(format!("/{}", segs.join("/")))
}

fn split_path_components(path: &str) -> Vec<String> {
    let unified = strip_win_verbatim(path).replace('\\', "/");
    let mut comps: Vec<String> = Vec::new();
    for raw in unified.split('/') {
        if raw.is_empty() || raw == "." {
            continue;
        }
        if raw == ".." {
            if matches!(comps.last().map(String::as_str), Some(c) if c != ".." && !c.ends_with(':'))
            {
                comps.pop();
            } else {
                comps.push("..".into());
            }
            continue;
        }
        comps.push(raw.to_ascii_lowercase());
    }
    comps
}

fn matches_sensitive_components(path: &str) -> bool {
    let comps = split_path_components(path);
    if comps.is_empty() {
        return false;
    }

    for (i, c) in comps.iter().enumerate() {
        if matches!(c.as_str(), ".ssh" | ".gnupg" | ".aws") {
            return true;
        }
        if c == ".git" && comps.get(i + 1).map(String::as_str) == Some("hooks") {
            return true;
        }
    }

    // Windows: `C:\Windows\...` (drive letter + windows root)
    if comps.len() >= 2 {
        let drive = comps[0].as_str();
        if drive.len() == 2
            && drive.as_bytes()[1] == b':'
            && drive.as_bytes()[0].is_ascii_alphabetic()
            && comps[1] == "windows"
        {
            return true;
        }
    }
    // POSIX system roots (`/etc`, `/usr`, ...)
    let unified = strip_win_verbatim(path).replace('\\', "/");
    unified.starts_with('/')
        && comps.first().is_some_and(|first| {
            matches!(
                first.as_str(),
                "etc" | "bin" | "sbin" | "usr" | "boot" | "sys" | "proc"
            )
        })
}

/// Returns true when `target_path` is an OS, credential, or git-hook location that must never be written.
pub fn is_sensitive_write_path(target_path: &str) -> bool {
    let trimmed = target_path.trim();
    if trimmed.is_empty() {
        return false;
    }
    if matches_sensitive_components(trimmed) {
        return true;
    }
    if let Some(posix_norm) = normalize_posix_leading_slash(trimmed) {
        if matches_sensitive_components(&posix_norm) {
            return true;
        }
    }
    let abs = if Path::new(trimmed).is_absolute() {
        PathBuf::from(trimmed)
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(trimmed)
    };
    let lexical = normalize_path_lexical(&abs);
    if matches_sensitive_components(&lexical.to_string_lossy()) {
        return true;
    }
    if let Some(canon) = canonicalize_deepest_ancestor(&lexical) {
        if matches_sensitive_components(&canon.to_string_lossy()) {
            return true;
        }
    }
    false
}

/// Restrict `path` to owner read/write. Fails closed if the restriction cannot be applied.
pub fn restrict_owner_only_file(path: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o600))?;
        let mode = fs::metadata(path)?.permissions().mode() & 0o777;
        if mode != 0o600 {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "failed to restrict {} to owner-only mode (got {mode:o})",
                    path.display()
                ),
            ));
        }
        Ok(())
    }
    #[cfg(windows)]
    {
        restrict_owner_only_file_windows(path)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = path;
        Ok(())
    }
}

#[cfg(windows)]
fn restrict_owner_only_file_windows(path: &Path) -> io::Result<()> {
    let user = std::env::var("USERNAME").unwrap_or_default();
    if user.trim().is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "USERNAME is unset; cannot apply owner-only ACL",
        ));
    }
    let status = std::process::Command::new("icacls")
        .arg(path)
        .arg("/inheritance:r")
        .arg("/grant:r")
        .arg(format!("{user}:(R,W)"))
        .status()?;
    if !status.success() {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("icacls failed to restrict {}", path.display()),
        ));
    }
    Ok(())
}

/// Write `bytes` to `path` with owner-only permissions from creation, then rename into place.
pub fn write_owner_only_file(path: &Path, bytes: &[u8]) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let tmp = {
        let mut name = path
            .file_name()
            .map(|n| n.to_os_string())
            .unwrap_or_else(|| std::ffi::OsString::from("oflo-secret"));
        name.push(format!(".tmp.{}", std::process::id()));
        match path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.join(name),
            _ => PathBuf::from(name),
        }
    };

    let write_res = (|| -> io::Result<()> {
        let mut opts = OpenOptions::new();
        opts.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts.open(&tmp)?;
        f.write_all(bytes)?;
        f.sync_data()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    if let Err(err) = restrict_owner_only_file(&tmp) {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    #[cfg(windows)]
    if path.exists() {
        fs::remove_file(path)?;
    }
    if let Err(err) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    if let Err(err) = restrict_owner_only_file(path) {
        let _ = fs::remove_file(path);
        return Err(err);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sensitive_paths_cover_credentials_os_and_traversal() {
        assert!(is_sensitive_write_path(
            r"C:\Users\dev\.ssh\authorized_keys"
        ));
        assert!(is_sensitive_write_path(
            r"C:\Windows\System32\drivers\etc\hosts"
        ));
        assert!(is_sensitive_write_path(
            r"C:\workspace\..\Windows\System32\hosts"
        ));
        assert!(is_sensitive_write_path(r"src\..\.git\hooks\pre-commit"));
        assert!(is_sensitive_write_path("/tmp/safe/../../etc/passwd"));
        assert!(is_sensitive_write_path(r"C:\Users\dev\proj\..\.ssh\id_rsa"));
        assert!(!is_sensitive_write_path(r"C:\workspace\src\lib.rs"));
        assert!(!is_sensitive_write_path("src/util.rs"));
    }

    #[test]
    fn owner_only_write_sets_mode_0600() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cluster.env");
        write_owner_only_file(&path, b"OFLO_CLUSTER_TOKEN=0123456789abcdef\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            "OFLO_CLUSTER_TOKEN=0123456789abcdef\n"
        );
    }
}
