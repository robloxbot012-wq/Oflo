use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

#[derive(Debug, Default)]
pub struct FileTailState {
    pub offset: u64,
    pub partial: String,
}

#[derive(Debug, Default)]
pub struct IncrementalTailer {
    files: rustc_hash::FxHashMap<PathBuf, FileTailState>,
}

impl IncrementalTailer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Reads only newly appended complete lines since the previous call.
    /// Returns `(new_lines, was_reset)` where `was_reset` is true if the file was
    /// truncated/rotated or read for the first time.
    pub fn read_new_lines(&mut self, path: &Path, max_initial_tail_bytes: u64) -> (Vec<String>, bool) {
        let meta = match std::fs::metadata(path) {
            Ok(m) => m,
            Err(_) => return (Vec::new(), false),
        };
        let len = meta.len();
        let entry = self.files.entry(path.to_path_buf()).or_default();
        let mut was_reset = false;

        if len < entry.offset {
            entry.offset = 0;
            entry.partial.clear();
            was_reset = true;
        } else if entry.offset == 0 && len > 0 {
            was_reset = true;
            if max_initial_tail_bytes > 0 && len > max_initial_tail_bytes {
                entry.offset = len - max_initial_tail_bytes;
            }
        }

        if len == entry.offset {
            return (Vec::new(), false);
        }

        let mut file = match File::open(path) {
            Ok(f) => f,
            Err(_) => return (Vec::new(), false),
        };

        let skipped_head = entry.offset > 0 && was_reset;
        if file.seek(SeekFrom::Start(entry.offset)).is_err() {
            return (Vec::new(), false);
        }

        let to_read = (len - entry.offset).min(16 * 1024 * 1024) as usize;
        let mut buf = vec![0u8; to_read];
        let n = match file.read(&mut buf) {
            Ok(n) => n,
            Err(_) => return (Vec::new(), false),
        };
        buf.truncate(n);
        entry.offset += n as u64;

        let chunk = String::from_utf8_lossy(&buf);
        let mut combined = String::with_capacity(entry.partial.len() + chunk.len());
        combined.push_str(&entry.partial);
        combined.push_str(&chunk);
        entry.partial.clear();

        let mut lines = Vec::new();
        let mut start = 0usize;
        if skipped_head {
            if let Some(first_nl) = combined.find('\n') {
                start = first_nl + 1;
            } else {
                entry.partial = combined;
                return (Vec::new(), true);
            }
        }

        while let Some(rel_nl) = combined[start..].find('\n') {
            let end = start + rel_nl;
            let line = combined[start..end].trim_end_matches('\r');
            if !line.trim().is_empty() {
                lines.push(line.to_string());
            }
            start = end + 1;
        }

        if start < combined.len() {
            entry.partial.push_str(&combined[start..]);
        }

        (lines, was_reset)
    }
}
