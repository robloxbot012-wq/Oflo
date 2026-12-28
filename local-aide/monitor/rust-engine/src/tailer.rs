use rustc_hash::{FxHashMap, FxHashSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

const MAX_READ_CHUNK_BYTES: u64 = 16 * 1024 * 1024;
const MAX_PARTIAL_BYTES: usize = 2 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FileIdentity {
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
    #[cfg(not(unix))]
    created: std::time::SystemTime,
}

fn file_identity(meta: &std::fs::Metadata) -> Option<FileIdentity> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        Some(FileIdentity {
            dev: meta.dev(),
            ino: meta.ino(),
        })
    }
    #[cfg(not(unix))]
    {
        meta.created().ok().map(|created| FileIdentity { created })
    }
}

#[derive(Debug, Default)]
pub struct FileTailState {
    pub offset: u64,
    pub partial: Vec<u8>,
    discard_until_nl: bool,
    past_file_start: bool,
    file_id: Option<FileIdentity>,
}

#[derive(Debug, Default)]
pub struct IncrementalTailer {
    files: FxHashMap<PathBuf, FileTailState>,
}

impl IncrementalTailer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn retain_paths(&mut self, keep: &FxHashSet<PathBuf>) {
        self.files.retain(|p, _| keep.contains(p));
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
        let identity = file_identity(&meta);

        let entry = self.files.entry(path.to_path_buf()).or_default();
        let replaced = match (entry.file_id, identity) {
            (Some(prev), Some(cur)) => prev != cur,
            _ => false,
        };

        let mut was_reset = false;
        let mut read_start = entry.offset;

        if replaced || len < entry.offset || (entry.offset == 0 && len > 0) {
            was_reset = true;
            read_start = if max_initial_tail_bytes > 0 && len > max_initial_tail_bytes {
                len - max_initial_tail_bytes
            } else {
                0
            };
        }

        if len == read_start {
            if was_reset {
                entry.offset = 0;
                entry.partial.clear();
                entry.discard_until_nl = false;
                entry.past_file_start = false;
                entry.file_id = identity;
            } else if entry.file_id.is_none() {
                entry.file_id = identity;
            }
            return (Vec::new(), was_reset);
        }

        let mut file = match File::open(path) {
            Ok(f) => f,
            Err(_) => return (Vec::new(), false),
        };

        if file.seek(SeekFrom::Start(read_start)).is_err() {
            return (Vec::new(), false);
        }

        let to_read = (len - read_start).min(MAX_READ_CHUNK_BYTES) as usize;
        let mut buf = vec![0u8; to_read];
        let n = match file.read(&mut buf) {
            Ok(n) => n,
            Err(_) => return (Vec::new(), false),
        };
        if n == 0 {
            return (Vec::new(), false);
        }

        let skipped_head = read_start > 0 && was_reset;
        if was_reset {
            entry.partial.clear();
            entry.discard_until_nl = skipped_head;
            entry.past_file_start = skipped_head;
            entry.file_id = identity;
        } else if entry.file_id.is_none() {
            entry.file_id = identity;
        }
        entry.offset = read_start + n as u64;

        let slice = &buf[..n];
        let mut pos = 0usize;
        if entry.discard_until_nl {
            if let Some(rel_nl) = slice.iter().position(|&b| b == b'\n') {
                entry.discard_until_nl = false;
                pos = rel_nl + 1;
            } else {
                return (Vec::new(), was_reset);
            }
        }

        let mut lines = Vec::new();
        while pos < slice.len() {
            if let Some(rel_nl) = slice[pos..].iter().position(|&b| b == b'\n') {
                let seg = &slice[pos..pos + rel_nl];
                pos += rel_nl + 1;

                if entry.partial.is_empty() {
                    if seg.len() > MAX_PARTIAL_BYTES {
                        entry.past_file_start = true;
                        continue;
                    }
                    push_line_bytes(seg, &mut entry.past_file_start, &mut lines);
                } else {
                    if entry.partial.len().saturating_add(seg.len()) > MAX_PARTIAL_BYTES {
                        entry.partial.clear();
                        entry.partial.shrink_to(0);
                        entry.past_file_start = true;
                        continue;
                    }
                    entry.partial.extend_from_slice(seg);
                    push_line_bytes(&entry.partial, &mut entry.past_file_start, &mut lines);
                    entry.partial.clear();
                }
            } else {
                let rem = &slice[pos..];
                if entry.partial.len().saturating_add(rem.len()) > MAX_PARTIAL_BYTES {
                    entry.partial.clear();
                    entry.partial.shrink_to(0);
                    entry.discard_until_nl = true;
                    entry.past_file_start = true;
                } else {
                    entry.partial.extend_from_slice(rem);
                }
                break;
            }
        }

        (lines, was_reset)
    }
}

fn push_line_bytes(mut raw: &[u8], past_file_start: &mut bool, lines: &mut Vec<String>) {
    while raw.last() == Some(&b'\r') {
        raw = &raw[..raw.len() - 1];
    }
    if !*past_file_start {
        *past_file_start = true;
        if let Some(rest) = raw.strip_prefix(&[0xEF, 0xBB, 0xBF]) {
            raw = rest;
        }
    }
    if raw.is_empty() || raw.iter().all(|b| b.is_ascii_whitespace()) {
        return;
    }
    let decoded = String::from_utf8_lossy(raw);
    if !decoded.trim().is_empty() {
        lines.push(decoded.into_owned());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_file(name: &str) -> PathBuf {
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "jstack_tailer_test_{}_{}",
            std::process::id(),
            seq
        ));
        let _ = std::fs::create_dir_all(&dir);
        dir.join(name)
    }

    #[test]
    fn splits_multibyte_utf8_across_reads_and_strips_bom_and_crlf() {
        let path = temp_file("utf8_bom.jsonl");
        let mut f = File::create(&path).unwrap();
        // UTF-8 BOM + start of 4-byte emoji '🚀' (F0 9F 9A 80) split across two writes
        f.write_all(&[0xEF, 0xBB, 0xBF]).unwrap();
        f.write_all(b"{\"msg\":\"hi ").unwrap();
        f.write_all(&[0xF0, 0x9F]).unwrap();
        f.flush().unwrap();

        let mut tailer = IncrementalTailer::new();
        let (lines1, reset1) = tailer.read_new_lines(&path, 0);
        assert!(reset1);
        assert!(lines1.is_empty());

        f.write_all(&[0x9A, 0x80]).unwrap();
        f.write_all(b"\"}\r\n{\"n\":2}\n").unwrap();
        f.flush().unwrap();

        let (lines2, reset2) = tailer.read_new_lines(&path, 0);
        assert!(!reset2);
        assert_eq!(lines2, vec!["{\"msg\":\"hi 🚀\"}", "{\"n\":2}"]);

        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn truncation_to_zero_signals_was_reset_once() {
        let path = temp_file("trunc.jsonl");
        std::fs::write(&path, b"{\"a\":1}\n").unwrap();

        let mut tailer = IncrementalTailer::new();
        let (lines1, reset1) = tailer.read_new_lines(&path, 0);
        assert!(reset1);
        assert_eq!(lines1.len(), 1);

        // Truncate to 0 bytes
        File::create(&path).unwrap();
        let (lines2, reset2) = tailer.read_new_lines(&path, 0);
        assert!(reset2, "truncation to zero must not swallow was_reset");
        assert!(lines2.is_empty());

        // Subsequent poll on still-empty file must NOT reset again
        let (lines3, reset3) = tailer.read_new_lines(&path, 0);
        assert!(!reset3);
        assert!(lines3.is_empty());

        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn skipped_head_without_newline_discards_until_newline() {
        let path = temp_file("skipped_head.jsonl");
        let mut payload = vec![b'x'; 200];
        std::fs::write(&path, &payload).unwrap();

        let mut tailer = IncrementalTailer::new();
        let (lines1, reset1) = tailer.read_new_lines(&path, 64);
        assert!(reset1);
        assert!(lines1.is_empty());
        assert!(tailer.files.get(&path).unwrap().partial.is_empty());

        // Append more bytes without newline, then newline + real line
        payload.extend_from_slice(b"yyyy\n{\"ok\":true}\n");
        std::fs::write(&path, &payload).unwrap();
        let (lines2, reset2) = tailer.read_new_lines(&path, 64);
        assert!(!reset2);
        assert_eq!(lines2, vec!["{\"ok\":true}"]);

        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn oversized_partial_line_discards_cleanly_without_oom() {
        let path = temp_file("oversized.jsonl");
        let mut f = File::create(&path).unwrap();
        let big = vec![b'A'; MAX_PARTIAL_BYTES + 128];
        f.write_all(&big).unwrap();
        f.flush().unwrap();

        let mut tailer = IncrementalTailer::new();
        let (lines1, reset1) = tailer.read_new_lines(&path, 0);
        assert!(reset1);
        assert!(lines1.is_empty());
        assert!(tailer.files.get(&path).unwrap().partial.is_empty());
        assert!(tailer.files.get(&path).unwrap().discard_until_nl);

        f.write_all(b"still_garbage\n{\"recovered\":1}\n").unwrap();
        f.flush().unwrap();

        let (lines2, reset2) = tailer.read_new_lines(&path, 0);
        assert!(!reset2);
        assert_eq!(lines2, vec!["{\"recovered\":1}"]);

        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn retain_paths_evicts_untracked_files() {
        let p1 = temp_file("keep.jsonl");
        let p2 = temp_file("drop.jsonl");
        std::fs::write(&p1, b"a\n").unwrap();
        std::fs::write(&p2, b"b\n").unwrap();

        let mut tailer = IncrementalTailer::new();
        tailer.read_new_lines(&p1, 0);
        tailer.read_new_lines(&p2, 0);
        assert_eq!(tailer.files.len(), 2);

        let mut keep = FxHashSet::default();
        keep.insert(p1.clone());
        tailer.retain_paths(&keep);
        assert_eq!(tailer.files.len(), 1);
        assert!(tailer.files.contains_key(&p1));

        let _ = std::fs::remove_dir_all(p1.parent().unwrap());
        let _ = std::fs::remove_dir_all(p2.parent().unwrap());
    }
}
