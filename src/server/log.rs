//! Tail the timestamped RustingStrata log. Keep partial writes until the next poll.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::os::unix::fs::MetadataExt;
use std::time::{Duration, SystemTime};

pub const MAX_LINES: usize = 1_000;
const MAX_BYTES: u64 = 1024 * 1024;
// Long chunks can take several seconds. Expire an abandoned progress report.
const MAX_AGE: Duration = Duration::from_secs(15);

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Progress {
    Prefill(f64),
    Decode(f64),
    #[default]
    None,
}

impl Progress {
    fn parse(line: &str) -> Option<Self> {
        let line = line.trim();
        let body = line
            .strip_prefix('[')
            .and_then(|s| s.split_once(']'))
            .map_or(line, |(_, rest)| rest.trim_start());
        let (kind, rest) = body.split_once(':').unwrap_or((body, ""));
        let phase = match kind {
            "prefill" => Self::Prefill,
            "decode" => Self::Decode,
            "request" | "done" | "error" | "stopping" | "sampling" => return Some(Self::None),
            _ if body.starts_with("listening on ") => return Some(Self::None),
            _ => return None,
        };
        // A "done:" summary contains both rates. Only progress lines count.
        let rate = rest
            .trim_start()
            .split_once(" tok/s")
            .and_then(|(n, _)| n.parse::<f64>().ok())
            .filter(|n| n.is_finite() && *n >= 0.);
        Some(rate.map_or(Self::None, phase))
    }
}

#[derive(Default)]
pub struct Update {
    pub reset: bool,
    pub lines: Vec<String>,
}

#[derive(Default)]
pub struct Reader {
    inode: Option<u64>,
    offset: u64,
    partial: Vec<u8>,
    progress: Option<(SystemTime, Progress)>,
}

impl Reader {
    pub fn poll(&mut self, path: &str) -> Update {
        self.read(path).unwrap_or_else(|_| {
            let reset = self.inode.is_some();
            *self = Self::default();
            Update {
                reset,
                ..Update::default()
            }
        })
    }

    fn read(&mut self, path: &str) -> io::Result<Update> {
        let mut file = File::open(path)?;
        let meta = file.metadata()?;
        let len = meta.len();
        let reset =
            self.inode != Some(meta.ino()) || len < self.offset || len - self.offset > MAX_BYTES;
        if reset {
            *self = Self {
                inode: Some(meta.ino()),
                offset: len.saturating_sub(MAX_BYTES),
                ..Self::default()
            };
        }
        if len == self.offset {
            return Ok(Update {
                reset,
                ..Update::default()
            });
        }
        file.seek(SeekFrom::Start(self.offset))?;
        let skip_first = reset && self.offset != 0;
        self.offset += file
            .take(len - self.offset)
            .read_to_end(&mut self.partial)? as u64;
        let mut parts = self.partial.split(|&b| b == b'\n');
        let partial = parts.next_back().unwrap_or_default().to_vec();
        if skip_first {
            parts.next();
        }
        let mut lines: Vec<_> = parts
            .rev()
            .take(MAX_LINES)
            .map(|b| {
                String::from_utf8_lossy(b)
                    .trim_end_matches('\r')
                    .to_string()
            })
            .collect();
        lines.reverse();
        self.partial = if partial.len() < MAX_BYTES as usize {
            partial
        } else {
            Vec::new()
        };
        if let Some(event) = lines.iter().rev().find_map(|s| Progress::parse(s)) {
            self.progress = Some((meta.modified()?, event));
        }
        Ok(Update { reset, lines })
    }

    pub fn progress(&self) -> Progress {
        self.progress
            .filter(|(at, _)| at.elapsed().unwrap_or_default() <= MAX_AGE)
            .map_or(Progress::None, |(_, p)| p)
    }

    pub fn clear_progress(&mut self) {
        self.progress = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn only_progress_lines_report_live_rates() {
        assert_eq!(
            Progress::parse("[20:28:37] prefill: 174.8 tok/s, 6144 tok"),
            Some(Progress::Prefill(174.8))
        );
        assert_eq!(
            Progress::parse("[20:28:47] decode: 1.0 tok/s, 2 tok"),
            Some(Progress::Decode(1.0))
        );
        assert_eq!(
            Progress::parse("done: decode 22.5 tok/s, prefill 173.9 tok/s"),
            Some(Progress::None)
        );
        assert_eq!(
            Progress::parse("request: POST /v1/chat/completions"),
            Some(Progress::None)
        );
        assert_eq!(Progress::parse("prefill: NaN tok/s"), Some(Progress::None));
        assert_eq!(Progress::parse("prefill: -1 tok/s"), Some(Progress::None));
        assert_eq!(Progress::parse("GPU memory: prefill 226 MB"), None);
    }

    #[test]
    fn incremental_reads_handle_partial_lines_truncation_and_removal() {
        let path = std::env::temp_dir().join(format!("brain-log-{}", std::process::id()));
        let path = path.to_str().unwrap();
        let mut file = File::create_new(path).unwrap();
        let mut reader = Reader::default();
        write!(file, "request: POST\nprefill: 143.").unwrap();
        assert_eq!(reader.poll(path).lines, ["request: POST"]);
        assert_eq!(reader.progress(), Progress::None);
        writeln!(file, "2 tok/s, 512 tok").unwrap();
        assert_eq!(reader.poll(path).lines, ["prefill: 143.2 tok/s, 512 tok"]);
        assert!(reader.poll(path).lines.is_empty());
        assert_eq!(reader.progress(), Progress::Prefill(143.2));
        reader.progress.as_mut().unwrap().0 -= MAX_AGE + Duration::from_secs(1);
        assert_eq!(reader.progress(), Progress::None);
        std::fs::write(path, "decode: 33.2 tok/s\n").unwrap();
        assert!(reader.poll(path).reset);
        assert_eq!(reader.progress(), Progress::Decode(33.2));
        std::fs::remove_file(path).unwrap();
        assert!(reader.poll(path).reset);
        assert_eq!(reader.progress(), Progress::None);
    }
}
