//! Tail the server log (RustingStrata or llama.cpp). Keep partial writes until the next poll.

use crate::stats::{Recent, Stats};
use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::os::unix::fs::MetadataExt;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub const MAX_LINES: usize = 1_000;
const MAX_RECENT: usize = 64;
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
        if let Some(llama) = parse_llama_progress(line) {
            return Some(llama);
        }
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

fn parse_llama_progress(line: &str) -> Option<Progress> {
    if line.contains("listening on ")
        || line.contains("cleaning up before exit")
        || line.contains("cancel task")
        || line.contains("slot launch_slot_:")
        || line.contains("stop processing:")
        || line.contains("prompt eval time =")
        || line.contains("eval time =")
        || line.contains("total time =")
    {
        return Some(Progress::None);
    }
    if line.contains("prompt processing,")
        && let Some((_, tail)) = line.rsplit_once('/')
        && let Some(rate) = tail
            .trim()
            .strip_suffix("tokens per second")
            .and_then(|n| n.trim().parse::<f64>().ok())
            .filter(|n| n.is_finite() && *n >= 0.)
    {
        return Some(Progress::Prefill(rate));
    }
    if line.contains("n_gen =") {
        let rate = parse_after(line, "tg_3s =", "t/s")
            .or_else(|| parse_after(line, "tg =", "t/s"))
            .filter(|n| n.is_finite() && *n >= 0.);
        return Some(rate.map_or(Progress::None, Progress::Decode));
    }
    None
}

fn parse_after(line: &str, key: &str, unit: &str) -> Option<f64> {
    let (_, after) = line.split_once(key)?;
    let (raw, _) = after.split_once(unit)?;
    raw.trim().parse::<f64>().ok()
}

fn parse_slot_task(line: &str) -> Option<(u32, u64)> {
    let (_, after_id) = line.split_once("id")?;
    let (id_part, after_pipe) = after_id.split_once('|')?;
    let slot_id = id_part.trim().parse::<u32>().ok()?;
    let (_, after_task) = after_pipe.split_once("task")?;
    let task_part = after_task.split('|').next().unwrap_or(after_task).trim();
    let task_id = task_part.parse::<u64>().ok()?;
    Some((slot_id, task_id))
}

fn parse_timing_pair(line: &str, prefix: &str) -> Option<(f64, u64)> {
    let (_, after) = line.split_once(prefix)?;
    let (ms_str, rest) = after.split_once("ms /")?;
    let (tok_str, _) = rest.split_once("tokens")?;
    let ms = ms_str.trim().parse::<f64>().ok()?;
    let tokens = tok_str.trim().parse::<u64>().ok()?;
    if ms.is_finite() && ms >= 0. {
        Some((ms, tokens))
    } else {
        None
    }
}

#[derive(Default)]
struct PendingLlama {
    prompt_eval_tokens: u64,
    prefill_ms: f64,
    completion_tokens: u64,
    decode_ms: f64,
}

#[derive(Default)]
struct LlamaHistory {
    pending: HashMap<(u32, u64), PendingLlama>,
    recent: VecDeque<Recent>,
}

impl LlamaHistory {
    fn clear(&mut self) {
        self.pending.clear();
        self.recent.clear();
    }

    fn ingest(&mut self, line: &str, now_unix: u64) {
        if line.contains("listening on http://") || line.contains("server_run_i: model loaded") {
            self.clear();
            return;
        }
        let Some(key) = parse_slot_task(line) else {
            return;
        };
        if let Some((ms, tokens)) = parse_timing_pair(line, "prompt eval time =") {
            let entry = self.pending.entry(key).or_default();
            entry.prefill_ms = ms;
            entry.prompt_eval_tokens = tokens;
        } else if let Some((ms, tokens)) = parse_timing_pair(line, "eval time =") {
            let entry = self.pending.entry(key).or_default();
            entry.decode_ms = ms;
            entry.completion_tokens = tokens;
        } else if let Some((_, after)) = line.split_once("stop processing: n_tokens =")
            && let Some(entry) = self.pending.remove(&key)
            && (entry.completion_tokens > 0 || entry.prompt_eval_tokens > 0)
        {
            let total_tokens = after
                .split(',')
                .next()
                .and_then(|s| s.trim().parse::<u64>().ok())
                .unwrap_or(0);
            let truncated = after.contains("truncated = 1");
            // llama.cpp reports `prompt eval time` for uncached tokens only, while
            // `n_tokens` is total sequence length at stop (prompt + generated - 1).
            let prompt_total = total_tokens
                .saturating_sub(entry.completion_tokens.saturating_sub(1))
                .max(entry.prompt_eval_tokens);
            let cached = prompt_total.saturating_sub(entry.prompt_eval_tokens);
            self.recent.push_back(Recent {
                at: now_unix,
                prompt_tokens: prompt_total,
                cached_tokens: cached,
                completion_tokens: entry.completion_tokens,
                prefill_ms: entry.prefill_ms,
                decode_ms: entry.decode_ms,
                finish: if truncated { "length" } else { "stop" }.into(),
            });
            while self.recent.len() > MAX_RECENT {
                self.recent.pop_front();
            }
        }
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
    llama: LlamaHistory,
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
        let modified = meta.modified().unwrap_or_else(|_| SystemTime::now());
        let now_unix = modified
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        for line in &lines {
            self.llama.ingest(line, now_unix);
        }
        if let Some(event) = lines.iter().rev().find_map(|s| Progress::parse(s)) {
            self.progress = Some((modified, event));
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

    pub fn llama_recent(&self) -> Vec<Recent> {
        self.llama.recent.iter().cloned().collect()
    }

    pub fn apply_llama_stats(&self, st: &mut Stats) {
        if st.backend != "llama.cpp" || st.loading {
            return;
        }
        let recent = self.llama_recent();
        if recent.is_empty() {
            return;
        }
        if st.requests == 0 {
            st.requests = recent.len() as u64;
        }
        if st.prompt_tokens == 0 {
            st.prompt_tokens = recent.iter().map(|r| r.prompt_tokens).sum();
            st.cached_tokens = recent.iter().map(|r| r.cached_tokens).sum();
        }
        if st.completion_tokens == 0 {
            st.completion_tokens = recent.iter().map(|r| r.completion_tokens).sum();
        }
        st.recent = recent;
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
    fn parses_llama_server_progress_and_recent_requests() {
        assert_eq!(
            Progress::parse(
                "0.18.981.110 I slot print_timing: id  0 | task 9 | prompt processing, n_tokens =   1536, progress = 0.12, t =   3.34 s / 460.24 tokens per second"
            ),
            Some(Progress::Prefill(460.24))
        );
        assert_eq!(
            Progress::parse(
                "1.10.250.834 I slot print_timing: id  0 | task 140 | n_gen =    100, tg =  22.83 t/s, tg_3s =  23.06 t/s"
            ),
            Some(Progress::Decode(23.06))
        );
        assert_eq!(
            Progress::parse(
                "1.52.032.188 I slot print_timing: id  0 | task 140 | prompt eval time =     272.35 ms /    13 tokens (   20.95 ms per token,    47.73 tokens per second)"
            ),
            Some(Progress::None)
        );
        assert_eq!(
            Progress::parse(
                "1.52.032.864 I slot      release: id  0 | task 140 | stop processing: n_tokens = 14113, truncated = 0"
            ),
            Some(Progress::None)
        );

        let mut h = LlamaHistory::default();
        h.ingest(
            "0.04.551.018 I srv  server_on_li: listening on http://localhost:8080",
            100,
        );
        h.ingest(
            "0.15.326.708 I slot print_timing: id  0 | task 7 | prompt eval time =    1862.11 ms /   583 tokens (    3.19 ms per token,   313.09 tokens per second)",
            101,
        );
        h.ingest(
            "0.15.326.712 I slot print_timing: id  0 | task 7 |        eval time =    1959.46 ms /    50 tokens (   39.99 ms per token,    25.01 tokens per second)",
            101,
        );
        h.ingest(
            "0.15.326.792 I slot      release: id  0 | task 7 | stop processing: n_tokens = 632, truncated = 0",
            101,
        );
        h.ingest(
            "1.52.032.188 I slot print_timing: id  0 | task 140 | prompt eval time =     272.35 ms /    13 tokens (   20.95 ms per token,    47.73 tokens per second)",
            120,
        );
        h.ingest(
            "1.52.032.192 I slot print_timing: id  0 | task 140 |        eval time =   46117.98 ms /   832 tokens (   55.50 ms per token,    18.02 tokens per second)",
            120,
        );
        h.ingest(
            "1.52.032.864 I slot      release: id  0 | task 140 | stop processing: n_tokens = 14113, truncated = 0",
            120,
        );
        assert_eq!(h.recent.len(), 2);
        assert_eq!(h.recent[0].prompt_tokens, 583);
        assert_eq!(h.recent[0].cached_tokens, 0);
        assert_eq!(h.recent[0].completion_tokens, 50);
        assert!((h.recent[0].prefill_tok_s() - 313.09).abs() < 0.05);
        assert_eq!(h.recent[1].prompt_tokens, 13282);
        assert_eq!(h.recent[1].cached_tokens, 13269);
        assert_eq!(h.recent[1].completion_tokens, 832);
        assert!((h.recent[1].prefill_tok_s() - 47.73).abs() < 0.05);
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
