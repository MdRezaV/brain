//! What the running server says about itself.
//!
//! RustingStrata keeps a small JSON view of its own state on /api/stats:
//! the model, the context, the VRAM it holds, how the experts were split
//! between the card and the CPU, and the last requests it answered. That is
//! the interesting part of watching a local model, so the dashboard reads it.

use serde::{Deserialize, Deserializer};

/// The server writes some flags as 0 and 1 rather than true and false,
/// so they are read either way.
fn de_bool<'de, D>(deserializer: D) -> Result<bool, D::Error>
where
    D: Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Boolish {
        Bool(bool),
        Num(i64),
    }
    match Boolish::deserialize(deserializer)? {
        Boolish::Bool(b) => Ok(b),
        Boolish::Num(n) => Ok(n != 0),
    }
}

/// A request the server answered.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct Recent {
    /// when it was answered (unix seconds)
    #[serde(default)]
    pub at: u64,
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub cached_tokens: u64,
    #[serde(default)]
    pub completion_tokens: u64,
    /// how long the prompt took
    #[serde(default)]
    pub prefill_ms: f64,
    /// how long the answer took
    #[serde(default)]
    pub decode_ms: f64,
    #[serde(default)]
    pub finish: String,
}

impl Recent {
    /// The decode speed of this request, in tokens per second.
    ///
    /// This one carries the fixed cost of the request in it - the prompt,
    /// the first token, the bookkeeping - so a short answer reads slow
    /// even when the server is quick. Use `Stats::decode_rate` for the
    /// speed of the server.
    pub fn decode_tok_s(&self) -> f64 {
        if self.decode_ms <= 0.0 {
            return 0.0;
        }
        self.completion_tokens as f64 / (self.decode_ms / 1000.0)
    }

    /// The prefill speed of this request, in tokens per second.
    pub fn prefill_tok_s(&self) -> f64 {
        if self.prefill_ms <= 0.0 {
            return 0.0;
        }
        let fresh = self.prompt_tokens.saturating_sub(self.cached_tokens);
        fresh as f64 / (self.prefill_ms / 1000.0)
    }
}

/// The state of the server, as /api/stats reports it.
///
/// A few of the fields are carried along but not shown: the window reads the
/// machine's own numbers with `free` and `nvidia-smi` as well.
#[allow(dead_code)]
#[derive(Debug, Clone, Default, Deserialize)]
pub struct Stats {
    #[serde(default)]
    pub backend: String,
    /// a reply is being generated right now
    #[serde(default, deserialize_with = "de_bool")]
    pub busy: bool,
    #[serde(default, deserialize_with = "de_bool")]
    pub loading: bool,
    #[serde(default, deserialize_with = "de_bool")]
    pub unloaded: bool,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub ctx: u64,
    #[serde(default)]
    pub device: String,
    /// routed experts that were found on the GPU
    #[serde(default)]
    pub experts: (u64, u64),
    /// the tokens of the reply being generated right now
    #[serde(default)]
    pub live_tokens: u64,
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub completion_tokens: u64,
    #[serde(default)]
    pub cached_tokens: u64,
    #[serde(default)]
    pub requests: u64,
    #[serde(default)]
    pub slots: u64,
    #[serde(default)]
    pub uptime_s: u64,
    /// the VRAM the server holds, and the total the card has
    #[serde(default)]
    pub vram: (u64, u64),
    #[serde(default)]
    pub recent: Vec<Recent>,
    #[serde(default)]
    pub system: System,
}

impl Stats {
    /// The speed the server is really doing, in tokens per second.
    ///
    /// The rate of a single answer carries the fixed cost of a request in
    /// it - the prompt, the first token, the bookkeeping - so a short
    /// answer reads slow even when the server is quick. The longer
    /// answers are the ones that hide that cost, so they are measured
    /// first and the short ones are only used when there is nothing else.
    ///
    /// This is the number to compare with a measured one.
    pub fn decode_rate(&self) -> f64 {
        for floor in [128, 32, 0] {
            let measured: Vec<&Recent> = self
                .recent
                .iter()
                .filter(|r| r.completion_tokens >= floor)
                .collect();
            if measured.is_empty() {
                continue;
            }
            let tokens: f64 = measured.iter().map(|r| r.completion_tokens as f64).sum();
            let seconds: f64 = measured.iter().map(|r| r.decode_ms / 1000.0).sum();
            if seconds > 0.0 {
                return tokens / seconds;
            }
        }
        0.0
    }

    /// The speed of the prompts, the same way.
    pub fn prefill_rate(&self) -> f64 {
        let tokens: f64 = self
            .recent
            .iter()
            .map(|r| r.prompt_tokens.saturating_sub(r.cached_tokens) as f64)
            .sum();
        let seconds: f64 = self
            .recent
            .iter()
            .map(|r| r.prefill_ms / 1000.0)
            .sum();
        if seconds > 0.0 { tokens / seconds } else { 0.0 }
    }
}

/// What the server sees of the machine.
///
/// The window reads the machine's own numbers with `free` as well, so a few
/// of these are carried along but not shown.
#[allow(dead_code)]
#[derive(Debug, Clone, Default, Deserialize)]
pub struct System {
    #[serde(default)]
    pub cpu_pct: f64,
    #[serde(default)]
    pub ram_used: u64,
    #[serde(default)]
    pub ram_total: u64,
    /// the memory this process holds
    #[serde(default)]
    pub rss: u64,
    #[serde(default)]
    pub threads: u64,
}

/// The model list: the id the server answers to and its context sizes.
#[allow(dead_code)]
#[derive(Debug, Clone, Default, Deserialize)]
pub struct ModelMeta {
    pub id: String,
    pub n_ctx: Option<u32>,
    pub n_ctx_train: Option<u64>,
    /// the efforts this server accepts
    pub reasoning_effort: Vec<String>,
}

/// Read the server's own state.
///
/// The call is blocking: it is made from a thread of its own, so the window
/// never waits for the server to answer.
pub fn fetch(addr: &str) -> Option<Stats> {
    let client = reqwest::blocking::Client::new();
    fetch_with(&client, addr)
}

/// Read the server's own state with a client of our own.
pub fn fetch_with(client: &reqwest::blocking::Client, addr: &str) -> Option<Stats> {
    let url = format!("http://{addr}/api/stats");
    let resp = client.get(&url).send().ok()?;
    let stats: Stats = resp.json().ok()?;
    Some(stats)
}

/// Read the model list with a client of our own.
pub fn model_meta_with(client: &reqwest::blocking::Client, addr: &str) -> Option<ModelMeta> {
    let url = format!("http://{addr}/v1/models");
    let resp = client.get(&url).send().ok()?;
    let json: serde_json::Value = resp.json().ok()?;
    let model = json.get("data")?.get(0)?;
    let meta = model.get("meta");
    let efforts = meta
        .and_then(|m| m.get("reasoning_effort"))
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();
    Some(ModelMeta {
        id: model
            .get("id")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string(),
        n_ctx: meta
            .and_then(|m| m.get("n_ctx"))
            .and_then(|v| v.as_u64())
            .map(|v| v as u32),
        n_ctx_train: meta
            .and_then(|m| m.get("n_ctx_train"))
            .and_then(|v| v.as_u64()),
        reasoning_effort: efforts,
    })
}

/// Turn a number of seconds into "2d 4h" or "12m 30s".
pub fn uptime(seconds: u64) -> String {
    let d = seconds / 86400;
    let h = (seconds % 86400) / 3600;
    let m = (seconds % 3600) / 60;
    let s = seconds % 60;
    if d > 0 {
        format!("{d}d {h}h")
    } else if h > 0 {
        format!("{h}h {m}m")
    } else if m > 0 {
        format!("{m}m {s}s")
    } else {
        format!("{s}s")
    }
}

/// The offset of the local time zone from UTC, in seconds.
fn local_offset() -> i64 {
    use std::sync::OnceLock;
    static OFFSET: OnceLock<i64> = OnceLock::new();
    *OFFSET.get_or_init(|| {
        let out = std::process::Command::new("date")
            .arg("+%z")
            .output()
            .ok()
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .unwrap_or_default();
        // "+0200" or "-0500"
        let sign = if out.starts_with('-') { -1 } else { 1 };
        let digits: String = out.chars().filter(|c| c.is_ascii_digit()).collect();
        if digits.len() != 4 {
            return 0;
        }
        let hours: i64 = digits[0..2].parse().unwrap_or(0);
        let minutes: i64 = digits[2..4].parse().unwrap_or(0);
        sign * (hours * 3600 + minutes * 60)
    })
}

/// A unix timestamp as the local time of day.
pub fn clock(timestamp: u64) -> String {
    let secs = (timestamp as i64 + local_offset()).rem_euclid(86400);
    format!(
        "{:02}:{:02}:{:02}",
        secs / 3600,
        (secs % 3600) / 60,
        secs % 60
    )
}
