//! RustingStrata's stats endpoint and completed-request rates.

use serde::{Deserialize, Deserializer};
use std::time::Duration;

// The server sends explicit nulls before a model is loaded and on CPU.
fn nullable<'de, T: Deserialize<'de> + Default, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<T, D::Error> {
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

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
    /// Generated tokens per second for this request.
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
    #[serde(default, deserialize_with = "nullable")]
    pub model: String,
    #[serde(default)]
    pub ctx: u64,
    #[serde(default)]
    pub device: String,
    /// routed experts that were found on the GPU
    #[serde(default, deserialize_with = "nullable")]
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
    #[serde(default, deserialize_with = "nullable")]
    pub vram: (u64, u64),
    #[serde(default)]
    pub recent: Vec<Recent>,
    #[serde(default)]
    pub system: System,
}

impl Stats {
    /// True once the server has finished loading a model and can serve requests.
    pub fn is_ready(&self) -> bool {
        !self.loading && !self.unloaded && !self.model.is_empty()
    }

    /// Prefer longer completions to reduce the effect of per-request overhead.
    pub fn decode_rate(&self) -> f64 {
        for floor in [128, 32, 0] {
            let rate = weighted_rate(
                self.recent
                    .iter()
                    .filter(|r| r.completion_tokens >= floor)
                    .map(|r| (r.completion_tokens, r.decode_ms)),
            );
            if rate > 0.0 {
                return rate;
            }
        }
        0.0
    }

    /// Only uncached prompt tokens require prefill.
    pub fn prefill_rate(&self) -> f64 {
        weighted_rate(self.recent.iter().map(|r| {
            (
                r.prompt_tokens.saturating_sub(r.cached_tokens),
                r.prefill_ms,
            )
        }))
    }
}

fn weighted_rate(samples: impl Iterator<Item = (u64, f64)>) -> f64 {
    let (tokens, ms) = samples
        .filter(|&(tokens, ms)| tokens > 0 && ms > 0.0)
        .fold((0., 0.), |(tokens, ms), (n, t)| (tokens + n as f64, ms + t));
    if ms > 0. { tokens * 1000. / ms } else { 0. }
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

/// Read the server's own state.
///
/// The call is blocking: it is made from a thread of its own, so the window
/// never waits for the server to answer.
pub fn fetch(addr: &str) -> Option<Stats> {
    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(3))
        .build()
        .ok()?;
    fetch_with(&client, addr)
}

/// Read the server's own state with a client of our own.
///
/// Tries RustingStrata's `/api/stats` first, then falls back to `llama-server`'s
/// `/health`, `/props`, and `/slots` endpoints.
pub fn fetch_with(client: &reqwest::blocking::Client, addr: &str) -> Option<Stats> {
    let url = format!("http://{addr}/api/stats");
    if let Ok(resp) = client.get(&url).send()
        && resp.status().is_success()
        && let Ok(stats) = resp.json::<Stats>()
    {
        return Some(stats);
    }
    fetch_llama_server(client, addr)
}

fn fetch_llama_server(client: &reqwest::blocking::Client, addr: &str) -> Option<Stats> {
    let health = client.get(format!("http://{addr}/health")).send().ok()?;
    let code = health.status().as_u16();
    if code == 503 {
        return Some(Stats {
            backend: "llama.cpp".into(),
            loading: true,
            ..Stats::default()
        });
    }
    if code != 200 {
        return None;
    }

    let mut model = String::new();
    let mut ctx = 0u64;
    if let Ok(resp) = client.get(format!("http://{addr}/props")).send()
        && resp.status().is_success()
        && let Ok(json) = resp.json::<serde_json::Value>()
    {
        model = json
            .get("model_alias")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| {
                json.get("model_path")
                    .and_then(|v| v.as_str())
                    .map(|p| crate::models::name_of(std::path::Path::new(p)))
            })
            .unwrap_or_default();
        ctx = json
            .get("default_generation_settings")
            .and_then(|v| v.get("n_ctx"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
    }

    let mut busy = false;
    let mut slots = 0u64;
    if let Ok(resp) = client.get(format!("http://{addr}/slots")).send()
        && resp.status().is_success()
        && let Ok(arr) = resp.json::<Vec<serde_json::Value>>()
    {
        slots = arr.len() as u64;
        busy = arr.iter().any(|s| {
            s.get("is_processing")
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
        });
        if ctx == 0 {
            ctx = arr
                .first()
                .and_then(|s| s.get("n_ctx"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
        }
    }

    Some(Stats {
        backend: "llama.cpp".into(),
        busy,
        loading: false,
        unloaded: false,
        model,
        ctx,
        slots,
        ..Stats::default()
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_the_no_model_response_and_parallel_busy_counts() {
        let s: Stats = serde_json::from_str(
            r#"{"model":null,"experts":null,"vram":null,"busy":0,"loading":false}"#,
        )
        .unwrap();
        assert!(!s.busy);
        assert!(s.model.is_empty());
        assert!(serde_json::from_str::<Stats>(r#"{"busy":2}"#).unwrap().busy);
    }

    #[test]
    fn is_ready_requires_loaded_model() {
        let ready = Stats {
            model: "Qwen4".into(),
            loading: false,
            unloaded: false,
            ..Stats::default()
        };
        assert!(ready.is_ready());
        assert!(
            !(Stats {
                loading: true,
                ..ready.clone()
            })
            .is_ready()
        );
        assert!(
            !(Stats {
                unloaded: true,
                ..ready.clone()
            })
            .is_ready()
        );
        assert!(
            !(Stats {
                model: String::new(),
                ..ready
            })
            .is_ready()
        );
    }

    #[test]
    fn rates_exclude_cached_tokens_and_records_without_timings() {
        let stats = Stats {
            recent: vec![
                Recent {
                    prompt_tokens: 1000,
                    cached_tokens: 800,
                    prefill_ms: 500.,
                    completion_tokens: 60,
                    decode_ms: 2000.,
                    ..Recent::default()
                },
                Recent {
                    prompt_tokens: 900,
                    completion_tokens: 500,
                    ..Recent::default()
                },
                Recent {
                    prompt_tokens: 100,
                    cached_tokens: 110,
                    prefill_ms: 40.,
                    ..Recent::default()
                },
            ],
            ..Stats::default()
        };
        assert_eq!(stats.prefill_rate(), 400.);
        assert_eq!(stats.decode_rate(), 30.);
    }
}
