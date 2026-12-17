//! Configuration and the context-profile table.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// One way to run the server.
///
/// The profiles are the whole point of the tool: the 4 GB card cannot hold
/// a long KV cache and the expert cache at the same time, so every context
/// length is a different trade. The measured speeds are the numbers we got
/// on this machine, so the choice is made with facts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Profile {
    /// the key of the profile, like "Q2-160K"
    pub name: String,
    /// the context length in tokens
    pub ctx: u32,
    /// the KV cache format (q8, q4, q2, turbo4, ...)
    pub kv: String,
    /// the K half, when it is not the same as the whole format
    #[serde(default)]
    pub k: Option<String>,
    /// the V half, when it is not the same as the whole format
    #[serde(default)]
    pub v: Option<String>,
    /// the prefill chunk in tokens
    pub chunk: u32,
    /// the reasoning effort the server uses when a request names none
    #[serde(default)]
    pub effort: String,
    /// the most reply tokens opencode may ask for on this profile.
    ///
    /// None means the number that follows the context. opencode sends
    /// this as max_tokens, so a cap that is too small cuts a tool call in
    /// the middle of its arguments and the call is thrown away.
    #[serde(default)]
    pub output: Option<u32>,
    /// whether the MTP draft head is used (it costs about 135 MB of VRAM
    /// and makes the decode faster)
    ///
    /// Off by default: the card is small, and the head is the first thing
    /// that does not fit.
    #[serde(default)]
    pub mtp: bool,
    /// the model file this profile runs.
    ///
    /// None means the one the config names. A profile made by the tuner
    /// names its own model, so a card can hold one model with one adapter
    /// and another model without it.
    #[serde(default)]
    pub model: Option<String>,
    /// the adapters this profile loads.
    ///
    /// None means the ones the config names. Some([]) means none at all.
    #[serde(default)]
    pub lora: Option<Vec<String>>,
    /// the measured prefill speed, tokens per second
    #[serde(default)]
    pub prefill_tok_s: f64,
    /// the measured decode speed, tokens per second
    #[serde(default)]
    pub decode_tok_s: f64,
    /// how much of the best quality the KV format keeps, in percent
    #[serde(default)]
    pub quality_pct: f64,
    /// false when the kernels of this format do not run on this card, so
    /// the tool says so instead of waiting for a compile that never ends
    #[serde(default = "yes")]
    pub works: bool,
    #[serde(default)]
    pub note: String,
}

impl Default for Profile {
    /// A profile with the settings that work everywhere.
    fn default() -> Self {
        Profile {
            name: String::new(),
            ctx: 16384,
            kv: "q2".into(),
            k: None,
            v: None,
            chunk: 2048,
            effort: "high".into(),
            output: None,
            mtp: false,
            model: None,
            lora: None,
            prefill_tok_s: 0.0,
            decode_tok_s: 0.0,
            quality_pct: 0.0,
            works: true,
            note: String::new(),
        }
    }
}

impl Profile {
    /// The name the user sees: Q2-160K-24tps-90.0%
    ///
    /// A profile the tuner made carries its speed in the name already, so
    /// nothing is added to it.
    pub fn label(&self) -> String {
        format!(
            "{}-{}tps-{:.1}%",
            self.name,
            self.decode_tok_s.round() as i64,
            self.quality_pct
        )
    }

    /// The context part of the name, like "131K" in "Q2-131K".
    pub fn ctx_label(&self) -> String {
        match self.name.split_once('-') {
            Some((_, rest)) => rest.to_string(),
            None => format!("{}K", self.ctx / 1024),
        }
    }

    /// The family of the profile, like "Q2" in "Q2-160K".
    pub fn family(&self) -> String {
        self.name
            .split_once('-')
            .map(|(head, _)| head.to_string())
            .unwrap_or_else(|| self.name.clone())
    }

    /// The flags the server needs for this KV format.
    pub fn kv_flags(&self) -> Vec<String> {
        match (&self.k, &self.v) {
            (Some(k), Some(v)) => vec!["--k".into(), k.clone(), "--v".into(), v.clone()],
            _ => vec!["--kv".into(), self.kv.clone()],
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    /// the folder the base models are in
    pub models_dir: String,
    /// the folder the LoRA adapters are in
    #[serde(default)]
    pub lora_dir: String,
    /// the model file the server is given (the first shard of a split)
    pub model: String,
    pub addr: String,
    pub state_dir: String,
    pub log_file: String,
    /// the profile the server is started with
    pub serve_profile: String,
    /// the most reply tokens opencode may ask for, when a profile does
    /// not name one
    #[serde(default)]
    pub opencode_output: Option<u32>,
    /// load the vision projector, so the server can read a picture
    #[serde(default)]
    pub vision: bool,
    /// the MTP draft head: the part that writes the next tokens ahead
    #[serde(default = "yes")]
    pub mtp: bool,
    /// how many tokens the draft head writes ahead
    #[serde(default = "one_draft")]
    pub mtp_drafts: u32,
    /// the LoRA adapters that are loaded
    #[serde(default)]
    pub lora: Vec<String>,
    /// the adapters that were turned off, so a new file does not bring
    /// them back
    #[serde(default)]
    pub lora_off: Vec<String>,
    /// the strength of the adapters
    #[serde(default = "one_scale")]
    pub lora_scale: f64,
    /// the card the window is drawn on: nvidia, intel or auto
    #[serde(default = "intel_renderer")]
    pub renderer: String,
    pub profiles: Vec<Profile>,
}

/// The serde default for a flag that is on unless it is turned off.
fn yes() -> bool {
    true
}

/// The serde default for the card the window is drawn on.
///
/// The desktop is on the Intel iGPU and the NVIDIA card is kept for the model
/// alone: nothing is drawn on it, so the VRAM that is left is the VRAM the
/// model gets. The window is a part of the desktop, so it is on the Intel card
/// as well.
fn intel_renderer() -> String {
    "intel".to_string()
}

/// The serde default for one draft per step.
fn one_draft() -> u32 {
    1
}

/// The serde default for the strength of an adapter.
fn one_scale() -> f64 {
    1.0
}

/// The strength of an adapter, as the server wants it: "1", "0.5", "1.25".
pub fn scale_text(scale: f64) -> String {
    let text = format!("{scale:.2}");
    let text = text.trim_end_matches('0').trim_end_matches('.').to_string();
    if text.is_empty() {
        "1".to_string()
    } else {
        text
    }
}

/// The output limit that follows the context: a quarter of it, at least 8K
/// and at most 32K, rounded down to a whole KiB.
///
/// opencode sends this as max_tokens, so it is the ceiling on a reply. The
/// reasoning tokens come out of the same budget, so a cap that is too small
/// leaves no room for the arguments of a tool call and the call is cut in the
/// middle.
pub fn default_output(ctx: u32) -> u32 {
    (ctx / 4).clamp(8192, 32768) / 1024 * 1024
}

/// The folder the base models are in.
///
/// The models of this machine live in a folder of their own, with the LoRA
/// adapters next to it. The folder is found rather than written down, so a
/// fresh config works on this machine as it is.
fn default_models_dir() -> String {
    let candidates = ["/mnt/ext/Models/Qwen4-35B-A3B/base", "/mnt/ext/Models"];
    for c in candidates {
        if std::path::Path::new(c).is_dir() {
            return c.to_string();
        }
    }
    candidates[0].to_string()
}

/// The folder the LoRA adapters are in: the one next to the base folder.
fn default_lora_dir(models_dir: &str) -> String {
    if let Some(parent) = std::path::Path::new(models_dir).parent() {
        let candidate = parent.join("LoRA");
        if candidate.is_dir() {
            return candidate.to_string_lossy().to_string();
        }
    }
    "/mnt/ext/Models/Qwen4-35B-A3B/LoRA".to_string()
}

/// The model the server runs: the first base model that is found.
fn default_model(models_dir: &str) -> String {
    let found = crate::models::discover(std::path::Path::new(models_dir));
    found
        .iter()
        .find(|m| m.kind == crate::models::Kind::Base)
        .map(|m| m.path.to_string_lossy().to_string())
        .unwrap_or_default()
}

impl Default for Config {
    fn default() -> Self {
        let models = default_models_dir();
        let lora_dir = default_lora_dir(&models);
        let state = format!("{}/.local/state/rustingstrata", home());
        // no adapter is loaded: the card is small and an adapter takes room
        // that the context needs. A file that is put in the folder is listed
        // in the models tab and loaded when it is asked for.
        let lora: Vec<String> = Vec::new();
        Config {
            models_dir: models.clone(),
            lora_dir,
            model: default_model(&models),
            addr: "127.0.0.1:8080".to_string(),
            state_dir: state.clone(),
            log_file: format!("{state}/serve.log"),
            serve_profile: "Q4-64K".to_string(),
            opencode_output: None,
            vision: true,
            mtp: true,
            mtp_drafts: 1,
            lora,
            lora_off: Vec::new(),
            lora_scale: 1.0,
            renderer: intel_renderer(),
            profiles: vec![
                Profile {
                    name: "Q2-16K".into(),
                    ctx: 16384,
                    kv: "q2".into(),
                    k: None,
                    v: None,
                    chunk: 512,
                    effort: "high".into(),
                    output: None,
                    mtp: true,
                    model: None,
                    lora: None,
                    prefill_tok_s: 382.9,
                    decode_tok_s: 38.2,
                    quality_pct: 97.4,
                    works: true,
                    note: "the smallest context, with the draft head".into(),
                },
                Profile {
                    name: "Q2-16K-0".into(),
                    ctx: 16384,
                    kv: "q2".into(),
                    k: None,
                    v: None,
                    chunk: 512,
                    effort: "high".into(),
                    output: None,
                    mtp: false,
                    model: None,
                    lora: None,
                    prefill_tok_s: 386.1,
                    decode_tok_s: 30.3,
                    quality_pct: 97.4,
                    works: true,
                    note: "without the draft head, so the card has the room".into(),
                },
                Profile {
                    name: "Q2-32K".into(),
                    ctx: 32768,
                    kv: "q2".into(),
                    k: None,
                    v: None,
                    chunk: 512,
                    effort: "high".into(),
                    output: None,
                    mtp: true,
                    model: None,
                    lora: None,
                    prefill_tok_s: 383.0,
                    decode_tok_s: 38.3,
                    quality_pct: 97.4,
                    works: true,
                    note: "with the draft head".into(),
                },
                Profile {
                    name: "Q2-32K-0".into(),
                    ctx: 32768,
                    kv: "q2".into(),
                    k: None,
                    v: None,
                    chunk: 512,
                    effort: "high".into(),
                    output: None,
                    mtp: false,
                    model: None,
                    lora: None,
                    prefill_tok_s: 386.4,
                    decode_tok_s: 30.2,
                    quality_pct: 97.4,
                    works: true,
                    note: "without the draft head, so the card has the room".into(),
                },
                Profile {
                    name: "Q2-48K".into(),
                    ctx: 49152,
                    kv: "q2".into(),
                    k: None,
                    v: None,
                    chunk: 512,
                    effort: "high".into(),
                    output: None,
                    mtp: true,
                    model: None,
                    lora: None,
                    prefill_tok_s: 379.6,
                    decode_tok_s: 38.2,
                    quality_pct: 97.4,
                    works: true,
                    note: "with the draft head".into(),
                },
                Profile {
                    name: "Q2-48K-0".into(),
                    ctx: 49152,
                    kv: "q2".into(),
                    k: None,
                    v: None,
                    chunk: 512,
                    effort: "high".into(),
                    output: None,
                    mtp: false,
                    model: None,
                    lora: None,
                    prefill_tok_s: 386.5,
                    decode_tok_s: 30.0,
                    quality_pct: 97.4,
                    works: true,
                    note: "without the draft head, so the card has the room".into(),
                },
                Profile {
                    name: "Q2-64K".into(),
                    ctx: 65536,
                    kv: "q2".into(),
                    k: None,
                    v: None,
                    chunk: 512,
                    effort: "high".into(),
                    output: None,
                    mtp: true,
                    model: None,
                    lora: None,
                    prefill_tok_s: 380.3,
                    decode_tok_s: 37.6,
                    quality_pct: 97.4,
                    works: true,
                    note: "with the draft head".into(),
                },
                Profile {
                    name: "Q2-64K-0".into(),
                    ctx: 65536,
                    kv: "q2".into(),
                    k: None,
                    v: None,
                    chunk: 512,
                    effort: "high".into(),
                    output: None,
                    mtp: false,
                    model: None,
                    lora: None,
                    prefill_tok_s: 385.3,
                    decode_tok_s: 30.0,
                    quality_pct: 97.4,
                    works: true,
                    note: "without the draft head, so the card has the room".into(),
                },
                Profile {
                    name: "Q2-96K".into(),
                    ctx: 98304,
                    kv: "q2".into(),
                    k: None,
                    v: None,
                    chunk: 512,
                    effort: "high".into(),
                    output: None,
                    mtp: true,
                    model: None,
                    lora: None,
                    prefill_tok_s: 380.2,
                    decode_tok_s: 37.4,
                    quality_pct: 97.4,
                    works: true,
                    note: "with the draft head".into(),
                },
                Profile {
                    name: "Q2-96K-0".into(),
                    ctx: 98304,
                    kv: "q2".into(),
                    k: None,
                    v: None,
                    chunk: 512,
                    effort: "high".into(),
                    output: None,
                    mtp: false,
                    model: None,
                    lora: None,
                    prefill_tok_s: 385.7,
                    decode_tok_s: 29.5,
                    quality_pct: 97.4,
                    works: true,
                    note: "without the draft head, so the card has the room".into(),
                },
                Profile {
                    name: "Q2-128K".into(),
                    ctx: 131072,
                    kv: "q2".into(),
                    k: None,
                    v: None,
                    chunk: 256,
                    effort: "high".into(),
                    output: None,
                    mtp: true,
                    model: None,
                    lora: None,
                    prefill_tok_s: 246.0,
                    decode_tok_s: 37.2,
                    quality_pct: 97.4,
                    works: true,
                    note: "with the draft head".into(),
                },
                Profile {
                    name: "Q2-128K-0".into(),
                    ctx: 131072,
                    kv: "q2".into(),
                    k: None,
                    v: None,
                    chunk: 512,
                    effort: "high".into(),
                    output: None,
                    mtp: false,
                    model: None,
                    lora: None,
                    prefill_tok_s: 382.5,
                    decode_tok_s: 29.2,
                    quality_pct: 97.4,
                    works: true,
                    note: "without the draft head, so the card has the room".into(),
                },
                Profile {
                    name: "Q2-160K-0".into(),
                    ctx: 163840,
                    kv: "q2".into(),
                    k: None,
                    v: None,
                    chunk: 512,
                    effort: "high".into(),
                    output: None,
                    mtp: false,
                    model: None,
                    lora: None,
                    prefill_tok_s: 383.8,
                    decode_tok_s: 29.1,
                    quality_pct: 97.4,
                    works: true,
                    note: "the most context the card takes".into(),
                },
                Profile {
                    name: "Q4-16K".into(),
                    ctx: 16384,
                    kv: "q4".into(),
                    k: None,
                    v: None,
                    chunk: 512,
                    effort: "high".into(),
                    output: None,
                    mtp: true,
                    model: None,
                    lora: None,
                    prefill_tok_s: 396.8,
                    decode_tok_s: 39.1,
                    quality_pct: 100.0,
                    works: true,
                    note: "the quickest decode".into(),
                },
                Profile {
                    name: "Q4-16K-0".into(),
                    ctx: 16384,
                    kv: "q4".into(),
                    k: None,
                    v: None,
                    chunk: 512,
                    effort: "high".into(),
                    output: None,
                    mtp: false,
                    model: None,
                    lora: None,
                    prefill_tok_s: 399.9,
                    decode_tok_s: 30.9,
                    quality_pct: 100.0,
                    works: true,
                    note: "without the draft head, so the card has the room".into(),
                },
                Profile {
                    name: "Q4-32K".into(),
                    ctx: 32768,
                    kv: "q4".into(),
                    k: None,
                    v: None,
                    chunk: 512,
                    effort: "high".into(),
                    output: None,
                    mtp: true,
                    model: None,
                    lora: None,
                    prefill_tok_s: 395.3,
                    decode_tok_s: 38.6,
                    quality_pct: 100.0,
                    works: true,
                    note: "with the draft head".into(),
                },
                Profile {
                    name: "Q4-32K-0".into(),
                    ctx: 32768,
                    kv: "q4".into(),
                    k: None,
                    v: None,
                    chunk: 512,
                    effort: "high".into(),
                    output: None,
                    mtp: false,
                    model: None,
                    lora: None,
                    prefill_tok_s: 400.6,
                    decode_tok_s: 30.5,
                    quality_pct: 100.0,
                    works: true,
                    note: "without the draft head, so the card has the room".into(),
                },
                Profile {
                    name: "Q4-48K".into(),
                    ctx: 49152,
                    kv: "q4".into(),
                    k: None,
                    v: None,
                    chunk: 512,
                    effort: "high".into(),
                    output: None,
                    mtp: true,
                    model: None,
                    lora: None,
                    prefill_tok_s: 394.8,
                    decode_tok_s: 37.9,
                    quality_pct: 100.0,
                    works: true,
                    note: "with the draft head".into(),
                },
                Profile {
                    name: "Q4-48K-0".into(),
                    ctx: 49152,
                    kv: "q4".into(),
                    k: None,
                    v: None,
                    chunk: 512,
                    effort: "high".into(),
                    output: None,
                    mtp: false,
                    model: None,
                    lora: None,
                    prefill_tok_s: 398.0,
                    decode_tok_s: 30.2,
                    quality_pct: 100.0,
                    works: true,
                    note: "without the draft head, so the card has the room".into(),
                },
                Profile {
                    name: "Q4-64K".into(),
                    ctx: 65536,
                    kv: "q4".into(),
                    k: None,
                    v: None,
                    chunk: 512,
                    effort: "high".into(),
                    output: None,
                    mtp: true,
                    model: None,
                    lora: None,
                    prefill_tok_s: 392.6,
                    decode_tok_s: 37.5,
                    quality_pct: 100.0,
                    works: true,
                    note: "with the draft head".into(),
                },
                Profile {
                    name: "Q4-64K-0".into(),
                    ctx: 65536,
                    kv: "q4".into(),
                    k: None,
                    v: None,
                    chunk: 512,
                    effort: "high".into(),
                    output: None,
                    mtp: false,
                    model: None,
                    lora: None,
                    prefill_tok_s: 398.1,
                    decode_tok_s: 30.2,
                    quality_pct: 100.0,
                    works: true,
                    note: "without the draft head, so the card has the room".into(),
                },
                Profile {
                    name: "Q4-96K".into(),
                    ctx: 98304,
                    kv: "q4".into(),
                    k: None,
                    v: None,
                    chunk: 256,
                    effort: "high".into(),
                    output: None,
                    mtp: true,
                    model: None,
                    lora: None,
                    prefill_tok_s: 258.6,
                    decode_tok_s: 37.5,
                    quality_pct: 100.0,
                    works: true,
                    note: "with the draft head".into(),
                },
                Profile {
                    name: "Q4-96K-0".into(),
                    ctx: 98304,
                    kv: "q4".into(),
                    k: None,
                    v: None,
                    chunk: 512,
                    effort: "high".into(),
                    output: None,
                    mtp: false,
                    model: None,
                    lora: None,
                    prefill_tok_s: 397.2,
                    decode_tok_s: 29.1,
                    quality_pct: 100.0,
                    works: true,
                    note: "without the draft head, so the card has the room".into(),
                },
                Profile {
                    name: "Q4-128K-0".into(),
                    ctx: 131072,
                    kv: "q4".into(),
                    k: None,
                    v: None,
                    chunk: 256,
                    effort: "high".into(),
                    output: None,
                    mtp: false,
                    model: None,
                    lora: None,
                    prefill_tok_s: 259.4,
                    decode_tok_s: 29.1,
                    quality_pct: 100.0,
                    works: true,
                    note: "without the draft head, so the card has the room".into(),
                },
            ],
        }
    }
}

/// "131072" or "131K" as a number of tokens (1000 to a K).
fn parse_tokens_decimal(value: &str) -> Option<u32> {
    let v = value.trim().to_lowercase();
    let (digits, multiplier) = if let Some(rest) = v.strip_suffix('k') {
        (rest, 1000u32)
    } else if let Some(rest) = v.strip_suffix('m') {
        (rest, 1000 * 1000)
    } else {
        (v.as_str(), 1u32)
    };
    let number: f64 = digits.trim().parse().ok()?;
    let tokens = number * multiplier as f64;
    if tokens <= 0.0 {
        return None;
    }
    Some(tokens.round() as u32)
}

fn home() -> String {
    std::env::var("HOME").unwrap_or_else(|_| "/home/ed".to_string())
}

/// "131072" or "128K" or "1M" as a number of tokens (1024 to a K).
fn parse_tokens(value: &str) -> Option<u32> {
    let v = value.trim().to_lowercase();
    let (digits, multiplier) = if let Some(rest) = v.strip_suffix('k') {
        (rest, 1024u32)
    } else if let Some(rest) = v.strip_suffix('m') {
        (rest, 1024 * 1024)
    } else {
        (v.as_str(), 1u32)
    };
    let number: f64 = digits.trim().parse().ok()?;
    let tokens = number * multiplier as f64;
    if tokens <= 0.0 {
        return None;
    }
    Some(tokens.round() as u32)
}

impl Config {
    pub fn path() -> PathBuf {
        PathBuf::from(format!("{}/.config/brain/config.toml", home()))
    }

    /// The profiles in the config file.
    ///
    /// The table in the file is the one that counts, so a hand-made change
    /// is picked up while the app is open. Only the profiles are taken: the
    /// rest of the config belongs to the app that is running.
    pub fn profiles_from_file() -> Vec<Profile> {
        let Ok(text) = std::fs::read_to_string(Self::path()) else {
            return Vec::new();
        };
        let Ok(file) = text.parse::<toml::Table>() else {
            return Vec::new();
        };
        let Some(tables) = file.get("profiles").and_then(|p| p.as_array()) else {
            return Vec::new();
        };
        tables
            .iter()
            .filter_map(|t| {
                let text = toml::to_string(t).ok()?;
                toml::from_str::<Profile>(&text).ok()
            })
            .collect()
    }

    /// Read ~/.config/brain/config.toml, falling back to the built-in
    /// defaults. A broken file is reported but never fatal.
    pub fn load() -> Result<Self> {
        let path = Self::path();
        if !path.exists() {
            let cfg = Config::default();
            let _ = std::fs::create_dir_all(path.parent().unwrap());
            let _ = std::fs::write(&path, toml::to_string_pretty(&cfg)?);
            return Ok(cfg);
        }
        match std::fs::read_to_string(&path) {
            Ok(text) => Ok(toml::from_str(&text).unwrap_or_else(|e| {
                eprintln!(
                    "brain: {} is invalid ({e}), using the defaults",
                    path.display()
                );
                Config::default()
            })),
            Err(e) => {
                eprintln!(
                    "brain: cannot read {} ({e}), using the defaults",
                    path.display()
                );
                Ok(Config::default())
            }
        }
        .map(|mut cfg| {
            cfg.fill_in_the_gaps();
            cfg
        })
    }

    /// An older config file has no effort and no measured speeds: fill them
    /// in from the built-in table so the profile list is never empty. A
    /// profile that is new since the file was written is added to it.
    ///
    /// When the file is changed this way it is written back, so the file on
    /// disk always holds every profile the app knows about.
    fn fill_in_the_gaps(&mut self) {
        let defaults = Config::default();
        let mut changed = false;
        let text = std::fs::read_to_string(Self::path()).unwrap_or_default();
        for p in self.profiles.iter_mut() {
            let Some(d) = defaults.profile(&p.name) else {
                continue;
            };
            if p.effort.is_empty() {
                p.effort = d.effort.clone();
                changed = true;
            }
            if p.prefill_tok_s == 0.0 {
                p.prefill_tok_s = d.prefill_tok_s;
                changed = true;
            }
            if p.decode_tok_s == 0.0 {
                p.decode_tok_s = d.decode_tok_s;
                changed = true;
            }
        }
        // a profile that is new since the file was written is added to it
        for d in &defaults.profiles {
            if self.profile(&d.name).is_none() {
                self.profiles.push(d.clone());
                changed = true;
            }
        }
        if self.profile(&self.serve_profile).is_none()
            && let Some(first) = self.profiles.first()
        {
            self.serve_profile = first.name.clone();
            changed = true;
        }

        // ---- the models ---------------------------------------------------
        // an old file points at a folder without models in it, so the folder
        // is looked for again
        if !crate::models::discover(std::path::Path::new(&self.models_dir))
            .iter()
            .any(|m| m.kind == crate::models::Kind::Base)
            && let Some(dir) =
                crate::models::find_models_dir(std::path::Path::new(&self.models_dir))
        {
            self.models_dir = dir.to_string_lossy().to_string();
            changed = true;
        }
        // an old file points at a model that is not there any more, so the
        // model is looked for again when the file is gone
        if !text.contains("lora_dir") {
            self.lora_dir = defaults.lora_dir.clone();
            changed = true;
        }
        if self.model.is_empty() || !std::path::Path::new(&self.model).exists() {
            let found = default_model(&self.models_dir);
            if !found.is_empty() && found != self.model {
                self.model = found;
                changed = true;
            }
        }

        // ---- the adapters -------------------------------------------------
        // an old file has no list at all: no adapter is loaded, the same as
        // the defaults
        if !text.contains("lora =") {
            self.lora = defaults.lora.clone();
            changed = true;
        }
        // an adapter whose file is gone is taken off the list
        let before = self.lora.len();
        self.lora
            .retain(|p| std::path::Path::new(p).exists() || self.lora_off.contains(p));
        if self.lora.len() != before {
            changed = true;
        }

        if changed {
            let _ = self.save();
        }
    }

    pub fn save(&self) -> Result<()> {
        let path = Self::path();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&path, toml::to_string_pretty(self)?)
            .with_context(|| format!("writing {}", path.display()))?;
        Ok(())
    }

    /// The profile with this name.
    pub fn profile(&self, name: &str) -> Option<&Profile> {
        self.profiles.iter().find(|p| p.name == name)
    }

    /// The profile a `--context` argument asks for.
    ///
    /// "Q2-160K" finds the profile by its full name, "160K" by the context
    /// part of the name, "131072" by its number and "128K" by the number it
    /// stands for. A number that no profile has gets one that is close,
    /// with the requested context.
    pub fn profile_for_context(&self, value: &str) -> Option<Profile> {
        let wanted = value.trim().to_lowercase();
        // the full name
        if let Some(p) = self
            .profiles
            .iter()
            .find(|p| p.name.to_lowercase() == wanted)
        {
            return Some(p.clone());
        }
        // the context part of a name: "160K" finds every profile of that
        // size, and the family of the serve profile decides between them
        let mut same_size: Vec<&Profile> = self
            .profiles
            .iter()
            .filter(|p| p.ctx_label().to_lowercase() == wanted)
            .collect();
        if !same_size.is_empty() {
            if same_size.len() > 1
                && let Some(serve) = self.profile(&self.serve_profile)
            {
                let family = serve.family();
                if let Some(p) = same_size.iter().find(|p| p.family() == family) {
                    return Some((*p).clone());
                }
            }
            return Some(same_size.remove(0).clone());
        }
        // "128K" is 131072 tokens and "131K" is close enough to mean the
        // same thing to a person, so both readings are tried
        let readings: Vec<u32> = [parse_tokens(&wanted), parse_tokens_decimal(&wanted)]
            .into_iter()
            .flatten()
            .collect();
        for tokens in &readings {
            if let Some(p) = self.profiles.iter().find(|p| p.ctx == *tokens) {
                return Some(p.clone());
            }
        }
        // no profile has that number exactly. The closest profile is picked
        // over both readings, so "131K" (131000 in decimal, 134144 in
        // binary) lands on the 131072 profile instead of a made-up one.
        let mut best: Option<(&Profile, u64)> = None;
        for p in &self.profiles {
            for tokens in &readings {
                let distance = (p.ctx as i64 - *tokens as i64).unsigned_abs();
                if best.map(|(_, d)| distance < d).unwrap_or(true) {
                    best = Some((p, distance));
                }
            }
        }
        let (closest, distance) = best?;
        // near enough? then it is the same context, written in another way
        let tolerance = closest.ctx as f64 * 0.01 + 256.0;
        if distance as f64 <= tolerance {
            return Some(closest.clone());
        }
        // too far: take the closest profile and change only the context, so
        // the KV format and the chunk still make sense
        let tokens = parse_tokens(&wanted)?;
        let mut p = closest.clone();
        p.ctx = tokens;
        Some(p)
    }

    /// Remember this profile as the one the server runs with.
    pub fn set_serve_profile(&mut self, name: &str) -> Result<()> {
        self.serve_profile = name.to_string();
        self.save()
    }

    /// Remember whether the server should load the vision projector.
    pub fn set_vision(&mut self, on: bool) -> Result<()> {
        self.vision = on;
        self.save()
    }

    /// Remember whether the MTP draft head should be used.
    pub fn set_mtp(&mut self, on: bool) -> Result<()> {
        self.mtp = on;
        self.save()
    }

    /// Remember another model as the one the server runs.
    pub fn set_model(&mut self, model: &str) -> Result<()> {
        self.model = model.to_string();
        self.save()
    }

    /// Remember another adapter as one that is loaded (or one that is not).
    pub fn set_lora(&mut self, on: bool, path: &str) -> Result<()> {
        self.lora.retain(|p| p != path);
        self.lora_off.retain(|p| p != path);
        if on {
            self.lora.push(path.to_string());
        } else {
            self.lora_off.push(path.to_string());
        }
        self.save()
    }

    /// Remember how strong the adapters are.
    pub fn set_lora_scale(&mut self, scale: f64) -> Result<()> {
        self.lora_scale = scale;
        self.save()
    }

    /// Make this profile the one the server starts with.
    pub fn save_profile(&self, profile: &Profile) -> Result<()> {
        let mut cfg = self.clone();
        for p in cfg.profiles.iter_mut() {
            if p.name == profile.name {
                *p = profile.clone();
            }
        }
        cfg.serve_profile = profile.name.clone();
        cfg.save()
    }

    /// Which profile is a running server using? (matched on its flags)
    pub fn profile_of(&self, ctx: u32, kv: &str, chunk: u32) -> Option<&Profile> {
        self.profiles
            .iter()
            .find(|p| p.ctx == ctx && p.kv == kv && p.chunk == chunk)
    }

    /// How many reply tokens opencode may ask for on this profile.
    ///
    /// The profile names it, or the config does, or it follows the context:
    /// a quarter of it, between 8K and 32K.
    pub fn opencode_output(&self, profile: &Profile) -> u32 {
        profile
            .output
            .or(self.opencode_output)
            .unwrap_or_else(|| default_output(profile.ctx))
    }

    /// The models, the draft head and the projector that are on disk.
    pub fn found(&self) -> Vec<crate::models::Model> {
        crate::models::discover(std::path::Path::new(&self.models_dir))
    }

    /// The LoRA adapters that are on disk.
    pub fn found_adapters(&self) -> Vec<crate::models::Adapter> {
        crate::models::adapters(std::path::Path::new(&self.lora_dir))
    }

    /// The id the server reports in /v1/models: the name of the model.
    ///
    /// A split model is called after the whole model, not after the shard
    /// the server is given.
    pub fn model_id(&self) -> String {
        let path = std::path::Path::new(&self.model);
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            return "model".to_string();
        };
        crate::models::group_name(name)
    }

    /// The family of the model: its name without the quantisation.
    pub fn model_family(&self) -> String {
        let id = self.model_id();
        for q in [
            "Q4_K_M", "Q4_K_S", "Q5_K_M", "Q6_K", "Q8_0", "Q4_0", "F16", "BF16",
        ] {
            if let Some(rest) = id.strip_suffix(q)
                && rest.ends_with('-')
            {
                return rest.trim_end_matches('-').to_string();
            }
        }
        id
    }

    /// The MTP draft head that belongs to the model.
    ///
    /// The heads are named after the model they belong to, so the one that
    /// carries the family of the model is the one that fits.
    pub fn mtp_model(&self) -> Option<String> {
        let found = self.found();
        let head = crate::models::mtp_for(&found, &self.model_family())?;
        Some(head.path.to_string_lossy().to_string())
    }

    /// The vision projector, if there is one.
    ///
    /// The model itself has no vision tower: the picture comes from a
    /// separate projector file next to it (mmproj-*.gguf). Without it the
    /// server refuses an image with "image input needs --mmproj".
    pub fn mmproj_model(&self) -> Option<String> {
        let found = self.found();
        let projector = crate::models::mmproj_for(&found, &self.model_family())?;
        Some(projector.path.to_string_lossy().to_string())
    }

    /// The adapters that are loaded.
    pub fn active_loras(&self) -> Vec<String> {
        self.lora
            .iter()
            .filter(|p| !self.lora_off.contains(p))
            .filter(|p| std::path::Path::new(p).exists())
            .cloned()
            .collect()
    }

    /// The model a profile runs: its own, or the one the config names.
    pub fn profile_model(&self, profile: &Profile) -> String {
        match &profile.model {
            Some(m) if !m.is_empty() => m.clone(),
            _ => self.model.clone(),
        }
    }

    /// The adapters a profile loads: its own, or the ones the config names.
    pub fn profile_lora(&self, profile: &Profile) -> Vec<String> {
        match &profile.lora {
            Some(list) => list
                .iter()
                .filter(|p| std::path::Path::new(p).exists())
                .cloned()
                .collect(),
            None => self.active_loras(),
        }
    }

    /// The name a profile's model answers to.
    pub fn profile_model_id(&self, profile: &Profile) -> String {
        let path = self.profile_model(profile);
        match std::path::Path::new(&path)
            .file_name()
            .and_then(|n| n.to_str())
        {
            Some(name) => crate::models::group_name(name),
            None => "model".to_string(),
        }
    }

    /// The family of a profile's model: its name without the quantisation.
    pub fn profile_family(&self, profile: &Profile) -> String {
        crate::models::family_of(std::path::Path::new(&self.profile_model(profile)))
    }

    /// The MTP draft head that belongs to a profile's model.
    pub fn profile_mtp_model(&self, profile: &Profile) -> Option<String> {
        let found = self.found();
        crate::models::mtp_for(&found, &self.profile_family(profile))
            .map(|m| m.path.to_string_lossy().to_string())
    }

    /// The projector that belongs to a profile's model.
    pub fn profile_mmproj_model(&self, profile: &Profile) -> Option<String> {
        let found = self.found();
        crate::models::mmproj_for(&found, &self.profile_family(profile))
            .map(|m| m.path.to_string_lossy().to_string())
    }

    /// Is the draft head used for this profile?
    ///
    /// The switch in the config is the master: it turns the head off for
    /// every profile. A profile can also say no on its own, which is what
    /// the longest contexts do to keep the card free.
    pub fn mtp_enabled(&self, profile: &Profile) -> bool {
        self.mtp && profile.mtp
    }

    /// The model the server is given: the first shard of the split.
    ///
    /// The server finds the other shards itself, so only the first one is
    /// named.
    pub fn model_path(&self) -> String {
        crate::models::first_shard(std::path::Path::new(&self.model))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_output_limit_follows_the_context() {
        assert_eq!(default_output(16384), 8192);
        assert_eq!(default_output(32768), 8192);
        assert_eq!(default_output(49152), 12288);
        assert_eq!(default_output(65536), 16384);
        assert_eq!(default_output(98304), 24576);
        assert_eq!(default_output(131072), 32768);
        assert_eq!(default_output(163840), 32768);
    }

    #[test]
    fn the_profile_wins_over_the_config() {
        let mut cfg = Config::default();
        let mut profile = Profile::default();

        // nothing named: the context decides
        assert_eq!(cfg.opencode_output(&profile), 8192);

        // the config names one
        cfg.opencode_output = Some(4096);
        assert_eq!(cfg.opencode_output(&profile), 4096);

        // the profile names one
        profile.output = Some(2048);
        assert_eq!(cfg.opencode_output(&profile), 2048);

        // and the context of the profile is what the default follows
        profile.output = None;
        profile.ctx = 98304;
        cfg.opencode_output = None;
        assert_eq!(cfg.opencode_output(&profile), 24576);
    }
}
