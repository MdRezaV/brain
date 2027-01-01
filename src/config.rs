//! Configuration and the context-profile table.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;

/// Server settings and benchmark results for one context size.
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
    /// optimization goal: balanced, max-speed, max-prefill, max-context, max-quality, custom
    #[serde(default)]
    pub goal: String,
    /// per-profile MTP draft count override (None inherits config.mtp_drafts)
    #[serde(default)]
    pub mtp_drafts: Option<u32>,
    /// per-profile VRAM reserve override in MiB (None inherits config.vram_margin_mb)
    #[serde(default)]
    pub vram_margin_mb: Option<u64>,
    /// keep KV cache in host RAM ("all" or layer index) to leave VRAM for experts
    #[serde(default)]
    pub kv_host: Option<String>,
    /// where Qwen4's PLE n-gram table rows are read from: auto, ram, disk
    #[serde(default)]
    pub ple_rows: Option<String>,
    /// concurrent request slots (--parallel N)
    #[serde(default)]
    pub parallel: Option<u32>,
    /// speculative lookup drafter (--spec-type: suffix, ngram-cache, ...)
    #[serde(default)]
    pub spec_type: Option<String>,
    /// pin CPU expert threads to physical cores (--pin)
    #[serde(default)]
    pub pin: bool,
    /// assist prefill with CPU for experts outside VRAM (--prefill-cpu)
    #[serde(default)]
    pub prefill_cpu: bool,
    /// accelerate CPU-offloaded expert math using Q8_K activations (--fast-cpu)
    #[serde(default)]
    pub fast_cpu: bool,
    /// measured peak VRAM in MiB recorded during auto-tune
    #[serde(default)]
    pub vram_used_mb: Option<u64>,
    /// GPU model name where this profile was generated or tuned
    #[serde(default)]
    pub tuned_gpu: Option<String>,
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
            goal: String::new(),
            mtp_drafts: None,
            vram_margin_mb: None,
            kv_host: None,
            ple_rows: None,
            parallel: None,
            spec_type: None,
            pin: false,
            prefill_cpu: false,
            fast_cpu: false,
            vram_used_mb: None,
            tuned_gpu: None,
            note: String::new(),
        }
    }
}

impl Profile {
    /// Short badge label for the profile's optimization goal.
    pub fn goal_label(&self) -> Option<&'static str> {
        match self.goal.as_str() {
            "max-speed" => Some("SPEED"),
            "max-prefill" => Some("PREFILL"),
            "max-context" => Some("CONTEXT"),
            "max-quality" => Some("QUALITY"),
            "balanced" => Some("BALANCED"),
            "custom" => Some("CUSTOM"),
            _ => None,
        }
    }

    /// Relative quality estimate for a KV cache format when not explicitly set.
    pub fn quality_for_kv(kv: &str) -> f64 {
        match kv.to_ascii_lowercase().as_str() {
            "f32" | "f16" | "bf16" | "f8_e4m3" | "fp8" | "q8" | "q8_0" | "q5" | "q5_0" | "q5_1"
            | "q4" | "q4_0" | "q4_1" | "iq4_nl" => 100.0,
            "turbo4" | "turbo4-3" => 99.4,
            "turbo4-2" | "turbo3" | "turbo3-2" => 98.5,
            "q2" | "turbo2" => 97.4,
            _ => 98.0,
        }
    }

    /// Whether this profile has live measured speeds.
    pub fn is_measured(&self) -> bool {
        self.prefill_tok_s > 0.0 && self.decode_tok_s > 0.0
    }
    pub fn display_note(&self) -> &str {
        match self.note.as_str() {
            "with the draft head"
            | "the smallest context, with the draft head"
            | "without the draft head, so the card has the room" => "",
            "the most context the card takes" => "Largest tested context",
            "the quickest decode" => "Fastest measured decode",
            note => note,
        }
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
            _ if self.kv.to_ascii_lowercase().starts_with("turbo") => {
                vec!["--k".into(), self.kv.clone(), "--v".into(), self.kv.clone()]
            }
            _ => vec!["--kv".into(), self.kv.clone()],
        }
    }

    /// Generate a descriptive profile name from KV format, context, MTP, Host-KV, and goal.
    pub fn auto_name(&self) -> String {
        let kv = {
            let trimmed = self.kv.trim().to_ascii_uppercase();
            if trimmed.is_empty() {
                "Q4".to_string()
            } else {
                trimmed
            }
        };
        let ctx_part = if self.ctx >= 1024 && self.ctx.is_multiple_of(1024) {
            format!("{}K", self.ctx / 1024)
        } else {
            self.ctx.to_string()
        };
        let mut name = format!("{kv}-{ctx_part}");
        if !self.mtp {
            name.push_str("-0");
        }
        if self
            .kv_host
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
        {
            name.push_str("-HostKV");
        }
        match self.goal.as_str() {
            "max-speed" => name.push_str("-D"),
            "max-prefill" => name.push_str("-P"),
            _ => {}
        }
        name
    }
}

/// Default sampling parameters passed to `rustingstrata serve`.
/// `None` omits the flag so the GGUF's `general.sampling.*` defaults apply.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SamplingConfig {
    #[serde(default)]
    pub temp: Option<f64>,
    #[serde(default)]
    pub think_temp: Option<f64>,
    #[serde(default)]
    pub answer_temp: Option<f64>,
    #[serde(default)]
    pub top_k: Option<u32>,
    #[serde(default)]
    pub top_p: Option<f64>,
    #[serde(default)]
    pub min_p: Option<f64>,
    #[serde(default)]
    pub presence_penalty: Option<f64>,
    #[serde(default)]
    pub frequency_penalty: Option<f64>,
    #[serde(default)]
    pub repeat_penalty: Option<f64>,
    #[serde(default)]
    pub penalty_last_n: Option<i32>,
    #[serde(default)]
    pub dry_multiplier: Option<f64>,
    #[serde(default)]
    pub force_sampling: bool,
}

impl SamplingConfig {
    pub fn is_auto(&self) -> bool {
        self.temp.is_none()
            && self.think_temp.is_none()
            && self.answer_temp.is_none()
            && self.top_k.is_none()
            && self.top_p.is_none()
            && self.min_p.is_none()
            && self.presence_penalty.is_none()
            && self.frequency_penalty.is_none()
            && self.repeat_penalty.is_none()
            && self.penalty_last_n.is_none()
            && self.dry_multiplier.is_none()
            && !self.force_sampling
    }

    pub fn format_f64(v: f64) -> String {
        let s = format!("{v:.2}");
        let s = s.trim_end_matches('0').trim_end_matches('.');
        if s.is_empty() || s == "-0" {
            "0".to_string()
        } else {
            s.to_string()
        }
    }

    pub fn approx_eq(&self, other: &Self) -> bool {
        let opt_f64_eq = |a: Option<f64>, b: Option<f64>| match (a, b) {
            (Some(x), Some(y)) => (x - y).abs() < 1e-4,
            (None, None) => true,
            _ => false,
        };
        opt_f64_eq(self.temp, other.temp)
            && opt_f64_eq(self.think_temp, other.think_temp)
            && opt_f64_eq(self.answer_temp, other.answer_temp)
            && self.top_k == other.top_k
            && opt_f64_eq(self.top_p, other.top_p)
            && opt_f64_eq(self.min_p, other.min_p)
            && opt_f64_eq(self.presence_penalty, other.presence_penalty)
            && opt_f64_eq(self.frequency_penalty, other.frequency_penalty)
            && opt_f64_eq(self.repeat_penalty, other.repeat_penalty)
            && self.penalty_last_n == other.penalty_last_n
            && opt_f64_eq(self.dry_multiplier, other.dry_multiplier)
            && self.force_sampling == other.force_sampling
    }

    pub fn summary(&self) -> String {
        if self.is_auto() {
            return "Auto (GGUF defaults)".to_string();
        }
        let mut parts = Vec::new();
        if let Some(v) = self.temp {
            parts.push(format!("temp {}", Self::format_f64(v)));
        }
        if let Some(v) = self.think_temp {
            parts.push(format!("think {}", Self::format_f64(v)));
        }
        if let Some(v) = self.answer_temp {
            parts.push(format!("answer {}", Self::format_f64(v)));
        }
        if let Some(v) = self.top_k {
            parts.push(format!("top-k {v}"));
        }
        if let Some(v) = self.top_p {
            parts.push(format!("top-p {}", Self::format_f64(v)));
        }
        if let Some(v) = self.min_p {
            parts.push(format!("min-p {}", Self::format_f64(v)));
        }
        if let Some(v) = self.presence_penalty {
            parts.push(format!("pres {}", Self::format_f64(v)));
        }
        if let Some(v) = self.frequency_penalty {
            parts.push(format!("freq {}", Self::format_f64(v)));
        }
        if let Some(v) = self.repeat_penalty {
            parts.push(format!("repeat {}", Self::format_f64(v)));
        }
        if let Some(v) = self.penalty_last_n {
            parts.push(if v < 0 {
                "last-n all".to_string()
            } else {
                format!("last-n {v}")
            });
        }
        if let Some(v) = self.dry_multiplier {
            parts.push(format!("dry {}", Self::format_f64(v)));
        }
        if self.force_sampling {
            parts.push("forced".to_string());
        }
        parts.join(" · ")
    }
}

/// Desired GPU and CPU power/frequency limits applied via `Power` tab or `brain power`.
/// `None` leaves that hardware knob untouched when applying.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PowerConfig {
    #[serde(default)]
    pub gpu_limit_w: Option<u32>,
    #[serde(default)]
    pub cpu_pl1_w: Option<u32>,
    #[serde(default)]
    pub cpu_pl2_w: Option<u32>,
    #[serde(default)]
    pub cpu_max_freq_mhz: Option<u32>,
    #[serde(default)]
    pub cpu_turbo: Option<bool>,
    #[serde(default)]
    pub cpu_epp: Option<String>,
}

impl PowerConfig {
    pub fn is_empty(&self) -> bool {
        self.gpu_limit_w.is_none()
            && self.cpu_pl1_w.is_none()
            && self.cpu_pl2_w.is_none()
            && self.cpu_max_freq_mhz.is_none()
            && self.cpu_turbo.is_none()
            && self.cpu_epp.is_none()
    }
}

fn default_decode_weight() -> f64 {
    0.65
}

fn default_prefill_weight() -> f64 {
    0.35
}

/// User-defined performance targets, constraints, and stage controls for tuning.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TuneTargets {
    /// Minimum desired prefill throughput (tok/s); `None` means no floor.
    #[serde(default)]
    pub min_prefill_tok_s: Option<f64>,
    /// When true, prefill above `min_prefill_tok_s` is optional (tie-breaker only).
    #[serde(default)]
    pub prefill_optional_above_min: bool,
    /// Optional explicit cap on rewarded prefill (tok/s), independent of `min_prefill_tok_s`.
    #[serde(default)]
    pub prefill_cap_tok_s: Option<f64>,
    /// Minimum desired decode throughput (tok/s); `None` means no floor.
    #[serde(default)]
    pub min_decode_tok_s: Option<f64>,
    /// When true, decode above `min_decode_tok_s` is optional (tie-breaker only).
    #[serde(default)]
    pub decode_optional_above_min: bool,
    /// Relative decode weight in composite scoring.
    #[serde(default = "default_decode_weight")]
    pub decode_weight: f64,
    /// Relative prefill weight in composite scoring.
    #[serde(default = "default_prefill_weight")]
    pub prefill_weight: f64,
    /// Minimum acceptable KV cache quality percentage; `None` means any.
    #[serde(default)]
    pub min_quality_pct: Option<f64>,
    /// Optional maximum peak VRAM in MiB; `None` means rely only on desktop reserve.
    #[serde(default)]
    pub max_vram_mb: Option<u64>,
    /// Override benchmark prompt length (`--pp`); `None` follows `TuneDepth`.
    #[serde(default)]
    pub bench_pp: Option<u32>,
    /// Override benchmark generation length (`--tg`); `None` follows `TuneDepth`.
    #[serde(default)]
    pub bench_tg: Option<u32>,
    /// Override benchmark repeat count (`--reps`); `None` follows `TuneDepth`.
    #[serde(default)]
    pub bench_reps: Option<u32>,
    /// Allow Extended Tune to switch between GPU VRAM and Host RAM KV placement.
    #[serde(default = "yes")]
    pub allow_host_kv: bool,
    /// Allow Extended Tune to toggle MTP/DFlash and sweep draft counts.
    #[serde(default = "yes")]
    pub allow_mtp_sweep: bool,
    /// Allow Extended Tune to sweep speculative lookup drafters.
    #[serde(default = "yes")]
    pub allow_spec_sweep: bool,
    /// Allow Extended Tune to sweep CPU tuning flags (`pin`, `prefill-cpu`, `fast-cpu`).
    #[serde(default = "yes")]
    pub allow_cpu_sweep: bool,
    /// Run a Stage 6 refinement pass around the Stage 5 winner in Extended Tune.
    #[serde(default = "yes")]
    pub refine_pass: bool,
}

impl Default for TuneTargets {
    fn default() -> Self {
        Self {
            min_prefill_tok_s: None,
            prefill_optional_above_min: false,
            prefill_cap_tok_s: None,
            min_decode_tok_s: None,
            decode_optional_above_min: false,
            decode_weight: default_decode_weight(),
            prefill_weight: default_prefill_weight(),
            min_quality_pct: None,
            max_vram_mb: None,
            bench_pp: None,
            bench_tg: None,
            bench_reps: None,
            allow_host_kv: true,
            allow_mtp_sweep: true,
            allow_spec_sweep: true,
            allow_cpu_sweep: true,
            refine_pass: true,
        }
    }
}

impl TuneTargets {
    /// Effective ceiling above which extra prefill speed only breaks ties.
    pub fn effective_prefill_cap(&self) -> Option<f64> {
        let from_min = self
            .prefill_optional_above_min
            .then_some(self.min_prefill_tok_s)
            .flatten();
        match (from_min, self.prefill_cap_tok_s) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    /// Effective ceiling above which extra decode speed only breaks ties.
    pub fn effective_decode_cap(&self) -> Option<f64> {
        self.decode_optional_above_min
            .then_some(self.min_decode_tok_s)
            .flatten()
    }

    /// List human-readable tags for any active constraint missed by `p`.
    pub fn missed_constraints(&self, p: &Profile) -> Vec<String> {
        let mut missed = Vec::new();
        if let Some(min_p) = self.min_prefill_tok_s
            && p.prefill_tok_s < min_p
        {
            missed.push(format!("prefill<{min_p:.0}"));
        }
        if let Some(min_d) = self.min_decode_tok_s
            && p.decode_tok_s < min_d
        {
            missed.push(format!("decode<{min_d:.0}"));
        }
        if let Some(min_q) = self.min_quality_pct
            && p.quality_pct + 1e-6 < min_q
        {
            missed.push(format!("q<{}", SamplingConfig::format_f64(min_q)));
        }
        if let Some(max_v) = self.max_vram_mb
            && let Some(v) = p.vram_used_mb
            && v > max_v
        {
            missed.push(format!("vram>{max_v}"));
        }
        missed
    }

    pub fn constraints_met(&self, p: &Profile) -> bool {
        self.missed_constraints(p).is_empty()
    }

    /// Normalized total constraint violation (0.0 when all constraints are satisfied).
    pub fn constraint_deficit(&self, p: &Profile) -> f64 {
        let mut deficit = 0.0;
        if let Some(min_p) = self.min_prefill_tok_s
            && p.prefill_tok_s < min_p
        {
            deficit += (min_p - p.prefill_tok_s) / min_p.max(1.0);
        }
        if let Some(min_d) = self.min_decode_tok_s
            && p.decode_tok_s < min_d
        {
            deficit += (min_d - p.decode_tok_s) / min_d.max(1.0);
        }
        if let Some(min_q) = self.min_quality_pct
            && p.quality_pct + 1e-6 < min_q
        {
            deficit += (min_q - p.quality_pct) / 5.0;
        }
        if let Some(max_v) = self.max_vram_mb
            && let Some(v) = p.vram_used_mb
            && v > max_v
        {
            deficit += (v - max_v) as f64 / max_v.max(1) as f64;
        }
        deficit
    }

    pub fn is_default(&self) -> bool {
        self == &Self::default()
    }

    pub fn summary(&self) -> String {
        let mut parts = Vec::new();
        if let Some(p) = self.min_prefill_tok_s {
            if self.prefill_optional_above_min {
                parts.push(format!("prefill≥{p:.0} (cap)"));
            } else {
                parts.push(format!("prefill≥{p:.0}"));
            }
        }
        if let Some(cap) = self.prefill_cap_tok_s
            && self.effective_prefill_cap() == Some(cap)
            && !(self.prefill_optional_above_min && self.min_prefill_tok_s == Some(cap))
        {
            parts.push(format!("prefill cap {cap:.0}"));
        }
        if let Some(d) = self.min_decode_tok_s {
            if self.decode_optional_above_min {
                parts.push(format!("decode≥{d:.0} (cap)"));
            } else {
                parts.push(format!("decode≥{d:.0}"));
            }
        }
        let wd = (self.decode_weight * 100.0).round() as i32;
        let wp = (self.prefill_weight * 100.0).round() as i32;
        if (self.decode_weight - default_decode_weight()).abs() > 1e-4
            || (self.prefill_weight - default_prefill_weight()).abs() > 1e-4
        {
            parts.push(format!("w {wd}/{wp}"));
        }
        if let Some(q) = self.min_quality_pct {
            parts.push(format!("q≥{}%", SamplingConfig::format_f64(q)));
        }
        if let Some(v) = self.max_vram_mb {
            parts.push(format!("vram≤{v}M"));
        }
        if let Some(pp) = self.bench_pp {
            parts.push(format!("pp {pp}"));
        }
        if let Some(tg) = self.bench_tg {
            parts.push(format!("tg {tg}"));
        }
        if let Some(r) = self.bench_reps {
            parts.push(format!("{r}x"));
        }
        let mut skipped = Vec::new();
        if !self.allow_host_kv {
            skipped.push("no-HostKV");
        }
        if !self.allow_mtp_sweep {
            skipped.push("no-MTP-sweep");
        }
        if !self.allow_spec_sweep {
            skipped.push("no-Spec");
        }
        if !self.allow_cpu_sweep {
            skipped.push("no-CPU");
        }
        if !self.refine_pass {
            skipped.push("no-refine");
        }
        parts.extend(skipped.into_iter().map(String::from));
        if parts.is_empty() {
            "Default (no caps · 65/35 · refine on)".into()
        } else {
            parts.join(" · ")
        }
    }
}

/// One model's own profile table, tuning settings, and sampling parameters.
///
/// The top-level `profiles`, `serve_profile`, `tune_*`, and `sampling` fields
/// of `Config` hold the active model's copy; `Config::save` writes them back
/// here under the active model's path and `Config::set_model` swaps them when
/// the model changes.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModelTable {
    #[serde(default)]
    pub serve_profile: String,
    #[serde(default)]
    pub profiles: Vec<Profile>,
    #[serde(default)]
    pub tune_kvs: Option<Vec<String>>,
    #[serde(default)]
    pub tune_contexts_k: Option<Vec<u32>>,
    #[serde(default)]
    pub tune_mtp_on: Option<bool>,
    #[serde(default)]
    pub tune_mtp_off: Option<bool>,
    #[serde(default)]
    pub tune_host_kv: Option<bool>,
    #[serde(default)]
    pub tune_find_max_ctx: Option<bool>,
    #[serde(default)]
    pub tune_realistic_prompt: Option<bool>,
    #[serde(default)]
    pub bench_prompt_file: Option<String>,
    #[serde(default)]
    pub tune_targets: Option<TuneTargets>,
    #[serde(default)]
    pub sampling: Option<SamplingConfig>,
}

/// User-configured model entry: registers a GGUF file anywhere on disk and/or
/// overrides its display name, inference engine, companion files, or `--swa-full`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelEntry {
    /// Path to the model GGUF file (normalized to the first shard when split).
    pub path: String,
    /// Optional custom display name / OpenCode alias (None = derived from filename).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Engine override: `None` / `"auto"`, `"rustingstrata"`, `"llama-server"`, or `"llama-puli"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<String>,
    /// Optional explicit RustingStrata MTP draft head GGUF (`--mtp-model`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mtp_model: Option<String>,
    /// Optional explicit external draft model GGUF (DFlash/DSpark/EAGLE `--draft-model` / `--spec-draft-model`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_model: Option<String>,
    /// Optional explicit vision projector GGUF (`--mmproj`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mmproj_model: Option<String>,
    /// Optional `--swa-full` override for llama.cpp engines (`None` = auto).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub swa_full: Option<bool>,
}

impl ModelEntry {
    /// Canonical engine key: `"rustingstrata"`, `"llama-server"`, `"llama-puli"`, or `None` (`auto`).
    pub fn normalized_engine(&self) -> Option<&'static str> {
        let raw = self.engine.as_deref()?.trim().to_ascii_lowercase();
        match raw.as_str() {
            "" | "auto" => None,
            "rustingstrata" | "strata" => Some("rustingstrata"),
            "llama-server" | "llama" | "llama.cpp" => Some("llama-server"),
            "llama-puli" | "puli" => Some("llama-puli"),
            _ => None,
        }
    }

    /// True if any per-model override field is configured beyond `path`.
    pub fn has_overrides(&self) -> bool {
        self.name.as_deref().is_some_and(|s| !s.trim().is_empty())
            || self.normalized_engine().is_some()
            || self
                .mtp_model
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
            || self
                .draft_model
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
            || self
                .mmproj_model
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
            || self.swa_full.is_some()
    }

    pub fn cleaned(mut self) -> Self {
        let norm = |opt: Option<String>| -> Option<String> {
            opt.map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
        };
        let trimmed = self.path.trim().to_string();
        self.path = if trimmed.is_empty() {
            trimmed
        } else {
            crate::models::first_shard(std::path::Path::new(&trimmed))
        };
        self.name = norm(self.name);
        self.engine = self.normalized_engine().map(str::to_string);
        self.mtp_model = norm(self.mtp_model);
        self.draft_model = norm(self.draft_model);
        self.mmproj_model = norm(self.mmproj_model);
        self
    }
}

/// Valid user-facing engine override values for `ModelEntry.engine`.
pub const ENGINE_CHOICES: &[(&str, &str)] = &[
    ("auto", "Auto"),
    ("rustingstrata", "RustingStrata"),
    ("llama-server", "llama-server"),
    ("llama-puli", "llama-puli"),
];

/// A fresh table for a model that has no profiles yet, matching its resolved engine.
fn default_model_table_for_engine(engine: crate::server::Engine) -> ModelTable {
    if engine == crate::server::Engine::LlamaServer {
        let profile = Profile {
            name: "Q4_0-32K".into(),
            ctx: 32768,
            kv: "q4_0".into(),
            chunk: 1024,
            mtp: true,
            quality_pct: 100.0,
            goal: "balanced".into(),
            ..Profile::default()
        };
        return ModelTable {
            serve_profile: profile.name.clone(),
            profiles: vec![profile],
            tune_kvs: Some(default_llama_tune_kvs()),
            tune_contexts_k: Some(vec![16, 32, 64, 128, 256]),
            tune_mtp_on: Some(true),
            tune_mtp_off: Some(true),
            tune_host_kv: Some(false),
            tune_find_max_ctx: Some(true),
            tune_realistic_prompt: Some(true),
            bench_prompt_file: None,
            tune_targets: Some(TuneTargets::default()),
            sampling: Some(SamplingConfig::default()),
        };
    }
    default_model_table()
}

fn default_model_table() -> ModelTable {
    let profile = Profile {
        name: "Q4-16K".into(),
        ctx: 16384,
        kv: "q4".into(),
        chunk: 1024,
        mtp: true,
        quality_pct: 100.0,
        goal: "balanced".into(),
        ..Profile::default()
    };
    ModelTable {
        serve_profile: profile.name.clone(),
        profiles: vec![profile],
        tune_kvs: Some(default_tune_kvs()),
        tune_contexts_k: Some(default_tune_contexts()),
        tune_mtp_on: Some(true),
        tune_mtp_off: Some(true),
        tune_host_kv: Some(true),
        tune_find_max_ctx: Some(true),
        tune_realistic_prompt: Some(true),
        bench_prompt_file: None,
        tune_targets: Some(TuneTargets::default()),
        sampling: Some(SamplingConfig::default()),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    /// the folder the base models are in
    pub models_dir: String,
    /// additional folders scanned for GGUF models
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_models_dirs: Vec<String>,
    /// explicitly added models and per-model engine/companion overrides
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub custom_models: Vec<ModelEntry>,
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
    /// Optional custom path to OpenCode's `opencode.json` (None = ~/.config/opencode/opencode.json)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opencode_config_path: Option<String>,
    /// Automatically configure OpenCode when the server is ready and revert when stopped.
    #[serde(default = "yes")]
    pub opencode_auto: bool,
    /// Inference backend: "auto", "cuda", "vulkan", "hip", or "cpu"
    #[serde(default = "default_backend")]
    pub backend: String,
    /// GPU device index(es) or backend device names (e.g. "0", "1", "0,1", "Vulkan0")
    #[serde(default = "default_gpu_devices")]
    pub gpu_devices: String,
    /// Multi-GPU layer split ratio (e.g. "50,50" or "30,70"); None = engine proportional split
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer_split: Option<String>,
    /// CPU worker thread count override (`--threads N`); None = engine auto/calibrated
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_threads: Option<u32>,
    /// Absolute host RAM cap in MiB (`--max-ram` for RustingStrata); None = use `ram_margin_mb`
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_ram_mb: Option<u64>,
    /// `llama-server` GPU layer offload (`--n-gpu-layers`; None = 999 all GPU, or 0 when backend = cpu)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub llama_gpu_layers: Option<u32>,
    /// `llama-server` Flash Attention mode (`--flash-attn`: "on", "auto", or "off")
    #[serde(default = "default_flash_attn")]
    pub llama_flash_attn: String,
    /// Optional custom path or command for `rustingstrata`
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rustingstrata_bin: Option<String>,
    /// Optional custom path or command for `llama-server`
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub llama_server_bin: Option<String>,
    /// Optional custom path or command for `llama-puli`
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub llama_puli_bin: Option<String>,
    /// Extra CLI flags appended to `rustingstrata serve` and `rustingstrata bench`
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra_strata_args: Option<String>,
    /// Extra CLI flags appended to `llama-server` / `llama-puli`
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra_llama_args: Option<String>,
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
    #[serde(default = "default_renderer")]
    pub renderer: String,
    /// VRAM reserved for desktop applications in MiB (passed as --vram-margin; 0 = engine default)
    #[serde(default)]
    pub vram_margin_mb: u64,
    /// host RAM reserved for OS and desktop applications in MiB (--ram-margin; 0 = engine default)
    #[serde(default)]
    pub ram_margin_mb: u64,
    /// host RAM in MiB for conversation prefix cache (--cache-ram; None = engine default)
    #[serde(default)]
    pub cache_ram_mb: Option<u64>,
    /// GPU model name the current profile table was generated or tuned for
    #[serde(default)]
    pub gpu_profile: String,
    /// KV cache quantizations enabled for profile generation and auto-tuning
    #[serde(default = "default_tune_kvs")]
    pub tune_kvs: Vec<String>,
    /// Context lengths (in Ki tokens) enabled for profile generation and auto-tuning
    #[serde(default = "default_tune_contexts")]
    pub tune_contexts_k: Vec<u32>,
    /// Generate/tune profiles with MTP enabled
    #[serde(default = "yes")]
    pub tune_mtp_on: bool,
    /// Generate/tune profiles with MTP disabled
    #[serde(default = "yes")]
    pub tune_mtp_off: bool,
    /// Include Host-RAM KV cache (`--kv-host all`) candidates when generating/tuning
    #[serde(default = "yes")]
    pub tune_host_kv: bool,
    /// Run max-context discovery probe after Full Matrix tuning
    #[serde(default = "yes")]
    pub tune_find_max_ctx: bool,
    /// Pass the built-in realistic multi-domain prompt corpus to `rustingstrata bench`
    #[serde(default = "yes")]
    pub tune_realistic_prompt: bool,
    /// Optional path to a custom prompt file passed to `rustingstrata bench --prompt-file`
    #[serde(default)]
    pub bench_prompt_file: Option<String>,
    /// User-defined performance targets, constraints, and stage controls for tuning
    #[serde(default)]
    pub tune_targets: TuneTargets,
    /// Default sampling parameters passed to `rustingstrata serve`
    #[serde(default)]
    pub sampling: SamplingConfig,
    /// Saved GPU and CPU power/frequency limit targets
    #[serde(default)]
    pub power: PowerConfig,
    /// Each model's own profile table and tuning settings, keyed by model path.
    #[serde(default)]
    pub model_tables: BTreeMap<String, ModelTable>,
    pub profiles: Vec<Profile>,
}

/// All supported KV cache quantization formats in display order (RustingStrata).
pub const ALL_KV_FORMATS: &[&str] = &["q2", "q4", "q8", "f16", "turbo2", "turbo3", "turbo4"];

/// Supported KV cache quantization formats for `llama-server` / `llama.cpp`.
pub const ALL_LLAMA_KV_FORMATS: &[&str] =
    &["q4_0", "q8_0", "f16", "q5_0", "q4_1", "iq4_nl", "bf16"];

/// All supported context length presets (in Ki tokens) in ascending order.
pub const ALL_CONTEXTS_K: &[u32] = &[
    16, 32, 48, 64, 96, 128, 160, 192, 224, 256, 384, 512, 768, 1024,
];

fn default_tune_kvs() -> Vec<String> {
    vec!["q2".into(), "q4".into()]
}

fn default_llama_tune_kvs() -> Vec<String> {
    vec!["q4_0".into(), "q8_0".into()]
}

fn default_tune_contexts() -> Vec<u32> {
    vec![16, 32, 64, 128, 256, 512]
}

/// The serde default for a flag that is on unless it is turned off.
fn yes() -> bool {
    true
}

fn default_backend() -> String {
    "auto".to_string()
}

fn default_gpu_devices() -> String {
    "0".to_string()
}

fn default_flash_attn() -> String {
    "on".to_string()
}

/// Split a shell-like CLI argument string into individual arguments, supporting
/// single/double quotes and backslash escapes.
pub fn parse_shell_args(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    let mut in_token = false;
    let mut quote: Option<char> = None;
    let mut chars = raw.chars().peekable();
    while let Some(c) = chars.next() {
        match quote {
            Some(q) => {
                if c == q {
                    quote = None;
                } else if q == '"' && c == '\\' {
                    if let Some(&next) = chars.peek()
                        && matches!(next, '"' | '\\' | '$' | '`')
                    {
                        current.push(chars.next().unwrap());
                    } else {
                        current.push(c);
                    }
                } else {
                    current.push(c);
                }
            }
            None => match c {
                '\'' | '"' => {
                    quote = Some(c);
                    in_token = true;
                }
                '\\' => {
                    in_token = true;
                    if let Some(next) = chars.next() {
                        current.push(next);
                    }
                }
                c if c.is_whitespace() => {
                    if in_token {
                        out.push(std::mem::take(&mut current));
                        in_token = false;
                    }
                }
                _ => {
                    in_token = true;
                    current.push(c);
                }
            },
        }
    }
    if in_token {
        out.push(current);
    }
    out
}

/// The recommended renderer for a machine with no hardware probe at hand:
/// software (llvmpipe) when installed, otherwise follow the session.
fn default_renderer() -> String {
    crate::gpu::recommended(false).to_string()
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

/// The default folder scanned for GGUF models.
///
/// Checks common portable user locations first and falls back to `~/models`
/// so fresh installs work on any Linux PC without machine-specific paths.
fn default_models_dir() -> String {
    let home_dir = user_home();
    let mut candidates = vec![format!("{home_dir}/Models"), format!("{home_dir}/models")];
    if let Ok(xdg_data) = std::env::var("XDG_DATA_HOME")
        && !xdg_data.trim().is_empty()
    {
        candidates.push(format!("{}/models", xdg_data.trim_end_matches('/')));
    } else {
        candidates.push(format!("{home_dir}/.local/share/models"));
    }
    candidates.push("/mnt/ext/Models".to_string());
    for c in &candidates {
        if std::path::Path::new(c).is_dir() {
            return c.clone();
        }
    }
    format!("{home_dir}/models")
}

/// The default folder scanned for LoRA adapter GGUF files.
fn default_lora_dir(models_dir: &str) -> String {
    let base = std::path::Path::new(models_dir);
    for candidate in [
        base.parent().map(|p| p.join("LoRA")),
        Some(base.join("LoRA")),
        Some(base.join("loras")),
    ]
    .into_iter()
    .flatten()
    {
        if candidate.is_dir() {
            return candidate.to_string_lossy().to_string();
        }
    }
    base.join("LoRA").to_string_lossy().to_string()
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

/// RustingStrata 1.8.2, RTX 3050 Laptop, 4 GiB. See docs/profile-bench.md.
fn measured_profiles() -> Vec<Profile> {
    // Name, KV format, context in Ki tokens, MTP, chunk, prefill, decode, note.
    #[rustfmt::skip]
    let rows = [
        ("Q2-16K", "q2", 16, true, 512, 462.1, 50.8, ""),
        ("Q2-16K-D", "q2", 16, true, 128, 187.3, 53.8, "Fastest measured decode"),
        ("Q2-16K-P", "q2", 16, true, 2048, 809.1, 44.9, "Fast prefill for long prompts"),
        ("Q2-16K-0", "q2", 16, false, 512, 450.4, 39.4, ""),
        ("Q2-16K-0-P", "q2", 16, false, 2048, 824.6, 35.3, "Fast prefill for long prompts"),
        ("Q2-32K", "q2", 32, true, 512, 457.4, 50.4, ""),
        ("Q2-32K-P", "q2", 32, true, 2048, 809.2, 44.0, "Fast prefill for long prompts"),
        ("Q2-32K-0", "q2", 32, false, 512, 464.0, 38.5, ""),
        ("Q2-32K-0-P", "q2", 32, false, 2048, 803.7, 34.2, "Fast prefill for long prompts"),
        ("Q2-48K", "q2", 48, true, 512, 460.3, 48.3, ""),
        ("Q2-48K-P", "q2", 48, true, 1536, 646.6, 44.0, "Fast prefill for long prompts"),
        ("Q2-48K-0", "q2", 48, false, 512, 464.4, 37.6, ""),
        ("Q2-48K-0-P", "q2", 48, false, 2048, 823.3, 33.1, "Fast prefill for long prompts"),
        ("Q2-64K", "q2", 64, true, 512, 461.3, 47.8, ""),
        ("Q2-64K-P", "q2", 64, true, 1536, 649.5, 42.7, "Fast prefill for long prompts"),
        ("Q2-64K-0", "q2", 64, false, 512, 464.9, 37.0, ""),
        ("Q2-64K-0-P", "q2", 64, false, 2048, 823.1, 32.3, "Fast prefill for long prompts"),
        ("Q2-96K", "q2", 96, true, 512, 450.7, 43.3, ""),
        ("Q2-96K-P", "q2", 96, true, 1024, 634.0, 41.9, "Fast prefill for long prompts"),
        ("Q2-96K-0", "q2", 96, false, 512, 452.3, 34.5, ""),
        ("Q2-96K-0-P", "q2", 96, false, 1536, 658.3, 31.7, "Fast prefill for long prompts"),
        ("Q2-112K", "q2", 112, true, 512, 463.0, 44.1, ""),
        ("Q2-128K", "q2", 128, true, 256, 294.7, 41.6, ""),
        ("Q2-128K-P", "q2", 128, true, 384, 355.1, 42.5, "Fast prefill for long prompts"),
        ("Q2-128K-0", "q2", 128, false, 512, 465.7, 34.1, ""),
        ("Q2-128K-0-P", "q2", 128, false, 1024, 638.4, 30.9, "Fast prefill for long prompts"),
        ("Q2-136K", "q2", 136, true, 192, 232.2, 40.3, ""),
        ("Q2-144K", "q2", 144, true, 64, 105.7, 41.3, ""),
        ("Q2-160K-0", "q2", 160, false, 384, 358.7, 31.7, ""),
        ("Q2-176K-0", "q2", 176, false, 128, 176.4, 31.6, ""),
        ("Q2-180K-0", "q2", 180, false, 64, 108.3, 31.7, "Largest tested context"),
        ("Q4-16K", "q4", 16, true, 512, 469.9, 50.1, ""),
        ("Q4-16K-D", "q4", 16, true, 128, 189.5, 53.4, "Fast decode for long replies"),
        ("Q4-16K-P", "q4", 16, true, 2048, 814.3, 44.9, "Fast prefill for long prompts"),
        ("Q4-16K-0", "q4", 16, false, 512, 476.8, 39.5, ""),
        ("Q4-16K-0-P", "q4", 16, false, 2048, 838.7, 35.7, "Fastest measured prefill"),
        ("Q4-32K", "q4", 32, true, 512, 467.7, 49.3, ""),
        ("Q4-32K-P", "q4", 32, true, 2048, 819.3, 42.2, "Fast prefill for long prompts"),
        ("Q4-32K-0", "q4", 32, false, 512, 472.9, 38.3, ""),
        ("Q4-32K-0-P", "q4", 32, false, 2048, 831.9, 33.6, "Fast prefill for long prompts"),
        ("Q4-48K", "q4", 48, true, 512, 471.0, 46.4, ""),
        ("Q4-48K-P", "q4", 48, true, 1536, 664.5, 43.1, "Fast prefill for long prompts"),
        ("Q4-48K-0", "q4", 48, false, 512, 472.9, 37.3, ""),
        ("Q4-48K-0-P", "q4", 48, false, 2048, 832.6, 32.5, "Fast prefill for long prompts"),
        ("Q4-64K", "q4", 64, true, 512, 465.8, 45.2, ""),
        ("Q4-64K-D", "q4", 64, true, 128, 184.2, 46.9, "Fast decode for long replies"),
        ("Q4-64K-P", "q4", 64, true, 1024, 645.0, 43.9, "Fast prefill for long prompts"),
        ("Q4-64K-0", "q4", 64, false, 512, 471.6, 36.5, ""),
        ("Q4-64K-0-P", "q4", 64, false, 1536, 671.7, 32.9, "Fast prefill for long prompts"),
        ("Q4-80K", "q4", 80, true, 512, 468.9, 43.2, ""),
        ("Q4-96K", "q4", 96, true, 256, 302.8, 42.7, ""),
        ("Q4-96K-0", "q4", 96, false, 512, 468.4, 33.9, ""),
        ("Q4-96K-0-P", "q4", 96, false, 768, 544.5, 32.3, "Fast prefill for long prompts"),
        ("Q4-100K", "q4", 100, true, 128, 179.5, 42.3, ""),
        ("Q4-104K", "q4", 104, true, 64, 106.5, 42.0, ""),
        ("Q4-112K-0", "q4", 112, false, 512, 472.1, 31.7, ""),
        ("Q4-120K-0", "q4", 120, false, 256, 303.7, 32.0, ""),
        ("Q4-128K-0", "q4", 128, false, 128, 177.4, 30.5, ""),
        ("Q4-128K-0-P", "q4", 128, false, 160, 206.6, 30.0, "Fast prefill for long prompts"),
        ("Q4-132K-0", "q4", 132, false, 64, 109.0, 31.6, ""),
    ];
    rows.into_iter()
        .map(
            |(name, kv, size, mtp, chunk, prefill, decode, note)| Profile {
                name: name.into(),
                ctx: size * 1024,
                kv: kv.into(),
                mtp,
                chunk,
                prefill_tok_s: prefill,
                decode_tok_s: decode,
                quality_pct: if kv == "q2" { 97.4 } else { 100.0 },
                note: note.into(),
                ..Profile::default()
            },
        )
        .collect()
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
            extra_models_dirs: Vec::new(),
            custom_models: Vec::new(),
            lora_dir,
            model: default_model(&models),
            addr: "127.0.0.1:8080".to_string(),
            state_dir: state.clone(),
            log_file: format!("{state}/serve.log"),
            serve_profile: "Q4-64K".to_string(),
            opencode_output: None,
            opencode_config_path: None,
            opencode_auto: true,
            backend: default_backend(),
            gpu_devices: default_gpu_devices(),
            layer_split: None,
            cpu_threads: None,
            max_ram_mb: None,
            llama_gpu_layers: None,
            llama_flash_attn: default_flash_attn(),
            rustingstrata_bin: None,
            llama_server_bin: None,
            llama_puli_bin: None,
            extra_strata_args: None,
            extra_llama_args: None,
            vision: true,
            mtp: true,
            mtp_drafts: 1,
            lora,
            lora_off: Vec::new(),
            lora_scale: 1.0,
            renderer: default_renderer(),
            vram_margin_mb: 0,
            ram_margin_mb: 0,
            cache_ram_mb: None,
            gpu_profile: String::new(),
            tune_kvs: default_tune_kvs(),
            tune_contexts_k: default_tune_contexts(),
            tune_mtp_on: true,
            tune_mtp_off: true,
            tune_host_kv: true,
            tune_find_max_ctx: true,
            tune_realistic_prompt: true,
            bench_prompt_file: None,
            tune_targets: TuneTargets::default(),
            sampling: SamplingConfig::default(),
            power: PowerConfig::default(),
            model_tables: BTreeMap::new(),
            profiles: measured_profiles(),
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
    if !tokens.is_finite() || tokens.round() < 1. || tokens.round() > u32::MAX as f64 {
        return None;
    }
    Some(tokens.round() as u32)
}

/// Portable home directory resolution for any user/machine (never hardcodes a username).
pub fn user_home() -> String {
    std::env::var("HOME")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            std::env::var("USERPROFILE")
                .ok()
                .filter(|s| !s.trim().is_empty())
        })
        .or_else(|| {
            std::env::current_dir()
                .ok()
                .map(|p| p.to_string_lossy().to_string())
        })
        .unwrap_or_else(|| ".".to_string())
}

fn home() -> String {
    user_home()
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
    if !tokens.is_finite() || tokens.round() < 1. || tokens.round() > u32::MAX as f64 {
        return None;
    }
    Some(tokens.round() as u32)
}

impl Config {
    pub fn path() -> PathBuf {
        PathBuf::from(format!("{}/.config/brain/config.toml", home()))
    }

    /// Re-read profiles before launching or saving a selection. The CLI may
    /// have edited the file while the window was open.
    pub fn reload_profiles(&mut self, selected: &str) -> Result<usize> {
        self.replace_profiles(&std::fs::read_to_string(Self::path())?, selected)
    }

    fn replace_profiles(&mut self, text: &str, selected: &str) -> Result<usize> {
        #[derive(Deserialize)]
        struct Table {
            #[serde(default)]
            profiles: Vec<Profile>,
            #[serde(default)]
            serve_profile: String,
            #[serde(default)]
            model_tables: BTreeMap<String, ModelTable>,
        }
        let table: Table = toml::from_str(text)?;
        // the active model's own table wins over the top-level copy, which
        // may belong to another model after a CLI switch
        let (profiles, serve_profile) = match table.model_tables.get(&self.model) {
            Some(entry) if !entry.profiles.is_empty() => {
                (entry.profiles.clone(), entry.serve_profile.clone())
            }
            _ => (table.profiles, table.serve_profile),
        };
        let index = profiles
            .iter()
            .position(|p| p.name == selected)
            .with_context(|| format!("Profile {selected} is missing from config.toml"))?;
        self.profiles = profiles;
        if !serve_profile.is_empty() && self.profile(&serve_profile).is_some() {
            self.serve_profile = serve_profile;
        }
        Ok(index)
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
        // A parse error must never trigger migration writes to the original file.
        let loaded = std::fs::read_to_string(&path)
            .map_err(anyhow::Error::from)
            .and_then(|text| Ok(toml::from_str::<Config>(&text)?));
        match loaded {
            Ok(mut cfg) => {
                cfg.restore_active_table();
                cfg.fill_in_the_gaps();
                Ok(cfg)
            }
            Err(e) => {
                eprintln!(
                    "brain: could not load {} ({e}). Using defaults.",
                    path.display()
                );
                Ok(Config::default())
            }
        }
    }

    /// Fill missing defaults on older config files without resurrecting profiles
    /// the user replaced or tuned for another GPU.
    fn fill_in_the_gaps(&mut self) {
        let mut changed = false;
        if self.profiles.is_empty() {
            self.profiles = measured_profiles();
            changed = true;
        }
        for p in self.profiles.iter_mut() {
            if p.effort.is_empty() {
                p.effort = "high".into();
                changed = true;
            }
            if p.quality_pct == 0.0 {
                p.quality_pct = Profile::quality_for_kv(&p.kv);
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
        if self.lora_dir.is_empty() {
            self.lora_dir = default_lora_dir(&self.models_dir);
            changed = true;
        }
        if self.model.is_empty() || !std::path::Path::new(&self.model).exists() {
            let found = self
                .found()
                .into_iter()
                .find(|m| m.kind == crate::models::Kind::Base)
                .map(|m| m.path.to_string_lossy().to_string())
                .unwrap_or_default();
            if !found.is_empty() && found != self.model {
                self.stash_active_table();
                self.model = found;
                if self
                    .model_tables
                    .get(&self.model)
                    .and_then(|t| t.sampling.as_ref())
                    .is_none()
                {
                    self.sampling = SamplingConfig::default();
                }
                self.restore_active_table();
                changed = true;
            }
        }

        // ---- the adapters -------------------------------------------------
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
        // the active table goes into the map under the active model, so the
        // file always holds every model's own profiles and tuning settings
        let mut snapshot = self.clone();
        snapshot.stash_active_table();
        std::fs::write(&path, toml::to_string_pretty(&snapshot)?)
            .with_context(|| format!("writing {}", path.display()))?;
        Ok(())
    }

    /// Copy the active model's profile table, tuning settings, and sampling
    /// parameters into `model_tables` under the active model's path.
    fn stash_active_table(&mut self) {
        if self.model.is_empty() {
            return;
        }
        let table = ModelTable {
            serve_profile: self.serve_profile.clone(),
            profiles: self.profiles.clone(),
            tune_kvs: Some(self.tune_kvs.clone()),
            tune_contexts_k: Some(self.tune_contexts_k.clone()),
            tune_mtp_on: Some(self.tune_mtp_on),
            tune_mtp_off: Some(self.tune_mtp_off),
            tune_host_kv: Some(self.tune_host_kv),
            tune_find_max_ctx: Some(self.tune_find_max_ctx),
            tune_realistic_prompt: Some(self.tune_realistic_prompt),
            bench_prompt_file: self.bench_prompt_file.clone(),
            tune_targets: Some(self.tune_targets.clone()),
            sampling: Some(self.sampling.clone()),
        };
        self.model_tables.insert(self.model.clone(), table);
    }

    /// Copy a stored model table into the active top-level fields.
    fn apply_table(&mut self, table: &ModelTable) {
        if !table.profiles.is_empty() {
            self.profiles = table.profiles.clone();
            if !table.serve_profile.is_empty()
                && self.profiles.iter().any(|p| p.name == table.serve_profile)
            {
                self.serve_profile = table.serve_profile.clone();
            } else if self.profile(&self.serve_profile).is_none() {
                self.serve_profile = self.profiles[0].name.clone();
            }
        }
        if let Some(v) = &table.tune_kvs {
            self.tune_kvs = v.clone();
        }
        if let Some(v) = &table.tune_contexts_k {
            self.tune_contexts_k = v.clone();
        }
        if let Some(v) = table.tune_mtp_on {
            self.tune_mtp_on = v;
        }
        if let Some(v) = table.tune_mtp_off {
            self.tune_mtp_off = v;
        }
        if let Some(v) = table.tune_host_kv {
            self.tune_host_kv = v;
        }
        if let Some(v) = table.tune_find_max_ctx {
            self.tune_find_max_ctx = v;
        }
        if let Some(v) = table.tune_realistic_prompt {
            self.tune_realistic_prompt = v;
        }
        self.bench_prompt_file = table.bench_prompt_file.clone();
        if let Some(t) = &table.tune_targets {
            self.tune_targets = t.clone();
        }
        if let Some(s) = &table.sampling {
            self.sampling = s.clone();
        }
    }

    /// Restore the active model's table from `model_tables`, when it has one.
    fn restore_active_table(&mut self) {
        if let Some(table) = self.model_tables.get(&self.model).cloned() {
            self.apply_table(&table);
        }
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
        let old = std::mem::replace(&mut self.serve_profile, name.to_string());
        self.save().inspect_err(|_| self.serve_profile = old)
    }

    /// Remember whether the server should load the vision projector.
    pub fn set_vision(&mut self, on: bool) -> Result<()> {
        self.vision = on;
        self.save()
    }

    /// Remember whether Brain should automatically configure and revert OpenCode.
    pub fn set_opencode_auto(&mut self, on: bool) -> Result<()> {
        self.opencode_auto = on;
        self.save()
    }

    /// Remember whether the MTP draft head should be used.
    pub fn set_mtp(&mut self, on: bool) -> Result<()> {
        self.mtp = on;
        self.save()
    }

    /// Remember another model as the one the server runs.
    ///
    /// Each model keeps its own profiles, tuning settings, and sampling
    /// parameters: the active table is put away under the old model and the
    /// new model's table is restored. A model seen for the first time starts
    /// with one default profile and Auto sampling; the caller may generate a
    /// full matrix for it. Returns true when that default table was created.
    pub fn set_model(&mut self, model: &str) -> Result<bool> {
        if self.model == model {
            return Ok(false);
        }
        self.stash_active_table();
        self.model = model.to_string();
        let created = !self.model_tables.contains_key(model);
        if created {
            let engine = self.engine_for_model(std::path::Path::new(model));
            self.model_tables
                .insert(model.to_string(), default_model_table_for_engine(engine));
        } else if self
            .model_tables
            .get(model)
            .and_then(|t| t.sampling.as_ref())
            .is_none()
        {
            // Legacy model tables saved before per-model sampling start at Auto
            // instead of inheriting the previous model's settings.
            self.sampling = SamplingConfig::default();
        }
        self.restore_active_table();
        self.save()?;
        Ok(created)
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

    /// Remember the active model's default sampling parameters.
    pub fn set_sampling(&mut self, sampling: SamplingConfig) -> Result<()> {
        self.sampling = sampling;
        self.save()
    }

    /// Sampling parameters for a profile's target model.
    ///
    /// Uses `self.sampling` for the active model, or the target model's saved
    /// `ModelTable.sampling` when a profile overrides `model` (defaulting to
    /// Auto when that model has no saved sampling yet).
    pub fn profile_sampling(&self, profile: &Profile) -> SamplingConfig {
        let model = self.profile_model(profile);
        if model.is_empty() || model == self.model {
            return self.sampling.clone();
        }
        self.model_tables
            .get(&model)
            .and_then(|t| t.sampling.clone())
            .unwrap_or_default()
    }

    /// Remember the desired GPU and CPU power limit targets.
    pub fn set_power(&mut self, power: PowerConfig) -> Result<()> {
        self.power = power;
        self.save()
    }

    /// Remember how much VRAM to leave free for desktop applications (MiB).
    pub fn set_vram_margin(&mut self, mb: u64) -> Result<()> {
        self.vram_margin_mb = mb;
        self.save()
    }

    /// Remember how much host RAM to leave free for desktop applications (MiB).
    pub fn set_ram_margin(&mut self, mb: u64) -> Result<()> {
        self.ram_margin_mb = mb;
        self.save()
    }

    /// Remember which desktop Vulkan renderer the window uses.
    pub fn set_renderer(&mut self, renderer: &str) -> Result<()> {
        self.renderer = renderer.to_string();
        self.save()
    }

    /// Look up the saved `ModelEntry` for a model path (matching normalized first shard).
    pub fn model_entry(&self, path: &std::path::Path) -> Option<&ModelEntry> {
        let needle = crate::models::first_shard(path);
        self.custom_models.iter().find(|e| {
            let ep = crate::models::first_shard(std::path::Path::new(&e.path));
            ep == needle || e.path == needle
        })
    }

    /// True when `path` is registered in `custom_models` and not already discovered
    /// via `models_dir` or `extra_models_dirs`.
    pub fn is_custom_only_model(&self, path: &std::path::Path) -> bool {
        let needle = std::path::PathBuf::from(crate::models::first_shard(path));
        if self.model_entry(&needle).is_none() {
            return false;
        }
        !self.discovered_in_dirs().iter().any(|m| m.path == needle)
    }

    /// Display name for a model path: custom entry name if set, otherwise GGUF group name.
    pub fn model_display_name(&self, path: &std::path::Path) -> String {
        if let Some(custom) = self
            .model_entry(path)
            .and_then(|e| e.name.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return custom.to_string();
        }
        crate::models::name_of(path)
    }

    /// Effective inference engine for `path`, honoring any per-model `ModelEntry` override.
    pub fn engine_for_model(&self, path: &std::path::Path) -> crate::server::Engine {
        match self
            .model_entry(path)
            .and_then(ModelEntry::normalized_engine)
        {
            Some("rustingstrata") => crate::server::Engine::RustingStrata,
            Some("llama-server") | Some("llama-puli") => crate::server::Engine::LlamaServer,
            _ => crate::server::Engine::for_model(path),
        }
    }

    /// Human-readable engine binary label for `path` (`rustingstrata`, `llama-server`, or `llama-puli`).
    pub fn engine_label_for_model(&self, path: &std::path::Path) -> &'static str {
        match self
            .model_entry(path)
            .and_then(ModelEntry::normalized_engine)
        {
            Some("rustingstrata") => "rustingstrata",
            Some("llama-server") => crate::server::LLAMA_SERVER_BIN,
            Some("llama-puli") => crate::server::LLAMA_PULI_BIN,
            _ => crate::server::Engine::label_for_model(path),
        }
    }

    /// Llama binary name (`llama-server` or `llama-puli`) for `path`.
    pub fn llama_bin_for_model(&self, path: &std::path::Path) -> &'static str {
        match self
            .model_entry(path)
            .and_then(ModelEntry::normalized_engine)
        {
            Some("llama-puli") => crate::server::LLAMA_PULI_BIN,
            Some("llama-server") => crate::server::LLAMA_SERVER_BIN,
            _ => crate::server::llama_bin_for_model(path),
        }
    }

    /// Resolved executable path for `rustingstrata`, honoring `rustingstrata_bin`.
    pub fn rustingstrata_cmd(&self) -> String {
        if let Some(custom) = self
            .rustingstrata_bin
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return custom.to_string();
        }
        crate::server::rustingstrata_cmd()
    }

    /// Resolved executable path for a llama.cpp-backed model, honoring custom binary overrides
    /// (`llama_server_bin` / `llama_puli_bin`) and `ModelEntry.engine`.
    pub fn llama_server_cmd_for(&self, path: &std::path::Path) -> String {
        let bin = self.llama_bin_for_model(path);
        let custom = if bin == crate::server::LLAMA_PULI_BIN {
            self.llama_puli_bin.as_deref()
        } else {
            self.llama_server_bin.as_deref()
        };
        if let Some(cmd) = custom.map(str::trim).filter(|s| !s.is_empty()) {
            return cmd.to_string();
        }
        crate::server::llama_server_cmd_for_bin(bin)
    }

    /// Normalized inference backend (`"auto"`, `"cuda"`, `"vulkan"`, `"hip"`, or `"cpu"`).
    pub fn normalized_backend(&self) -> &'static str {
        match self.backend.trim().to_ascii_lowercase().as_str() {
            "cuda" => "cuda",
            "vulkan" | "vk" => "vulkan",
            "hip" | "rocm" => "hip",
            "cpu" | "none" => "cpu",
            _ => "auto",
        }
    }

    /// Normalized GPU device selector (defaults to `"0"` when blank).
    pub fn effective_gpu_devices(&self) -> String {
        let trimmed = self.gpu_devices.trim();
        if trimmed.is_empty() {
            "0".to_string()
        } else {
            trimmed.to_string()
        }
    }

    /// Normalized Flash Attention mode for `llama-server` (`"on"`, `"auto"`, or `"off"`).
    pub fn effective_flash_attn(&self) -> &'static str {
        match self.llama_flash_attn.trim().to_ascii_lowercase().as_str() {
            "off" | "false" | "0" => "off",
            "auto" => "auto",
            _ => "on",
        }
    }

    /// Effective `--n-gpu-layers` for `llama-server` (`0` in CPU mode, else configured value or `999`).
    pub fn effective_llama_gpu_layers(&self) -> u32 {
        if self.normalized_backend() == "cpu" {
            0
        } else {
            self.llama_gpu_layers.unwrap_or(999)
        }
    }

    /// Resolved path to OpenCode's JSON config file.
    pub fn opencode_config_path_buf(&self) -> PathBuf {
        crate::opencode::resolve_config_path(self.opencode_config_path.as_deref())
    }

    /// Extra binary basenames configured by the user (for detecting custom-named server processes).
    pub fn custom_server_bins(&self) -> Vec<String> {
        let mut bins = Vec::new();
        for raw in [
            self.rustingstrata_bin.as_deref(),
            self.llama_server_bin.as_deref(),
            self.llama_puli_bin.as_deref(),
        ]
        .into_iter()
        .flatten()
        {
            if let Some(name) = std::path::Path::new(raw.trim())
                .file_name()
                .and_then(|n| n.to_str())
                .filter(|s| !s.is_empty())
            {
                let s = name.to_string();
                if !bins.contains(&s) {
                    bins.push(s);
                }
            }
        }
        bins
    }

    /// Remember the server bind address (`HOST:PORT`).
    pub fn set_addr(&mut self, addr: &str) -> Result<()> {
        let trimmed = addr.trim();
        anyhow::ensure!(
            !trimmed.is_empty() && trimmed.contains(':'),
            "Server address must be HOST:PORT (e.g. 127.0.0.1:8080)"
        );
        self.addr = trimmed.to_string();
        self.save()
    }

    /// Remember the server log file path.
    pub fn set_log_file(&mut self, path: &str) -> Result<()> {
        let trimmed = path.trim();
        anyhow::ensure!(!trimmed.is_empty(), "Log file path cannot be empty");
        self.log_file = trimmed.to_string();
        self.save()
    }

    /// Remember the compute backend (`auto`, `cuda`, `vulkan`, `hip`, or `cpu`).
    pub fn set_backend(&mut self, backend: &str) -> Result<()> {
        let norm = match backend.trim().to_ascii_lowercase().as_str() {
            "auto" => "auto",
            "cuda" => "cuda",
            "vulkan" | "vk" => "vulkan",
            "hip" | "rocm" => "hip",
            "cpu" | "none" => "cpu",
            other => {
                anyhow::bail!("Unknown backend '{other}' (use auto, cuda, vulkan, hip, or cpu)")
            }
        };
        self.backend = norm.to_string();
        self.save()
    }

    /// Remember the GPU device index(es) or backend device names.
    pub fn set_gpu_devices(&mut self, devices: &str) -> Result<()> {
        let trimmed = devices.trim();
        self.gpu_devices = if trimmed.is_empty() {
            "0".to_string()
        } else {
            trimmed.to_string()
        };
        self.save()
    }

    /// Remember the multi-GPU layer split ratio (`None` for automatic proportional split).
    pub fn set_layer_split(&mut self, split: Option<String>) -> Result<()> {
        self.layer_split = split
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        self.save()
    }

    /// Remember the CPU thread override (`None` = engine auto/calibrated).
    pub fn set_cpu_threads(&mut self, threads: Option<u32>) -> Result<()> {
        self.cpu_threads = threads.filter(|&n| n > 0);
        self.save()
    }

    /// Remember the host prefix cache RAM budget in MiB (`None` = engine default).
    pub fn set_cache_ram(&mut self, mb: Option<u64>) -> Result<()> {
        self.cache_ram_mb = mb;
        self.save()
    }

    /// Remember the absolute host RAM cap in MiB (`None` = use `ram_margin_mb`).
    pub fn set_max_ram(&mut self, mb: Option<u64>) -> Result<()> {
        self.max_ram_mb = mb.filter(|&n| n > 0);
        self.save()
    }

    /// Remember the `llama-server` GPU layer offload override (`None` = 999 all layers).
    pub fn set_llama_gpu_layers(&mut self, layers: Option<u32>) -> Result<()> {
        self.llama_gpu_layers = layers;
        self.save()
    }

    /// Remember the `llama-server` Flash Attention mode (`on`, `auto`, or `off`).
    pub fn set_llama_flash_attn(&mut self, mode: &str) -> Result<()> {
        let norm = match mode.trim().to_ascii_lowercase().as_str() {
            "on" | "true" | "1" => "on",
            "auto" => "auto",
            "off" | "false" | "0" => "off",
            other => anyhow::bail!("Unknown flash-attn mode '{other}' (use on, auto, or off)"),
        };
        self.llama_flash_attn = norm.to_string();
        self.save()
    }

    /// Remember the OpenCode reply token cap (`None` = auto based on context).
    pub fn set_opencode_output(&mut self, tokens: Option<u32>) -> Result<()> {
        self.opencode_output = tokens.filter(|&n| n > 0);
        self.save()
    }

    /// Remember an optional custom path to `opencode.json` (`None` = default path).
    pub fn set_opencode_config_path(&mut self, path: Option<String>) -> Result<()> {
        self.opencode_config_path = path.map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
        self.save()
    }

    /// Remember an optional custom benchmark prompt file (`None` = built-in corpus).
    pub fn set_bench_prompt_file(&mut self, path: Option<String>) -> Result<()> {
        self.bench_prompt_file = path.map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
        self.save()
    }

    /// Whether `--swa-full` should be passed to llama.cpp for `path`.
    pub fn swa_full_for_model(&self, path: &std::path::Path) -> bool {
        self.model_entry(path)
            .and_then(|e| e.swa_full)
            .unwrap_or_else(|| crate::models::is_tq1_g(path))
    }

    /// Engine used by the active model.
    pub fn active_engine(&self) -> crate::server::Engine {
        let model = self.model_path();
        self.engine_for_model(std::path::Path::new(&model))
    }

    /// Engine used by a specific profile's model.
    pub fn profile_engine(&self, profile: &Profile) -> crate::server::Engine {
        let model = self.profile_model(profile);
        let first = crate::models::first_shard(std::path::Path::new(&model));
        self.engine_for_model(std::path::Path::new(&first))
    }

    /// All configured model scan folders (`models_dir` followed by unique `extra_models_dirs`).
    pub fn all_models_dirs(&self) -> Vec<String> {
        let mut out = Vec::new();
        if !self.models_dir.trim().is_empty() {
            out.push(self.models_dir.trim().to_string());
        }
        for d in &self.extra_models_dirs {
            let trimmed = d.trim();
            if !trimmed.is_empty() && !out.iter().any(|existing| existing == trimmed) {
                out.push(trimmed.to_string());
            }
        }
        out
    }

    /// Register or update a custom/configured model entry, returning its normalized first-shard path.
    pub fn upsert_model_entry(&mut self, entry: ModelEntry) -> Result<String> {
        let cleaned = entry.cleaned();
        anyhow::ensure!(!cleaned.path.is_empty(), "Model path cannot be empty");
        let path = cleaned.path.clone();
        let old_engine = self.engine_for_model(std::path::Path::new(&path));

        let is_discovered = self
            .discovered_in_dirs()
            .iter()
            .any(|m| m.path == std::path::Path::new(&path));
        if is_discovered && !cleaned.has_overrides() {
            self.custom_models.retain(|e| {
                let ep = crate::models::first_shard(std::path::Path::new(&e.path));
                ep != path && e.path != path
            });
        } else if let Some(existing) = self.custom_models.iter_mut().find(|e| {
            crate::models::first_shard(std::path::Path::new(&e.path)) == path || e.path == path
        }) {
            *existing = cleaned;
        } else {
            self.custom_models.push(cleaned);
        }

        let new_engine = self.engine_for_model(std::path::Path::new(&path));
        if old_engine != new_engine {
            self.adapt_model_for_engine(&path, new_engine);
        }
        self.save()?;
        Ok(path)
    }

    /// Remove a `ModelEntry` by normalized path (deleting a custom model or clearing overrides
    /// on an auto-discovered model). Returns `true` if an entry was removed.
    pub fn remove_model_entry(&mut self, path: &str) -> Result<bool> {
        let needle = crate::models::first_shard(std::path::Path::new(path.trim()));
        let old_engine = self.engine_for_model(std::path::Path::new(&needle));
        let before = self.custom_models.len();
        self.custom_models.retain(|e| {
            let ep = crate::models::first_shard(std::path::Path::new(&e.path));
            ep != needle && e.path != needle
        });
        if self.custom_models.len() == before {
            return Ok(false);
        }

        let still_discovered = self
            .discovered_in_dirs()
            .iter()
            .any(|m| m.path == std::path::Path::new(&needle));
        if still_discovered {
            let new_engine = self.engine_for_model(std::path::Path::new(&needle));
            if old_engine != new_engine {
                self.adapt_model_for_engine(&needle, new_engine);
            }
        } else if crate::models::first_shard(std::path::Path::new(&self.model)) == needle
            && let Some(fallback) = self
                .found()
                .into_iter()
                .find(|m| m.kind == crate::models::Kind::Base)
        {
            let next = fallback.path.to_string_lossy().to_string();
            let _ = self.set_model(&next);
            return Ok(true);
        }
        self.save()?;
        Ok(true)
    }

    /// Remap profile KV formats and `tune_kvs` when a model's engine changes so existing
    /// profiles remain launchable instead of failing with unsupported KV errors.
    fn adapt_model_for_engine(&mut self, model_path: &str, engine: crate::server::Engine) {
        let is_llama = engine == crate::server::Engine::LlamaServer;
        let fix_profile = |p: &mut Profile| {
            if is_llama {
                if let Some(mapped) = crate::server::map_llama_kv(&p.kv) {
                    p.kv = mapped.to_string();
                } else {
                    p.kv = "q4_0".into();
                }
                if let Some(ref k) = p.k {
                    p.k = Some(crate::server::map_llama_kv(k).unwrap_or("q4_0").to_string());
                }
                if let Some(ref v) = p.v {
                    p.v = Some(crate::server::map_llama_kv(v).unwrap_or("q4_0").to_string());
                }
                p.ple_rows = None;
                p.pin = false;
                p.prefill_cpu = false;
                p.fast_cpu = false;
            } else {
                p.kv = match p.kv.to_ascii_lowercase().as_str() {
                    "q4_0" | "q4_1" | "iq4_nl" | "q5_0" | "q5_1" => "q4".into(),
                    "q8_0" => "q8".into(),
                    "bf16" | "f32" => "f16".into(),
                    _ => p.kv.clone(),
                };
                p.k = None;
                p.v = None;
            }
            p.quality_pct = Profile::quality_for_kv(&p.kv);
        };

        let active_key = crate::models::first_shard(std::path::Path::new(&self.model));
        if active_key == model_path || self.model == model_path {
            for p in &mut self.profiles {
                fix_profile(p);
            }
            self.tune_kvs = self.enabled_tune_kvs_for(engine);
        }
        if let Some(table) = self.model_tables.get_mut(model_path) {
            for p in &mut table.profiles {
                fix_profile(p);
            }
            table.tune_kvs = Some(if is_llama {
                default_llama_tune_kvs()
            } else {
                default_tune_kvs()
            });
        }
    }

    pub fn set_models_dir(&mut self, dir: &str) -> Result<()> {
        let trimmed = dir.trim();
        anyhow::ensure!(!trimmed.is_empty(), "Models folder cannot be empty");
        self.models_dir = trimmed.to_string();
        self.extra_models_dirs.retain(|d| d.trim() != trimmed);
        self.save()
    }

    pub fn add_extra_models_dir(&mut self, dir: &str) -> Result<bool> {
        let trimmed = dir.trim();
        anyhow::ensure!(!trimmed.is_empty(), "Folder path cannot be empty");
        if self.models_dir.trim() == trimmed
            || self.extra_models_dirs.iter().any(|d| d.trim() == trimmed)
        {
            return Ok(false);
        }
        self.extra_models_dirs.push(trimmed.to_string());
        self.save()?;
        Ok(true)
    }

    pub fn remove_extra_models_dir(&mut self, dir: &str) -> Result<bool> {
        let trimmed = dir.trim();
        let before = self.extra_models_dirs.len();
        self.extra_models_dirs.retain(|d| d.trim() != trimmed);
        if self.extra_models_dirs.len() == before {
            return Ok(false);
        }
        self.save()?;
        Ok(true)
    }

    pub fn set_lora_dir(&mut self, dir: &str) -> Result<()> {
        let trimmed = dir.trim();
        anyhow::ensure!(!trimmed.is_empty(), "LoRA folder cannot be empty");
        self.lora_dir = trimmed.to_string();
        self.save()
    }

    /// Enabled KV cache quantizations in canonical order for `engine`.
    pub fn enabled_tune_kvs_for(&self, engine: crate::server::Engine) -> Vec<String> {
        let is_llama = engine == crate::server::Engine::LlamaServer;
        let allowed = if is_llama {
            ALL_LLAMA_KV_FORMATS
        } else {
            ALL_KV_FORMATS
        };
        let mut out = Vec::new();
        for raw in &self.tune_kvs {
            let candidate = if is_llama {
                crate::server::map_llama_kv(raw).unwrap_or("")
            } else {
                raw.as_str()
            };
            if let Some(&canonical) = allowed.iter().find(|&&k| k.eq_ignore_ascii_case(candidate))
                && !out.iter().any(|existing: &String| existing == canonical)
            {
                out.push(canonical.to_string());
            }
        }
        out.sort_by_key(|k| allowed.iter().position(|&a| a == k).unwrap_or(usize::MAX));
        if out.is_empty() {
            out = if is_llama {
                default_llama_tune_kvs()
            } else {
                default_tune_kvs()
            };
        }
        out
    }

    /// Enabled KV cache quantizations in canonical order for the active engine.
    pub fn enabled_tune_kvs(&self) -> Vec<String> {
        self.enabled_tune_kvs_for(self.active_engine())
    }

    /// Enabled context sizes (in Ki tokens) sorted ascending and deduplicated.
    pub fn enabled_tune_contexts_k(&self) -> Vec<u32> {
        let mut out: Vec<u32> = self
            .tune_contexts_k
            .iter()
            .copied()
            .filter(|&k| k > 0)
            .collect();
        out.sort_unstable();
        out.dedup();
        if out.is_empty() {
            out = default_tune_contexts();
        }
        out
    }

    /// Toggle a KV format for profile generation and auto-tuning (keeps at least one enabled).
    pub fn toggle_tune_kv(&mut self, kv: &str) -> Result<bool> {
        self.toggle_tune_kv_for(self.active_engine(), kv)
    }

    pub fn toggle_tune_kv_for(&mut self, engine: crate::server::Engine, kv: &str) -> Result<bool> {
        let allowed = if engine == crate::server::Engine::LlamaServer {
            ALL_LLAMA_KV_FORMATS
        } else {
            ALL_KV_FORMATS
        };
        let key = kv.trim().to_ascii_lowercase();
        let mut list = self.enabled_tune_kvs_for(engine);
        let enabled = if let Some(pos) = list.iter().position(|x| x == &key) {
            if list.len() <= 1 {
                return Ok(true);
            }
            list.remove(pos);
            false
        } else {
            list.push(key.clone());
            true
        };
        self.tune_kvs = allowed
            .iter()
            .filter(|&&k| list.iter().any(|x| x == k))
            .map(|&k| k.to_string())
            .collect();
        self.save()?;
        Ok(enabled)
    }

    /// Toggle a context size (in Ki tokens) for tuning (keeps at least one enabled).
    pub fn toggle_tune_context_k(&mut self, ctx_k: u32) -> Result<bool> {
        let mut list = self.enabled_tune_contexts_k();
        let enabled = if let Some(pos) = list.iter().position(|&x| x == ctx_k) {
            if list.len() <= 1 {
                return Ok(true);
            }
            list.remove(pos);
            false
        } else {
            list.push(ctx_k);
            true
        };
        list.sort_unstable();
        list.dedup();
        self.tune_contexts_k = list;
        self.save()?;
        Ok(enabled)
    }

    /// Toggle MTP ON or MTP OFF variants for tuning (keeps at least one enabled).
    pub fn toggle_tune_mtp(&mut self, on_variant: bool) -> Result<bool> {
        let enabled = if on_variant {
            if self.tune_mtp_on && !self.tune_mtp_off {
                return Ok(true);
            }
            self.tune_mtp_on = !self.tune_mtp_on;
            self.tune_mtp_on
        } else {
            if self.tune_mtp_off && !self.tune_mtp_on {
                return Ok(true);
            }
            self.tune_mtp_off = !self.tune_mtp_off;
            self.tune_mtp_off
        };
        self.save()?;
        Ok(enabled)
    }

    /// Toggle Host-RAM KV cache (`--kv-host all`) variants for tuning.
    pub fn toggle_tune_host_kv(&mut self) -> Result<bool> {
        self.tune_host_kv = !self.tune_host_kv;
        let val = self.tune_host_kv;
        self.save()?;
        Ok(val)
    }

    /// Toggle automatic max-context discovery after Full Matrix tuning.
    pub fn toggle_tune_find_max_ctx(&mut self) -> Result<bool> {
        self.tune_find_max_ctx = !self.tune_find_max_ctx;
        let val = self.tune_find_max_ctx;
        self.save()?;
        Ok(val)
    }

    pub fn toggle_tune_realistic_prompt(&mut self) -> Result<bool> {
        self.tune_realistic_prompt = !self.tune_realistic_prompt;
        let val = self.tune_realistic_prompt;
        self.save()?;
        Ok(val)
    }

    pub fn set_tune_targets(&mut self, targets: TuneTargets) -> Result<()> {
        self.tune_targets = targets;
        self.save()
    }

    /// Return a collision-free auto-generated name for `profile`, ignoring `ignore_name`.
    pub fn unique_auto_name(&self, profile: &Profile, ignore_name: Option<&str>) -> String {
        let taken = |cand: &str| {
            self.profiles
                .iter()
                .any(|p| p.name == cand && ignore_name != Some(p.name.as_str()))
        };
        let base = profile.auto_name();
        if !taken(&base) {
            return base;
        }
        let with_chunk = format!("{base}-c{}", profile.chunk);
        if !taken(&with_chunk) {
            return with_chunk;
        }
        let mut n = 2usize;
        loop {
            let cand = format!("{base}-{n}");
            if !taken(&cand) {
                return cand;
            }
            n += 1;
        }
    }

    /// Replace an existing profile in place (supporting renames), or upsert if not found.
    pub fn replace_profile(&mut self, old_name: Option<&str>, profile: Profile) -> usize {
        if let Some(orig) = old_name
            && let Some(idx) = self.profiles.iter().position(|p| p.name == orig)
        {
            self.profiles[idx] = profile;
            return idx;
        }
        self.upsert_profile(profile)
    }

    /// Insert a new profile or update an existing one with the same name.
    pub fn upsert_profile(&mut self, profile: Profile) -> usize {
        if let Some(idx) = self.profiles.iter().position(|p| p.name == profile.name) {
            self.profiles[idx] = profile;
            idx
        } else {
            self.profiles.push(profile);
            self.profiles.len() - 1
        }
    }

    /// Remove a profile by name, always keeping at least one profile.
    pub fn remove_profile(&mut self, name: &str) -> bool {
        if self.profiles.len() <= 1 {
            return false;
        }
        let before = self.profiles.len();
        self.profiles.retain(|p| p.name != name);
        if self.profiles.len() == before {
            return false;
        }
        if self.serve_profile == name
            && let Some(first) = self.profiles.first()
        {
            self.serve_profile = first.name.clone();
        }
        true
    }

    /// Replace or merge auto-generated profiles tailored to a GPU.
    pub fn apply_generated_profiles(
        &mut self,
        generated: Vec<Profile>,
        gpu_name: String,
        replace: bool,
    ) {
        if generated.is_empty() {
            return;
        }
        if replace {
            self.profiles = generated;
        } else {
            for p in generated {
                self.upsert_profile(p);
            }
        }
        if !gpu_name.is_empty() {
            self.gpu_profile = gpu_name;
        }
        if self.profile(&self.serve_profile).is_none() {
            let preferred = self
                .profiles
                .iter()
                .find(|p| p.name == "Balanced" || p.name == "Q4-64K" || p.goal == "balanced")
                .or_else(|| self.profiles.first());
            if let Some(p) = preferred {
                self.serve_profile = p.name.clone();
            }
        }
    }

    /// Effective VRAM margin in MiB for a profile (profile override or global).
    pub fn effective_vram_margin(&self, profile: &Profile) -> u64 {
        profile.vram_margin_mb.unwrap_or(self.vram_margin_mb)
    }

    /// Effective MTP draft count for a profile (profile override or global).
    pub fn effective_mtp_drafts(&self, profile: &Profile) -> u32 {
        profile.mtp_drafts.unwrap_or(self.mtp_drafts).max(1)
    }

    /// Which profile is a running server using? (matched on its flags)
    pub fn profile_of(&self, ctx: u32, kv: &str, chunk: u32, mtp: bool) -> Option<&Profile> {
        self.profile_of_detailed(ctx, kv, chunk, mtp, None, None)
    }

    /// Match a running server including optional host-KV and draft count details.
    pub fn profile_of_detailed(
        &self,
        ctx: u32,
        kv: &str,
        chunk: u32,
        mtp: bool,
        kv_host: Option<&str>,
        drafts: Option<u32>,
    ) -> Option<&Profile> {
        // Several profiles differ only in MTP, draft count, or host KV offload.
        self.profiles
            .iter()
            .filter(|p| p.ctx == ctx && p.kv == kv && p.chunk == chunk)
            .min_by_key(|p| {
                let host_mismatch = match kv_host {
                    Some(h) => p.kv_host.as_deref() != Some(h),
                    None => p.kv_host.as_deref().is_some_and(|h| !h.is_empty()),
                };
                let draft_mismatch = match drafts {
                    Some(d) if mtp => self.effective_mtp_drafts(p) != d,
                    _ => false,
                };
                (
                    p.mtp != mtp,
                    host_mismatch,
                    draft_mismatch,
                    p.name != self.serve_profile,
                )
            })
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

    /// Models discovered purely from `models_dir` and `extra_models_dirs`.
    fn discovered_in_dirs(&self) -> Vec<crate::models::Model> {
        let mut seen = std::collections::BTreeSet::<PathBuf>::new();
        let mut out = Vec::new();
        for dir in self.all_models_dirs() {
            for m in crate::models::discover(std::path::Path::new(&dir)) {
                if seen.insert(m.path.clone()) {
                    out.push(m);
                }
            }
        }
        out
    }

    /// The models, the draft heads, and the projectors on disk across `models_dir`,
    /// `extra_models_dirs`, and explicitly registered `custom_models`.
    pub fn found(&self) -> Vec<crate::models::Model> {
        let mut seen = std::collections::BTreeSet::<PathBuf>::new();
        let mut out = Vec::new();
        for m in self.discovered_in_dirs() {
            if seen.insert(m.path.clone()) {
                out.push(m);
            }
        }
        for entry in &self.custom_models {
            let p = std::path::Path::new(&entry.path);
            if let Some(m) = crate::models::inspect_file(p, Some(crate::models::Kind::Base))
                && seen.insert(m.path.clone())
            {
                out.push(m);
            }
            if let Some(parent) = p.parent() {
                for comp in crate::models::discover_companions_in(parent) {
                    if seen.insert(comp.path.clone()) {
                        out.push(comp);
                    }
                }
            }
            for (opt_path, kind) in [
                (entry.mtp_model.as_deref(), crate::models::Kind::Mtp),
                (entry.draft_model.as_deref(), crate::models::Kind::Draft),
                (entry.mmproj_model.as_deref(), crate::models::Kind::Mmproj),
            ] {
                if let Some(cp) = opt_path.filter(|s| !s.is_empty())
                    && let Some(comp) =
                        crate::models::inspect_file(std::path::Path::new(cp), Some(kind))
                    && seen.insert(comp.path.clone())
                {
                    out.push(comp);
                }
            }
        }
        out.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.path.cmp(&b.path)));
        out
    }

    /// The LoRA adapters that are on disk.
    pub fn found_adapters(&self) -> Vec<crate::models::Adapter> {
        crate::models::adapters(std::path::Path::new(&self.lora_dir))
    }

    /// The id the server reports in /v1/models: the custom alias if set, else the model name.
    ///
    /// A split model is called after the whole model, not after the shard
    /// the server is given.
    pub fn model_id(&self) -> String {
        let path = std::path::Path::new(&self.model);
        if let Some(custom) = self
            .model_entry(path)
            .and_then(|e| e.name.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return custom.to_string();
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            return "model".to_string();
        };
        crate::models::group_name(name)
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
        let p = std::path::Path::new(&path);
        if let Some(custom) = self
            .model_entry(p)
            .and_then(|e| e.name.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return custom.to_string();
        }
        match p.file_name().and_then(|n| n.to_str()) {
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
        let model = self.profile_model(profile);
        if let Some(explicit) = self
            .model_entry(std::path::Path::new(&model))
            .and_then(|e| e.mtp_model.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty() && std::path::Path::new(s).is_file())
        {
            return Some(crate::models::first_shard(std::path::Path::new(explicit)));
        }
        let found = self.found();
        crate::models::mtp_for(&found, &self.profile_family(profile))
            .map(|m| m.path.to_string_lossy().to_string())
    }

    /// The separate DFlash/DFlash2/EAGLE drafter that belongs to a profile's model.
    pub fn profile_draft_model(&self, profile: &Profile) -> Option<String> {
        let model = self.profile_model(profile);
        if let Some(explicit) = self
            .model_entry(std::path::Path::new(&model))
            .and_then(|e| e.draft_model.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty() && std::path::Path::new(s).is_file())
        {
            return Some(crate::models::first_shard(std::path::Path::new(explicit)));
        }
        let found = self.found();
        crate::models::draft_for_model(&found, std::path::Path::new(&model))
            .map(|m| m.path.to_string_lossy().to_string())
    }

    /// The projector that belongs to a profile's model.
    pub fn profile_mmproj_model(&self, profile: &Profile) -> Option<String> {
        let model = self.profile_model(profile);
        if let Some(explicit) = self
            .model_entry(std::path::Path::new(&model))
            .and_then(|e| e.mmproj_model.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty() && std::path::Path::new(s).is_file())
        {
            return Some(crate::models::first_shard(std::path::Path::new(explicit)));
        }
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
    fn each_model_keeps_its_own_profiles_and_tune_settings() {
        let mut cfg = Config {
            model: "/models/A.gguf".into(),
            profiles: vec![Profile {
                name: "A-32K".into(),
                ctx: 32768,
                kv: "q8".into(),
                ..Profile::default()
            }],
            serve_profile: "A-32K".into(),
            tune_kvs: vec!["q8".into()],
            tune_contexts_k: vec![32],
            tune_mtp_on: false,
            sampling: SamplingConfig {
                temp: Some(0.6),
                top_k: Some(20),
                ..SamplingConfig::default()
            },
            ..Config::default()
        };
        cfg.stash_active_table();

        // a model seen for the first time starts with its own default table
        cfg.model = "/models/B.gguf".into();
        cfg.model_tables
            .insert(cfg.model.clone(), default_model_table());
        cfg.restore_active_table();
        assert_eq!(cfg.serve_profile, "Q4-16K");
        assert_eq!(cfg.profiles.len(), 1);
        assert_eq!(cfg.tune_kvs, vec!["q2".to_string(), "q4".to_string()]);
        assert_eq!(cfg.tune_contexts_k, vec![16, 32, 64, 128, 256, 512]);
        assert!(cfg.tune_mtp_on);
        assert!(cfg.sampling.is_auto());

        // customize B's sampling independently of A
        cfg.sampling = SamplingConfig {
            temp: Some(1.0),
            min_p: Some(0.05),
            ..SamplingConfig::default()
        };

        // switching back brings A's table and sampling back
        cfg.stash_active_table();
        cfg.model = "/models/A.gguf".into();
        cfg.restore_active_table();
        assert_eq!(cfg.serve_profile, "A-32K");
        assert_eq!(cfg.profiles[0].kv, "q8");
        assert_eq!(cfg.tune_kvs, vec!["q8".to_string()]);
        assert_eq!(cfg.tune_contexts_k, vec![32]);
        assert!(!cfg.tune_mtp_on);
        assert_eq!(cfg.sampling.temp, Some(0.6));
        assert_eq!(cfg.sampling.top_k, Some(20));

        // profile targeting B resolves B's sampling even while A is active
        let b_profile = Profile {
            model: Some("/models/B.gguf".into()),
            ..Profile::default()
        };
        assert_eq!(cfg.profile_sampling(&b_profile).temp, Some(1.0));
        assert_eq!(cfg.profile_sampling(&b_profile).min_p, Some(0.05));
        let legacy_c = Profile {
            model: Some("/models/C.gguf".into()),
            ..Profile::default()
        };
        assert!(cfg.profile_sampling(&legacy_c).is_auto());

        // both tables survive a save/load round trip
        let text = toml::to_string_pretty(&cfg).unwrap();
        let back: Config = toml::from_str(&text).unwrap();
        assert_eq!(back.model_tables["/models/A.gguf"].serve_profile, "A-32K");
        assert_eq!(back.model_tables["/models/B.gguf"].serve_profile, "Q4-16K");
        assert_eq!(
            back.model_tables["/models/A.gguf"].tune_kvs.as_deref(),
            Some(&["q8".to_string()][..])
        );
        assert_eq!(
            back.model_tables["/models/A.gguf"]
                .sampling
                .as_ref()
                .and_then(|s| s.temp),
            Some(0.6)
        );
        assert_eq!(
            back.model_tables["/models/B.gguf"]
                .sampling
                .as_ref()
                .and_then(|s| s.temp),
            Some(1.0)
        );
    }

    #[test]
    fn old_configs_without_model_tables_still_load() {
        let cfg = Config {
            model: "/models/A.gguf".into(),
            ..Config::default()
        };
        let mut text = toml::to_string_pretty(&cfg).unwrap();
        // drop the new table section to mimic a pre-feature file
        text = text
            .lines()
            .filter(|l| !l.contains("model_tables"))
            .collect::<Vec<_>>()
            .join("\n");
        let back: Config = toml::from_str(&text).unwrap();
        assert!(back.model_tables.is_empty());
        assert!(!back.profiles.is_empty());
    }

    #[test]
    fn reload_picks_up_chunk_changes_and_preserves_selection_by_name() {
        let mut cfg = Config::default();
        let name = "Q4-128K-0";
        let mut disk = cfg.clone();
        disk.profiles.reverse();
        assert_eq!(disk.profile(name).unwrap().chunk, 128);
        cfg.profiles
            .iter_mut()
            .find(|p| p.name == name)
            .unwrap()
            .chunk = 256;
        let index = cfg
            .replace_profiles(&toml::to_string(&disk).unwrap(), name)
            .unwrap();
        assert_eq!(cfg.profiles[index].name, name);
        assert_eq!(cfg.profiles[index].chunk, 128);
        assert!(cfg.replace_profiles("profiles = []", name).is_err());
        assert_eq!(cfg.profiles[index].name, name);
    }

    #[test]
    fn bundled_profiles_round_trip_through_server_flags() {
        let cfg = Config::default();
        let mut names = std::collections::HashSet::new();
        for p in &cfg.profiles {
            assert!(names.insert(&p.name));
            assert!(p.prefill_tok_s > 0. && p.decode_tok_s > 0.);
            let active = cfg.profile_of(p.ctx, &p.kv, p.chunk, p.mtp).unwrap();
            assert_eq!(active.name, p.name);
            let selected = cfg.profile_for_context(&p.name).unwrap();
            assert_eq!(selected.name, p.name);
        }
    }

    #[test]
    fn distinguishes_mtp_variants() {
        let cfg = Config::default();
        assert_eq!(
            cfg.profile_of(32768, "q4", 512, true).unwrap().name,
            "Q4-32K"
        );
        assert_eq!(
            cfg.profile_of(32768, "q4", 512, false).unwrap().name,
            "Q4-32K-0"
        );
    }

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

    #[test]
    fn realistic_prompt_defaults_on_with_no_override() {
        let cfg = Config::default();
        assert!(cfg.tune_realistic_prompt);
        assert!(cfg.bench_prompt_file.is_none());
    }

    #[test]
    fn profile_auto_name_reflects_settings() {
        let base = Profile {
            ctx: 131072,
            kv: "q4".into(),
            mtp: true,
            goal: "balanced".into(),
            ..Profile::default()
        };
        assert_eq!(base.auto_name(), "Q4-128K");

        let no_mtp = Profile {
            ctx: 65536,
            mtp: false,
            ..base.clone()
        };
        assert_eq!(no_mtp.auto_name(), "Q4-64K-0");

        let host_kv = Profile {
            ctx: 262144,
            kv_host: Some("all".into()),
            ..base.clone()
        };
        assert_eq!(host_kv.auto_name(), "Q4-256K-HostKV");

        let speed = Profile {
            goal: "max-speed".into(),
            ..base.clone()
        };
        assert_eq!(speed.auto_name(), "Q4-128K-D");

        let prefill = Profile {
            goal: "max-prefill".into(),
            ..base
        };
        assert_eq!(prefill.auto_name(), "Q4-128K-P");
    }

    #[test]
    fn unique_auto_name_avoids_collisions_and_ignores_self() {
        let cfg = Config {
            profiles: vec![
                Profile {
                    name: "Q4-128K".into(),
                    ctx: 131072,
                    kv: "q4".into(),
                    chunk: 1024,
                    mtp: true,
                    goal: "balanced".into(),
                    ..Profile::default()
                },
                Profile {
                    name: "Q4-128K-c1024".into(),
                    ctx: 131072,
                    kv: "q4".into(),
                    chunk: 1024,
                    mtp: true,
                    goal: "balanced".into(),
                    ..Profile::default()
                },
            ],
            ..Config::default()
        };
        let cand = cfg.profiles[0].clone();
        assert_eq!(cfg.unique_auto_name(&cand, Some("Q4-128K")), "Q4-128K");
        assert_eq!(cfg.unique_auto_name(&cand, None), "Q4-128K-2");

        let diff_chunk = Profile { chunk: 512, ..cand };
        assert_eq!(cfg.unique_auto_name(&diff_chunk, None), "Q4-128K-c512");
    }

    #[test]
    fn replace_profile_renames_in_place() {
        let mut cfg = Config {
            profiles: vec![
                Profile {
                    name: "First".into(),
                    ..Profile::default()
                },
                Profile {
                    name: "Second".into(),
                    ..Profile::default()
                },
            ],
            ..Config::default()
        };
        let renamed = Profile {
            name: "Renamed".into(),
            ctx: 65536,
            ..Profile::default()
        };
        let idx = cfg.replace_profile(Some("First"), renamed);
        assert_eq!(idx, 0);
        assert_eq!(cfg.profiles.len(), 2);
        assert_eq!(cfg.profiles[0].name, "Renamed");
        assert_eq!(cfg.profiles[1].name, "Second");
    }

    #[test]
    fn sampling_config_defaults_format_and_round_trips() {
        let s = SamplingConfig::default();
        assert!(s.is_auto());
        assert_eq!(s.summary(), "Auto (GGUF defaults)");
        assert_eq!(SamplingConfig::format_f64(0.70), "0.7");
        assert_eq!(SamplingConfig::format_f64(0.0), "0");
        assert_eq!(SamplingConfig::format_f64(-0.0), "0");
        assert_eq!(SamplingConfig::format_f64(1.0), "1");
        assert_eq!(SamplingConfig::format_f64(0.95), "0.95");

        let a = SamplingConfig {
            temp: Some(0.6),
            top_k: Some(20),
            top_p: Some(0.95),
            min_p: Some(0.05),
            presence_penalty: Some(1.5),
            force_sampling: true,
            ..SamplingConfig::default()
        };
        let b = SamplingConfig {
            temp: Some(0.60001),
            ..a.clone()
        };
        assert!(!a.is_auto());
        assert!(a.approx_eq(&b));
        assert!(a.summary().contains("temp 0.6"));
        assert!(a.summary().contains("forced"));

        let cfg = Config {
            sampling: a.clone(),
            ..Config::default()
        };
        let serialized = toml::to_string(&cfg).unwrap();
        let decoded: Config = toml::from_str(&serialized).unwrap();
        assert!(decoded.sampling.approx_eq(&a));

        // Older configs without `[sampling]` deserialize cleanly to defaults.
        let legacy = toml::to_string(&Config::default())
            .unwrap()
            .replace("[sampling]\n", "");
        let decoded_legacy: Config = toml::from_str(&legacy).unwrap();
        assert!(decoded_legacy.sampling.is_auto());
    }

    #[test]
    fn power_config_defaults_and_round_trips() {
        let empty = PowerConfig::default();
        assert!(empty.is_empty());

        let p = PowerConfig {
            gpu_limit_w: Some(150),
            cpu_pl1_w: Some(45),
            cpu_pl2_w: Some(65),
            cpu_max_freq_mhz: Some(3600),
            cpu_turbo: Some(false),
            cpu_epp: Some("balance_power".into()),
        };
        assert!(!p.is_empty());

        let cfg = Config {
            power: p.clone(),
            ..Config::default()
        };
        let serialized = toml::to_string(&cfg).unwrap();
        let decoded: Config = toml::from_str(&serialized).unwrap();
        assert_eq!(decoded.power, p);

        let legacy = toml::to_string(&Config::default())
            .unwrap()
            .replace("[power]\n", "");
        let decoded_legacy: Config = toml::from_str(&legacy).unwrap();
        assert!(decoded_legacy.power.is_empty());
    }

    #[test]
    fn tune_targets_cap_constraints_and_summary() {
        let mut t = TuneTargets::default();
        assert!(t.is_default());
        assert_eq!(t.effective_prefill_cap(), None);

        t.min_prefill_tok_s = Some(600.0);
        t.prefill_optional_above_min = true;
        t.min_decode_tok_s = Some(55.0);
        t.decode_weight = 0.85;
        t.prefill_weight = 0.15;
        assert_eq!(t.effective_prefill_cap(), Some(600.0));
        assert!(t.summary().contains("prefill≥600 (cap)"));
        assert!(t.summary().contains("decode≥55"));

        let ok = Profile {
            prefill_tok_s: 620.0,
            decode_tok_s: 56.0,
            quality_pct: 100.0,
            works: true,
            ..Profile::default()
        };
        assert!(t.constraints_met(&ok));
        assert_eq!(t.constraint_deficit(&ok), 0.0);

        let low_p = Profile {
            prefill_tok_s: 450.0,
            ..ok
        };
        assert!(!t.constraints_met(&low_p));
        assert_eq!(t.missed_constraints(&low_p), vec!["prefill<600"]);
        assert!(t.constraint_deficit(&low_p) > 0.2);

        let serialized = toml::to_string(&t).unwrap();
        let back: TuneTargets = toml::from_str(&serialized).unwrap();
        assert_eq!(back, t);
    }

    #[test]
    fn custom_models_extra_dirs_engine_and_companion_overrides_work() {
        let root = std::env::temp_dir().join(format!(
            "brain-custom-models-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let dir_a = root.join("dir_a");
        let dir_b = root.join("dir_b/nested_org/model_x");
        let dir_c = root.join("standalone");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();
        std::fs::create_dir_all(&dir_c).unwrap();

        let m_a = dir_a.join("Alpha-7B-Q4_K_M.gguf");
        let m_b = dir_b.join("Beta-14B-Q4_K_M.gguf");
        let m_c1 = dir_c.join("Gamma-32B-Q4_K_M-00001-of-00002.gguf");
        let m_c2 = dir_c.join("Gamma-32B-Q4_K_M-00002-of-00002.gguf");
        let draft_c = dir_c.join("custom-drafter.gguf");
        let mmproj_c = dir_c.join("custom-vision.gguf");
        for f in [&m_a, &m_b, &m_c1, &m_c2, &draft_c, &mmproj_c] {
            std::fs::write(f, b"gguf").unwrap();
        }

        let mut cfg = Config {
            models_dir: dir_a.to_string_lossy().to_string(),
            extra_models_dirs: vec![root.join("dir_b").to_string_lossy().to_string()],
            model: m_a.to_string_lossy().to_string(),
            profiles: vec![Profile {
                name: "Q2-32K".into(),
                ctx: 32768,
                kv: "q2".into(),
                chunk: 1024,
                mtp: true,
                ..Profile::default()
            }],
            serve_profile: "Q2-32K".into(),
            custom_models: vec![
                // Point at shard 2 of 2 to verify automatic normalization to shard 1!
                ModelEntry {
                    path: m_c2.to_string_lossy().to_string(),
                    name: Some("Gamma Custom".into()),
                    engine: Some("llama-server".into()),
                    mtp_model: None,
                    draft_model: Some(draft_c.to_string_lossy().to_string()),
                    mmproj_model: Some(mmproj_c.to_string_lossy().to_string()),
                    swa_full: Some(true),
                }
                .cleaned(),
            ],
            ..Config::default()
        };

        // Shard 2 normalized to shard 1
        assert_eq!(cfg.custom_models[0].path, m_c1.to_string_lossy());
        assert_eq!(
            cfg.engine_for_model(&m_c1),
            crate::server::Engine::LlamaServer
        );
        assert_eq!(cfg.engine_label_for_model(&m_c1), "llama-server");
        assert!(cfg.swa_full_for_model(&m_c1));
        assert_eq!(cfg.model_display_name(&m_c1), "Gamma Custom");
        assert!(cfg.is_custom_only_model(&m_c1));
        assert!(!cfg.is_custom_only_model(&m_a));

        // found() discovers dir_a, nested extra dir_b, and custom standalone split model
        let found = cfg.found();
        let base_paths: Vec<PathBuf> = found
            .iter()
            .filter(|m| m.kind == crate::models::Kind::Base)
            .map(|m| m.path.clone())
            .collect();
        assert!(base_paths.contains(&m_a));
        assert!(base_paths.contains(&m_b));
        assert!(base_paths.contains(&m_c1));
        let gamma = found.iter().find(|m| m.path == m_c1).unwrap();
        assert_eq!(gamma.shards.len(), 2);
        assert_eq!(gamma.size, 8);

        // Explicit companions and alias work on profiles pointing at Gamma
        cfg.model = m_c1.to_string_lossy().to_string();
        assert_eq!(cfg.model_id(), "Gamma Custom");
        let p = Profile::default();
        assert_eq!(
            cfg.profile_draft_model(&p).as_deref(),
            Some(draft_c.to_string_lossy().as_ref())
        );
        assert_eq!(
            cfg.profile_mmproj_model(&p).as_deref(),
            Some(mmproj_c.to_string_lossy().as_ref())
        );

        // Switching engine adapts incompatible KV formats (q2 -> q4_0)
        cfg.adapt_model_for_engine(&m_c1.to_string_lossy(), crate::server::Engine::LlamaServer);
        assert_eq!(cfg.profiles[0].kv, "q4_0");
        assert_eq!(cfg.profiles[0].ple_rows, None);

        // Round-trip serialization preserves custom_models and extra_models_dirs
        let serialized = toml::to_string_pretty(&cfg).unwrap();
        let decoded: Config = toml::from_str(&serialized).unwrap();
        assert_eq!(decoded.extra_models_dirs, cfg.extra_models_dirs);
        assert_eq!(decoded.custom_models, cfg.custom_models);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn parse_shell_args_supports_quotes_and_escapes() {
        assert_eq!(
            parse_shell_args(r#"--arena --chat-template "/my dir/chat.jinja" --tag 'a b' --x\ y"#),
            vec![
                "--arena",
                "--chat-template",
                "/my dir/chat.jinja",
                "--tag",
                "a b",
                "--x y",
            ]
        );
        assert!(parse_shell_args("   ").is_empty());
    }

    #[test]
    fn portable_general_settings_round_trip_and_backward_compat() {
        // Minimal legacy TOML without any new hardware/binary fields must still parse cleanly.
        let legacy = r#"
models_dir = "/tmp/models"
model = "/tmp/models/demo.gguf"
addr = "127.0.0.1:8080"
state_dir = "/tmp/state"
log_file = "/tmp/state/serve.log"
serve_profile = "Q4-32K"

[[profiles]]
name = "Q4-32K"
ctx = 32768
kv = "q4"
chunk = 512
"#;
        let parsed: Config = toml::from_str(legacy).unwrap();
        assert_eq!(parsed.normalized_backend(), "auto");
        assert_eq!(parsed.effective_gpu_devices(), "0");
        assert_eq!(parsed.effective_flash_attn(), "on");
        assert_eq!(parsed.effective_llama_gpu_layers(), 999);
        assert!(parsed.layer_split.is_none());
        assert!(parsed.cpu_threads.is_none());
        assert!(parsed.extra_strata_args.is_none());

        // Custom general settings round-trip cleanly.
        let mut custom = parsed;
        custom.backend = "cpu".into();
        assert_eq!(custom.effective_llama_gpu_layers(), 0);
        custom.backend = "vulkan".into();
        custom.gpu_devices = "0,1".into();
        custom.layer_split = Some("40,60".into());
        custom.cpu_threads = Some(12);
        custom.max_ram_mb = Some(24576);
        custom.llama_gpu_layers = Some(32);
        custom.llama_flash_attn = "auto".into();
        custom.rustingstrata_bin = Some("/opt/strata/bin/rustingstrata".into());
        custom.llama_server_bin = Some("/opt/llama/bin/llama-server".into());
        custom.extra_strata_args = Some("--arena".into());
        custom.extra_llama_args = Some("--mlock".into());
        custom.opencode_config_path = Some("/tmp/custom-opencode.json".into());

        assert_eq!(custom.effective_llama_gpu_layers(), 32);
        assert_eq!(custom.rustingstrata_cmd(), "/opt/strata/bin/rustingstrata");
        assert_eq!(
            custom.llama_server_cmd_for(std::path::Path::new("/m/Muse-Glimmer.gguf")),
            "/opt/llama/bin/llama-server"
        );
        assert_eq!(
            custom.opencode_config_path_buf(),
            PathBuf::from("/tmp/custom-opencode.json")
        );

        let text = toml::to_string_pretty(&custom).unwrap();
        let decoded: Config = toml::from_str(&text).unwrap();
        assert_eq!(decoded.backend, "vulkan");
        assert_eq!(decoded.gpu_devices, "0,1");
        assert_eq!(decoded.layer_split.as_deref(), Some("40,60"));
        assert_eq!(decoded.cpu_threads, Some(12));
        assert_eq!(decoded.max_ram_mb, Some(24576));
        assert_eq!(decoded.llama_gpu_layers, Some(32));
        assert_eq!(decoded.llama_flash_attn, "auto");
        assert_eq!(
            decoded.rustingstrata_bin.as_deref(),
            Some("/opt/strata/bin/rustingstrata")
        );
        assert_eq!(decoded.extra_strata_args.as_deref(), Some("--arena"));
        assert_eq!(decoded.extra_llama_args.as_deref(), Some("--mlock"));
        assert_eq!(
            decoded.opencode_config_path.as_deref(),
            Some("/tmp/custom-opencode.json")
        );
    }
}
