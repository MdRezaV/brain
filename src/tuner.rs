//! Hardware-aware profile generation and real-hardware auto-tuning.
//!
//! Generates tailored profile matrices for the detected GPU + desktop VRAM reserve,
//! filtered by the user's selected KV quantizations, contexts, and MTP variants,
//! and runs `rustingstrata bench --json-out` sweeps to auto-tune for peak decode,
//! peak prefill, balanced use, full matrix sweeps, and exact max-context discovery.

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

use crate::config::{Config, Profile, TuneTargets};
use crate::sys::SysInfo;

/// Detected hardware snapshot used to size VRAM budgets and generate profiles.
#[derive(Debug, Clone)]
pub struct HardwareProfile {
    pub gpu_name: String,
    pub vram_total_mb: u64,
    pub vram_reserved_mb: u64,
    pub vram_margin_mb: u64,
    pub ai_budget_mb: u64,
    pub ram_total_mb: u64,
    pub cores: u32,
    pub has_igpu: bool,
    pub has_mtp: bool,
    pub is_llama: bool,
}

impl HardwareProfile {
    pub fn from_sys(info: &SysInfo, cfg: &Config) -> Self {
        let ram_total_mb = info.ram_total / (1024 * 1024);
        let cores = info.cores.trim().parse::<u32>().unwrap_or(4).max(1);
        let is_llama = cfg.active_engine() == crate::server::Engine::LlamaServer;
        let probe_profile = Profile::default();
        let has_mtp = if is_llama {
            cfg.profile_draft_model(&probe_profile).is_some()
        } else {
            cfg.profile_mtp_model(&probe_profile).is_some()
                || cfg.profile_draft_model(&probe_profile).is_some()
        };
        Self {
            gpu_name: if info.gpu_name.is_empty() {
                "NVIDIA GPU".into()
            } else {
                info.gpu_name.clone()
            },
            vram_total_mb: info.vram_total,
            vram_reserved_mb: info.vram_reserved,
            vram_margin_mb: cfg.vram_margin_mb,
            ai_budget_mb: info.ai_vram_budget(cfg.vram_margin_mb),
            ram_total_mb,
            cores,
            has_igpu: info.has_igpu,
            has_mtp,
            is_llama,
        }
    }

    /// Suggested desktop VRAM reserve (MiB) based on whether the desktop shares this GPU.
    pub fn recommended_vram_margin_mb(&self) -> u64 {
        if self.has_igpu {
            // Laptop/dual-GPU where desktop apps render on the iGPU:
            // let RustingStrata use its built-in margin unless the user sets one.
            0
        } else if self.vram_total_mb >= 10_000 {
            // Desktop 12 GiB+ single-GPU (e.g. RTX 3060 12G): keep 2 GiB free for compositor & apps.
            2048
        } else if self.vram_total_mb >= 6_000 {
            1536
        } else {
            768
        }
    }

    /// Suggested host RAM reserve (MiB) for OS and desktop apps.
    pub fn recommended_ram_margin_mb(&self) -> u64 {
        if self.ram_total_mb >= 24_000 {
            4096
        } else if self.ram_total_mb >= 12_000 {
            2048
        } else {
            512
        }
    }

    pub fn tier_label(&self) -> &'static str {
        if self.ai_budget_mb >= 14_000 {
            "High-VRAM Workstation"
        } else if self.ai_budget_mb >= 7_000 {
            "Desktop 12 GiB Class"
        } else if self.ai_budget_mb >= 4_500 {
            "Mid-Range 8 GiB Class"
        } else {
            "Compact 4 GiB Class"
        }
    }
}

/// User-selected matrix options controlling which KV formats, contexts, and MTP variants to generate/tune.
#[derive(Debug, Clone)]
pub struct TuneOptions {
    pub kvs: Vec<String>,
    pub contexts_k: Vec<u32>,
    pub mtp_on: bool,
    pub mtp_off: bool,
    pub host_kv: bool,
    pub find_max_ctx: bool,
}

impl TuneOptions {
    pub fn from_config(cfg: &Config) -> Self {
        let kvs = cfg.enabled_tune_kvs();
        let contexts_k = cfg.enabled_tune_contexts_k();
        let mtp_on = cfg.tune_mtp_on;
        let mtp_off = cfg.tune_mtp_off || !mtp_on;
        Self {
            kvs,
            contexts_k,
            mtp_on,
            mtp_off,
            host_kv: cfg.tune_host_kv,
            find_max_ctx: cfg.tune_find_max_ctx,
        }
    }

    /// Which MTP variants are enabled for tuning on this hardware.
    fn mtp_modes(&self, has_mtp: bool) -> Vec<bool> {
        let mut modes = Vec::new();
        if self.mtp_on && has_mtp {
            modes.push(true);
        }
        if self.mtp_off || modes.is_empty() {
            modes.push(false);
        }
        modes
    }

    /// Preferred KV format for calibration or Host-KV tracks.
    fn primary_kv(&self) -> &str {
        if let Some(k) = self
            .kvs
            .iter()
            .find(|k| k.eq_ignore_ascii_case("q4_0") || k.eq_ignore_ascii_case("q4"))
        {
            k.as_str()
        } else {
            self.kvs.first().map(String::as_str).unwrap_or("q4")
        }
    }
}

/// What the auto-tuner should optimize.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TuneMode {
    FullSuite,
    MaxSpeed,
    MaxPrefill,
    MaxContext,
    Balanced,
    SingleProfile(String),
    ExtendedProfile(String),
    BenchProfile(String),
    AllProfiles,
    Calibrate,
}

impl TuneMode {
    pub fn title(&self) -> String {
        match self {
            Self::FullSuite => "Full Matrix + Max Ctx".into(),
            Self::MaxSpeed => "Max Speed".into(),
            Self::MaxPrefill => "Max Prefill".into(),
            Self::MaxContext => "Max Context".into(),
            Self::Balanced => "Balanced".into(),
            Self::SingleProfile(name) => format!("Optimize {name}"),
            Self::ExtendedProfile(name) => format!("Extended Tune {name}"),
            Self::BenchProfile(name) => format!("Bench {name}"),
            Self::AllProfiles => "Tune Every Profile".into(),
            Self::Calibrate => "Calibrate Engine".into(),
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "full" | "suite" | "matrix" => Some(Self::FullSuite),
            "max-speed" | "speed" | "decode" => Some(Self::MaxSpeed),
            "max-prefill" | "prefill" => Some(Self::MaxPrefill),
            "max-context" | "context" | "ctx" => Some(Self::MaxContext),
            "balanced" | "daily" => Some(Self::Balanced),
            "all" | "every" | "all-profiles" => Some(Self::AllProfiles),
            "calibrate" | "cal" => Some(Self::Calibrate),
            _ => None,
        }
    }
}

/// Benchmark depth controlling speed vs repeatability during auto-tuning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TuneDepth {
    Quick,
    Standard,
    Thorough,
}

impl TuneDepth {
    pub const ALL: [Self; 3] = [Self::Quick, Self::Standard, Self::Thorough];

    pub fn label(self) -> &'static str {
        match self {
            Self::Quick => "Quick",
            Self::Standard => "Standard",
            Self::Thorough => "Thorough",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "quick" | "fast" => Some(Self::Quick),
            "standard" | "std" | "default" => Some(Self::Standard),
            "thorough" | "deep" => Some(Self::Thorough),
            _ => None,
        }
    }

    pub fn pp(self) -> u32 {
        match self {
            Self::Quick => 512,
            Self::Standard => 2048,
            Self::Thorough => 4096,
        }
    }

    pub fn tg(self) -> u32 {
        match self {
            Self::Quick => 64,
            Self::Standard => 96,
            Self::Thorough => 128,
        }
    }

    pub fn reps(self) -> u32 {
        match self {
            Self::Quick => 2,
            Self::Standard => 3,
            Self::Thorough => 4,
        }
    }

    pub fn timeout(self) -> Duration {
        match self {
            Self::Quick => Duration::from_secs(180),
            Self::Standard => Duration::from_secs(300),
            Self::Thorough => Duration::from_secs(540),
        }
    }
}

fn yes_true() -> bool {
    true
}

/// Record of one benchmark trial executed by the auto-tuner.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrialRecord {
    pub label: String,
    pub kv: String,
    pub mtp_desc: String,
    pub prefill_tok_s: f64,
    pub decode_tok_s: f64,
    pub vram_used_mb: Option<u64>,
    pub ok: bool,
    #[serde(default = "yes_true")]
    pub targets_met: bool,
    pub detail: String,
    /// Full measured profile settings for passing trials so users can manually pick any candidate.
    #[serde(default)]
    pub profile: Option<Box<Profile>>,
    /// Relative prefill spread `(max - min) / robust * 100` across reps, when reps >= 2.
    #[serde(default)]
    pub prefill_spread_pct: Option<f64>,
    /// Relative decode spread `(max - min) / robust * 100` across reps, when reps >= 2.
    #[serde(default)]
    pub decode_spread_pct: Option<f64>,
    /// Expert GPU cache hit rate (%) reported by `rustingstrata bench`.
    #[serde(default)]
    pub expert_hit_pct: Option<f64>,
    /// Speculative / MTP / DFlash draft acceptance rate (%).
    #[serde(default)]
    pub draft_accept_pct: Option<f64>,
    /// True when this trial came from a head-to-head confirmation re-measurement.
    #[serde(default)]
    pub confirmed: bool,
}

impl TrialRecord {
    fn failed(label: String, kv: String, mtp_desc: String, detail: String) -> Self {
        Self {
            label,
            kv,
            mtp_desc,
            prefill_tok_s: 0.0,
            decode_tok_s: 0.0,
            vram_used_mb: None,
            ok: false,
            targets_met: false,
            detail,
            profile: None,
            prefill_spread_pct: None,
            decode_spread_pct: None,
            expert_hit_pct: None,
            draft_accept_pct: None,
            confirmed: false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn passed(
        label: String,
        kv: String,
        mtp_desc: String,
        profile: Profile,
        res: &BenchResult,
        targets_met: bool,
        detail: String,
        confirmed: bool,
    ) -> Self {
        Self {
            label,
            kv,
            mtp_desc,
            prefill_tok_s: profile.prefill_tok_s,
            decode_tok_s: profile.decode_tok_s,
            vram_used_mb: profile.vram_used_mb,
            ok: true,
            targets_met,
            detail,
            profile: Some(Box::new(profile)),
            prefill_spread_pct: res.prefill_spread_pct.map(round1),
            decode_spread_pct: res.decode_spread_pct.map(round1),
            expert_hit_pct: res.expert_hit_pct.map(round1),
            draft_accept_pct: res.draft_accept_pct.map(round1),
            confirmed,
        }
    }
}

/// Effective `(pp, tg, reps)` for a benchmark call, honoring `TuneTargets` overrides.
pub fn effective_bench_params(
    depth: TuneDepth,
    targets: &TuneTargets,
    ctx: u32,
) -> (u32, u32, u32) {
    let max_pp = ctx.saturating_sub(256).max(256);
    let pp = targets.bench_pp.unwrap_or_else(|| depth.pp()).min(max_pp);
    let tg = targets.bench_tg.unwrap_or_else(|| depth.tg()).max(1);
    let reps = targets.bench_reps.unwrap_or_else(|| depth.reps()).max(1);
    (pp, tg, reps)
}

fn trial_verdict(p: &Profile, targets: &TuneTargets) -> (bool, String) {
    let missed = targets.missed_constraints(p);
    if missed.is_empty() {
        (true, "OK".into())
    } else {
        (false, format!("MISS {}", missed.join(", ")))
    }
}

/// Persisted snapshot of the most recent tuning run for one model.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TuneHistoryEntry {
    #[serde(default)]
    pub mode_label: String,
    #[serde(default)]
    pub best: Option<Profile>,
    #[serde(default)]
    pub trials: Vec<TrialRecord>,
    #[serde(default)]
    pub summary: Option<(String, bool)>,
    #[serde(default)]
    pub picked_trial: Option<usize>,
}

impl TuneHistoryEntry {
    pub fn apply(&mut self, event: &TuneEvent) {
        match event {
            TuneEvent::Started { mode, .. } => {
                self.mode_label = mode.clone();
                self.best = None;
                self.trials.clear();
                self.summary = None;
                self.picked_trial = None;
            }
            TuneEvent::Trial(record) => {
                self.trials.push(record.clone());
            }
            TuneEvent::Best(profile) => {
                self.best = Some((**profile).clone());
            }
            TuneEvent::Finished {
                summary,
                ok,
                cancelled,
            } => {
                self.summary = Some((summary.clone(), *ok && !*cancelled));
            }
            TuneEvent::Step { .. }
            | TuneEvent::ProfileUpdated(_)
            | TuneEvent::ProfilesSynced(_)
            | TuneEvent::Log(_) => {}
        }
    }
}

fn tune_history_path() -> PathBuf {
    let home = crate::config::user_home();
    PathBuf::from(format!("{home}/.local/state/brain/tune-history.json"))
}

fn load_tune_history_from(path: &Path, model_key: &str) -> Option<TuneHistoryEntry> {
    if model_key.is_empty() {
        return None;
    }
    let text = std::fs::read_to_string(path).ok()?;
    let map: BTreeMap<String, TuneHistoryEntry> = serde_json::from_str(&text).ok()?;
    map.get(model_key)
        .filter(|e| !e.trials.is_empty() || e.best.is_some())
        .cloned()
}

fn save_tune_history_to(path: &Path, model_key: &str, entry: &TuneHistoryEntry) -> Result<()> {
    if model_key.is_empty() {
        return Ok(());
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut map: BTreeMap<String, TuneHistoryEntry> = std::fs::read_to_string(path)
        .ok()
        .and_then(|text| serde_json::from_str(&text).ok())
        .unwrap_or_default();
    if entry.trials.is_empty() && entry.best.is_none() && entry.summary.is_none() {
        map.remove(model_key);
    } else {
        map.insert(model_key.to_string(), entry.clone());
    }
    let text = serde_json::to_string_pretty(&map)?;
    std::fs::write(path, text).with_context(|| format!("writing {}", path.display()))?;
    Ok(())
}

pub fn load_tune_history(model_path: &str) -> Option<TuneHistoryEntry> {
    let key = crate::models::first_shard(Path::new(model_path));
    load_tune_history_from(&tune_history_path(), &key)
}

pub fn save_tune_history(model_path: &str, entry: &TuneHistoryEntry) -> Result<()> {
    let key = crate::models::first_shard(Path::new(model_path));
    save_tune_history_to(&tune_history_path(), &key, entry)
}

/// True when two profiles share the same runtime configuration knobs (ignoring name/metrics).
pub fn is_same_candidate(a: &Profile, b: &Profile) -> bool {
    a.ctx == b.ctx
        && a.kv.eq_ignore_ascii_case(&b.kv)
        && a.k == b.k
        && a.v == b.v
        && a.chunk == b.chunk
        && a.kv_host.as_deref().filter(|s| !s.is_empty())
            == b.kv_host.as_deref().filter(|s| !s.is_empty())
        && a.mtp == b.mtp
        && (if a.mtp { a.mtp_drafts } else { None }) == (if b.mtp { b.mtp_drafts } else { None })
        && a.ple_rows.as_deref().filter(|s| !s.is_empty())
            == b.ple_rows.as_deref().filter(|s| !s.is_empty())
        && a.spec_type
            .as_deref()
            .filter(|s| !s.is_empty() && *s != "none")
            == b.spec_type
                .as_deref()
                .filter(|s| !s.is_empty() && *s != "none")
        && a.pin == b.pin
        && a.prefill_cpu == b.prefill_cpu
        && a.fast_cpu == b.fast_cpu
        && a.parallel == b.parallel
}

fn full_suite_trial_name(p: &Profile) -> String {
    let mut name = format!("{}-{}", p.kv.to_uppercase(), ctx_k_label(p.ctx));
    if !p.mtp {
        name.push_str("-0");
    }
    if p.kv_host.as_deref().is_some_and(|h| !h.is_empty()) {
        name.push_str("-HostKV");
    }
    name.push_str(&format!("-c{}", p.chunk));
    if p.mtp {
        name.push_str(&format!("-m{}", p.mtp_drafts.unwrap_or(1)));
    }
    name
}

/// Live progress notifications from the background tuner thread.
#[derive(Debug, Clone)]
pub enum TuneEvent {
    Started {
        mode: String,
        total: usize,
    },
    Step {
        index: usize,
        total: usize,
        label: String,
        detail: String,
    },
    Trial(TrialRecord),
    Best(Box<Profile>),
    ProfileUpdated(Box<Profile>),
    ProfilesSynced(Vec<Profile>),
    Log(String),
    Finished {
        summary: String,
        ok: bool,
        cancelled: bool,
    },
}

fn default_ple(hw: &HardwareProfile) -> Option<String> {
    Some(if hw.ram_total_mb >= 24_000 {
        "auto".to_string()
    } else {
        "disk".to_string()
    })
}

/// Generate a hardware-scaled profile matrix honoring the user's selected
/// KV quantizations, context lengths, and MTP/DFlash ON/OFF preferences.
pub fn generate_profiles(hw: &HardwareProfile, opts: &TuneOptions) -> Vec<Profile> {
    let gpu = (!hw.gpu_name.is_empty()).then(|| hw.gpu_name.clone());
    let ple = (!hw.is_llama).then(|| default_ple(hw)).flatten();
    let pin = !hw.is_llama && hw.cores >= 6;
    let hi_vram = hw.ai_budget_mb >= 7_000;

    let mut out = Vec::new();
    for kv in &opts.kvs {
        let kv_lo = if hw.is_llama {
            let Some(mapped) = crate::server::map_llama_kv(kv) else {
                continue;
            };
            mapped.to_string()
        } else {
            kv.to_ascii_lowercase()
        };
        let kv_up = kv_lo.to_uppercase();
        let quality = Profile::quality_for_kv(&kv_lo);

        for &ctx_k in &opts.contexts_k {
            let bal_chunk = if hw.is_llama && ctx_k > 64 {
                512
            } else if hi_vram {
                1024
            } else {
                512
            };
            let dec_chunk = if hw.is_llama {
                512
            } else if hi_vram {
                256
            } else {
                128
            };
            let pre_chunk = if hw.is_llama && ctx_k > 64 {
                1024
            } else if hi_vram && ctx_k <= 128 {
                2048
            } else {
                1024
            };

            if opts.mtp_on {
                let (bal_drafts, dec_drafts) = if hw.is_llama {
                    (4, 4)
                } else if hi_vram {
                    (1, 2)
                } else {
                    (1, 1)
                };
                out.push(Profile {
                    name: format!("{kv_up}-{ctx_k}K"),
                    ctx: ctx_k * 1024,
                    kv: kv_lo.clone(),
                    chunk: bal_chunk,
                    effort: "high".into(),
                    mtp: true,
                    mtp_drafts: Some(bal_drafts),
                    ple_rows: ple.clone(),
                    pin,
                    quality_pct: quality,
                    goal: "balanced".into(),
                    tuned_gpu: gpu.clone(),
                    note: String::new(),
                    ..Profile::default()
                });
                out.push(Profile {
                    name: format!("{kv_up}-{ctx_k}K-D"),
                    ctx: ctx_k * 1024,
                    kv: kv_lo.clone(),
                    chunk: dec_chunk,
                    effort: "high".into(),
                    mtp: true,
                    mtp_drafts: Some(dec_drafts),
                    ple_rows: ple.clone(),
                    pin,
                    quality_pct: quality,
                    goal: "max-speed".into(),
                    tuned_gpu: gpu.clone(),
                    note: "Fast decode".into(),
                    ..Profile::default()
                });
                out.push(Profile {
                    name: format!("{kv_up}-{ctx_k}K-P"),
                    ctx: ctx_k * 1024,
                    kv: kv_lo.clone(),
                    chunk: pre_chunk,
                    effort: "high".into(),
                    mtp: true,
                    mtp_drafts: Some(bal_drafts),
                    ple_rows: ple.clone(),
                    pin,
                    quality_pct: quality,
                    goal: "max-prefill".into(),
                    tuned_gpu: gpu.clone(),
                    note: "Fast prefill".into(),
                    ..Profile::default()
                });
            }

            if opts.mtp_off {
                out.push(Profile {
                    name: format!("{kv_up}-{ctx_k}K-0"),
                    ctx: ctx_k * 1024,
                    kv: kv_lo.clone(),
                    chunk: bal_chunk,
                    effort: "high".into(),
                    mtp: false,
                    mtp_drafts: None,
                    ple_rows: ple.clone(),
                    pin,
                    quality_pct: quality,
                    goal: "balanced".into(),
                    tuned_gpu: gpu.clone(),
                    note: if hw.is_llama {
                        "No draft".into()
                    } else {
                        "No MTP".into()
                    },
                    ..Profile::default()
                });
                out.push(Profile {
                    name: format!("{kv_up}-{ctx_k}K-0-P"),
                    ctx: ctx_k * 1024,
                    kv: kv_lo.clone(),
                    chunk: pre_chunk,
                    effort: "high".into(),
                    mtp: false,
                    mtp_drafts: None,
                    ple_rows: ple.clone(),
                    pin,
                    quality_pct: quality,
                    goal: "max-prefill".into(),
                    tuned_gpu: gpu.clone(),
                    note: if hw.is_llama {
                        "No draft · fast prefill".into()
                    } else {
                        "No MTP · fast prefill".into()
                    },
                    ..Profile::default()
                });
            }

            if opts.host_kv && ctx_k >= 64 {
                let use_mtp = opts.mtp_on;
                let drafts = use_mtp.then_some(if hw.is_llama {
                    4
                } else if hi_vram {
                    2
                } else {
                    1
                });
                out.push(Profile {
                    name: format!("{kv_up}-{ctx_k}K-HostKV"),
                    ctx: ctx_k * 1024,
                    kv: kv_lo.clone(),
                    chunk: bal_chunk,
                    effort: "high".into(),
                    mtp: use_mtp,
                    mtp_drafts: drafts,
                    kv_host: Some("all".into()),
                    ple_rows: ple.clone(),
                    pin,
                    quality_pct: quality,
                    goal: "max-speed".into(),
                    tuned_gpu: gpu.clone(),
                    note: "KV cache in host RAM".into(),
                    ..Profile::default()
                });
            }
        }
    }
    out
}

/// Measurement returned by one benchmark invocation (`rustingstrata bench` or `llama-server`).
#[derive(Debug, Clone)]
pub struct BenchResult {
    pub prefill_tok_s: f64,
    pub decode_tok_s: f64,
    pub prefill_min_tok_s: Option<f64>,
    pub prefill_max_tok_s: Option<f64>,
    pub decode_min_tok_s: Option<f64>,
    pub decode_max_tok_s: Option<f64>,
    pub prefill_spread_pct: Option<f64>,
    pub decode_spread_pct: Option<f64>,
    pub vram_used_mb: Option<u64>,
    pub expert_hit_pct: Option<f64>,
    pub experts_resident: Option<u32>,
    pub experts_total: Option<u32>,
    pub draft_accept_pct: Option<f64>,
    pub actual_chunk: Option<u32>,
    pub reps: u32,
}

impl BenchResult {
    fn is_hybrid_moe_offload(&self) -> bool {
        matches!(
            (self.experts_resident, self.experts_total),
            (Some(res), Some(tot)) if tot > 0 && res < tot
        )
    }

    fn max_spread_pct(&self) -> f64 {
        if self.is_hybrid_moe_offload() {
            // Hybrid GPU+CPU MoE offload has a deterministic cold->warm decode ramp across reps
            // as hot decode experts swap into VRAM; prefill spread tracks true run-to-run jitter.
            self.prefill_spread_pct.unwrap_or(0.0)
        } else {
            self.decode_spread_pct
                .unwrap_or(0.0)
                .max(self.prefill_spread_pct.unwrap_or(0.0))
        }
    }

    fn is_noisy(&self) -> bool {
        if self.reps < 2 {
            return false;
        }
        if self.prefill_spread_pct.unwrap_or(0.0) > 15.0 {
            return true;
        }
        let decode_limit = if self.is_hybrid_moe_offload() {
            55.0
        } else {
            12.0
        };
        self.decode_spread_pct.unwrap_or(0.0) > decode_limit
    }
}

/// Outcome of one candidate benchmark.
#[derive(Debug, Clone)]
enum BenchOutcome {
    Ok(BenchResult),
    Failed(String),
    Cancelled,
}

/// Compute a robust central rate from `{mean, min, max}` over `reps` repetitions.
///
/// For `reps == 3`, `(3 * mean - min - max)` recovers the exact median; for `reps >= 4`,
/// `(n * mean - min - max) / (n - 2)` recovers the exact trimmed mean dropping the single
/// lowest and highest outliers. Falls back to `mean` when `reps <= 2` or bounds are absent.
pub fn robust_rate(mean: f64, min: Option<f64>, max: Option<f64>, reps: u32) -> f64 {
    if reps >= 3
        && let (Some(lo), Some(hi)) = (min, max)
        && lo.is_finite()
        && hi.is_finite()
        && hi >= lo
        && lo > 0.0
    {
        let trimmed = (mean * reps as f64 - lo - hi) / (reps - 2) as f64;
        if trimmed.is_finite() {
            return trimmed.clamp(lo, hi);
        }
    }
    mean
}

/// Compute `(robust, min, max, spread_pct)` directly from raw per-rep rate samples.
pub fn samples_robust_rate(samples: &[f64]) -> (f64, Option<f64>, Option<f64>, Option<f64>) {
    let mut vals: Vec<f64> = samples
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .collect();
    if vals.is_empty() {
        return (0.0, None, None, None);
    }
    vals.sort_by(f64::total_cmp);
    let n = vals.len();
    let lo = vals[0];
    let hi = vals[n - 1];
    let center = if n >= 4 {
        let mid = &vals[1..n - 1];
        mid.iter().sum::<f64>() / mid.len() as f64
    } else if n == 3 {
        vals[1]
    } else {
        vals.iter().sum::<f64>() / n as f64
    };
    let spread = (n >= 2 && center > 0.0).then_some(((hi - lo).max(0.0) / center) * 100.0);
    (center, Some(lo), Some(hi), spread)
}

fn calc_spread_pct(center: f64, min: Option<f64>, max: Option<f64>, reps: u32) -> Option<f64> {
    if reps < 2 || center <= 0.0 {
        return None;
    }
    let (lo, hi) = (min?, max?);
    if !lo.is_finite() || !hi.is_finite() || hi < lo {
        return None;
    }
    Some(((hi - lo) / center) * 100.0)
}

/// Combine two measurements of the exact same configuration (for jitter retries or confirmation).
fn combine_bench_results(a: &BenchResult, b: &BenchResult, prefer_cleaner: bool) -> BenchResult {
    let a_spread = a.max_spread_pct();
    let b_spread = b.max_spread_pct();
    // If one measurement suffered a transient OS/thermal spike while the re-run is clean,
    // trust the clean measurement rather than dragging it toward the spike.
    if prefer_cleaner && a_spread > 10.0 && b_spread < a_spread * 0.7 && b_spread <= 8.0 {
        let mut out = b.clone();
        out.vram_used_mb = match (a.vram_used_mb, b.vram_used_mb) {
            (Some(x), Some(y)) => Some(x.max(y)),
            (x, y) => x.or(y),
        };
        return out;
    }
    if prefer_cleaner && b_spread > 10.0 && a_spread < b_spread * 0.7 && a_spread <= 8.0 {
        let mut out = a.clone();
        out.vram_used_mb = match (a.vram_used_mb, b.vram_used_mb) {
            (Some(x), Some(y)) => Some(x.max(y)),
            (x, y) => x.or(y),
        };
        return out;
    }

    let wa = a.reps.max(1) as f64;
    let wb = b.reps.max(1) as f64;
    let wsum = wa + wb;
    let prefill = (a.prefill_tok_s * wa + b.prefill_tok_s * wb) / wsum;
    let decode = (a.decode_tok_s * wa + b.decode_tok_s * wb) / wsum;
    let prefill_min = match (a.prefill_min_tok_s, b.prefill_min_tok_s) {
        (Some(x), Some(y)) => Some(x.min(y)),
        (x, y) => x.or(y),
    };
    let prefill_max = match (a.prefill_max_tok_s, b.prefill_max_tok_s) {
        (Some(x), Some(y)) => Some(x.max(y)),
        (x, y) => x.or(y),
    };
    let decode_min = match (a.decode_min_tok_s, b.decode_min_tok_s) {
        (Some(x), Some(y)) => Some(x.min(y)),
        (x, y) => x.or(y),
    };
    let decode_max = match (a.decode_max_tok_s, b.decode_max_tok_s) {
        (Some(x), Some(y)) => Some(x.max(y)),
        (x, y) => x.or(y),
    };
    let combined_spread = |sa: Option<f64>, sb: Option<f64>, center: f64, lo: f64, hi: f64| {
        let run_gap = if center > 0.0 {
            ((hi - lo).abs() / center) * 100.0
        } else {
            0.0
        };
        match (sa, sb) {
            (Some(x), Some(y)) => Some(((x + y) * 0.5).max(run_gap)),
            (Some(x), None) | (None, Some(x)) => Some(x.max(run_gap)),
            (None, None) => (run_gap > 0.0).then_some(run_gap),
        }
    };
    let avg_opt = |x: Option<f64>, y: Option<f64>| match (x, y) {
        (Some(u), Some(v)) => Some((u * wa + v * wb) / wsum),
        (u, v) => u.or(v),
    };
    BenchResult {
        prefill_tok_s: prefill,
        decode_tok_s: decode,
        prefill_min_tok_s: prefill_min,
        prefill_max_tok_s: prefill_max,
        decode_min_tok_s: decode_min,
        decode_max_tok_s: decode_max,
        prefill_spread_pct: combined_spread(
            a.prefill_spread_pct,
            b.prefill_spread_pct,
            prefill,
            a.prefill_tok_s,
            b.prefill_tok_s,
        ),
        decode_spread_pct: combined_spread(
            a.decode_spread_pct,
            b.decode_spread_pct,
            decode,
            a.decode_tok_s,
            b.decode_tok_s,
        ),
        vram_used_mb: match (a.vram_used_mb, b.vram_used_mb) {
            (Some(x), Some(y)) => Some(x.max(y)),
            (x, y) => x.or(y),
        },
        expert_hit_pct: avg_opt(a.expert_hit_pct, b.expert_hit_pct),
        experts_resident: b.experts_resident.or(a.experts_resident),
        experts_total: b.experts_total.or(a.experts_total),
        draft_accept_pct: avg_opt(a.draft_accept_pct, b.draft_accept_pct),
        actual_chunk: b.actual_chunk.or(a.actual_chunk),
        reps: a.reps.saturating_add(b.reps),
    }
}

/// Parse rich metrics from `strata.bench.v1` JSON output written by `rustingstrata bench --json-out`.
pub fn parse_bench_report(text: &str) -> Result<BenchResult> {
    let v: Value = serde_json::from_str(text).context("parsing strata.bench.v1 JSON")?;
    anyhow::ensure!(
        v.get("schema").and_then(Value::as_str) == Some("strata.bench.v1"),
        "unexpected bench JSON schema"
    );
    let results = v
        .get("results")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
        .context("bench JSON contains no results")?;
    let reps = v.get("reps").and_then(Value::as_u64).unwrap_or(1).max(1) as u32;
    let actual_chunk = v.get("chunk").and_then(Value::as_u64).map(|c| c as u32);
    // Prefer the longest prompt result when multiple --pp lengths exist.
    let row = results
        .iter()
        .max_by_key(|r| r.get("pp").and_then(Value::as_u64).unwrap_or(0))
        .unwrap();
    let prefill_obj = row
        .get("prefill_tok_s")
        .context("missing prefill_tok_s object")?;
    let prefill_mean = prefill_obj
        .get("mean")
        .and_then(Value::as_f64)
        .context("missing prefill_tok_s.mean")?;
    let prefill_min = prefill_obj.get("min").and_then(Value::as_f64);
    let prefill_max = prefill_obj.get("max").and_then(Value::as_f64);
    let prefill = robust_rate(prefill_mean, prefill_min, prefill_max, reps);

    let decode_obj = row
        .get("decode_tok_s")
        .context("missing decode_tok_s object")?;
    let decode_mean = decode_obj
        .get("mean")
        .and_then(Value::as_f64)
        .context("missing decode_tok_s.mean")?;
    let decode_min = decode_obj.get("min").and_then(Value::as_f64);
    let decode_max = decode_obj.get("max").and_then(Value::as_f64);
    let decode = robust_rate(decode_mean, decode_min, decode_max, reps);

    let expert = v.get("expert");
    let expert_hit_pct = expert
        .and_then(|e| e.get("hit_rate_pct"))
        .and_then(Value::as_f64)
        .filter(|x| x.is_finite() && *x >= 0.0);
    let experts_resident = expert
        .and_then(|e| e.get("resident"))
        .and_then(Value::as_u64)
        .map(|n| n as u32);
    let experts_total = expert
        .and_then(|e| e.get("total"))
        .and_then(Value::as_u64)
        .map(|n| n as u32);

    let draft_accept_pct = v.get("drafts").and_then(|d| {
        let made = d.get("made").and_then(Value::as_u64)?;
        let accepted = d.get("accepted").and_then(Value::as_u64)?;
        (made > 0).then_some((accepted as f64 / made as f64) * 100.0)
    });

    Ok(BenchResult {
        prefill_tok_s: prefill,
        decode_tok_s: decode,
        prefill_min_tok_s: prefill_min,
        prefill_max_tok_s: prefill_max,
        decode_min_tok_s: decode_min,
        decode_max_tok_s: decode_max,
        prefill_spread_pct: calc_spread_pct(prefill, prefill_min, prefill_max, reps),
        decode_spread_pct: calc_spread_pct(decode, decode_min, decode_max, reps),
        vram_used_mb: None,
        expert_hit_pct,
        experts_resident,
        experts_total,
        draft_accept_pct,
        actual_chunk,
        reps,
    })
}

/// Parse `strata.bench.v1` JSON output written by `rustingstrata bench --json-out`.
#[cfg(test)]
pub fn parse_bench_json(text: &str) -> Result<(f64, f64)> {
    let report = parse_bench_report(text)?;
    Ok((report.prefill_tok_s, report.decode_tok_s))
}

/// Extract a concise, human-readable failure reason from server stderr/stdout.
pub fn classify_bench_error(output: &str) -> String {
    let lower = output.to_ascii_lowercase();
    if lower.contains("cuda_error_out_of_memory")
        || lower.contains("cuda error: out of memory")
        || lower.contains("cudamalloc failed")
        || lower.contains("ggml_cuda_pool_vmm")
        || lower.contains("out of memory")
        || lower.contains("vram margin")
        || lower.contains("not enough vram")
        || lower.contains("not enough memory")
        || lower.contains("failed to allocate")
    {
        return "Out of VRAM (within reserve)".into();
    }
    if lower.contains("has no gpu backend") {
        return "No GPU backend installed (install ggml-cuda)".into();
    }
    if lower.contains("unknown cache type")
        || lower.contains("unsupported cache")
        || lower.contains("is not supported by llama-server")
        || lower.contains("unsupported")
        || lower.contains("not supported")
    {
        return "Unsupported KV or feature".into();
    }
    if lower.contains("no such file") || lower.contains("missing") {
        return "Model file not found".into();
    }
    for line in output.lines().rev() {
        let t = line.trim();
        let tl = t.to_ascii_lowercase();
        if (tl.contains("error") || tl.contains("failed to load")) && t.len() <= 140 {
            return t.to_string();
        }
    }
    output
        .lines()
        .rev()
        .find(|l| !l.trim().is_empty())
        .map(|l| l.trim().chars().take(120).collect())
        .unwrap_or_else(|| "Benchmark failed".into())
}

/// True when a benchmark failure indicates the KV format is unsupported on this GPU/engine
/// (for example NVRTC kernel compilation hanging or explicit unsupported error).
pub fn is_kv_unsupported_error(reason: &str) -> bool {
    let lower = reason.to_ascii_lowercase();
    lower.contains("kernel compile timed out") || lower.contains("unsupported kv")
}

/// Remove Pareto-dominated candidates and collapse near-duplicate points.
///
/// A candidate `a` is dominated by `b` when `b` matches both decode and prefill
/// within 1% while beating either by >0.5%, or matching decode within 0.5% with
/// a strictly larger prefill chunk.
#[cfg(test)]
pub fn prune_pareto(candidates: Vec<Profile>) -> Vec<Profile> {
    prune_pareto_with(candidates, &TuneTargets::default())
}

/// Target-aware Pareto pruning: an infeasible candidate never dominates a feasible one.
pub fn prune_pareto_with(candidates: Vec<Profile>, targets: &TuneTargets) -> Vec<Profile> {
    let mut valid: Vec<Profile> = candidates
        .into_iter()
        .filter(|p| p.works && p.is_measured())
        .collect();
    valid.sort_by(|a, b| {
        b.decode_tok_s
            .total_cmp(&a.decode_tok_s)
            .then_with(|| b.prefill_tok_s.total_cmp(&a.prefill_tok_s))
            .then_with(|| b.chunk.cmp(&a.chunk))
    });

    let mut frontier: Vec<Profile> = Vec::new();
    for (i, a) in valid.iter().enumerate() {
        let a_ok = targets.constraints_met(a);
        let dominated = valid.iter().enumerate().any(|(j, b)| {
            if i == j {
                return false;
            }
            if a_ok && !targets.constraints_met(b) {
                return false;
            }
            let covers = b.decode_tok_s >= a.decode_tok_s * 0.99
                && b.prefill_tok_s >= a.prefill_tok_s * 0.99;
            let strictly_better = b.decode_tok_s > a.decode_tok_s * 1.005
                || b.prefill_tok_s > a.prefill_tok_s * 1.005
                || (b.chunk > a.chunk && b.decode_tok_s >= a.decode_tok_s * 0.995);
            covers && strictly_better
        });
        if !dominated {
            frontier.push(a.clone());
        }
    }

    // Deduplicate near-identical adjacent frontier points, keeping higher target-aware score.
    let mut deduped: Vec<Profile> = Vec::new();
    for p in frontier {
        if let Some(last) = deduped.last_mut() {
            let decode_close =
                (last.decode_tok_s - p.decode_tok_s).abs() <= last.decode_tok_s.max(1.0) * 0.02;
            let prefill_close =
                (last.prefill_tok_s - p.prefill_tok_s).abs() <= last.prefill_tok_s.max(1.0) * 0.05;
            if decode_close && prefill_close {
                if is_better_for_goal_with("balanced", targets, &p, last) {
                    *last = p;
                }
                continue;
            }
        }
        deduped.push(p);
    }
    deduped
}

/// Assign stable, human-readable names and goals to surviving Pareto-frontier profiles.
#[cfg(test)]
pub fn name_pareto_frontier(
    frontier: Vec<Profile>,
    kv_up: &str,
    ctx_k: u32,
    mtp: bool,
) -> Vec<Profile> {
    name_pareto_frontier_with(frontier, kv_up, ctx_k, mtp, &TuneTargets::default())
}

/// Target-aware Pareto frontier naming (uses `targets` when picking the `balanced` slot).
pub fn name_pareto_frontier_with(
    mut frontier: Vec<Profile>,
    kv_up: &str,
    ctx_k: u32,
    mtp: bool,
    targets: &TuneTargets,
) -> Vec<Profile> {
    if frontier.is_empty() {
        return frontier;
    }
    let base = if mtp {
        format!("{kv_up}-{ctx_k}K")
    } else {
        format!("{kv_up}-{ctx_k}K-0")
    };
    let host_suffix = |p: &Profile| -> &'static str {
        if p.kv_host.as_deref().is_some_and(|h| !h.is_empty()) {
            " · HostKV"
        } else {
            ""
        }
    };

    if frontier.len() == 1 {
        let p = &mut frontier[0];
        p.name = base;
        p.goal = "balanced".into();
        p.note = format!("Best overall · c{}{}", p.chunk, host_suffix(p));
        return frontier;
    }

    let pick_balanced = |items: &[Profile], exclude: &[usize]| -> usize {
        items
            .iter()
            .enumerate()
            .filter(|(i, _)| !exclude.contains(i))
            .max_by(|(_, a), (_, b)| {
                if is_better_for_goal_with("balanced", targets, a, b) {
                    std::cmp::Ordering::Greater
                } else if is_better_for_goal_with("balanced", targets, b, a) {
                    std::cmp::Ordering::Less
                } else {
                    std::cmp::Ordering::Equal
                }
            })
            .map(|(i, _)| i)
            .unwrap_or(0)
    };

    let (bal_idx, dec_idx, pre_idx) = if frontier.len() >= 3 {
        let dec = frontier
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.decode_tok_s.total_cmp(&b.decode_tok_s))
            .map(|(i, _)| i)
            .unwrap();
        let pre = frontier
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != dec)
            .max_by(|(_, a), (_, b)| a.prefill_tok_s.total_cmp(&b.prefill_tok_s))
            .map(|(i, _)| i)
            .unwrap();
        let bal = pick_balanced(&frontier, &[dec, pre]);
        (bal, Some(dec), Some(pre))
    } else {
        let bal = pick_balanced(&frontier, &[]);
        let bal_decode = frontier[bal].decode_tok_s;
        let bal_prefill = frontier[bal].prefill_tok_s;
        let dec = frontier
            .iter()
            .enumerate()
            .filter(|(i, p)| *i != bal && p.decode_tok_s > bal_decode)
            .max_by(|(_, a), (_, b)| a.decode_tok_s.total_cmp(&b.decode_tok_s))
            .map(|(i, _)| i);
        let pre = frontier
            .iter()
            .enumerate()
            .filter(|(i, p)| *i != bal && Some(*i) != dec && p.prefill_tok_s > bal_prefill)
            .max_by(|(_, a), (_, b)| a.prefill_tok_s.total_cmp(&b.prefill_tok_s))
            .map(|(i, _)| i);
        (bal, dec, pre)
    };

    let mut used = std::collections::HashSet::new();
    for (i, p) in frontier.iter_mut().enumerate() {
        let (name, goal, note) = if i == bal_idx {
            (
                base.clone(),
                "balanced",
                format!("Balanced · c{}{}", p.chunk, host_suffix(p)),
            )
        } else if Some(i) == dec_idx {
            (
                format!("{base}-D"),
                "max-speed",
                format!("Fast decode · c{}{}", p.chunk, host_suffix(p)),
            )
        } else if Some(i) == pre_idx {
            (
                format!("{base}-P"),
                "max-prefill",
                format!("Fast prefill · c{}{}", p.chunk, host_suffix(p)),
            )
        } else {
            let candidate_name = if p.kv_host.as_deref().is_some_and(|h| !h.is_empty()) {
                format!("{base}-HostKV")
            } else {
                format!("{base}-c{}", p.chunk)
            };
            (
                candidate_name,
                "balanced",
                format!("Pareto tradeoff · c{}{}", p.chunk, host_suffix(p)),
            )
        };
        let mut final_name = name.clone();
        let mut n = 2usize;
        while !used.insert(final_name.clone()) {
            final_name = format!("{name}-{n}");
            n += 1;
        }
        p.name = final_name;
        p.goal = goal.into();
        p.note = note;
    }
    frontier
}

/// Build the multi-config exploration list for one `(kv, ctx_k, mtp)` group,
/// ordered from smallest to largest chunk so OOM pruning can skip larger buffers.
fn matrix_candidates_for(
    kv_lo: &str,
    ctx_k: u32,
    mtp: bool,
    host_kv: bool,
    hw: &HardwareProfile,
    depth: TuneDepth,
) -> Vec<Profile> {
    let ple = (!hw.is_llama).then(|| default_ple(hw)).flatten();
    let pin = !hw.is_llama && hw.cores >= 6;
    let hi_vram = hw.ai_budget_mb >= 7_000;
    let quality = Profile::quality_for_kv(kv_lo);
    let kv_up = kv_lo.to_uppercase();
    let is_quick = matches!(depth, TuneDepth::Quick);

    let chunks: &[u32] = if hw.is_llama {
        if hw.ai_budget_mb >= 14_000 {
            &[256, 512, 1024, 2048, 4096]
        } else {
            &[256, 512, 1024, 2048]
        }
    } else {
        match (is_quick, hi_vram) {
            (true, true) => &[256, 512, 1024, 2048, 4096],
            (true, false) => &[256, 512, 1024, 2048],
            (false, true) => &[128, 256, 512, 1024, 2048, 4096],
            (false, false) => &[128, 256, 512, 1024, 2048],
        }
    };

    let make =
        |chunk: u32, drafts: Option<u32>, prefill_cpu: bool, kv_host: Option<&str>| Profile {
            name: format!("{kv_up}-{ctx_k}K-c{chunk}"),
            ctx: ctx_k * 1024,
            kv: kv_lo.to_string(),
            chunk,
            effort: "high".into(),
            mtp,
            mtp_drafts: if mtp { drafts } else { None },
            kv_host: kv_host.map(String::from),
            ple_rows: ple.clone(),
            pin,
            prefill_cpu,
            quality_pct: quality,
            goal: "balanced".into(),
            tuned_gpu: Some(hw.gpu_name.clone()),
            note: String::new(),
            ..Profile::default()
        };

    let mut out = Vec::new();
    for &chunk in chunks {
        if hw.is_llama {
            let base_draft = mtp.then_some(4);
            out.push(make(chunk, base_draft, false, None));
            if mtp && hw.has_mtp && matches!(chunk, 512 | 1024) && !is_quick {
                out.push(make(chunk, Some(8), false, None));
                if matches!(depth, TuneDepth::Thorough) {
                    out.push(make(chunk, Some(15), false, None));
                }
            }
        } else {
            out.push(make(chunk, mtp.then_some(1), false, None));
            if mtp && hw.has_mtp && matches!(chunk, 256 | 512 | 1024) {
                out.push(make(chunk, Some(2), false, None));
                if !is_quick && hi_vram && chunk == 512 {
                    out.push(make(chunk, Some(3), false, None));
                }
            }
        }
    }
    if host_kv && ctx_k >= 64 {
        let host_draft = if hw.is_llama { 4 } else { 2 };
        let host_chunk = if hw.is_llama { 512 } else { 1024 };
        out.push(make(
            host_chunk,
            mtp.then_some(host_draft),
            false,
            Some("all"),
        ));
    }
    out
}

/// Composite score honoring user-defined weights and optional prefill/decode caps.
pub fn weighted_score(p: &Profile, targets: &TuneTargets) -> f64 {
    if !p.works || p.decode_tok_s <= 0.0 || p.prefill_tok_s <= 0.0 {
        return 0.0;
    }
    let eff_prefill = match targets.effective_prefill_cap() {
        Some(cap) => p.prefill_tok_s.min(cap),
        None => p.prefill_tok_s,
    };
    let eff_decode = match targets.effective_decode_cap() {
        Some(cap) => p.decode_tok_s.min(cap),
        None => p.decode_tok_s,
    };
    let quality_factor = if p.quality_pct > 0.0 {
        (p.quality_pct / 100.0).clamp(0.85, 1.0)
    } else {
        1.0
    };
    let ctx_bonus = (p.ctx as f64 / 65536.0).clamp(0.5, 2.0) * 6.0;
    let w_d = targets.decode_weight.max(0.0);
    let w_p = targets.prefill_weight.max(0.0);
    (eff_decode * w_d + (eff_prefill / 15.0) * w_p + ctx_bonus) * quality_factor
}

/// Normalized display/logging label for a profile's optimization goal.
fn effective_goal_label(goal: &str) -> &'static str {
    match goal.trim().to_ascii_lowercase().as_str() {
        "max-speed" => "max-speed",
        "max-prefill" => "max-prefill",
        "max-context" => "max-context",
        "max-quality" => "max-quality",
        "custom" => "custom",
        _ => "balanced",
    }
}

/// Compare two candidates according to a profile's optimization goal string.
#[cfg(test)]
pub fn is_better_for_goal(goal: &str, candidate: &Profile, best: &Profile) -> bool {
    is_better_for_goal_with(goal, &TuneTargets::default(), candidate, best)
}

/// Compare two candidates honoring user-defined constraints, caps, weights, and profile goal.
pub fn is_better_for_goal_with(
    goal: &str,
    targets: &TuneTargets,
    candidate: &Profile,
    best: &Profile,
) -> bool {
    if !candidate.works {
        return false;
    }
    if !best.works || !best.is_measured() {
        return candidate.is_measured();
    }
    let cand_ok = targets.constraints_met(candidate);
    let best_ok = targets.constraints_met(best);
    if cand_ok != best_ok {
        return cand_ok;
    }
    if !cand_ok {
        let cand_def = targets.constraint_deficit(candidate);
        let best_def = targets.constraint_deficit(best);
        if (cand_def - best_def).abs() > 1e-4 {
            return cand_def < best_def;
        }
    }
    let eff_p = |p: &Profile| match targets.effective_prefill_cap() {
        Some(cap) => p.prefill_tok_s.min(cap),
        None => p.prefill_tok_s,
    };
    let eff_d = |p: &Profile| match targets.effective_decode_cap() {
        Some(cap) => p.decode_tok_s.min(cap),
        None => p.decode_tok_s,
    };
    match goal.trim().to_ascii_lowercase().as_str() {
        "max-speed" => {
            (
                eff_d(candidate),
                eff_p(candidate),
                candidate.decode_tok_s,
                candidate.prefill_tok_s,
            ) > (
                eff_d(best),
                eff_p(best),
                best.decode_tok_s,
                best.prefill_tok_s,
            )
        }
        "max-prefill" => {
            (
                eff_p(candidate),
                eff_d(candidate),
                candidate.prefill_tok_s,
                candidate.decode_tok_s,
            ) > (
                eff_p(best),
                eff_d(best),
                best.prefill_tok_s,
                best.decode_tok_s,
            )
        }
        "max-context" => {
            let cand_q = (candidate.quality_pct * 10.0) as i64;
            let best_q = (best.quality_pct * 10.0) as i64;
            match candidate
                .ctx
                .cmp(&best.ctx)
                .then_with(|| cand_q.cmp(&best_q))
            {
                std::cmp::Ordering::Greater => true,
                std::cmp::Ordering::Less => false,
                std::cmp::Ordering::Equal => {
                    let cs = weighted_score(candidate, targets);
                    let bs = weighted_score(best, targets);
                    if (cs - bs).abs() > 1e-6 {
                        cs > bs
                    } else {
                        (candidate.decode_tok_s, candidate.prefill_tok_s)
                            > (best.decode_tok_s, best.prefill_tok_s)
                    }
                }
            }
        }
        "max-quality" => {
            let cand_q = (candidate.quality_pct * 10.0) as i64;
            let best_q = (best.quality_pct * 10.0) as i64;
            match cand_q.cmp(&best_q) {
                std::cmp::Ordering::Greater => true,
                std::cmp::Ordering::Less => false,
                std::cmp::Ordering::Equal => {
                    let cs = weighted_score(candidate, targets);
                    let bs = weighted_score(best, targets);
                    if (cs - bs).abs() > 1e-6 {
                        cs > bs
                    } else {
                        (candidate.decode_tok_s, candidate.prefill_tok_s)
                            > (best.decode_tok_s, best.prefill_tok_s)
                    }
                }
            }
        }
        _ => {
            let cs = weighted_score(candidate, targets);
            let bs = weighted_score(best, targets);
            if (cs - bs).abs() > 1e-6 {
                cs > bs
            } else {
                (candidate.decode_tok_s, candidate.prefill_tok_s)
                    > (best.decode_tok_s, best.prefill_tok_s)
            }
        }
    }
}

/// Compare two candidates under a specific optimization mode.
#[cfg(test)]
pub fn is_better(mode: &TuneMode, candidate: &Profile, best: &Profile) -> bool {
    is_better_with(mode, &TuneTargets::default(), candidate, best)
}

/// Compare two candidates under a specific optimization mode and user targets.
pub fn is_better_with(
    mode: &TuneMode,
    targets: &TuneTargets,
    candidate: &Profile,
    best: &Profile,
) -> bool {
    match mode {
        TuneMode::MaxSpeed => is_better_for_goal_with("max-speed", targets, candidate, best),
        TuneMode::MaxPrefill => is_better_for_goal_with("max-prefill", targets, candidate, best),
        TuneMode::MaxContext => is_better_for_goal_with("max-context", targets, candidate, best),
        TuneMode::Balanced | TuneMode::FullSuite => {
            is_better_for_goal_with("balanced", targets, candidate, best)
        }
        TuneMode::SingleProfile(_) | TuneMode::ExtendedProfile(_) => {
            is_better_for_goal_with(&best.goal, targets, candidate, best)
        }
        TuneMode::AllProfiles | TuneMode::BenchProfile(_) | TuneMode::Calibrate => false,
    }
}

/// Count of intrusive or numerics/stability-affecting flags enabled beyond clean defaults.
fn invasiveness_tier(p: &Profile) -> u8 {
    let mut tier = 0u8;
    if p.fast_cpu {
        tier += 1;
    }
    if p.prefill_cpu {
        tier += 1;
    }
    if p.spec_type
        .as_deref()
        .is_some_and(|s| !s.is_empty() && !s.eq_ignore_ascii_case("none"))
    {
        tier += 1;
    }
    if p.ple_rows
        .as_deref()
        .is_some_and(|s| s.eq_ignore_ascii_case("disk"))
    {
        tier += 1;
    }
    tier
}

/// Relative advantage of `candidate` over `best` along the primary optimization objective.
fn relative_objective_gain(
    goal: &str,
    targets: &TuneTargets,
    candidate: &Profile,
    best: &Profile,
) -> f64 {
    let eff_p = |p: &Profile| match targets.effective_prefill_cap() {
        Some(cap) => p.prefill_tok_s.min(cap),
        None => p.prefill_tok_s,
    };
    let eff_d = |p: &Profile| match targets.effective_decode_cap() {
        Some(cap) => p.decode_tok_s.min(cap),
        None => p.decode_tok_s,
    };
    let ratio = |c: f64, b: f64| {
        if b > 0.0 { (c - b) / b } else { 1.0 }
    };
    match goal.trim().to_ascii_lowercase().as_str() {
        "max-speed" => {
            let rd = ratio(eff_d(candidate), eff_d(best));
            if rd.abs() > 0.004 {
                rd
            } else {
                ratio(candidate.prefill_tok_s, best.prefill_tok_s) * 0.25
            }
        }
        "max-prefill" => {
            let rp = ratio(eff_p(candidate), eff_p(best));
            if rp.abs() > 0.004 {
                rp
            } else {
                ratio(eff_d(candidate), eff_d(best))
            }
        }
        "max-context" => {
            if candidate.ctx != best.ctx {
                ratio(candidate.ctx as f64, best.ctx.max(1) as f64)
            } else if (candidate.quality_pct - best.quality_pct).abs() > 0.05 {
                ratio(candidate.quality_pct, best.quality_pct.max(1.0))
            } else {
                ratio(
                    weighted_score(candidate, targets),
                    weighted_score(best, targets),
                )
            }
        }
        "max-quality" => {
            if (candidate.quality_pct - best.quality_pct).abs() > 0.05 {
                ratio(candidate.quality_pct, best.quality_pct.max(1.0))
            } else {
                ratio(
                    weighted_score(candidate, targets),
                    weighted_score(best, targets),
                )
            }
        }
        _ => {
            let rs = ratio(
                weighted_score(candidate, targets),
                weighted_score(best, targets),
            );
            if rs.abs() > 0.003 {
                rs
            } else {
                // Handle capped-metric tie-breakers (e.g. equal decode above min_prefill cap,
                // where extra prefill breaks the tie).
                let rd = ratio(candidate.decode_tok_s, best.decode_tok_s);
                if rd.abs() > 0.003 {
                    rd
                } else {
                    ratio(candidate.prefill_tok_s, best.prefill_tok_s) * 0.25
                }
            }
        }
    }
}

/// Noise-resistant adoption check with complexity hysteresis.
///
/// Always adopts candidates that unlock unmet target constraints or meaningfully reduce
/// constraint shortfall. When both candidates satisfy constraints, requires a small margin
/// (>= 0.5%) for equal-complexity switches and a clear margin (>= 2.0%) before enabling
/// intrusive/approximate knobs (`--fast-cpu`, `--prefill-cpu`, `--spec-type`, `--ple-rows disk`).
pub fn should_adopt_candidate(
    goal: &str,
    targets: &TuneTargets,
    candidate: &Profile,
    best: &Profile,
) -> bool {
    if !is_better_for_goal_with(goal, targets, candidate, best) {
        return false;
    }
    if !best.works || !best.is_measured() {
        return true;
    }
    let cand_ok = targets.constraints_met(candidate);
    let best_ok = targets.constraints_met(best);
    if cand_ok && !best_ok {
        return true;
    }
    if !cand_ok && !best_ok {
        let cand_def = targets.constraint_deficit(candidate);
        let best_def = targets.constraint_deficit(best);
        if best_def > 0.0 && (best_def - cand_def) / best_def >= 0.005 {
            return true;
        }
    }
    let gain = relative_objective_gain(goal, targets, candidate, best);
    let cand_tier = invasiveness_tier(candidate);
    let best_tier = invasiveness_tier(best);
    if cand_tier > best_tier {
        gain >= 0.02
    } else if cand_tier < best_tier {
        true
    } else {
        gain >= 0.005
    }
}

/// Positive percentage gap between `best` and `other` along the primary objective.
fn objective_gap_pct(goal: &str, targets: &TuneTargets, best: &Profile, other: &Profile) -> f64 {
    if targets.constraints_met(best) != targets.constraints_met(other) {
        return 100.0;
    }
    relative_objective_gain(goal, targets, best, other).max(0.0) * 100.0
}

/// Snap a chunk size cleanly to 64-token boundaries (<512) or 128-token boundaries (>=512).
pub fn snap_chunk(v: u32) -> u32 {
    let clamped = v.clamp(64, 4096);
    if clamped < 512 {
        ((clamped + 32) / 64 * 64).clamp(64, 512)
    } else {
        ((clamped + 64) / 128 * 128).clamp(512, 4096)
    }
}

/// Find the midpoint chunk straddling a `min_prefill_tok_s` floor boundary, if one exists.
///
/// For example, if `chunk=512` misses `min_prefill=500` and `chunk=1024` passes it,
/// returns `Some(768)` so the tuner finds the smallest chunk meeting the prefill floor
/// while keeping maximum GPU VRAM for resident experts and decode speed.
pub fn boundary_midpoint_chunk(
    tested: &[(u32, Profile)],
    targets: &TuneTargets,
    oom_at: Option<u32>,
) -> Option<u32> {
    let floor = targets.min_prefill_tok_s?;
    let max_miss = tested
        .iter()
        .filter(|(_, p)| p.works && p.prefill_tok_s < floor)
        .map(|(c, _)| *c)
        .max()?;
    let min_pass = tested
        .iter()
        .filter(|(c, p)| *c > max_miss && p.works && p.prefill_tok_s >= floor)
        .map(|(c, _)| *c)
        .min()?;
    if min_pass.saturating_sub(max_miss) < 256 {
        return None;
    }
    let mid = snap_chunk((max_miss + min_pass) / 2);
    if mid <= max_miss || mid >= min_pass {
        return None;
    }
    if oom_at.is_some_and(|oom| mid >= oom) {
        return None;
    }
    if tested.iter().any(|(c, _)| *c == mid) {
        return None;
    }
    Some(mid)
}

/// Generate untested half-step intermediate chunks around `winner_chunk` (e.g. 768, 1536, 3072).
pub fn neighbor_refine_chunks(winner_chunk: u32, oom_at: Option<u32>, tested: &[u32]) -> Vec<u32> {
    let mut out = Vec::new();
    let lower = snap_chunk(winner_chunk.saturating_mul(3) / 4);
    let upper = snap_chunk(winner_chunk.saturating_mul(3) / 2);
    for c in [lower, upper] {
        if (128..=4096).contains(&c)
            && c != winner_chunk
            && !out.contains(&c)
            && !tested.contains(&c)
            && oom_at.is_none_or(|oom| c < oom)
        {
            out.push(c);
        }
    }
    out
}

/// Ensure global `cfg.mtp` is enabled whenever an optimization sweep saves an MTP-ON winner.
fn sync_mtp_for_saved_winner(cfg: &mut Config, winner: &Profile, hw: &HardwareProfile) {
    if winner.mtp && hw.has_mtp {
        cfg.mtp = true;
    }
}

/// Run an auto-tune session synchronously, streaming progress through `emit`.
///
/// Saves updated profiles incrementally into `~/.config/brain/config.toml` so
/// progress survives cancellation.
pub fn run_tune<F>(
    cfg: Config,
    mode: TuneMode,
    depth: TuneDepth,
    cancel: Arc<AtomicBool>,
    mut emit: F,
) -> Result<Config>
where
    F: FnMut(TuneEvent),
{
    let info = SysInfo::probe(&cfg);
    let hw = HardwareProfile::from_sys(&info, &cfg);
    let opts = TuneOptions::from_config(&cfg);
    let model_path = cfg.model_path();
    anyhow::ensure!(
        !model_path.is_empty() && Path::new(&model_path).is_file(),
        "Model file is not ready yet ({model_path}). Wait for the GGUF file to finish copying."
    );

    // Stop any running server holding GPU VRAM before benchmarking.
    if let Some(pid) = crate::sys::server_pid_for(&cfg) {
        emit(TuneEvent::Log(format!(
            "Stopping running server (PID {pid}) to free GPU VRAM for benchmarking…"
        )));
        crate::server::stop_pid(pid)?;
        match crate::opencode::revert_with(cfg.opencode_config_path.as_deref()) {
            Ok(true) => {
                crate::opencode::reload_async();
                emit(TuneEvent::Log(
                    "Reverted OpenCode to previous config.".into(),
                ));
            }
            Err(e) => emit(TuneEvent::Log(format!(
                "Could not revert OpenCode config: {e}"
            ))),
            Ok(false) => {}
        }
    }

    let should_save_history = !matches!(mode, TuneMode::Calibrate);
    let history_model = cfg.model_path();
    let history = std::cell::RefCell::new(TuneHistoryEntry::default());
    let emit_tracked = move |ev: TuneEvent| {
        if should_save_history {
            let save_now = {
                let mut h = history.borrow_mut();
                h.apply(&ev);
                matches!(ev, TuneEvent::Finished { .. })
            };
            if save_now {
                let snapshot = history.borrow().clone();
                let _ = save_tune_history(&history_model, &snapshot);
            }
        }
        emit(ev);
    };

    let cache_session = (!hw.is_llama && !matches!(mode, TuneMode::Calibrate))
        .then(BenchCacheSession::new)
        .flatten();
    let cache_ref = cache_session.as_ref();

    match mode {
        TuneMode::Calibrate => run_calibrate(cfg, &hw, &opts, depth, cancel, emit_tracked),
        TuneMode::MaxContext => {
            run_max_context(cfg, &hw, &opts, depth, cache_ref, cancel, emit_tracked)
        }
        TuneMode::FullSuite => {
            run_full_suite(cfg, &hw, &opts, depth, cache_ref, cancel, emit_tracked)
        }
        TuneMode::MaxSpeed | TuneMode::MaxPrefill | TuneMode::Balanced => run_per_context_sweep(
            cfg,
            &hw,
            &opts,
            &mode,
            depth,
            cache_ref,
            cancel,
            emit_tracked,
        ),
        TuneMode::SingleProfile(name) => {
            run_single_profile(cfg, &hw, name, depth, cache_ref, cancel, emit_tracked)
        }
        TuneMode::ExtendedProfile(name) => {
            run_extended_profile(cfg, &hw, name, depth, cache_ref, cancel, emit_tracked)
        }
        TuneMode::BenchProfile(name) => {
            run_bench_profile(cfg, &hw, name, depth, cache_ref, cancel, emit_tracked)
        }
        TuneMode::AllProfiles => run_profile_list(cfg, &hw, depth, cache_ref, cancel, emit_tracked),
    }
}

/// Full matrix sweep over all enabled (KV, MTP) tracks and contexts, exploring
/// multiple prefill chunks, MTP draft counts, and optional Host-KV per point,
/// then pruning Pareto-dominated configs and optionally probing max context.
fn run_full_suite<F>(
    mut cfg: Config,
    hw: &HardwareProfile,
    opts: &TuneOptions,
    depth: TuneDepth,
    cache: Option<&BenchCacheSession>,
    cancel: Arc<AtomicBool>,
    mut emit: F,
) -> Result<Config>
where
    F: FnMut(TuneEvent),
{
    let bench_ctx = BenchContext::sweep(cache);
    let mtp_modes = opts.mtp_modes(hw.has_mtp);

    let matrix_total: usize = opts
        .kvs
        .iter()
        .map(|kv| {
            let kv_lo = kv.to_ascii_lowercase();
            mtp_modes
                .iter()
                .map(|&m| {
                    opts.contexts_k
                        .iter()
                        .map(|&ctx_k| {
                            matrix_candidates_for(&kv_lo, ctx_k, m, opts.host_kv, hw, depth).len()
                        })
                        .sum::<usize>()
                })
                .sum::<usize>()
        })
        .sum();
    let extra_probe = if opts.find_max_ctx {
        opts.kvs.len() * mtp_modes.len() * 6
    } else {
        0
    };
    let mut est_total = matrix_total + extra_probe;

    emit(TuneEvent::Started {
        mode: TuneMode::FullSuite.title(),
        total: est_total,
    });
    if !cfg.tune_targets.is_default() {
        emit(TuneEvent::Log(format!(
            "Targets: {}",
            cfg.tune_targets.summary()
        )));
    }

    let mut step = 0usize;
    let mut saved = 0usize;
    let mut succeeded = 0usize;
    let mut best: Option<Profile> = None;
    let mut track_max_ok: Vec<(String, bool, u32)> = Vec::new();
    let mut unsupported_kvs = std::collections::HashSet::new();

    for kv in &opts.kvs {
        let kv_lo = kv.to_ascii_lowercase();
        let kv_up = kv_lo.to_uppercase();
        if unsupported_kvs.contains(&kv_lo) {
            continue;
        }

        'mtp_loop: for &mtp in &mtp_modes {
            let mut highest_ok_ctx_k = 0u32;

            for &ctx_k in &opts.contexts_k {
                if cancel.load(Ordering::Relaxed) {
                    emit(TuneEvent::Finished {
                        summary: format!("Cancelled after {step} trials ({saved} saved)"),
                        ok: succeeded > 0,
                        cancelled: true,
                    });
                    return Ok(cfg);
                }

                let candidates = matrix_candidates_for(&kv_lo, ctx_k, mtp, opts.host_kv, hw, depth);
                let tested_group = candidates.len();
                let mut passed_group: Vec<Profile> = Vec::new();
                let mut gpu_chunk_oom_at: Option<u32> = None;

                for mut candidate in candidates {
                    if cancel.load(Ordering::Relaxed) {
                        emit(TuneEvent::Finished {
                            summary: format!("Cancelled after {step} trials ({saved} saved)"),
                            ok: succeeded > 0,
                            cancelled: true,
                        });
                        return Ok(cfg);
                    }

                    // Smart OOM chunk pruning: if a drafts=1 GPU-KV chunk OOMs,
                    // larger chunks need even larger prefill buffers so skip them.
                    if candidate.kv_host.is_none()
                        && let Some(oom_chunk) = gpu_chunk_oom_at
                        && candidate.chunk >= oom_chunk
                    {
                        est_total = est_total.saturating_sub(1).max(step);
                        continue;
                    }

                    step += 1;
                    est_total = est_total.max(step);
                    let label = format!(
                        "{kv_up} {ctx_k}K c{}{}{}",
                        candidate.chunk,
                        if mtp {
                            format!(" m{}", candidate.mtp_drafts.unwrap_or(1))
                        } else {
                            " noMTP".into()
                        },
                        if candidate.kv_host.is_some() {
                            " HostKV"
                        } else {
                            ""
                        }
                    );
                    let display_cfg = bench_ctx.effective_cfg(&cfg);
                    let detail = trial_detail(&display_cfg, &candidate);
                    emit(TuneEvent::Step {
                        index: step,
                        total: est_total,
                        label: label.clone(),
                        detail,
                    });

                    let (bench_pp, bench_tg, bench_reps) =
                        effective_bench_params(depth, &cfg.tune_targets, candidate.ctx);
                    match bench_candidate(
                        &cfg,
                        &candidate,
                        bench_pp,
                        bench_tg,
                        bench_reps,
                        depth.timeout(),
                        &cancel,
                        bench_ctx,
                    ) {
                        BenchOutcome::Cancelled => {
                            emit(TuneEvent::Finished {
                                summary: format!("Cancelled during {label} ({saved} saved)"),
                                ok: succeeded > 0,
                                cancelled: true,
                            });
                            return Ok(cfg);
                        }
                        BenchOutcome::Failed(reason) => {
                            let kv_unsupported = is_kv_unsupported_error(&reason);
                            let is_oom = reason.to_ascii_lowercase().contains("out of vram");
                            emit(TuneEvent::Trial(TrialRecord::failed(
                                label,
                                kv_badge(&candidate),
                                mtp_desc(&display_cfg, &candidate),
                                reason.clone(),
                            )));
                            if kv_unsupported {
                                unsupported_kvs.insert(kv_lo.clone());
                                emit(TuneEvent::Log(format!("Skipping {kv_up}: {reason}")));
                                break 'mtp_loop;
                            }
                            if is_oom
                                && candidate.kv_host.is_none()
                                && (!mtp || candidate.mtp_drafts.unwrap_or(1) == 1)
                            {
                                gpu_chunk_oom_at = Some(
                                    gpu_chunk_oom_at
                                        .map_or(candidate.chunk, |c| c.min(candidate.chunk)),
                                );
                            }
                        }
                        BenchOutcome::Ok(res) => {
                            succeeded += 1;
                            candidate.works = true;
                            candidate.prefill_tok_s = round1(res.prefill_tok_s);
                            candidate.decode_tok_s = round1(res.decode_tok_s);
                            candidate.vram_used_mb = res.vram_used_mb;

                            let (targets_met, verdict) =
                                trial_verdict(&candidate, &cfg.tune_targets);
                            let mut trial_profile = candidate.clone();
                            trial_profile.name = full_suite_trial_name(&candidate);
                            trial_profile.tuned_gpu = Some(hw.gpu_name.clone());
                            emit(TuneEvent::Trial(TrialRecord::passed(
                                label,
                                kv_badge(&candidate),
                                mtp_desc(&display_cfg, &candidate),
                                trial_profile,
                                &res,
                                targets_met,
                                verdict,
                                false,
                            )));
                            passed_group.push(candidate);
                        }
                    }
                }

                if passed_group.is_empty() {
                    emit(TuneEvent::Log(format!(
                        "{kv_up} (MTP {}) hit VRAM limit at {ctx_k}K — pruning larger contexts",
                        if mtp { "on" } else { "off" }
                    )));
                    break;
                }

                let passed_count = passed_group.len();
                let survivors = name_pareto_frontier_with(
                    prune_pareto_with(passed_group, &cfg.tune_targets),
                    &kv_up,
                    ctx_k,
                    mtp,
                    &cfg.tune_targets,
                );
                let kept_count = survivors.len();
                let pruned_count = passed_count.saturating_sub(kept_count);
                let survivor_names: std::collections::HashSet<String> =
                    survivors.iter().map(|p| p.name.clone()).collect();

                // Remove stale/dominated profiles for this exact (kv, ctx, mtp) slot.
                cfg.profiles.retain(|p| {
                    !(p.kv.eq_ignore_ascii_case(&kv_lo)
                        && p.ctx == ctx_k * 1024
                        && p.mtp == mtp
                        && !survivor_names.contains(&p.name))
                });
                for s in survivors {
                    sync_mtp_for_saved_winner(&mut cfg, &s, hw);
                    cfg.upsert_profile(s.clone());
                    if best.as_ref().is_none_or(|b| {
                        should_adopt_candidate("balanced", &cfg.tune_targets, &s, b)
                    }) {
                        best = Some(s.clone());
                        emit(TuneEvent::Best(Box::new(s)));
                    }
                    saved += 1;
                }
                if !hw.gpu_name.is_empty() {
                    cfg.gpu_profile = hw.gpu_name.clone();
                }
                let _ = cfg.save();
                emit(TuneEvent::ProfilesSynced(cfg.profiles.clone()));
                emit(TuneEvent::Log(format!(
                    "{kv_up} {ctx_k}K (MTP {}): tested {tested_group}, {passed_count} passed → kept {kept_count} Pareto-optimal (pruned {pruned_count} dominated)",
                    if mtp { "on" } else { "off" }
                )));

                highest_ok_ctx_k = highest_ok_ctx_k.max(ctx_k);
            }

            track_max_ok.push((kv_lo.clone(), mtp, highest_ok_ctx_k));
        }
    }

    if opts.find_max_ctx {
        for (kv_lo, mtp, start_after_k) in track_max_ok {
            if unsupported_kvs.contains(&kv_lo) {
                continue;
            }
            if cancel.load(Ordering::Relaxed) {
                emit(TuneEvent::Finished {
                    summary: format!("Cancelled before max-context probe ({saved} saved)"),
                    ok: succeeded > 0,
                    cancelled: true,
                });
                return Ok(cfg);
            }
            let track = ContextTrack {
                label: format!(
                    "{} {}",
                    kv_lo.to_uppercase(),
                    if mtp { "MTP" } else { "NoMTP" }
                ),
                kv: kv_lo.clone(),
                kv_host: None,
                mtp,
                suffix: if mtp { "" } else { "-0" }.into(),
            };
            let (winner_opt, kv_unsupported) = probe_max_context_track(
                &mut cfg,
                hw,
                depth,
                &track,
                start_after_k,
                cache,
                &mut step,
                &mut est_total,
                &cancel,
                &mut emit,
            );
            if kv_unsupported {
                unsupported_kvs.insert(kv_lo);
                continue;
            }
            if let Some(winner) = winner_opt {
                saved += 1;
                succeeded += 1;
                if best.as_ref().is_none_or(|b| {
                    is_better_with(&TuneMode::Balanced, &cfg.tune_targets, &winner, b)
                }) {
                    best = Some(winner.clone());
                    emit(TuneEvent::Best(Box::new(winner)));
                }
            }
        }
        if opts.host_kv && !cancel.load(Ordering::Relaxed) {
            let primary = opts.primary_kv().to_ascii_lowercase();
            if !unsupported_kvs.contains(&primary) {
                let use_mtp = opts.mtp_on && hw.has_mtp;
                let track = ContextTrack {
                    label: format!("{} HostKV", primary.to_uppercase()),
                    kv: primary,
                    kv_host: Some("all".into()),
                    mtp: use_mtp,
                    suffix: "-HostKV".into(),
                };
                let (winner_opt, _) = probe_max_context_track(
                    &mut cfg,
                    hw,
                    depth,
                    &track,
                    0,
                    cache,
                    &mut step,
                    &mut est_total,
                    &cancel,
                    &mut emit,
                );
                if let Some(winner) = winner_opt {
                    saved += 1;
                    succeeded += 1;
                    if best.as_ref().is_none_or(|b| {
                        is_better_with(&TuneMode::Balanced, &cfg.tune_targets, &winner, b)
                    }) {
                        emit(TuneEvent::Best(Box::new(winner)));
                    }
                }
            }
        }
    }

    let summary =
        format!("Full Matrix complete: {succeeded} passed, {saved} Pareto profiles saved");
    emit(TuneEvent::Finished {
        summary,
        ok: succeeded > 0,
        cancelled: false,
    });
    Ok(cfg)
}

/// Sweep `MaxSpeed`, `MaxPrefill`, or `Balanced` independently for each enabled `(kv, ctx_k)`.
#[allow(clippy::too_many_arguments)]
fn run_per_context_sweep<F>(
    mut cfg: Config,
    hw: &HardwareProfile,
    opts: &TuneOptions,
    mode: &TuneMode,
    depth: TuneDepth,
    cache: Option<&BenchCacheSession>,
    cancel: Arc<AtomicBool>,
    mut emit: F,
) -> Result<Config>
where
    F: FnMut(TuneEvent),
{
    let bench_ctx = BenchContext::sweep(cache);
    let goal_str = match mode {
        TuneMode::MaxSpeed => "max-speed",
        TuneMode::MaxPrefill => "max-prefill",
        _ => "balanced",
    };
    let mut est_total = 0usize;
    for kv in &opts.kvs {
        for &ctx_k in &opts.contexts_k {
            est_total += candidates_for(mode, kv, ctx_k, hw, opts, &cfg.tune_targets).len();
        }
    }

    emit(TuneEvent::Started {
        mode: mode.title(),
        total: est_total,
    });
    if !cfg.tune_targets.is_default() {
        emit(TuneEvent::Log(format!(
            "Targets: {}",
            cfg.tune_targets.summary()
        )));
    }

    let mut step = 0usize;
    let mut saved = 0usize;
    let mut succeeded = 0usize;
    let mut overall_best: Option<Profile> = None;

    for kv in &opts.kvs {
        let kv_up = kv.to_uppercase();
        let mut kv_unsupported = false;
        for &ctx_k in &opts.contexts_k {
            let candidates = candidates_for(mode, kv, ctx_k, hw, opts, &cfg.tune_targets);
            let mut ctx_best: Option<Profile> = None;
            let mut prev_slot_winner_name: Option<String> = None;
            let mut gpu_oom_by_mtp: [Option<u32>; 2] = [None, None];

            for mut candidate in candidates {
                if cancel.load(Ordering::Relaxed) {
                    emit(TuneEvent::Finished {
                        summary: format!(
                            "Cancelled after {step}/{est_total} trials ({saved} saved)"
                        ),
                        ok: saved > 0,
                        cancelled: true,
                    });
                    return Ok(cfg);
                }

                let mtp_idx = usize::from(candidate.mtp);
                if candidate.kv_host.is_none()
                    && let Some(oom_chunk) = gpu_oom_by_mtp[mtp_idx]
                    && candidate.chunk >= oom_chunk
                {
                    est_total = est_total.saturating_sub(1).max(step);
                    continue;
                }

                step += 1;
                est_total = est_total.max(step);
                let display_cfg = bench_ctx.effective_cfg(&cfg);
                let label = trial_label(&candidate, false);
                let detail = trial_detail(&display_cfg, &candidate);
                emit(TuneEvent::Step {
                    index: step,
                    total: est_total,
                    label: label.clone(),
                    detail,
                });

                let (bench_pp, bench_tg, bench_reps) =
                    effective_bench_params(depth, &cfg.tune_targets, candidate.ctx);
                match bench_candidate(
                    &cfg,
                    &candidate,
                    bench_pp,
                    bench_tg,
                    bench_reps,
                    depth.timeout(),
                    &cancel,
                    bench_ctx,
                ) {
                    BenchOutcome::Cancelled => {
                        emit(TuneEvent::Finished {
                            summary: format!(
                                "Cancelled during trial {step}/{est_total} ({saved} saved)"
                            ),
                            ok: saved > 0,
                            cancelled: true,
                        });
                        return Ok(cfg);
                    }
                    BenchOutcome::Failed(reason) => {
                        let unsupported = is_kv_unsupported_error(&reason);
                        let is_oom = reason.to_ascii_lowercase().contains("out of vram");
                        emit(TuneEvent::Trial(TrialRecord::failed(
                            label,
                            kv_badge(&candidate),
                            mtp_desc(&display_cfg, &candidate),
                            reason.clone(),
                        )));
                        if unsupported {
                            emit(TuneEvent::Log(format!("Skipping {kv_up}: {reason}")));
                            kv_unsupported = true;
                            break;
                        }
                        if is_oom
                            && candidate.kv_host.is_none()
                            && (!candidate.mtp || candidate.mtp_drafts.unwrap_or(1) <= 1)
                        {
                            gpu_oom_by_mtp[mtp_idx] = Some(
                                gpu_oom_by_mtp[mtp_idx]
                                    .map_or(candidate.chunk, |prev| prev.min(candidate.chunk)),
                            );
                        }
                    }
                    BenchOutcome::Ok(res) => {
                        succeeded += 1;
                        candidate.works = true;
                        candidate.prefill_tok_s = round1(res.prefill_tok_s);
                        candidate.decode_tok_s = round1(res.decode_tok_s);
                        candidate.vram_used_mb = res.vram_used_mb;
                        candidate.tuned_gpu = Some(hw.gpu_name.clone());

                        let mut winner = candidate.clone();
                        winner.name = winner_profile_name(mode, &kv_up, ctx_k, winner.mtp);
                        let draft_note = if hw.is_llama {
                            if winner.mtp { "DFlash" } else { "No draft" }
                        } else if winner.mtp {
                            "MTP"
                        } else {
                            "No MTP"
                        };
                        let goal_note = match mode {
                            TuneMode::MaxSpeed => "fast decode",
                            TuneMode::MaxPrefill => "fast prefill",
                            _ => "balanced",
                        };
                        winner.note = format!("{draft_note} · {goal_note} · c{}", winner.chunk);
                        let (targets_met, verdict) = trial_verdict(&candidate, &cfg.tune_targets);

                        emit(TuneEvent::Trial(TrialRecord::passed(
                            label,
                            kv_badge(&candidate),
                            mtp_desc(&display_cfg, &candidate),
                            winner.clone(),
                            &res,
                            targets_met,
                            verdict,
                            false,
                        )));

                        if ctx_best.as_ref().is_none_or(|b| {
                            should_adopt_candidate(goal_str, &cfg.tune_targets, &candidate, b)
                        }) {
                            // Remove stale opposite-MTP profile saved earlier in this same (kv, ctx_k) slot.
                            if let Some(ref prev_name) = prev_slot_winner_name
                                && prev_name != &winner.name
                            {
                                cfg.profiles.retain(|p| p.name != *prev_name);
                            }
                            prev_slot_winner_name = Some(winner.name.clone());
                            ctx_best = Some(winner.clone());
                            sync_mtp_for_saved_winner(&mut cfg, &winner, hw);
                            cfg.upsert_profile(winner.clone());
                            if !hw.gpu_name.is_empty() {
                                cfg.gpu_profile = hw.gpu_name.clone();
                            }
                            let _ = cfg.save();
                            emit(TuneEvent::ProfilesSynced(cfg.profiles.clone()));
                            emit(TuneEvent::ProfileUpdated(Box::new(winner.clone())));
                            if overall_best
                                .as_ref()
                                .is_none_or(|b| is_better_with(mode, &cfg.tune_targets, &winner, b))
                            {
                                overall_best = Some(winner.clone());
                                emit(TuneEvent::Best(Box::new(winner)));
                            }
                        }
                    }
                }
            }

            if kv_unsupported {
                break;
            }
            if ctx_best.is_some() {
                saved += 1;
            } else {
                emit(TuneEvent::Log(format!(
                    "{kv_up} {ctx_k}K did not fit within reserve — skipping larger contexts for {kv_up}"
                )));
                break;
            }
        }
    }

    let summary = match &overall_best {
        Some(w) => format!(
            "Saved {saved} {} profile(s) · best {}: {:.1} prefill / {:.1} decode tok/s",
            mode.title(),
            w.name,
            w.prefill_tok_s,
            w.decode_tok_s
        ),
        None => format!(
            "No working configuration found for {} within reserve",
            mode.title()
        ),
    };
    emit(TuneEvent::Finished {
        summary,
        ok: succeeded > 0,
        cancelled: false,
    });
    Ok(cfg)
}

fn winner_profile_name(mode: &TuneMode, kv_up: &str, ctx_k: u32, mtp: bool) -> String {
    match mode {
        TuneMode::MaxSpeed => {
            if mtp {
                format!("{kv_up}-{ctx_k}K-D")
            } else {
                format!("{kv_up}-{ctx_k}K-0-D")
            }
        }
        TuneMode::MaxPrefill => {
            if mtp {
                format!("{kv_up}-{ctx_k}K-P")
            } else {
                format!("{kv_up}-{ctx_k}K-0-P")
            }
        }
        _ => {
            if mtp {
                format!("{kv_up}-{ctx_k}K")
            } else {
                format!("{kv_up}-{ctx_k}K-0")
            }
        }
    }
}

fn candidates_for(
    mode: &TuneMode,
    kv: &str,
    ctx_k: u32,
    hw: &HardwareProfile,
    opts: &TuneOptions,
    targets: &TuneTargets,
) -> Vec<Profile> {
    match mode {
        TuneMode::MaxSpeed => speed_candidates_for(kv, ctx_k, hw, opts, targets),
        TuneMode::MaxPrefill => prefill_candidates_for(kv, ctx_k, hw, opts),
        TuneMode::Balanced => balanced_candidates_for(kv, ctx_k, hw, opts),
        _ => Vec::new(),
    }
}

/// Shared helper for head-to-head confirmation pass between the top 2 distinct passing
/// candidates in `all_passed`. Re-benchmarks both back-to-back at full depth so Winner's Curse
/// and stage-order drift cannot lock in a lucky outlier.
#[allow(clippy::too_many_arguments)]
fn run_top2_confirmation<F>(
    all_passed: &[(Profile, BenchResult)],
    incumbent: &mut Option<Profile>,
    goal: &str,
    targets: &TuneTargets,
    depth: TuneDepth,
    cfg: &mut Config,
    hw: &HardwareProfile,
    bench_ctx: BenchContext<'_>,
    step: &mut usize,
    est_total: &mut usize,
    cancel: &AtomicBool,
    cancelled: &mut bool,
    emit: &mut F,
    label_fn: impl Fn(&Profile) -> String,
) where
    F: FnMut(TuneEvent),
{
    if *cancelled || all_passed.len() < 2 {
        return;
    }
    let Some(first_best) = incumbent.clone() else {
        return;
    };

    // Find the best prior measurement for the incumbent and the best distinct runner-up.
    let mut ranked: Vec<&(Profile, BenchResult)> = all_passed.iter().collect();
    ranked.sort_by(|(a, _), (b, _)| {
        if is_better_for_goal_with(goal, targets, a, b) {
            std::cmp::Ordering::Less
        } else if is_better_for_goal_with(goal, targets, b, a) {
            std::cmp::Ordering::Greater
        } else {
            std::cmp::Ordering::Equal
        }
    });

    let first_pair = ranked
        .iter()
        .find(|(p, _)| is_same_candidate(p, &first_best))
        .copied()
        .or_else(|| ranked.first().copied());
    let Some((top1_prof, top1_res)) = first_pair else {
        return;
    };
    let Some((top2_prof, top2_res)) = ranked
        .iter()
        .find(|(p, _)| !is_same_candidate(p, top1_prof))
        .copied()
    else {
        return;
    };

    let gap_pct = objective_gap_pct(goal, targets, top1_prof, top2_prof);
    let top1_spread = top1_res.max_spread_pct();
    let close_threshold = if matches!(depth, TuneDepth::Quick) {
        8.0
    } else {
        12.0
    };
    if gap_pct > close_threshold && top1_spread <= 6.0 {
        emit(TuneEvent::Log(format!(
            "Skipping confirmation pass: #1 leads #2 by {gap_pct:.1}% with low spread ({top1_spread:.1}%)"
        )));
        return;
    }

    emit(TuneEvent::Log(format!(
        "Confirmation pass: re-testing top 2 finalists back-to-back ({} vs {}, gap {gap_pct:.1}%)",
        label_fn(top1_prof),
        label_fn(top2_prof),
    )));

    let (bench_pp, bench_tg, base_reps) = effective_bench_params(depth, targets, top1_prof.ctx);
    let confirm_reps = base_reps.max(if matches!(depth, TuneDepth::Quick) {
        2
    } else {
        3
    });
    let display_cfg = bench_ctx.effective_cfg(cfg);

    let mut finalists: Vec<(Profile, BenchResult)> = Vec::new();
    for (orig_prof, orig_res) in [(top1_prof, top1_res), (top2_prof, top2_res)] {
        if cancel.load(Ordering::Relaxed) {
            *cancelled = true;
            return;
        }
        *step += 1;
        *est_total = (*est_total).max(*step);
        let label = format!("Verify {}", label_fn(orig_prof));
        let detail = format!(
            "confirm {confirm_reps}× · {}",
            trial_detail(&display_cfg, orig_prof)
        );
        emit(TuneEvent::Step {
            index: *step,
            total: *est_total,
            label: label.clone(),
            detail,
        });

        match bench_candidate(
            cfg,
            orig_prof,
            bench_pp,
            bench_tg,
            confirm_reps,
            depth.timeout(),
            cancel,
            bench_ctx,
        ) {
            BenchOutcome::Cancelled => {
                *cancelled = true;
                return;
            }
            BenchOutcome::Failed(reason) => {
                emit(TuneEvent::Trial(TrialRecord::failed(
                    label,
                    kv_badge(orig_prof),
                    mtp_desc(&display_cfg, orig_prof),
                    reason,
                )));
            }
            BenchOutcome::Ok(fresh) => {
                let pooled = combine_bench_results(orig_res, &fresh, true);
                let mut updated = orig_prof.clone();
                updated.works = true;
                updated.prefill_tok_s = round1(pooled.prefill_tok_s);
                updated.decode_tok_s = round1(pooled.decode_tok_s);
                updated.vram_used_mb = pooled.vram_used_mb;
                updated.tuned_gpu = Some(hw.gpu_name.clone());
                let (targets_met, verdict) = trial_verdict(&updated, targets);
                emit(TuneEvent::Trial(TrialRecord::passed(
                    label,
                    kv_badge(&updated),
                    mtp_desc(&display_cfg, &updated),
                    updated.clone(),
                    &pooled,
                    targets_met,
                    verdict,
                    true,
                )));
                finalists.push((updated, pooled));
            }
        }
    }

    if finalists.is_empty() {
        return;
    }
    let confirmed_winner = if finalists.len() == 2 {
        let (a, _) = &finalists[0];
        let (b, _) = &finalists[1];
        if should_adopt_candidate(goal, targets, b, a) {
            b.clone()
        } else {
            a.clone()
        }
    } else {
        finalists[0].0.clone()
    };

    *incumbent = Some(confirmed_winner.clone());
    sync_mtp_for_saved_winner(cfg, &confirmed_winner, hw);
    cfg.upsert_profile(confirmed_winner.clone());
    if !hw.gpu_name.is_empty() {
        cfg.gpu_profile = hw.gpu_name.clone();
    }
    let _ = cfg.save();
    emit(TuneEvent::Best(Box::new(confirmed_winner.clone())));
    emit(TuneEvent::ProfileUpdated(Box::new(confirmed_winner)));
}

/// Smart 3-phase optimizer for a single profile:
/// Phase 1: Baseline + OOM-pruned chunk sweep + constraint-boundary midpoint bisection.
/// Phase 2: MTP / DFlash draft count sweep on the winning chunk (honoring `allow_mtp_sweep`).
/// Phase 3: Untested intermediate half-step chunk refinement + Top-2 head-to-head confirmation.
fn run_single_profile<F>(
    mut cfg: Config,
    hw: &HardwareProfile,
    name: String,
    depth: TuneDepth,
    cache: Option<&BenchCacheSession>,
    cancel: Arc<AtomicBool>,
    mut emit: F,
) -> Result<Config>
where
    F: FnMut(TuneEvent),
{
    let base = cfg
        .profile(&name)
        .cloned()
        .with_context(|| format!("Profile '{name}' not found"))?;
    let goal = base.goal.clone();
    let goal_label = effective_goal_label(&goal);
    let targets = cfg.tune_targets.clone();
    let bench_ctx = BenchContext::sweep(cache);
    let parallel_fixed = base.parallel.unwrap_or(1) > 1;

    let mut chunk_grid: Vec<u32> = match (goal_label, hw.is_llama) {
        ("max-speed", false) => vec![128, 256, 512, 1024, 2048],
        ("max-prefill", _) => vec![512, 1024, 2048, 4096],
        _ => vec![256, 512, 1024, 2048],
    };
    chunk_grid.retain(|&c| hw.ai_budget_mb >= 7_000 || c <= 1024 || c == base.chunk);
    if targets.min_prefill_tok_s.is_some()
        && hw.ai_budget_mb >= 7_000
        && !chunk_grid.contains(&2048)
    {
        chunk_grid.push(2048);
    }
    if !chunk_grid.contains(&base.chunk) {
        chunk_grid.push(base.chunk);
    }
    chunk_grid.sort_unstable();

    let draft_grid: Vec<u32> =
        if base.mtp && hw.has_mtp && targets.allow_mtp_sweep && !parallel_fixed {
            if hw.is_llama {
                match depth {
                    TuneDepth::Quick => vec![2, 4, 8],
                    TuneDepth::Standard => vec![2, 4, 8, 12],
                    TuneDepth::Thorough => vec![1, 2, 4, 8, 12, 15],
                }
            } else if goal_label == "max-speed" || !matches!(depth, TuneDepth::Quick) {
                vec![1, 2, 3]
            } else {
                vec![1, 2]
            }
        } else {
            Vec::new()
        };

    let mut est_total = chunk_grid.len()
        + draft_grid.len().saturating_sub(1)
        + if targets.refine_pass { 3 } else { 0 };
    emit(TuneEvent::Started {
        mode: TuneMode::SingleProfile(name.clone()).title(),
        total: est_total,
    });
    emit(TuneEvent::Log(format!(
        "Optimize {name}: fixed ctx {} · kv {} · reserve {} MiB · goal {goal_label}",
        ctx_k_label(base.ctx),
        kv_badge(&base),
        cfg.effective_vram_margin(&base),
    )));
    if !targets.is_default() {
        emit(TuneEvent::Log(format!("Targets: {}", targets.summary())));
    }

    let mut visited = std::collections::HashSet::<(u32, bool, Option<u32>)>::new();
    let mut step = 0usize;
    let mut best: Option<Profile> = None;
    let mut succeeded = 0usize;
    let mut cancelled = false;
    let mut all_passed: Vec<(Profile, BenchResult)> = Vec::new();
    let mut chunk_results: Vec<(u32, Profile)> = Vec::new();

    let eval_one = |mut candidate: Profile,
                    cfg: &mut Config,
                    emit: &mut F,
                    step: &mut usize,
                    est_total: &mut usize,
                    visited: &mut std::collections::HashSet<(u32, bool, Option<u32>)>,
                    best: &mut Option<Profile>,
                    succeeded: &mut usize,
                    cancelled: &mut bool,
                    all_passed: &mut Vec<(Profile, BenchResult)>,
                    chunk_results: &mut Vec<(u32, Profile)>|
     -> Option<bool> {
        if cancel.load(Ordering::Relaxed) {
            *cancelled = true;
            return None;
        }
        candidate.name = name.clone();
        candidate.goal = goal.clone();
        let key = (
            candidate.chunk,
            candidate.mtp,
            candidate.mtp.then_some(candidate.mtp_drafts.unwrap_or(1)),
        );
        if !visited.insert(key) {
            return Some(false);
        }

        *step += 1;
        *est_total = (*est_total).max(*step);
        let display_cfg = bench_ctx.effective_cfg(cfg);
        let label = format!(
            "{} {} c{}{}",
            kv_badge(&candidate),
            ctx_k_label(candidate.ctx),
            candidate.chunk,
            if candidate.mtp {
                format!(" m{}", candidate.mtp_drafts.unwrap_or(1))
            } else {
                String::new()
            }
        );
        let detail = trial_detail(&display_cfg, &candidate);
        emit(TuneEvent::Step {
            index: *step,
            total: *est_total,
            label: label.clone(),
            detail,
        });

        let (bench_pp, bench_tg, bench_reps) =
            effective_bench_params(depth, &targets, candidate.ctx);
        match bench_candidate(
            cfg,
            &candidate,
            bench_pp,
            bench_tg,
            bench_reps,
            depth.timeout(),
            &cancel,
            bench_ctx,
        ) {
            BenchOutcome::Cancelled => {
                *cancelled = true;
                None
            }
            BenchOutcome::Failed(reason) => {
                let is_oom = reason.to_ascii_lowercase().contains("out of vram");
                emit(TuneEvent::Trial(TrialRecord::failed(
                    label,
                    kv_badge(&candidate),
                    mtp_desc(&display_cfg, &candidate),
                    reason,
                )));
                Some(is_oom)
            }
            BenchOutcome::Ok(res) => {
                *succeeded += 1;
                candidate.works = true;
                candidate.prefill_tok_s = round1(res.prefill_tok_s);
                candidate.decode_tok_s = round1(res.decode_tok_s);
                candidate.vram_used_mb = res.vram_used_mb;
                candidate.tuned_gpu = Some(hw.gpu_name.clone());

                let (targets_met, verdict) = trial_verdict(&candidate, &targets);
                emit(TuneEvent::Trial(TrialRecord::passed(
                    label,
                    kv_badge(&candidate),
                    mtp_desc(&display_cfg, &candidate),
                    candidate.clone(),
                    &res,
                    targets_met,
                    verdict,
                    false,
                )));

                chunk_results.push((candidate.chunk, candidate.clone()));
                all_passed.push((candidate.clone(), res));

                let better = best
                    .as_ref()
                    .is_none_or(|b| should_adopt_candidate(&goal, &targets, &candidate, b));
                if better {
                    *best = Some(candidate.clone());
                    sync_mtp_for_saved_winner(cfg, &candidate, hw);
                    cfg.upsert_profile(candidate.clone());
                    if !hw.gpu_name.is_empty() {
                        cfg.gpu_profile = hw.gpu_name.clone();
                    }
                    let _ = cfg.save();
                    emit(TuneEvent::Best(Box::new(candidate.clone())));
                    emit(TuneEvent::ProfileUpdated(Box::new(candidate)));
                }
                Some(false)
            }
        }
    };

    // Phase 1: Baseline + OOM-pruned chunk sweep + boundary midpoint bisection
    emit(TuneEvent::Log("Phase 1/3: Prefill chunk sweep".into()));
    let _ = eval_one(
        base.clone(),
        &mut cfg,
        &mut emit,
        &mut step,
        &mut est_total,
        &mut visited,
        &mut best,
        &mut succeeded,
        &mut cancelled,
        &mut all_passed,
        &mut chunk_results,
    );
    let mut oom_at: Option<u32> = None;
    for &chunk in &chunk_grid {
        if cancelled {
            break;
        }
        if oom_at.is_some_and(|oom| chunk >= oom) {
            continue;
        }
        let mut c = base.clone();
        c.chunk = chunk;
        if let Some(is_oom) = eval_one(
            c,
            &mut cfg,
            &mut emit,
            &mut step,
            &mut est_total,
            &mut visited,
            &mut best,
            &mut succeeded,
            &mut cancelled,
            &mut all_passed,
            &mut chunk_results,
        ) && is_oom
        {
            oom_at = Some(oom_at.map_or(chunk, |prev| prev.min(chunk)));
        }
    }
    // Up to 2 bisection steps along the min_prefill boundary.
    for _ in 0..2 {
        if cancelled {
            break;
        }
        let Some(mid) = boundary_midpoint_chunk(&chunk_results, &targets, oom_at) else {
            break;
        };
        emit(TuneEvent::Log(format!(
            "Probing prefill-floor boundary chunk c{mid}"
        )));
        let mut c = base.clone();
        c.chunk = mid;
        if let Some(is_oom) = eval_one(
            c,
            &mut cfg,
            &mut emit,
            &mut step,
            &mut est_total,
            &mut visited,
            &mut best,
            &mut succeeded,
            &mut cancelled,
            &mut all_passed,
            &mut chunk_results,
        ) && is_oom
        {
            oom_at = Some(oom_at.map_or(mid, |prev| prev.min(mid)));
        }
    }

    // Phase 2: Draft count sweep ON THE WINNING CHUNK from Phase 1
    if !cancelled && !draft_grid.is_empty() {
        let start = best.clone().unwrap_or_else(|| base.clone());
        emit(TuneEvent::Log(format!(
            "Phase 2/3: Draft sweep at winning chunk c{}",
            start.chunk
        )));
        for &drafts in &draft_grid {
            if cancelled {
                break;
            }
            let mut c = start.clone();
            c.mtp = true;
            c.mtp_drafts = Some(drafts);
            let _ = eval_one(
                c,
                &mut cfg,
                &mut emit,
                &mut step,
                &mut est_total,
                &mut visited,
                &mut best,
                &mut succeeded,
                &mut cancelled,
                &mut all_passed,
                &mut chunk_results,
            );
        }
    }

    // Phase 3: Untested intermediate chunk refinement + Top-2 confirmation
    if !cancelled
        && targets.refine_pass
        && let Some(winner) = best.clone()
    {
        let tested_chunks: Vec<u32> = chunk_results.iter().map(|(c, _)| *c).collect();
        let neighbors = neighbor_refine_chunks(winner.chunk, oom_at, &tested_chunks);
        if !neighbors.is_empty() {
            emit(TuneEvent::Log(format!(
                "Phase 3/3: Intermediate chunk refinement around c{}",
                winner.chunk
            )));
            for chunk in neighbors {
                if cancelled {
                    break;
                }
                let mut c = best.clone().unwrap_or_else(|| winner.clone());
                c.chunk = chunk;
                let _ = eval_one(
                    c,
                    &mut cfg,
                    &mut emit,
                    &mut step,
                    &mut est_total,
                    &mut visited,
                    &mut best,
                    &mut succeeded,
                    &mut cancelled,
                    &mut all_passed,
                    &mut chunk_results,
                );
            }
        }
        run_top2_confirmation(
            &all_passed,
            &mut best,
            &goal,
            &targets,
            depth,
            &mut cfg,
            hw,
            bench_ctx,
            &mut step,
            &mut est_total,
            &cancel,
            &mut cancelled,
            &mut emit,
            |p| {
                format!(
                    "c{}{}",
                    p.chunk,
                    if p.mtp {
                        format!(" m{}", p.mtp_drafts.unwrap_or(1))
                    } else {
                        String::new()
                    }
                )
            },
        );
    }

    let summary = if cancelled {
        match &best {
            Some(w) => format!(
                "Cancelled after {step} trials · best {name}: c{} · {:.1}/{:.1} tok/s",
                w.chunk, w.prefill_tok_s, w.decode_tok_s
            ),
            None => format!("Cancelled Optimize {name} after {step} trials"),
        }
    } else {
        match &best {
            Some(winner) => format!(
                "Saved {name} ({goal_label}): {} ctx · {} · chunk {} · {:.1} prefill / {:.1} decode tok/s",
                ctx_k_label(winner.ctx),
                kv_badge(winner),
                winner.chunk,
                winner.prefill_tok_s,
                winner.decode_tok_s
            ),
            None => format!("No working configuration found for {name} within reserve"),
        }
    };

    emit(TuneEvent::Finished {
        summary,
        ok: succeeded > 0,
        cancelled,
    });
    Ok(cfg)
}

/// Benchmark every saved profile in `config.profiles` as currently configured.
fn run_profile_list<F>(
    mut cfg: Config,
    hw: &HardwareProfile,
    depth: TuneDepth,
    cache: Option<&BenchCacheSession>,
    cancel: Arc<AtomicBool>,
    mut emit: F,
) -> Result<Config>
where
    F: FnMut(TuneEvent),
{
    let bench_ctx = BenchContext::as_configured(cache);
    let candidates = cfg.profiles.clone();
    let total = candidates.len();
    emit(TuneEvent::Started {
        mode: TuneMode::AllProfiles.title(),
        total,
    });

    let mut saved = 0usize;
    let mut succeeded = 0usize;

    for (idx, mut candidate) in candidates.into_iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            emit(TuneEvent::Finished {
                summary: format!("Cancelled after {idx}/{total} trials ({saved} saved)"),
                ok: false,
                cancelled: true,
            });
            return Ok(cfg);
        }

        let label = trial_label(&candidate, true);
        let detail = trial_detail(&cfg, &candidate);
        emit(TuneEvent::Step {
            index: idx + 1,
            total,
            label: label.clone(),
            detail,
        });

        let (bench_pp, bench_tg, bench_reps) =
            effective_bench_params(depth, &cfg.tune_targets, candidate.ctx);
        match bench_candidate(
            &cfg,
            &candidate,
            bench_pp,
            bench_tg,
            bench_reps,
            depth.timeout(),
            &cancel,
            bench_ctx,
        ) {
            BenchOutcome::Cancelled => {
                emit(TuneEvent::Finished {
                    summary: format!("Cancelled during trial {}/{total} ({saved} saved)", idx + 1),
                    ok: false,
                    cancelled: true,
                });
                return Ok(cfg);
            }
            BenchOutcome::Failed(reason) => {
                emit(TuneEvent::Trial(TrialRecord::failed(
                    label,
                    kv_badge(&candidate),
                    mtp_desc(&cfg, &candidate),
                    reason.clone(),
                )));
                candidate.works = false;
                candidate.prefill_tok_s = 0.0;
                candidate.decode_tok_s = 0.0;
                candidate.tuned_gpu = Some(hw.gpu_name.clone());
                candidate.note = reason;
                cfg.upsert_profile(candidate.clone());
                if !hw.gpu_name.is_empty() {
                    cfg.gpu_profile = hw.gpu_name.clone();
                }
                let _ = cfg.save();
                emit(TuneEvent::ProfileUpdated(Box::new(candidate)));
                saved += 1;
            }
            BenchOutcome::Ok(res) => {
                succeeded += 1;
                candidate.works = true;
                candidate.prefill_tok_s = round1(res.prefill_tok_s);
                candidate.decode_tok_s = round1(res.decode_tok_s);
                candidate.vram_used_mb = res.vram_used_mb;
                candidate.tuned_gpu = Some(hw.gpu_name.clone());

                let (targets_met, verdict) = trial_verdict(&candidate, &cfg.tune_targets);
                emit(TuneEvent::Trial(TrialRecord::passed(
                    label,
                    kv_badge(&candidate),
                    mtp_desc(&cfg, &candidate),
                    candidate.clone(),
                    &res,
                    targets_met,
                    verdict,
                    false,
                )));

                cfg.upsert_profile(candidate.clone());
                if !hw.gpu_name.is_empty() {
                    cfg.gpu_profile = hw.gpu_name.clone();
                }
                let _ = cfg.save();
                saved += 1;
                emit(TuneEvent::ProfileUpdated(Box::new(candidate)));
            }
        }
    }

    let summary = format!("Benchmarked {total} profiles ({succeeded} passed, {saved} saved)");
    emit(TuneEvent::Finished {
        summary,
        ok: succeeded > 0,
        cancelled: false,
    });
    Ok(cfg)
}

type ExtendedKey = (
    u32,
    Option<String>,
    bool,
    Option<u32>,
    Option<String>,
    Option<String>,
    bool,
    bool,
    bool,
);

fn extended_key(p: &Profile) -> ExtendedKey {
    (
        p.chunk,
        p.kv_host.clone().filter(|s| !s.is_empty()),
        p.mtp,
        if p.mtp { p.mtp_drafts } else { None },
        p.ple_rows.clone().filter(|s| !s.is_empty()),
        p.spec_type.clone().filter(|s| !s.is_empty() && s != "none"),
        p.pin,
        p.prefill_cpu,
        p.fast_cpu,
    )
}

fn extended_trial_label(p: &Profile) -> String {
    let mut parts = vec![format!("c{}", p.chunk)];
    if p.kv_host.as_deref().is_some_and(|h| !h.is_empty()) {
        parts.push("HostKV".into());
    }
    if p.mtp {
        parts.push(format!("m{}", p.mtp_drafts.unwrap_or(1)));
    } else {
        parts.push("noMTP".into());
    }
    if let Some(ple) = p.ple_rows.as_deref().filter(|s| !s.is_empty()) {
        parts.push(format!("ple:{ple}"));
    }
    if let Some(spec) = p
        .spec_type
        .as_deref()
        .filter(|s| !s.is_empty() && *s != "none")
    {
        parts.push(format!("spec:{spec}"));
    }
    if p.pin {
        parts.push("pin".into());
    }
    if p.prefill_cpu {
        parts.push("pcpu".into());
    }
    if p.fast_cpu {
        parts.push("fcpu".into());
    }
    parts.join(" ")
}

fn extended_gpu_chunks(hw: &HardwareProfile, depth: TuneDepth, goal: &str) -> Vec<u32> {
    let mut chunks = if matches!(depth, TuneDepth::Quick) {
        if !hw.is_llama && effective_goal_label(goal) == "max-speed" {
            vec![128, 256, 512, 1024, 2048]
        } else {
            vec![256, 512, 1024, 2048]
        }
    } else {
        vec![128, 256, 512, 1024, 2048]
    };
    if hw.ai_budget_mb >= 7_000 {
        chunks.push(4096);
    }
    chunks
}

fn extended_host_chunks(hw: &HardwareProfile, depth: TuneDepth, goal: &str) -> Vec<u32> {
    let mut chunks = if hw.ai_budget_mb >= 7_000 || !matches!(depth, TuneDepth::Quick) {
        vec![512, 1024, 2048]
    } else {
        vec![512, 1024]
    };
    match effective_goal_label(goal) {
        "max-speed" if !hw.is_llama => {
            if !matches!(depth, TuneDepth::Quick) {
                chunks.insert(0, 128);
                chunks.insert(1, 256);
            } else {
                chunks.insert(0, 256);
            }
        }
        "max-prefill" if hw.ai_budget_mb >= 7_000 => {
            chunks.push(4096);
        }
        _ => {}
    }
    chunks
}

fn extended_mtp_drafts(depth: TuneDepth, is_llama: bool) -> Vec<u32> {
    if is_llama {
        return match depth {
            TuneDepth::Quick => vec![2, 4, 8],
            TuneDepth::Standard => vec![1, 2, 4, 8],
            TuneDepth::Thorough => vec![1, 2, 4, 8, 12, 15],
        };
    }
    match depth {
        TuneDepth::Quick => vec![1, 2],
        TuneDepth::Standard => vec![1, 2, 3],
        TuneDepth::Thorough => vec![1, 2, 3, 4],
    }
}

fn extended_summary(name: &str, p: &Profile, goal_label: &str) -> String {
    format!(
        "Extended {name} ({goal_label}): {} · {:.1} prefill / {:.1} decode tok/s",
        extended_trial_label(p),
        p.prefill_tok_s,
        p.decode_tok_s
    )
}

/// Extended tuning for one profile using smart staged coordinate descent with
/// OOM pruning, prefill-floor boundary bisection, joint KV×MTP checks, model/hardware
/// stage pruning, complexity hysteresis, intermediate refinement, and Top-2 confirmation.
///
/// Keeps KV cache format (`kv`/`k`/`v`), context (`ctx`), VRAM reserve (`vram_margin_mb`),
/// reasoning effort, output limit, model, LoRA, parallel, and name fixed while testing
/// prefill chunk, KV placement, MTP & draft count, PLE rows, speculative lookup, and
/// CPU tuning flags, picking the best configuration for the profile's `goal`.
fn run_extended_profile<F>(
    mut cfg: Config,
    hw: &HardwareProfile,
    name: String,
    depth: TuneDepth,
    cache: Option<&BenchCacheSession>,
    cancel: Arc<AtomicBool>,
    mut emit: F,
) -> Result<Config>
where
    F: FnMut(TuneEvent),
{
    let base = cfg
        .profile(&name)
        .cloned()
        .with_context(|| format!("Profile '{name}' not found"))?;
    let goal = base.goal.clone();
    let goal_label = effective_goal_label(&goal);
    let targets = cfg.tune_targets.clone();
    let bench_ctx = BenchContext::sweep(cache);
    let parallel_fixed = base.parallel.unwrap_or(1) > 1;
    let base_is_host_kv = base.kv_host.as_deref().is_some_and(|h| !h.is_empty());

    let model_first = crate::models::first_shard(Path::new(&cfg.profile_model(&base)));
    let model_info = if hw.is_llama {
        StrataModelInfo {
            has_ple: false,
            is_moe: false,
            model_size_mb: 0,
        }
    } else {
        probe_strata_model_info(&cfg, Path::new(&model_first))
    };

    let gpu_chunks = if targets.allow_host_kv || !base_is_host_kv {
        extended_gpu_chunks(hw, depth, &goal)
    } else {
        Vec::new()
    };
    let host_chunks = if targets.allow_host_kv || base_is_host_kv {
        extended_host_chunks(hw, depth, &goal)
    } else {
        Vec::new()
    };
    let mtp_drafts = if targets.allow_mtp_sweep && hw.has_mtp && !parallel_fixed {
        extended_mtp_drafts(depth, hw.is_llama)
    } else {
        Vec::new()
    };
    let extra_cpu = if !targets.allow_cpu_sweep || hw.is_llama {
        0
    } else {
        usize::from(matches!(depth, TuneDepth::Thorough))
    };
    let skip_ple_ram = !hw.is_llama
        && !matches!(depth, TuneDepth::Thorough)
        && base.ple_rows.as_deref() != Some("ram")
        && model_info.model_size_mb > 0
        && model_info.model_size_mb + 4096 > hw.ram_total_mb;
    let ple_steps = if hw.is_llama || !model_info.has_ple {
        0
    } else if skip_ple_ram {
        2
    } else {
        3
    };
    let spec_steps = if targets.allow_spec_sweep {
        if hw.is_llama || matches!(depth, TuneDepth::Thorough) {
            4
        } else {
            3
        }
    } else {
        0
    };
    let cpu_steps = if !targets.allow_cpu_sweep || hw.is_llama {
        0
    } else {
        6
    };
    let refine_steps = if targets.refine_pass { 4 } else { 0 };
    let mut est_total = 1
        + gpu_chunks.len()
        + host_chunks.len()
        + if mtp_drafts.is_empty() {
            0
        } else {
            1 + mtp_drafts.len()
        }
        + ple_steps
        + spec_steps
        + cpu_steps
        + extra_cpu
        + refine_steps;

    emit(TuneEvent::Started {
        mode: TuneMode::ExtendedProfile(name.clone()).title(),
        total: est_total,
    });
    emit(TuneEvent::Log(format!(
        "Extended tune for {name}: fixed ctx {} · kv {} · reserve {} MiB · goal {goal_label}",
        ctx_k_label(base.ctx),
        kv_badge(&base),
        cfg.effective_vram_margin(&base),
    )));
    if !targets.is_default() {
        emit(TuneEvent::Log(format!("Targets: {}", targets.summary())));
    }
    if hw.is_llama {
        emit(TuneEvent::Log(
            "llama.cpp engine: skipping RustingStrata-only PLE and CPU-pin/prefill-cpu/fast-cpu stages."
                .into(),
        ));
    } else if !model_info.has_ple {
        emit(TuneEvent::Log(
            "Model metadata has no PLE table — skipping Stage 3 (PLE rows).".into(),
        ));
    }
    if parallel_fixed {
        emit(TuneEvent::Log(format!(
            "Note: --parallel {} is serve-only; preserved as-is and MTP sweep skipped (parallel disables MTP).",
            base.parallel.unwrap_or(1)
        )));
    }

    let mut visited = std::collections::HashSet::new();
    let mut step = 0usize;
    let mut best: Option<Profile> = None;
    let mut succeeded = 0usize;
    let mut cancelled = false;
    let mut all_passed: Vec<(Profile, BenchResult)> = Vec::new();
    let mut all_experts_gpu_resident = false;

    enum EvalOutcome {
        Cancelled,
        Skipped,
        Oom,
        Failed,
        Passed(Box<Profile>),
    }

    let eval_candidate = |mut candidate: Profile,
                          cfg: &mut Config,
                          emit: &mut F,
                          step: &mut usize,
                          est_total: &mut usize,
                          visited: &mut std::collections::HashSet<ExtendedKey>,
                          best: &mut Option<Profile>,
                          succeeded: &mut usize,
                          cancelled: &mut bool,
                          all_passed: &mut Vec<(Profile, BenchResult)>,
                          all_experts_gpu_resident: &mut bool|
     -> EvalOutcome {
        if cancel.load(Ordering::Relaxed) {
            *cancelled = true;
            return EvalOutcome::Cancelled;
        }
        // Always enforce fixed fields from `base`.
        candidate.name = name.clone();
        candidate.ctx = base.ctx;
        candidate.kv = base.kv.clone();
        candidate.k = base.k.clone();
        candidate.v = base.v.clone();
        candidate.vram_margin_mb = base.vram_margin_mb;
        candidate.effort = base.effort.clone();
        candidate.output = base.output;
        candidate.model = base.model.clone();
        candidate.lora = base.lora.clone();
        candidate.goal = base.goal.clone();
        candidate.parallel = base.parallel;
        candidate.quality_pct = base.quality_pct;

        let key = extended_key(&candidate);
        if !visited.insert(key) {
            *est_total = (*est_total).saturating_sub(1).max(*step);
            return EvalOutcome::Skipped;
        }

        *step += 1;
        *est_total = (*est_total).max(*step);
        let display_cfg = bench_ctx.effective_cfg(cfg);
        let label = extended_trial_label(&candidate);
        let detail = trial_detail(&display_cfg, &candidate);
        emit(TuneEvent::Step {
            index: *step,
            total: *est_total,
            label: label.clone(),
            detail,
        });

        let (bench_pp, bench_tg, bench_reps) =
            effective_bench_params(depth, &targets, candidate.ctx);
        match bench_candidate(
            cfg,
            &candidate,
            bench_pp,
            bench_tg,
            bench_reps,
            depth.timeout(),
            &cancel,
            bench_ctx,
        ) {
            BenchOutcome::Cancelled => {
                *cancelled = true;
                EvalOutcome::Cancelled
            }
            BenchOutcome::Failed(reason) => {
                let is_oom = reason.to_ascii_lowercase().contains("out of vram");
                emit(TuneEvent::Trial(TrialRecord::failed(
                    label,
                    kv_badge(&candidate),
                    mtp_desc(&display_cfg, &candidate),
                    reason,
                )));
                if is_oom {
                    EvalOutcome::Oom
                } else {
                    EvalOutcome::Failed
                }
            }
            BenchOutcome::Ok(res) => {
                *succeeded += 1;
                if let (Some(resident), Some(total)) = (res.experts_resident, res.experts_total)
                    && total > 0
                    && resident >= total
                {
                    *all_experts_gpu_resident = true;
                }
                candidate.works = true;
                candidate.prefill_tok_s = round1(res.prefill_tok_s);
                candidate.decode_tok_s = round1(res.decode_tok_s);
                candidate.vram_used_mb = res.vram_used_mb;
                candidate.tuned_gpu = Some(hw.gpu_name.clone());

                let (targets_met, verdict) = trial_verdict(&candidate, &targets);
                emit(TuneEvent::Trial(TrialRecord::passed(
                    label,
                    kv_badge(&candidate),
                    mtp_desc(&display_cfg, &candidate),
                    candidate.clone(),
                    &res,
                    targets_met,
                    verdict,
                    false,
                )));

                all_passed.push((candidate.clone(), res));

                let better = best
                    .as_ref()
                    .is_none_or(|b| should_adopt_candidate(&goal, &targets, &candidate, b));
                if better {
                    *best = Some(candidate.clone());
                    sync_mtp_for_saved_winner(cfg, &candidate, hw);
                    cfg.upsert_profile(candidate.clone());
                    if !hw.gpu_name.is_empty() {
                        cfg.gpu_profile = hw.gpu_name.clone();
                    }
                    let _ = cfg.save();
                    emit(TuneEvent::Best(Box::new(candidate.clone())));
                    emit(TuneEvent::ProfileUpdated(Box::new(candidate.clone())));
                }
                EvalOutcome::Passed(Box::new(candidate))
            }
        }
    };

    let mut gpu_chunk_results: Vec<(u32, Profile)> = Vec::new();
    let mut host_chunk_results: Vec<(u32, Profile)> = Vec::new();
    let mut gpu_oom_at: Option<u32> = None;
    let mut host_oom_at: Option<u32> = None;
    let mut stage1_mtp = base.mtp;
    let mut best_gpu: Option<Profile> = None;
    let mut best_host: Option<Profile> = None;

    let record_stage1 = |p: &Profile,
                         gpu_chunk_results: &mut Vec<(u32, Profile)>,
                         host_chunk_results: &mut Vec<(u32, Profile)>,
                         best_gpu: &mut Option<Profile>,
                         best_host: &mut Option<Profile>| {
        let is_host = p.kv_host.as_deref().is_some_and(|h| !h.is_empty());
        if is_host {
            host_chunk_results.push((p.chunk, p.clone()));
            if best_host
                .as_ref()
                .is_none_or(|b| is_better_for_goal_with(&goal, &targets, p, b))
            {
                *best_host = Some(p.clone());
            }
        } else {
            gpu_chunk_results.push((p.chunk, p.clone()));
            if best_gpu
                .as_ref()
                .is_none_or(|b| is_better_for_goal_with(&goal, &targets, p, b))
            {
                *best_gpu = Some(p.clone());
            }
        }
    };

    // Stage 0: Baseline
    emit(TuneEvent::Log("Stage 0/6: Baseline profile".into()));
    if let EvalOutcome::Passed(p) = eval_candidate(
        base.clone(),
        &mut cfg,
        &mut emit,
        &mut step,
        &mut est_total,
        &mut visited,
        &mut best,
        &mut succeeded,
        &mut cancelled,
        &mut all_passed,
        &mut all_experts_gpu_resident,
    ) {
        record_stage1(
            &p,
            &mut gpu_chunk_results,
            &mut host_chunk_results,
            &mut best_gpu,
            &mut best_host,
        );
    }

    // Stage 1: Prefill chunk & KV placement (with OOM pruning & prefill-floor boundary bisection)
    if !cancelled {
        emit(TuneEvent::Log(format!(
            "Stage 1/6: Prefill chunk & KV placement (goal: {goal_label})"
        )));
        let start = best.clone().unwrap_or_else(|| base.clone());
        stage1_mtp = start.mtp;
        for &chunk in &gpu_chunks {
            if cancelled {
                break;
            }
            if gpu_oom_at.is_some_and(|oom| chunk >= oom) {
                est_total = est_total.saturating_sub(1).max(step);
                continue;
            }
            let mut c = start.clone();
            c.kv_host = None;
            c.chunk = chunk;
            match eval_candidate(
                c,
                &mut cfg,
                &mut emit,
                &mut step,
                &mut est_total,
                &mut visited,
                &mut best,
                &mut succeeded,
                &mut cancelled,
                &mut all_passed,
                &mut all_experts_gpu_resident,
            ) {
                EvalOutcome::Oom => {
                    gpu_oom_at = Some(gpu_oom_at.map_or(chunk, |prev| prev.min(chunk)));
                }
                EvalOutcome::Passed(p) => record_stage1(
                    &p,
                    &mut gpu_chunk_results,
                    &mut host_chunk_results,
                    &mut best_gpu,
                    &mut best_host,
                ),
                _ => {}
            }
        }
        for _ in 0..2 {
            if cancelled {
                break;
            }
            let Some(mid) = boundary_midpoint_chunk(&gpu_chunk_results, &targets, gpu_oom_at)
            else {
                break;
            };
            emit(TuneEvent::Log(format!(
                "Probing GPU-KV prefill-floor boundary chunk c{mid}"
            )));
            let mut c = start.clone();
            c.kv_host = None;
            c.chunk = mid;
            match eval_candidate(
                c,
                &mut cfg,
                &mut emit,
                &mut step,
                &mut est_total,
                &mut visited,
                &mut best,
                &mut succeeded,
                &mut cancelled,
                &mut all_passed,
                &mut all_experts_gpu_resident,
            ) {
                EvalOutcome::Oom => {
                    gpu_oom_at = Some(gpu_oom_at.map_or(mid, |prev| prev.min(mid)));
                }
                EvalOutcome::Passed(p) => record_stage1(
                    &p,
                    &mut gpu_chunk_results,
                    &mut host_chunk_results,
                    &mut best_gpu,
                    &mut best_host,
                ),
                _ => {}
            }
        }

        for &chunk in &host_chunks {
            if cancelled {
                break;
            }
            if host_oom_at.is_some_and(|oom| chunk >= oom) {
                est_total = est_total.saturating_sub(1).max(step);
                continue;
            }
            let mut c = start.clone();
            c.kv_host = Some("all".into());
            c.chunk = chunk;
            match eval_candidate(
                c,
                &mut cfg,
                &mut emit,
                &mut step,
                &mut est_total,
                &mut visited,
                &mut best,
                &mut succeeded,
                &mut cancelled,
                &mut all_passed,
                &mut all_experts_gpu_resident,
            ) {
                EvalOutcome::Oom => {
                    host_oom_at = Some(host_oom_at.map_or(chunk, |prev| prev.min(chunk)));
                }
                EvalOutcome::Passed(p) => record_stage1(
                    &p,
                    &mut gpu_chunk_results,
                    &mut host_chunk_results,
                    &mut best_gpu,
                    &mut best_host,
                ),
                _ => {}
            }
        }
        for _ in 0..2 {
            if cancelled {
                break;
            }
            let Some(mid) = boundary_midpoint_chunk(&host_chunk_results, &targets, host_oom_at)
            else {
                break;
            };
            emit(TuneEvent::Log(format!(
                "Probing HostKV prefill-floor boundary chunk c{mid}"
            )));
            let mut c = start.clone();
            c.kv_host = Some("all".into());
            c.chunk = mid;
            match eval_candidate(
                c,
                &mut cfg,
                &mut emit,
                &mut step,
                &mut est_total,
                &mut visited,
                &mut best,
                &mut succeeded,
                &mut cancelled,
                &mut all_passed,
                &mut all_experts_gpu_resident,
            ) {
                EvalOutcome::Oom => {
                    host_oom_at = Some(host_oom_at.map_or(mid, |prev| prev.min(mid)));
                }
                EvalOutcome::Passed(p) => record_stage1(
                    &p,
                    &mut gpu_chunk_results,
                    &mut host_chunk_results,
                    &mut best_gpu,
                    &mut best_host,
                ),
                _ => {}
            }
        }
    }

    // Stage 2: MTP & draft count + joint (KV placement × MTP) interaction check
    if !cancelled && !mtp_drafts.is_empty() {
        emit(TuneEvent::Log("Stage 2/6: MTP & draft count".into()));
        let start = best.clone().unwrap_or_else(|| base.clone());
        let mut off = start.clone();
        off.mtp = false;
        off.mtp_drafts = None;
        let _ = eval_candidate(
            off,
            &mut cfg,
            &mut emit,
            &mut step,
            &mut est_total,
            &mut visited,
            &mut best,
            &mut succeeded,
            &mut cancelled,
            &mut all_passed,
            &mut all_experts_gpu_resident,
        );
        let mut draft_oom_at: Option<u32> = None;
        for &drafts in &mtp_drafts {
            if cancelled {
                break;
            }
            if draft_oom_at.is_some_and(|oom| drafts >= oom) {
                est_total = est_total.saturating_sub(1).max(step);
                continue;
            }
            let mut c = start.clone();
            c.mtp = true;
            c.mtp_drafts = Some(drafts);
            if matches!(
                eval_candidate(
                    c,
                    &mut cfg,
                    &mut emit,
                    &mut step,
                    &mut est_total,
                    &mut visited,
                    &mut best,
                    &mut succeeded,
                    &mut cancelled,
                    &mut all_passed,
                    &mut all_experts_gpu_resident,
                ),
                EvalOutcome::Oom
            ) {
                draft_oom_at = Some(draft_oom_at.map_or(drafts, |prev| prev.min(drafts)));
            }
        }
        // Joint KV-placement × MTP check: if the alternate KV placement also passed Stage 1,
        // test it with Stage 2's winning MTP/draft count (catches HostKV + higher MTP synergy).
        if !cancelled && let Some(ref cur_best) = best.clone() {
            let cur_is_host = cur_best.kv_host.as_deref().is_some_and(|h| !h.is_empty());
            let alt_kv = if cur_is_host {
                best_gpu.clone()
            } else {
                best_host.clone()
            };
            if let Some(mut alt) = alt_kv {
                alt.mtp = cur_best.mtp;
                alt.mtp_drafts = cur_best.mtp_drafts;
                if !visited.contains(&extended_key(&alt)) {
                    emit(TuneEvent::Log(format!(
                        "Joint KV×MTP check: testing {} with {}",
                        extended_trial_label(&alt),
                        if cur_best.mtp {
                            format!("m{}", cur_best.mtp_drafts.unwrap_or(1))
                        } else {
                            "noMTP".into()
                        }
                    )));
                    let _ = eval_candidate(
                        alt,
                        &mut cfg,
                        &mut emit,
                        &mut step,
                        &mut est_total,
                        &mut visited,
                        &mut best,
                        &mut succeeded,
                        &mut cancelled,
                        &mut all_passed,
                        &mut all_experts_gpu_resident,
                    );
                }
            }
        }
    }

    // Stage 3: PLE rows (RustingStrata PLE models only)
    if !cancelled && !hw.is_llama && model_info.has_ple {
        emit(TuneEvent::Log("Stage 3/6: PLE n-gram row placement".into()));
        let start = best.clone().unwrap_or_else(|| base.clone());
        let ple_options: &[&str] = if skip_ple_ram {
            emit(TuneEvent::Log(format!(
                "Skipping ple:ram on {} (model {:.1} GiB + 4 GiB headroom > {:.1} GiB host RAM)",
                depth.label(),
                model_info.model_size_mb as f64 / 1024.0,
                hw.ram_total_mb as f64 / 1024.0,
            )));
            &["auto", "disk"]
        } else {
            &["auto", "ram", "disk"]
        };
        for &ple in ple_options {
            if cancelled {
                break;
            }
            let mut c = start.clone();
            c.ple_rows = Some(ple.into());
            let _ = eval_candidate(
                c,
                &mut cfg,
                &mut emit,
                &mut step,
                &mut est_total,
                &mut visited,
                &mut best,
                &mut succeeded,
                &mut cancelled,
                &mut all_passed,
                &mut all_experts_gpu_resident,
            );
        }
    }

    // Stage 4: Speculative lookup
    if !cancelled && targets.allow_spec_sweep {
        emit(TuneEvent::Log(
            "Stage 4/6: Speculative lookup drafter".into(),
        ));
        let start = best.clone().unwrap_or_else(|| base.clone());
        let specs: &[Option<&str>] = if hw.is_llama {
            &[None, Some("ngram-mod"), Some("ngram-cache")]
        } else if matches!(depth, TuneDepth::Thorough) {
            &[None, Some("suffix"), Some("ngram-cache"), Some("ngram-mod")]
        } else {
            &[None, Some("suffix"), Some("ngram-cache")]
        };
        for &spec in specs {
            if cancelled {
                break;
            }
            let mut c = start.clone();
            c.spec_type = spec.map(String::from);
            let _ = eval_candidate(
                c,
                &mut cfg,
                &mut emit,
                &mut step,
                &mut est_total,
                &mut visited,
                &mut best,
                &mut succeeded,
                &mut cancelled,
                &mut all_passed,
                &mut all_experts_gpu_resident,
            );
        }
    }

    // Stage 5: CPU tuning flags (RustingStrata hybrid GPU+CPU offload only)
    if !cancelled && targets.allow_cpu_sweep && !hw.is_llama {
        if all_experts_gpu_resident && !model_info.is_moe {
            emit(TuneEvent::Log(
                "Skipping Stage 5 (CPU flags): dense model runs fully on GPU.".into(),
            ));
        } else if all_experts_gpu_resident {
            emit(TuneEvent::Log(
                "Skipping Stage 5 (CPU flags): 100% experts are GPU-resident.".into(),
            ));
        } else {
            emit(TuneEvent::Log("Stage 5/6: CPU tuning flags".into()));
            for pin in [false, true] {
                if cancelled {
                    break;
                }
                let mut c = best.clone().unwrap_or_else(|| base.clone());
                c.pin = pin;
                let _ = eval_candidate(
                    c,
                    &mut cfg,
                    &mut emit,
                    &mut step,
                    &mut est_total,
                    &mut visited,
                    &mut best,
                    &mut succeeded,
                    &mut cancelled,
                    &mut all_passed,
                    &mut all_experts_gpu_resident,
                );
            }
            for prefill_cpu in [false, true] {
                if cancelled {
                    break;
                }
                let mut c = best.clone().unwrap_or_else(|| base.clone());
                c.prefill_cpu = prefill_cpu;
                let _ = eval_candidate(
                    c,
                    &mut cfg,
                    &mut emit,
                    &mut step,
                    &mut est_total,
                    &mut visited,
                    &mut best,
                    &mut succeeded,
                    &mut cancelled,
                    &mut all_passed,
                    &mut all_experts_gpu_resident,
                );
            }
            for fast_cpu in [false, true] {
                if cancelled {
                    break;
                }
                let mut c = best.clone().unwrap_or_else(|| base.clone());
                c.fast_cpu = fast_cpu;
                let _ = eval_candidate(
                    c,
                    &mut cfg,
                    &mut emit,
                    &mut step,
                    &mut est_total,
                    &mut visited,
                    &mut best,
                    &mut succeeded,
                    &mut cancelled,
                    &mut all_passed,
                    &mut all_experts_gpu_resident,
                );
            }
            if matches!(depth, TuneDepth::Thorough) && !cancelled {
                let mut both = best.clone().unwrap_or_else(|| base.clone());
                both.prefill_cpu = true;
                both.fast_cpu = true;
                let _ = eval_candidate(
                    both,
                    &mut cfg,
                    &mut emit,
                    &mut step,
                    &mut est_total,
                    &mut visited,
                    &mut best,
                    &mut succeeded,
                    &mut cancelled,
                    &mut all_passed,
                    &mut all_experts_gpu_resident,
                );
            }
        }
    }

    // Stage 6: Intermediate chunk refinement + Top-2 head-to-head confirmation pass
    if !cancelled
        && targets.refine_pass
        && let Some(winner) = best.clone()
    {
        emit(TuneEvent::Log(
            "Stage 6/6: Intermediate refinement & confirmation pass".into(),
        ));
        let winner_is_host = winner.kv_host.as_deref().is_some_and(|h| !h.is_empty());
        let mtp_freed_vram = !winner.mtp && stage1_mtp;
        let mut oom_limit = if mtp_freed_vram {
            None
        } else if winner_is_host {
            host_oom_at
        } else {
            gpu_oom_at
        };
        let tested_chunks: Vec<u32> = if mtp_freed_vram {
            vec![winner.chunk]
        } else if winner_is_host {
            host_chunk_results.iter().map(|(c, _)| *c).collect()
        } else {
            gpu_chunk_results.iter().map(|(c, _)| *c).collect()
        };
        let mut refine_chunks = neighbor_refine_chunks(winner.chunk, oom_limit, &tested_chunks);
        if mtp_freed_vram {
            // Stage 2 turned MTP/DFlash off and freed VRAM — re-check larger grid chunks that
            // were OOM-pruned in Stage 1 while the drafter was loaded.
            let grid = if winner_is_host {
                &host_chunks
            } else {
                &gpu_chunks
            };
            for &c in grid {
                if c > winner.chunk && !refine_chunks.contains(&c) {
                    refine_chunks.push(c);
                }
            }
            refine_chunks.sort_unstable();
        }
        let stage_results = if winner_is_host {
            &host_chunk_results
        } else {
            &gpu_chunk_results
        };
        if !mtp_freed_vram
            && let Some(mid) = boundary_midpoint_chunk(stage_results, &targets, oom_limit)
            && !refine_chunks.contains(&mid)
        {
            refine_chunks.insert(0, mid);
        }
        let chunk_before_refine = winner.chunk;
        for chunk in refine_chunks {
            if cancelled {
                break;
            }
            if oom_limit.is_some_and(|oom| chunk >= oom) {
                continue;
            }
            let mut c = best.clone().unwrap_or_else(|| winner.clone());
            c.chunk = chunk;
            if matches!(
                eval_candidate(
                    c,
                    &mut cfg,
                    &mut emit,
                    &mut step,
                    &mut est_total,
                    &mut visited,
                    &mut best,
                    &mut succeeded,
                    &mut cancelled,
                    &mut all_passed,
                    &mut all_experts_gpu_resident,
                ),
                EvalOutcome::Oom
            ) {
                oom_limit = Some(oom_limit.map_or(chunk, |prev| prev.min(chunk)));
            }
        }
        // If refinement discovered a better intermediate chunk and MTP is enabled, check adjacent draft counts.
        if !cancelled
            && let Some(cur) = best.clone()
            && cur.chunk != chunk_before_refine
            && cur.mtp
            && !mtp_drafts.is_empty()
        {
            let cur_drafts = cur.mtp_drafts.unwrap_or(if hw.is_llama { 4 } else { 1 });
            let mut neighbor_drafts = Vec::new();
            if let Some(pos) = mtp_drafts.iter().position(|&d| d == cur_drafts) {
                if pos > 0 {
                    neighbor_drafts.push(mtp_drafts[pos - 1]);
                }
                if pos + 1 < mtp_drafts.len() {
                    neighbor_drafts.push(mtp_drafts[pos + 1]);
                }
            }
            for drafts in neighbor_drafts {
                if cancelled {
                    break;
                }
                let mut c = best.clone().unwrap_or_else(|| cur.clone());
                c.mtp = true;
                c.mtp_drafts = Some(drafts);
                let _ = eval_candidate(
                    c,
                    &mut cfg,
                    &mut emit,
                    &mut step,
                    &mut est_total,
                    &mut visited,
                    &mut best,
                    &mut succeeded,
                    &mut cancelled,
                    &mut all_passed,
                    &mut all_experts_gpu_resident,
                );
            }
        }

        // Head-to-head confirmation of top 2 finalists to kill Winner's Curse & stage-order drift.
        run_top2_confirmation(
            &all_passed,
            &mut best,
            &goal,
            &targets,
            depth,
            &mut cfg,
            hw,
            bench_ctx,
            &mut step,
            &mut est_total,
            &cancel,
            &mut cancelled,
            &mut emit,
            extended_trial_label,
        );
    }

    let summary = if cancelled {
        match &best {
            Some(w) => format!(
                "Cancelled after {step} trials · best {}",
                extended_summary(&name, w, goal_label)
            ),
            None => format!("Cancelled extended tune for {name} after {step} trials"),
        }
    } else {
        match &best {
            Some(w) => extended_summary(&name, w, goal_label),
            None => format!("No working configuration found for {name} within reserve"),
        }
    };

    emit(TuneEvent::Finished {
        summary,
        ok: succeeded > 0,
        cancelled,
    });
    Ok(cfg)
}

/// Benchmark a single existing profile as-is without modifying its settings.
fn run_bench_profile<F>(
    mut cfg: Config,
    hw: &HardwareProfile,
    name: String,
    depth: TuneDepth,
    cache: Option<&BenchCacheSession>,
    cancel: Arc<AtomicBool>,
    mut emit: F,
) -> Result<Config>
where
    F: FnMut(TuneEvent),
{
    let bench_ctx = BenchContext::as_configured(cache);
    let mut candidate = cfg
        .profile(&name)
        .cloned()
        .with_context(|| format!("Profile '{name}' not found"))?;

    emit(TuneEvent::Started {
        mode: TuneMode::BenchProfile(name.clone()).title(),
        total: 1,
    });

    let label = trial_label(&candidate, true);
    let detail = trial_detail(&cfg, &candidate);
    emit(TuneEvent::Step {
        index: 1,
        total: 1,
        label: label.clone(),
        detail,
    });

    let (bench_pp, bench_tg, bench_reps) =
        effective_bench_params(depth, &cfg.tune_targets, candidate.ctx);
    match bench_candidate(
        &cfg,
        &candidate,
        bench_pp,
        bench_tg,
        bench_reps,
        depth.timeout(),
        &cancel,
        bench_ctx,
    ) {
        BenchOutcome::Cancelled => {
            emit(TuneEvent::Finished {
                summary: format!("Cancelled benchmark for {name}"),
                ok: false,
                cancelled: true,
            });
            return Ok(cfg);
        }
        BenchOutcome::Failed(reason) => {
            emit(TuneEvent::Trial(TrialRecord::failed(
                label,
                kv_badge(&candidate),
                mtp_desc(&cfg, &candidate),
                reason.clone(),
            )));
            candidate.works = false;
            candidate.prefill_tok_s = 0.0;
            candidate.decode_tok_s = 0.0;
            candidate.tuned_gpu = Some(hw.gpu_name.clone());
            candidate.note = reason.clone();
            cfg.upsert_profile(candidate.clone());
            if !hw.gpu_name.is_empty() {
                cfg.gpu_profile = hw.gpu_name.clone();
            }
            let _ = cfg.save();
            emit(TuneEvent::ProfileUpdated(Box::new(candidate)));
            emit(TuneEvent::Finished {
                summary: format!("Bench {name} failed: {reason}"),
                ok: false,
                cancelled: false,
            });
        }
        BenchOutcome::Ok(res) => {
            candidate.works = true;
            candidate.prefill_tok_s = round1(res.prefill_tok_s);
            candidate.decode_tok_s = round1(res.decode_tok_s);
            candidate.vram_used_mb = res.vram_used_mb;
            candidate.tuned_gpu = Some(hw.gpu_name.clone());
            cfg.upsert_profile(candidate.clone());
            if !hw.gpu_name.is_empty() {
                cfg.gpu_profile = hw.gpu_name.clone();
            }
            let _ = cfg.save();
            let (targets_met, verdict) = trial_verdict(&candidate, &cfg.tune_targets);
            emit(TuneEvent::Trial(TrialRecord::passed(
                label,
                kv_badge(&candidate),
                mtp_desc(&cfg, &candidate),
                candidate.clone(),
                &res,
                targets_met,
                verdict,
                false,
            )));
            emit(TuneEvent::Best(Box::new(candidate.clone())));
            emit(TuneEvent::ProfileUpdated(Box::new(candidate.clone())));
            emit(TuneEvent::Finished {
                summary: format!(
                    "Bench {name}: {} ctx · {} · chunk {} · {:.1} prefill / {:.1} decode tok/s",
                    ctx_k_label(candidate.ctx),
                    kv_badge(&candidate),
                    candidate.chunk,
                    candidate.prefill_tok_s,
                    candidate.decode_tok_s
                ),
                ok: true,
                cancelled: false,
            });
        }
    }
    Ok(cfg)
}

#[derive(Debug, Clone)]
struct ContextTrack {
    label: String,
    kv: String,
    kv_host: Option<String>,
    mtp: bool,
    suffix: String,
}

/// Exact max-context discovery for every enabled KV quantization and MTP mode,
/// plus a Host-RAM KV track on systems with >= 24 GiB RAM.
fn run_max_context<F>(
    mut cfg: Config,
    hw: &HardwareProfile,
    opts: &TuneOptions,
    depth: TuneDepth,
    cache: Option<&BenchCacheSession>,
    cancel: Arc<AtomicBool>,
    mut emit: F,
) -> Result<Config>
where
    F: FnMut(TuneEvent),
{
    let mtp_modes = opts.mtp_modes(hw.has_mtp);
    let mut tracks = Vec::new();
    for kv in &opts.kvs {
        let kv_lo = kv.to_ascii_lowercase();
        let kv_up = kv_lo.to_uppercase();
        for &mtp in &mtp_modes {
            tracks.push(ContextTrack {
                label: format!("{kv_up} {}", if mtp { "MTP" } else { "NoMTP" }),
                kv: kv_lo.clone(),
                kv_host: None,
                mtp,
                suffix: if mtp { "" } else { "-0" }.into(),
            });
        }
    }
    if opts.host_kv {
        let primary = opts.primary_kv().to_ascii_lowercase();
        let use_mtp = opts.mtp_on && hw.has_mtp;
        tracks.push(ContextTrack {
            label: format!("{} HostKV", primary.to_uppercase()),
            kv: primary,
            kv_host: Some("all".into()),
            mtp: use_mtp,
            suffix: "-HostKV".into(),
        });
    }

    let mut est_total = tracks.len() * 6;
    emit(TuneEvent::Started {
        mode: TuneMode::MaxContext.title(),
        total: est_total,
    });

    let mut step = 0usize;
    let mut found = Vec::new();
    let mut best: Option<Profile> = None;
    let mut unsupported_kvs = std::collections::HashSet::new();

    for track in &tracks {
        if unsupported_kvs.contains(&track.kv) {
            continue;
        }
        if cancel.load(Ordering::Relaxed) {
            emit(TuneEvent::Finished {
                summary: format!("Max-Context probe cancelled ({} saved)", found.len()),
                ok: !found.is_empty(),
                cancelled: true,
            });
            return Ok(cfg);
        }
        let (winner_opt, kv_unsupported) = probe_max_context_track(
            &mut cfg,
            hw,
            depth,
            track,
            0,
            cache,
            &mut step,
            &mut est_total,
            &cancel,
            &mut emit,
        );
        if kv_unsupported {
            unsupported_kvs.insert(track.kv.clone());
            continue;
        }
        if let Some(winner) = winner_opt {
            found.push(winner.clone());
            if best.as_ref().is_none_or(|b| {
                is_better_with(&TuneMode::MaxContext, &cfg.tune_targets, &winner, b)
            }) {
                best = Some(winner.clone());
                emit(TuneEvent::Best(Box::new(winner)));
            }
        }
    }

    let summary = match &best {
        Some(w) => format!(
            "Found {} max-context profile(s) · largest {}: {} · {:.1} prefill / {:.1} decode tok/s",
            found.len(),
            w.name,
            ctx_k_label(w.ctx),
            w.prefill_tok_s,
            w.decode_tok_s
        ),
        None => "No context length succeeded within the configured VRAM reserve".into(),
    };
    emit(TuneEvent::Finished {
        summary,
        ok: !found.is_empty(),
        cancelled: false,
    });
    Ok(cfg)
}

/// Probe a single `(kv, kv_host, mtp)` track upward along a coarse ladder and then
/// binary-refine between the highest passing context and lowest failing context
/// down to 8K granularity, finishing with a full-depth accurate measurement of the
/// discovered winner. Returns `(winner, kv_unsupported)`.
#[allow(clippy::too_many_arguments)]
fn probe_max_context_track<F>(
    cfg: &mut Config,
    hw: &HardwareProfile,
    depth: TuneDepth,
    track: &ContextTrack,
    start_after_k: u32,
    cache: Option<&BenchCacheSession>,
    step: &mut usize,
    est_total: &mut usize,
    cancel: &AtomicBool,
    emit: &mut F,
) -> (Option<Profile>, bool)
where
    F: FnMut(TuneEvent),
{
    const LADDER_HI: &[u32] = &[
        32, 64, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512, 640, 768, 896, 1024, 1280, 1536,
        2048,
    ];
    const LADDER_LO: &[u32] = &[
        16, 32, 64, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512, 640, 768, 896, 1024, 1280,
        1536, 2048,
    ];
    const COARSE_CHUNKS: &[u32] = &[2048, 1024, 512, 256, 128, 64];
    const REFINE_CHUNKS: &[u32] = &[1024, 512, 256, 128, 64];

    let ladder = if hw.ai_budget_mb < 7_000 {
        LADDER_LO
    } else {
        LADDER_HI
    };
    let bench_ctx = BenchContext::sweep(cache);
    let ple = (!hw.is_llama).then(|| default_ple(hw)).flatten();
    let pin = !hw.is_llama && hw.cores >= 6;
    let probe_pp = depth.pp().min(512);
    let probe_tg = depth.tg().min(32);

    let mut try_ctx = |ctx_k: u32, chunks: &[u32], max_chunk: u32| -> (Option<Profile>, bool) {
        let filtered: Vec<u32> = chunks.iter().copied().filter(|&c| c <= max_chunk).collect();
        let to_try = if filtered.is_empty() {
            vec![chunks.last().copied().unwrap_or(64)]
        } else {
            filtered
        };
        for chunk in to_try {
            if cancel.load(Ordering::Relaxed) {
                return (None, false);
            }
            *step += 1;
            *est_total = (*est_total).max(*step);

            let profile_name = format!("{}-{ctx_k}K{}", track.kv.to_uppercase(), track.suffix);
            let mut candidate = Profile {
                name: profile_name,
                ctx: ctx_k * 1024,
                kv: track.kv.clone(),
                chunk,
                effort: "high".into(),
                mtp: track.mtp,
                mtp_drafts: track.mtp.then_some(if hw.is_llama { 4 } else { 1 }),
                kv_host: track.kv_host.clone(),
                ple_rows: ple.clone(),
                pin,
                quality_pct: Profile::quality_for_kv(&track.kv),
                goal: "max-context".into(),
                tuned_gpu: Some(hw.gpu_name.clone()),
                note: "Auto-tuned max context".into(),
                ..Profile::default()
            };
            let display_cfg = bench_ctx.effective_cfg(cfg);
            let label = format!("{} {}K c{chunk}", track.label, ctx_k);
            emit(TuneEvent::Step {
                index: *step,
                total: *est_total,
                label: label.clone(),
                detail: trial_detail(&display_cfg, &candidate),
            });

            match bench_candidate(
                cfg,
                &candidate,
                probe_pp,
                probe_tg,
                1,
                depth.timeout(),
                cancel,
                bench_ctx,
            ) {
                BenchOutcome::Cancelled => return (None, false),
                BenchOutcome::Ok(res) => {
                    candidate.works = true;
                    candidate.prefill_tok_s = round1(res.prefill_tok_s);
                    candidate.decode_tok_s = round1(res.decode_tok_s);
                    candidate.vram_used_mb = res.vram_used_mb;
                    let (targets_met, verdict) = trial_verdict(&candidate, &cfg.tune_targets);
                    emit(TuneEvent::Trial(TrialRecord::passed(
                        label,
                        kv_badge(&candidate),
                        mtp_desc(&display_cfg, &candidate),
                        candidate.clone(),
                        &res,
                        targets_met,
                        verdict,
                        false,
                    )));
                    return (Some(candidate), false);
                }
                BenchOutcome::Failed(reason) => {
                    let unsupported = is_kv_unsupported_error(&reason);
                    let is_oom = reason.to_ascii_lowercase().contains("out of vram");
                    emit(TuneEvent::Trial(TrialRecord::failed(
                        label,
                        kv_badge(&candidate),
                        mtp_desc(&display_cfg, &candidate),
                        reason.clone(),
                    )));
                    if unsupported {
                        emit(TuneEvent::Log(format!(
                            "Skipping {} max-context probe: {reason}",
                            track.kv.to_uppercase()
                        )));
                        return (None, true);
                    }
                    if !is_oom {
                        // Fatal non-OOM error (missing file, backend error, etc.) — don't waste 5 more retries.
                        return (None, false);
                    }
                }
            }
        }
        (None, false)
    };

    let mut pass_k = start_after_k;
    let mut fail_k: Option<u32> = None;
    let mut best: Option<Profile> = None;
    let mut max_passing_chunk = 2048u32;

    for &ctx_k in ladder {
        if ctx_k <= start_after_k {
            continue;
        }
        if cancel.load(Ordering::Relaxed) {
            return (best, false);
        }
        let (res, unsupported) = try_ctx(ctx_k, COARSE_CHUNKS, max_passing_chunk);
        if unsupported {
            return (best, true);
        }
        if let Some(p) = res {
            pass_k = ctx_k;
            max_passing_chunk = max_passing_chunk.min(p.chunk);
            best = Some(p);
        } else {
            fail_k = Some(ctx_k);
            break;
        }
    }

    // Refine between the highest passing context and lowest failing context to 8K granularity.
    if let Some(mut hi) = fail_k
        && pass_k > 0
    {
        let mut lo = pass_k;
        while hi.saturating_sub(lo) > 8 && !cancel.load(Ordering::Relaxed) {
            let mid = ((lo + hi) / 2) / 8 * 8;
            if mid <= lo || mid >= hi {
                break;
            }
            let (res, unsupported) = try_ctx(mid, REFINE_CHUNKS, max_passing_chunk);
            if unsupported {
                return (best, true);
            }
            if let Some(p) = res {
                lo = mid;
                max_passing_chunk = max_passing_chunk.min(p.chunk);
                best = Some(p);
            } else {
                hi = mid;
            }
        }
    }

    if let Some(mut winner) = best.clone() {
        // Re-measure the discovered max-context winner at full depth so its saved speeds
        // and peak VRAM reflect realistic multi-rep benchmarks rather than a quick probe.
        let (full_pp, full_tg, full_reps) =
            effective_bench_params(depth, &cfg.tune_targets, winner.ctx);
        if !cancel.load(Ordering::Relaxed)
            && (full_pp > probe_pp || full_tg > probe_tg || full_reps > 1)
        {
            *step += 1;
            *est_total = (*est_total).max(*step);
            let display_cfg = bench_ctx.effective_cfg(cfg);
            let label = format!(
                "Verify {} {} c{}",
                track.label,
                ctx_k_label(winner.ctx),
                winner.chunk
            );
            emit(TuneEvent::Step {
                index: *step,
                total: *est_total,
                label: label.clone(),
                detail: format!("full measurement · {}", trial_detail(&display_cfg, &winner)),
            });
            if let BenchOutcome::Ok(res) = bench_candidate(
                cfg,
                &winner,
                full_pp,
                full_tg,
                full_reps,
                depth.timeout(),
                cancel,
                bench_ctx,
            ) {
                winner.works = true;
                winner.prefill_tok_s = round1(res.prefill_tok_s);
                winner.decode_tok_s = round1(res.decode_tok_s);
                winner.vram_used_mb = res.vram_used_mb;
                let (targets_met, verdict) = trial_verdict(&winner, &cfg.tune_targets);
                emit(TuneEvent::Trial(TrialRecord::passed(
                    label,
                    kv_badge(&winner),
                    mtp_desc(&display_cfg, &winner),
                    winner.clone(),
                    &res,
                    targets_met,
                    verdict,
                    true,
                )));
            }
        }

        sync_mtp_for_saved_winner(cfg, &winner, hw);
        cfg.upsert_profile(winner.clone());
        if !hw.gpu_name.is_empty() {
            cfg.gpu_profile = hw.gpu_name.clone();
        }
        let _ = cfg.save();
        emit(TuneEvent::ProfileUpdated(Box::new(winner.clone())));
        return (Some(winner), false);
    }
    (None, false)
}

/// Run `rustingstrata calibrate` for the active model, serve profile & VRAM reserve.
fn run_calibrate<F>(
    cfg: Config,
    hw: &HardwareProfile,
    opts: &TuneOptions,
    depth: TuneDepth,
    cancel: Arc<AtomicBool>,
    mut emit: F,
) -> Result<Config>
where
    F: FnMut(TuneEvent),
{
    emit(TuneEvent::Started {
        mode: TuneMode::Calibrate.title(),
        total: 1,
    });
    let model = cfg.model_path();
    let first = crate::models::first_shard(Path::new(&model));
    if cfg.engine_for_model(Path::new(&first)) == crate::server::Engine::LlamaServer {
        let label = cfg.engine_label_for_model(Path::new(&first));
        emit(TuneEvent::Step {
            index: 1,
            total: 1,
            label: format!("Calibrating {label}"),
            detail: format!("{label} uses its own CUDA kernels; nothing to calibrate"),
        });
        emit(TuneEvent::Finished {
            summary: format!("{label} needs no separate calibration"),
            ok: true,
            cancelled: false,
        });
        return Ok(cfg);
    }

    let active = cfg
        .profile(&cfg.serve_profile)
        .cloned()
        .unwrap_or_else(|| Profile {
            ctx: 32768,
            kv: opts.primary_kv().to_string(),
            mtp: cfg.mtp,
            ..Profile::default()
        });
    let cal_ctx = active.ctx.max(4096);
    let max_pp = cal_ctx.saturating_sub(256).max(256);
    let mut pp_points: Vec<u32> = match depth {
        TuneDepth::Quick => vec![256, 1024, 4096],
        TuneDepth::Standard => vec![256, 1024, 4096],
        TuneDepth::Thorough => vec![256, 1024, 2048, 4096],
    };
    if let Some(custom_pp) = cfg.tune_targets.bench_pp {
        pp_points.push(custom_pp);
    }
    for p in &mut pp_points {
        *p = (*p).clamp(128, max_pp);
    }
    pp_points.sort_unstable();
    pp_points.dedup();
    let pp_arg = pp_points
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let (_, bench_tg, bench_reps) = effective_bench_params(depth, &cfg.tune_targets, cal_ctx);
    let minutes = match depth {
        TuneDepth::Quick => 5,
        TuneDepth::Standard => 10,
        TuneDepth::Thorough => 20,
    };
    let margin = cfg.effective_vram_margin(&active);

    let mut cmd = Command::new(cfg.rustingstrata_cmd());
    cmd.arg("calibrate").arg("--model").arg(&first);
    let backend = cfg.normalized_backend();
    if backend != "cpu" {
        if backend != "auto" {
            cmd.arg("--backend").arg(backend);
        }
        cmd.arg("--device").arg(cfg.effective_gpu_devices());
        if let Some(split) = cfg
            .layer_split
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            cmd.arg("--split").arg(split);
        }
    }
    if let Some(threads) = cfg.cpu_threads.filter(|&n| n > 0) {
        cmd.arg("--threads").arg(threads.to_string());
    }
    cmd.arg("--ctx")
        .arg(cal_ctx.to_string())
        .arg("--pp")
        .arg(&pp_arg)
        .arg("--tg")
        .arg(bench_tg.to_string())
        .arg("--reps")
        .arg(bench_reps.to_string())
        .arg("--seed")
        .arg("1")
        .arg("--timeout")
        .arg(depth.timeout().as_secs().to_string())
        .arg("--minutes")
        .arg(minutes.to_string());
    for flag in active.kv_flags() {
        cmd.arg(flag);
    }
    if margin > 0 && backend != "cpu" {
        cmd.arg("--vram-margin").arg(margin.to_string());
    }
    if let Some(max_ram) = cfg.max_ram_mb.filter(|&n| n > 0) {
        cmd.arg("--max-ram").arg(max_ram.to_string());
    } else if cfg.ram_margin_mb > 0 {
        cmd.arg("--ram-margin").arg(cfg.ram_margin_mb.to_string());
    }
    if let Some(cache_ram) = cfg.cache_ram_mb {
        cmd.arg("--cache-ram").arg(cache_ram.to_string());
    }
    if let Some(kv_host) = active.kv_host.as_deref().filter(|s| !s.is_empty()) {
        cmd.arg("--kv-host").arg(kv_host);
    }
    if let Some(ple) = active.ple_rows.as_deref().filter(|s| !s.is_empty()) {
        cmd.arg("--ple-rows").arg(ple);
    }
    if active.pin {
        cmd.arg("--pin");
    }
    if active.prefill_cpu {
        cmd.arg("--prefill-cpu");
    }
    if cfg.mtp_enabled(&active) {
        if let Some(mtp) = cfg.profile_mtp_model(&active) {
            cmd.arg("--mtp-model").arg(mtp);
        } else if let Some(draft) = cfg.profile_draft_model(&active) {
            cmd.arg("--draft-model").arg(draft);
        }
    }
    if let Some(prompt_path) = resolve_bench_prompt_file(&cfg) {
        cmd.arg("--task")
            .arg(format!("user:{}", prompt_path.display()));
    }
    cmd.stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .stdin(Stdio::null());
    crate::server::clear_proxy(&mut cmd);
    cmd.env("STRATA_RESET_COUNTS", "1");

    emit(TuneEvent::Step {
        index: 1,
        total: 1,
        label: format!("Calibrating on {}", hw.gpu_name),
        detail: format!(
            "ctx {} · kv {} · pp {pp_arg} · tg {bench_tg} · {bench_reps}× · {minutes}m · reserve {margin} MiB",
            ctx_k_label(cal_ctx),
            kv_badge(&active),
        ),
    });

    let mut child = cmd.spawn().context("spawning rustingstrata calibrate")?;
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let (line_tx, line_rx) = std::sync::mpsc::channel::<String>();

    for stream in [
        stdout.map(|s| Box::new(s) as Box<dyn std::io::Read + Send>),
        stderr.map(|s| Box::new(s) as Box<dyn std::io::Read + Send>),
    ]
    .into_iter()
    .flatten()
    {
        let tx = line_tx.clone();
        std::thread::spawn(move || {
            for line in BufReader::new(stream).lines().map_while(Result::ok) {
                let t = line.trim();
                if !t.is_empty() {
                    let _ = tx.send(t.to_string());
                }
            }
        });
    }
    drop(line_tx);

    loop {
        while let Ok(line) = line_rx.try_recv() {
            emit(TuneEvent::Log(line));
        }
        if cancel.load(Ordering::Relaxed) {
            let _ = child.kill();
            let _ = child.wait();
            emit(TuneEvent::Finished {
                summary: "Calibration cancelled".into(),
                ok: false,
                cancelled: true,
            });
            return Ok(cfg);
        }
        if let Some(status) = child.try_wait()? {
            while let Ok(line) = line_rx.try_recv() {
                emit(TuneEvent::Log(line));
            }
            let ok = status.success();
            emit(TuneEvent::Finished {
                summary: if ok {
                    "Calibration complete — saved under ~/.cache/rusting_strata".into()
                } else {
                    format!("Calibration exited with status {status}")
                },
                ok,
                cancelled: false,
            });
            return Ok(cfg);
        }
        std::thread::sleep(Duration::from_millis(150));
    }
}

fn speed_candidates_for(
    kv: &str,
    ctx_k: u32,
    hw: &HardwareProfile,
    opts: &TuneOptions,
    targets: &TuneTargets,
) -> Vec<Profile> {
    let kv_lo = kv.to_ascii_lowercase();
    let ple = (!hw.is_llama).then(|| default_ple(hw)).flatten();
    let pin = !hw.is_llama && hw.cores >= 6;
    let has_prefill_floor = targets.min_prefill_tok_s.is_some();
    let mut out = Vec::new();
    let mut push = |chunk: u32, mtp: bool, drafts: u32, kv_host: Option<&str>| {
        out.push(Profile {
            name: format!("{}-{ctx_k}K", kv_lo.to_uppercase()),
            ctx: ctx_k * 1024,
            kv: kv_lo.clone(),
            chunk,
            effort: "high".into(),
            mtp,
            mtp_drafts: mtp.then_some(drafts),
            kv_host: kv_host.map(String::from),
            ple_rows: ple.clone(),
            pin,
            quality_pct: Profile::quality_for_kv(&kv_lo),
            goal: "max-speed".into(),
            note: "Auto-tuned for peak decode speed".into(),
            ..Profile::default()
        });
    };
    let mut pushed_mtp = false;
    if opts.mtp_on && hw.has_mtp {
        if hw.is_llama {
            push(512, true, 4, None);
            push(512, true, 8, None);
            push(512, true, 15, None);
            push(1024, true, 4, None);
            if has_prefill_floor && hw.ai_budget_mb >= 7_000 {
                push(2048, true, 4, None);
            }
            if opts.host_kv {
                push(512, true, 4, Some("all"));
            }
        } else {
            push(256, true, 2, None);
            push(512, true, 1, None);
            push(512, true, 2, None);
            push(512, true, 3, None);
            if has_prefill_floor {
                push(1024, true, 2, None);
                if hw.ai_budget_mb >= 7_000 {
                    push(2048, true, 2, None);
                }
            }
            if opts.host_kv {
                push(
                    if has_prefill_floor { 1024 } else { 512 },
                    true,
                    2,
                    Some("all"),
                );
            }
        }
        pushed_mtp = true;
    }
    if opts.mtp_off || !pushed_mtp {
        push(if hw.is_llama { 512 } else { 256 }, false, 0, None);
        push(if hw.is_llama { 1024 } else { 512 }, false, 0, None);
        if has_prefill_floor && !hw.is_llama {
            push(1024, false, 0, None);
            if hw.ai_budget_mb >= 7_000 {
                push(2048, false, 0, None);
            }
        }
        if opts.host_kv && !pushed_mtp {
            push(
                if has_prefill_floor { 1024 } else { 512 },
                false,
                0,
                Some("all"),
            );
        }
    }
    out
}

fn prefill_candidates_for(
    kv: &str,
    ctx_k: u32,
    hw: &HardwareProfile,
    opts: &TuneOptions,
) -> Vec<Profile> {
    let kv_lo = kv.to_ascii_lowercase();
    let ple = (!hw.is_llama).then(|| default_ple(hw)).flatten();
    let pin = !hw.is_llama && hw.cores >= 6;
    let chunks: &[u32] = if hw.is_llama {
        if hw.ai_budget_mb >= 14_000 {
            &[512, 1024, 2048, 4096]
        } else {
            &[512, 1024, 2048]
        }
    } else if hw.ai_budget_mb >= 7_000 {
        &[1024, 2048, 4096]
    } else {
        &[512, 1024, 2048]
    };
    let mtp_modes = opts.mtp_modes(hw.has_mtp);
    let mut out = Vec::new();
    for &mtp in &mtp_modes {
        for &chunk in chunks {
            let pcpu_opts: &[bool] = if hw.is_llama {
                &[false]
            } else {
                &[false, true]
            };
            for &prefill_cpu in pcpu_opts {
                out.push(Profile {
                    name: format!("{}-{ctx_k}K-P", kv_lo.to_uppercase()),
                    ctx: ctx_k * 1024,
                    kv: kv_lo.clone(),
                    chunk,
                    effort: "high".into(),
                    mtp,
                    mtp_drafts: mtp.then_some(if hw.is_llama { 4 } else { 1 }),
                    ple_rows: ple.clone(),
                    pin,
                    prefill_cpu,
                    quality_pct: Profile::quality_for_kv(&kv_lo),
                    goal: "max-prefill".into(),
                    note: if mtp {
                        "Auto-tuned for peak prefill"
                    } else {
                        "Auto-tuned for peak prefill (no draft)"
                    }
                    .into(),
                    ..Profile::default()
                });
            }
        }
    }
    out
}

fn balanced_candidates_for(
    kv: &str,
    ctx_k: u32,
    hw: &HardwareProfile,
    opts: &TuneOptions,
) -> Vec<Profile> {
    let kv_lo = kv.to_ascii_lowercase();
    let ple = (!hw.is_llama).then(|| default_ple(hw)).flatten();
    let pin = !hw.is_llama && hw.cores >= 6;
    let chunks: &[u32] = if hw.ai_budget_mb >= 7_000 {
        &[512, 1024, 2048]
    } else {
        &[256, 512, 1024]
    };
    let mtp_modes = opts.mtp_modes(hw.has_mtp);
    let mut out = Vec::new();
    for &mtp in &mtp_modes {
        for &chunk in chunks {
            out.push(Profile {
                name: format!("{}-{ctx_k}K", kv_lo.to_uppercase()),
                ctx: ctx_k * 1024,
                kv: kv_lo.clone(),
                chunk,
                effort: "high".into(),
                mtp,
                mtp_drafts: mtp.then_some(if hw.is_llama { 4 } else { 1 }),
                ple_rows: ple.clone(),
                pin,
                quality_pct: Profile::quality_for_kv(&kv_lo),
                goal: "balanced".into(),
                note: "Auto-tuned balanced profile".into(),
                ..Profile::default()
            });
        }
        if mtp && hw.ai_budget_mb >= 7_000 {
            out.push(Profile {
                name: format!("{}-{ctx_k}K", kv_lo.to_uppercase()),
                ctx: ctx_k * 1024,
                kv: kv_lo.clone(),
                chunk: if hw.is_llama { 512 } else { 1024 },
                effort: "high".into(),
                mtp: true,
                mtp_drafts: Some(if hw.is_llama { 8 } else { 2 }),
                ple_rows: ple.clone(),
                pin,
                quality_pct: Profile::quality_for_kv(&kv_lo),
                goal: "balanced".into(),
                note: "Auto-tuned balanced profile".into(),
                ..Profile::default()
            });
        }
    }
    out
}

#[cfg(test)]
fn optimize_single_candidates(base: &Profile, hw: &HardwareProfile) -> Vec<Profile> {
    let goal = effective_goal_label(&base.goal);
    let mut chunks = vec![base.chunk];
    let presets: &[u32] = match (goal, hw.is_llama) {
        ("max-speed", false) => &[128, 256, 512, 1024, 2048],
        ("max-prefill", _) => &[512, 1024, 2048, 4096],
        _ => &[256, 512, 1024, 2048],
    };
    for &c in presets {
        if !chunks.contains(&c) && (hw.ai_budget_mb >= 7_000 || c <= 1024) {
            chunks.push(c);
        }
    }
    let mut out = Vec::new();
    for chunk in chunks {
        let mut p = base.clone();
        p.chunk = chunk;
        out.push(p);
    }
    if base.mtp && hw.has_mtp {
        let draft_list: &[u32] = if hw.is_llama {
            &[2, 4, 8, 15]
        } else if goal == "max-speed" && hw.ai_budget_mb >= 7_000 {
            &[1, 2, 3]
        } else {
            &[1, 2]
        };
        for &drafts in draft_list {
            if base.mtp_drafts != Some(drafts) {
                let mut p = base.clone();
                p.mtp_drafts = Some(drafts);
                out.push(p);
            }
        }
    }
    out
}

static BENCH_SEQ: AtomicU64 = AtomicU64::new(1);
const REALISTIC_BENCH_PROMPT: &str = include_str!("../assets/bench-prompt.txt");

/// Isolated per-session cache snapshot so every `rustingstrata bench` trial starts from the
/// exact same calibration & expert routing profile without mutating `~/.cache/rusting_strata`,
/// while still sharing compiled CUDA `.cubin` kernels via `STRATA_CUBIN_CACHE_DIR`.
struct BenchCacheSession {
    root: PathBuf,
    snapshot_dir: PathBuf,
    cubin_cache_dir: PathBuf,
    seq: AtomicU64,
}

struct BenchTrialEnv {
    xdg_cache_home: PathBuf,
    cubin_cache_dir: PathBuf,
}

impl Drop for BenchTrialEnv {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.xdg_cache_home);
    }
}

impl Drop for BenchCacheSession {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn default_strata_cache_dir() -> Option<PathBuf> {
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME")
        && !xdg.trim().is_empty()
    {
        return Some(PathBuf::from(xdg).join("rusting_strata"));
    }
    let home = std::env::var("HOME").ok()?;
    if home.trim().is_empty() {
        return None;
    }
    Some(PathBuf::from(home).join(".cache").join("rusting_strata"))
}

fn is_strata_state_file(name: &str) -> bool {
    name.ends_with(".json") || (name.starts_with("profile-") && name.ends_with(".f32"))
}

fn copy_strata_state_files(from: &Path, to: &Path) {
    let Ok(entries) = std::fs::read_dir(from) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if is_strata_state_file(name) {
            let _ = std::fs::copy(&path, to.join(name));
        }
    }
}

impl BenchCacheSession {
    fn new() -> Option<Self> {
        let src = default_strata_cache_dir()?;
        Self::from_source_dir(&src)
    }

    fn from_source_dir(source_strata_dir: &Path) -> Option<Self> {
        let seq = BENCH_SEQ.fetch_add(1, Ordering::Relaxed);
        let root =
            std::env::temp_dir().join(format!("brain-strata-cache-{}-{seq}", std::process::id()));
        let snapshot_dir = root.join("snapshot");
        std::fs::create_dir_all(&snapshot_dir).ok()?;
        let _ = std::fs::create_dir_all(source_strata_dir);
        copy_strata_state_files(source_strata_dir, &snapshot_dir);
        Some(Self {
            root,
            snapshot_dir,
            cubin_cache_dir: source_strata_dir.to_path_buf(),
            seq: AtomicU64::new(1),
        })
    }

    fn prepare_trial(&self) -> Option<BenchTrialEnv> {
        let n = self.seq.fetch_add(1, Ordering::Relaxed);
        let xdg_cache_home = self.root.join(format!("trial-{n}"));
        let strata_dir = xdg_cache_home.join("rusting_strata");
        std::fs::create_dir_all(&strata_dir).ok()?;
        copy_strata_state_files(&self.snapshot_dir, &strata_dir);
        Some(BenchTrialEnv {
            xdg_cache_home,
            cubin_cache_dir: self.cubin_cache_dir.clone(),
        })
    }
}

/// Shared benchmark execution context passed to `bench_candidate`.
#[derive(Clone, Copy)]
struct BenchContext<'a> {
    cache: Option<&'a BenchCacheSession>,
    /// When true (optimization sweeps), honor `profile.mtp` directly even if global `cfg.mtp == false`.
    /// When false (`BenchProfile`/`AllProfiles`), reflect current live `brain serve` behavior.
    honor_profile_mtp: bool,
}

impl<'a> BenchContext<'a> {
    fn sweep(cache: Option<&'a BenchCacheSession>) -> Self {
        Self {
            cache,
            honor_profile_mtp: true,
        }
    }

    fn as_configured(cache: Option<&'a BenchCacheSession>) -> Self {
        Self {
            cache,
            honor_profile_mtp: false,
        }
    }

    fn effective_cfg(&self, cfg: &Config) -> Config {
        let mut out = cfg.clone();
        if self.honor_profile_mtp {
            out.mtp = true;
        }
        out
    }
}

/// Fast GGUF metadata snapshot from `rustingstrata info` to prune irrelevant tuning stages.
#[derive(Debug, Clone)]
struct StrataModelInfo {
    has_ple: bool,
    is_moe: bool,
    model_size_mb: u64,
}

fn parse_strata_info_field(text: &str, key: &str) -> Option<u32> {
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix(key) {
            let val = rest.trim().trim_end_matches(',').trim();
            if let Ok(n) = val.parse::<u32>() {
                return Some(n);
            }
        }
    }
    None
}

fn probe_strata_model_info(cfg: &Config, first_shard: &Path) -> StrataModelInfo {
    let model_size_mb = cfg
        .found()
        .into_iter()
        .find(|m| m.path == first_shard)
        .map(|m| m.size / (1024 * 1024))
        .or_else(|| {
            std::fs::metadata(first_shard)
                .ok()
                .map(|md| md.len() / (1024 * 1024))
        })
        .unwrap_or(0);
    let mut cmd = Command::new(cfg.rustingstrata_cmd());
    cmd.arg("info")
        .arg("--model")
        .arg(first_shard)
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .stdin(Stdio::null());
    crate::server::clear_proxy(&mut cmd);
    let Ok(out) = cmd.output() else {
        return StrataModelInfo {
            has_ple: true,
            is_moe: true,
            model_size_mb,
        };
    };
    if !out.status.success() {
        return StrataModelInfo {
            has_ple: true,
            is_moe: true,
            model_size_mb,
        };
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let has_ple = parse_strata_info_field(&text, "n_embd_ple:")
        .map(|n| n > 0)
        .unwrap_or(true);
    let is_moe = parse_strata_info_field(&text, "n_expert:")
        .map(|n| n > 0)
        .unwrap_or(true);
    StrataModelInfo {
        has_ple,
        is_moe,
        model_size_mb,
    }
}

fn resolve_bench_prompt_file(cfg: &Config) -> Option<PathBuf> {
    if let Some(custom) = cfg.bench_prompt_file.as_deref() {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            let path = PathBuf::from(trimmed);
            if path.is_file() {
                return Some(path);
            }
        }
    }
    if !cfg.tune_realistic_prompt {
        return None;
    }
    let path = std::env::temp_dir().join("brain-bench-prompt.txt");
    let up_to_date = std::fs::read_to_string(&path)
        .map(|existing| existing == REALISTIC_BENCH_PROMPT)
        .unwrap_or(false);
    if !up_to_date && std::fs::write(&path, REALISTIC_BENCH_PROMPT).is_err() {
        return None;
    }
    Some(path)
}

#[allow(clippy::too_many_arguments)]
fn bench_candidate(
    cfg: &Config,
    profile: &Profile,
    pp: u32,
    tg: u32,
    reps: u32,
    timeout: Duration,
    cancel: &AtomicBool,
    ctx: BenchContext<'_>,
) -> BenchOutcome {
    let first = bench_candidate_once(cfg, profile, pp, tg, reps, timeout, cancel, ctx);
    let BenchOutcome::Ok(first_res) = first else {
        return first;
    };
    if first_res.is_noisy()
        && !cancel.load(Ordering::Relaxed)
        && let BenchOutcome::Ok(second_res) =
            bench_candidate_once(cfg, profile, pp, tg, reps, timeout, cancel, ctx)
    {
        return BenchOutcome::Ok(combine_bench_results(&first_res, &second_res, true));
    }
    BenchOutcome::Ok(first_res)
}

#[allow(clippy::too_many_arguments)]
fn bench_candidate_once(
    cfg: &Config,
    profile: &Profile,
    pp: u32,
    tg: u32,
    reps: u32,
    timeout: Duration,
    cancel: &AtomicBool,
    ctx: BenchContext<'_>,
) -> BenchOutcome {
    let effective_cfg = ctx.effective_cfg(cfg);
    let model = effective_cfg.profile_model(profile);
    let first = crate::models::first_shard(Path::new(&model));
    if effective_cfg.engine_for_model(Path::new(&first)) == crate::server::Engine::LlamaServer {
        return bench_candidate_llama(&effective_cfg, profile, pp, tg, reps, timeout, cancel);
    }

    let seq = BENCH_SEQ.fetch_add(1, Ordering::Relaxed);
    let json_path: PathBuf =
        std::env::temp_dir().join(format!("brain-bench-{}-{seq}.json", std::process::id()));
    let _ = std::fs::remove_file(&json_path);

    let trial_env = ctx.cache.and_then(BenchCacheSession::prepare_trial);

    let mut cmd = Command::new(effective_cfg.rustingstrata_cmd());
    cmd.arg("bench")
        .arg("--model")
        .arg(&first)
        .arg("--pp")
        .arg(pp.to_string())
        .arg("--tg")
        .arg(tg.to_string())
        .arg("--reps")
        .arg(reps.to_string())
        .arg("--json-out")
        .arg(&json_path)
        // Deterministic greedy decode across all GGUF architectures and sampling defaults.
        .arg("--temp")
        .arg("0")
        .arg("--seed")
        .arg("42")
        // Never auto-load a sibling vision projector during text benchmarking.
        .arg("--mmproj")
        .arg("none");
    if let Some(prompt_path) = resolve_bench_prompt_file(&effective_cfg) {
        cmd.arg("--prompt-file").arg(&prompt_path);
    }
    for arg in crate::server::engine_args(&effective_cfg, profile) {
        cmd.arg(arg);
    }
    for lora in effective_cfg.profile_lora(profile) {
        cmd.arg("--lora").arg(format!(
            "{}:{}",
            lora,
            crate::config::scale_text(effective_cfg.lora_scale)
        ));
    }
    cmd.stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .stdin(Stdio::null());
    crate::server::clear_proxy(&mut cmd);
    // Match `rustingstrata serve`'s prefill-protect & count-reset policy to prevent unbounded
    // prefill expert thrashing across reps.
    cmd.env("STRATA_RESET_COUNTS", "1");
    if let Some(ref env) = trial_env {
        cmd.env("XDG_CACHE_HOME", &env.xdg_cache_home);
        cmd.env("STRATA_CUBIN_CACHE_DIR", &env.cubin_cache_dir);
    }

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return BenchOutcome::Failed(format!("Could not run rustingstrata: {e}")),
    };
    let child_pid = child.id();
    let captured = Arc::new(Mutex::new(String::new()));
    let mut readers = Vec::new();
    for stream in [
        child
            .stdout
            .take()
            .map(|s| Box::new(s) as Box<dyn std::io::Read + Send>),
        child
            .stderr
            .take()
            .map(|s| Box::new(s) as Box<dyn std::io::Read + Send>),
    ]
    .into_iter()
    .flatten()
    {
        let buf = Arc::clone(&captured);
        readers.push(std::thread::spawn(move || {
            for line in BufReader::new(stream).lines().map_while(Result::ok) {
                if let Ok(mut g) = buf.lock() {
                    g.push_str(&line);
                    g.push('\n');
                }
            }
        }));
    }

    let vram_stop = Arc::new(AtomicBool::new(false));
    let vram_peak = Arc::new(AtomicU64::new(0));
    let vram_thread = {
        let stop = Arc::clone(&vram_stop);
        let peak = Arc::clone(&vram_peak);
        std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                if let Some(mb) = process_vram_mb(child_pid) {
                    peak.fetch_max(mb, Ordering::Relaxed);
                }
                std::thread::sleep(Duration::from_millis(250));
            }
        })
    };
    let cleanup_vram = || {
        vram_stop.store(true, Ordering::Relaxed);
        let _ = vram_thread.join();
    };

    let started = Instant::now();
    let status = loop {
        if cancel.load(Ordering::Relaxed) {
            let _ = child.kill();
            let _ = child.wait();
            for r in readers {
                let _ = r.join();
            }
            cleanup_vram();
            let _ = std::fs::remove_file(&json_path);
            drop(trial_env);
            return BenchOutcome::Cancelled;
        }
        if started.elapsed() > timeout {
            let _ = child.kill();
            let _ = child.wait();
            for r in readers {
                let _ = r.join();
            }
            cleanup_vram();
            let _ = std::fs::remove_file(&json_path);
            drop(trial_env);
            let snapshot = captured.lock().map(|g| g.clone()).unwrap_or_default();
            let lower = snapshot.to_ascii_lowercase();
            if lower.contains("compiling cuda kernels") && !snapshot.contains("GPU memory:") {
                return BenchOutcome::Failed(
                    "Kernel compile timed out (NVRTC) — KV format unsupported on this GPU/engine"
                        .into(),
                );
            }
            return BenchOutcome::Failed(format!("Timed out after {} s", timeout.as_secs()));
        }
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => std::thread::sleep(Duration::from_millis(120)),
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                for r in readers {
                    let _ = r.join();
                }
                cleanup_vram();
                let _ = std::fs::remove_file(&json_path);
                drop(trial_env);
                return BenchOutcome::Failed(format!("Waiting on bench failed: {e}"));
            }
        }
    };

    for r in readers {
        let _ = r.join();
    }
    cleanup_vram();
    drop(trial_env);

    let peak_raw = vram_peak.load(Ordering::Relaxed);
    let peak_vram_mb = (peak_raw > 0).then_some(peak_raw);
    let combined = captured.lock().map(|g| g.clone()).unwrap_or_default();
    let json_text = std::fs::read_to_string(&json_path).ok();
    let _ = std::fs::remove_file(&json_path);

    if !status.success() {
        return BenchOutcome::Failed(classify_bench_error(&combined));
    }

    let Some(text) = json_text else {
        return BenchOutcome::Failed(classify_bench_error(&combined));
    };

    match parse_bench_report(&text) {
        Ok(mut report) => {
            report.vram_used_mb = peak_vram_mb.or_else(|| parse_gpu_memory_log(&combined));
            BenchOutcome::Ok(report)
        }
        Err(e) => BenchOutcome::Failed(format!("Invalid bench JSON: {e}")),
    }
}

/// A free localhost port for a temporary `llama-server` process.
fn free_local_port() -> Option<u16> {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").ok()?;
    listener.local_addr().ok().map(|addr| addr.port())
}

/// Stop a temporary server process and reap its reader threads.
fn stop_bench_child(child: &mut std::process::Child, readers: Vec<std::thread::JoinHandle<()>>) {
    let _ = child.kill();
    let _ = child.wait();
    for reader in readers {
        let _ = reader.join();
    }
}

/// Extract `(prefill_tok_s, decode_tok_s, draft_made, draft_accepted)` from a llama.cpp JSON response.
fn parse_llama_timings(value: &Value) -> Option<(f64, f64, u64, u64)> {
    let timings = value.get("timings")?;
    let prefill = timings
        .get("prompt_per_second")
        .and_then(Value::as_f64)
        .or_else(|| {
            let n = timings.get("prompt_n").and_then(Value::as_f64)?;
            let ms = timings.get("prompt_ms").and_then(Value::as_f64)?;
            (n > 0.0 && ms > 0.0).then_some(n * 1000.0 / ms)
        })
        .unwrap_or(0.0);
    let decode = timings
        .get("predicted_per_second")
        .and_then(Value::as_f64)
        .or_else(|| {
            let n = timings.get("predicted_n").and_then(Value::as_f64)?;
            let ms = timings.get("predicted_ms").and_then(Value::as_f64)?;
            (n > 0.0 && ms > 0.0).then_some(n * 1000.0 / ms)
        })
        .unwrap_or(0.0);
    if prefill <= 0.0 || decode <= 0.0 {
        return None;
    }
    let draft_made = timings.get("draft_n").and_then(Value::as_u64).unwrap_or(0);
    let draft_accepted = timings
        .get("draft_n_accepted")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    Some((prefill, decode, draft_made, draft_accepted))
}

/// Benchmark one profile on `llama-server` (or `llama-puli` for `TQ1_G`):
/// starts on a spare port with the exact profile flags (never silently dropping
/// DFlash or capping context), tokenizes the prompt to exact `pp` tokens, runs an
/// untimed warmup request, executes `reps` deterministic uncached completions with
/// `ignore_eos=true`, computes robust median/trimmed rates + spread, records peak
/// VRAM, and enforces the configured desktop VRAM reserve.
fn bench_candidate_llama(
    cfg: &Config,
    profile: &Profile,
    pp: u32,
    tg: u32,
    reps: u32,
    timeout: Duration,
    cancel: &AtomicBool,
) -> BenchOutcome {
    let model = cfg.profile_model(profile);
    let first = crate::models::first_shard(Path::new(&model));
    let first_path = Path::new(&first);
    let bin = cfg.llama_server_cmd_for(first_path);
    let label = cfg.engine_label_for_model(first_path);
    if cfg.effective_llama_gpu_layers() > 0 && crate::server::llama_gpu_devices(&bin).is_empty() {
        return BenchOutcome::Failed(format!(
            "{label} has no GPU backend detected (install a GPU backend or set backend to CPU in Settings)"
        ));
    }
    if cfg.mtp_enabled(profile) && cfg.profile_draft_model(profile).is_none() {
        return BenchOutcome::Failed("No DFlash/DSpark draft model found".into());
    }
    let Some(port) = free_local_port() else {
        return BenchOutcome::Failed("No free local port for the benchmark server".into());
    };
    let args =
        match crate::server::llama_server_args(cfg, profile, false, Some(("127.0.0.1", port))) {
            Ok(args) => args,
            Err(e) => return BenchOutcome::Failed(e.to_string()),
        };
    let free_before = SysInfo::probe(cfg).vram_free();
    let margin = cfg.effective_vram_margin(profile);

    let mut cmd = Command::new(&bin);
    cmd.arg("--model")
        .arg(&first)
        .arg("--alias")
        .arg(cfg.profile_model_id(profile))
        .args(&args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .stdin(Stdio::null());
    crate::server::clear_proxy(&mut cmd);

    let mut child = match cmd.spawn() {
        Ok(child) => child,
        Err(e) => return BenchOutcome::Failed(format!("Could not run {label}: {e}")),
    };
    let pid = child.id();
    let captured = Arc::new(Mutex::new(String::new()));
    let mut readers = Vec::new();
    for stream in [
        child
            .stdout
            .take()
            .map(|s| Box::new(s) as Box<dyn std::io::Read + Send>),
        child
            .stderr
            .take()
            .map(|s| Box::new(s) as Box<dyn std::io::Read + Send>),
    ]
    .into_iter()
    .flatten()
    {
        let buf = Arc::clone(&captured);
        readers.push(std::thread::spawn(move || {
            for line in BufReader::new(stream).lines().map_while(Result::ok) {
                if let Ok(mut g) = buf.lock() {
                    g.push_str(&line);
                    g.push('\n');
                }
            }
        }));
    }

    let vram_stop = Arc::new(AtomicBool::new(false));
    let vram_peak = Arc::new(AtomicU64::new(0));
    let vram_thread = {
        let stop = Arc::clone(&vram_stop);
        let peak = Arc::clone(&vram_peak);
        std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                if let Some(mb) = process_vram_mb(pid) {
                    peak.fetch_max(mb, Ordering::Relaxed);
                }
                std::thread::sleep(Duration::from_millis(250));
            }
        })
    };
    let stop_all = |child: &mut std::process::Child, readers: Vec<std::thread::JoinHandle<()>>| {
        vram_stop.store(true, Ordering::Relaxed);
        stop_bench_child(child, readers);
        let _ = vram_thread.join();
    };

    let started = Instant::now();
    let health = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(2))
        .build()
        .ok();
    let base = format!("http://127.0.0.1:{port}");
    let mut ready = false;
    while started.elapsed() < timeout {
        if cancel.load(Ordering::Relaxed) {
            stop_all(&mut child, readers);
            return BenchOutcome::Cancelled;
        }
        if let Ok(Some(_)) = child.try_wait() {
            let log = captured.lock().map(|g| g.clone()).unwrap_or_default();
            stop_all(&mut child, readers);
            return BenchOutcome::Failed(classify_bench_error(&log));
        }
        if let Some(client) = health.as_ref()
            && let Ok(resp) = client.get(format!("{base}/health")).send()
            && resp.status().is_success()
            && let Ok(v) = resp.json::<Value>()
            && v.get("status").and_then(Value::as_str) == Some("ok")
        {
            ready = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    if !ready {
        let log = captured.lock().map(|g| g.clone()).unwrap_or_default();
        stop_all(&mut child, readers);
        return BenchOutcome::Failed(classify_bench_error(&log));
    }
    if let Some(mb) = process_vram_mb(pid) {
        vram_peak.fetch_max(mb, Ordering::Relaxed);
    }

    let client = match reqwest::blocking::Client::builder()
        .timeout(timeout)
        .build()
    {
        Ok(client) => client,
        Err(e) => {
            stop_all(&mut child, readers);
            return BenchOutcome::Failed(format!("Could not build the benchmark client: {e}"));
        }
    };

    let prompt_text = resolve_bench_prompt_file(cfg)
        .and_then(|path| std::fs::read_to_string(path).ok())
        .unwrap_or_else(|| REALISTIC_BENCH_PROMPT.to_string());

    // Prefer exact token slicing via POST /tokenize so `--pp` is exact instead of char-estimated.
    let target_tokens = (pp as usize).max(32);
    let exact_tokens: Option<Vec<i64>> = client
        .post(format!("{base}/tokenize"))
        .json(&serde_json::json!({
            "content": prompt_text,
            "add_special": false,
        }))
        .send()
        .ok()
        .filter(|r| r.status().is_success())
        .and_then(|r| r.json::<Value>().ok())
        .and_then(|v| {
            let arr = v.get("tokens")?.as_array()?;
            let base_toks: Vec<i64> = arr.iter().filter_map(Value::as_i64).collect();
            if base_toks.is_empty() {
                return None;
            }
            let mut exact = Vec::with_capacity(target_tokens);
            while exact.len() < target_tokens {
                let remain = target_tokens - exact.len();
                exact.extend_from_slice(&base_toks[..remain.min(base_toks.len())]);
            }
            Some(exact)
        });

    let target_chars = (pp as usize).saturating_mul(4).max(64);
    let mut content = String::with_capacity(target_chars + prompt_text.len());
    while content.chars().count() < target_chars {
        content.push_str(&prompt_text);
    }
    content = content.chars().take(target_chars).collect();
    let warmup_text: String = content.chars().take(1024).collect();

    let completion_body = |n_predict: u32, is_warmup: bool| {
        if let Some(ref toks) = exact_tokens {
            let slice = if is_warmup {
                &toks[..toks.len().min(256)]
            } else {
                toks.as_slice()
            };
            serde_json::json!({
                "prompt": slice,
                "n_predict": n_predict.max(1),
                "temperature": 0.0,
                "seed": 42,
                "ignore_eos": true,
                "stream": false,
                "cache_prompt": false,
            })
        } else {
            serde_json::json!({
                "prompt": if is_warmup { &warmup_text } else { &content },
                "n_predict": n_predict.max(1),
                "temperature": 0.0,
                "seed": 42,
                "ignore_eos": true,
                "stream": false,
                "cache_prompt": false,
            })
        }
    };
    let chat_body = |max_tokens: u32, is_warmup: bool| {
        serde_json::json!({
            "model": cfg.profile_model_id(profile),
            "messages": [{"role": "user", "content": if is_warmup { &warmup_text } else { &content }}],
            "max_tokens": max_tokens.max(1),
            "temperature": 0.0,
            "seed": 42,
            "ignore_eos": true,
            "stream": false,
            "cache_prompt": false,
        })
    };

    // Run one untimed warmup pass to populate CUDA graphs, workspaces, and allocator pools.
    // Prefer raw `/completion` (exact token count, zero chat-template/thinking overhead);
    // fall back to `/v1/chat/completions` if `/completion` is disabled.
    let mut use_chat_endpoint = false;
    match client
        .post(format!("{base}/completion"))
        .json(&completion_body(16, true))
        .send()
    {
        Ok(resp) if matches!(resp.status().as_u16(), 404 | 405) => {
            use_chat_endpoint = true;
            if let Err(e) = client
                .post(format!("{base}/v1/chat/completions"))
                .json(&chat_body(16, true))
                .send()
            {
                let log = captured.lock().map(|g| g.clone()).unwrap_or_default();
                stop_all(&mut child, readers);
                return BenchOutcome::Failed(if log.trim().is_empty() {
                    format!("Warmup request failed: {e}")
                } else {
                    classify_bench_error(&log)
                });
            }
        }
        Ok(resp) if !resp.status().is_success() => {
            let status = resp.status();
            let log = captured.lock().map(|g| g.clone()).unwrap_or_default();
            stop_all(&mut child, readers);
            return BenchOutcome::Failed(classify_bench_error(&format!("HTTP {status}\n{log}")));
        }
        Ok(_) => {}
        Err(e) => {
            let log = captured.lock().map(|g| g.clone()).unwrap_or_default();
            stop_all(&mut child, readers);
            if cancel.load(Ordering::Relaxed) {
                return BenchOutcome::Cancelled;
            }
            return BenchOutcome::Failed(if log.trim().is_empty() {
                format!("Warmup request failed: {e}")
            } else {
                classify_bench_error(&log)
            });
        }
    }

    let endpoint = if use_chat_endpoint {
        format!("{base}/v1/chat/completions")
    } else {
        format!("{base}/completion")
    };
    let req_body = if use_chat_endpoint {
        chat_body(tg, false)
    } else {
        completion_body(tg, false)
    };

    let reps = reps.max(1);
    let mut prefill_samples = Vec::with_capacity(reps as usize);
    let mut decode_samples = Vec::with_capacity(reps as usize);
    let mut draft_made_total = 0u64;
    let mut draft_accepted_total = 0u64;

    for _ in 0..reps {
        if cancel.load(Ordering::Relaxed) {
            stop_all(&mut child, readers);
            return BenchOutcome::Cancelled;
        }
        let response = match client.post(&endpoint).json(&req_body).send() {
            Ok(response) => response,
            Err(e) => {
                let log = captured.lock().map(|g| g.clone()).unwrap_or_default();
                stop_all(&mut child, readers);
                if cancel.load(Ordering::Relaxed) {
                    return BenchOutcome::Cancelled;
                }
                return BenchOutcome::Failed(if log.trim().is_empty() {
                    format!("Benchmark request failed: {e}")
                } else {
                    classify_bench_error(&log)
                });
            }
        };
        let status = response.status();
        let value: Value = match response.json() {
            Ok(value) => value,
            Err(e) => {
                let log = captured.lock().map(|g| g.clone()).unwrap_or_default();
                stop_all(&mut child, readers);
                return BenchOutcome::Failed(if log.trim().is_empty() {
                    format!("Invalid benchmark response: {e}")
                } else {
                    classify_bench_error(&log)
                });
            }
        };
        if !status.is_success() {
            let msg = value
                .get("error")
                .and_then(|e| e.get("message").or(Some(e)))
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| format!("HTTP {status}"));
            let log = captured.lock().map(|g| g.clone()).unwrap_or_default();
            stop_all(&mut child, readers);
            return BenchOutcome::Failed(classify_bench_error(&format!("{msg}\n{log}")));
        }
        let Some((prefill, decode, d_made, d_acc)) = parse_llama_timings(&value) else {
            stop_all(&mut child, readers);
            return BenchOutcome::Failed(format!("{label} returned no timings"));
        };
        prefill_samples.push(prefill);
        decode_samples.push(decode);
        draft_made_total = draft_made_total.saturating_add(d_made);
        draft_accepted_total = draft_accepted_total.saturating_add(d_acc);
    }

    if let Some(mb) = process_vram_mb(pid) {
        vram_peak.fetch_max(mb, Ordering::Relaxed);
    }
    let peak_raw = vram_peak.load(Ordering::Relaxed);
    let peak_vram_mb = (peak_raw > 0).then_some(peak_raw);
    stop_all(&mut child, readers);

    if let Some(peak) = peak_vram_mb
        && margin > 0
        && free_before > 0
        && peak > free_before.saturating_sub(margin)
    {
        let budget = free_before.saturating_sub(margin);
        return BenchOutcome::Failed(format!(
            "Out of VRAM ({peak} MiB > {budget} MiB within {margin} MiB reserve)"
        ));
    }
    let (prefill_tok_s, prefill_min_tok_s, prefill_max_tok_s, prefill_spread_pct) =
        samples_robust_rate(&prefill_samples);
    let (decode_tok_s, decode_min_tok_s, decode_max_tok_s, decode_spread_pct) =
        samples_robust_rate(&decode_samples);
    let draft_accept_pct = (draft_made_total > 0)
        .then_some((draft_accepted_total as f64 / draft_made_total as f64) * 100.0);

    BenchOutcome::Ok(BenchResult {
        prefill_tok_s,
        decode_tok_s,
        prefill_min_tok_s,
        prefill_max_tok_s,
        decode_min_tok_s,
        decode_max_tok_s,
        prefill_spread_pct,
        decode_spread_pct,
        vram_used_mb: peak_vram_mb,
        expert_hit_pct: None,
        experts_resident: None,
        experts_total: None,
        draft_accept_pct,
        actual_chunk: Some(profile.chunk),
        reps,
    })
}

fn process_vram_mb(pid: u32) -> Option<u64> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-compute-apps=pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    for line in text.lines() {
        let mut parts = line.split(',').map(str::trim);
        if parts.next().and_then(|s| s.parse::<u32>().ok()) == Some(pid) {
            return parts.next().and_then(|s| s.parse::<u64>().ok());
        }
    }
    None
}

fn parse_gpu_memory_log(text: &str) -> Option<u64> {
    text.lines().rev().find_map(|line| {
        let after = line.split("GPU memory:").nth(1)?;
        after.split_whitespace().next()?.parse::<u64>().ok()
    })
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn ctx_k_label(ctx: u32) -> String {
    if ctx.is_multiple_of(1024) {
        format!("{}K", ctx / 1024)
    } else {
        ctx.to_string()
    }
}

fn kv_badge(p: &Profile) -> String {
    let base = match (&p.k, &p.v) {
        (Some(k), Some(v)) => format!("{k}/{v}").to_uppercase(),
        _ => p.kv.to_uppercase(),
    };
    if p.kv_host.as_deref().is_some_and(|h| !h.is_empty()) {
        format!("{base}·RAM")
    } else {
        base
    }
}

fn mtp_desc(cfg: &Config, p: &Profile) -> String {
    if cfg.mtp_enabled(p) {
        if cfg.profile_engine(p) == crate::server::Engine::LlamaServer {
            format!("dflash×{}", cfg.effective_mtp_drafts(p))
        } else {
            format!("×{}", cfg.effective_mtp_drafts(p))
        }
    } else {
        "off".into()
    }
}

fn trial_label(p: &Profile, use_name: bool) -> String {
    if use_name && !p.name.is_empty() {
        p.name.clone()
    } else {
        format!("{} {} c{}", kv_badge(p), ctx_k_label(p.ctx), p.chunk)
    }
}

fn trial_detail(cfg: &Config, p: &Profile) -> String {
    let is_llama = cfg.profile_engine(p) == crate::server::Engine::LlamaServer;
    let mut parts = vec![
        format!("ctx {}", ctx_k_label(p.ctx)),
        format!("kv {}", kv_badge(p)),
        if is_llama {
            let (b, ub) = crate::server::llama_batch_sizes(p);
            format!("batch {b}/{ub}")
        } else {
            format!("chunk {}", p.chunk)
        },
        format!(
            "{} {}",
            if is_llama { "draft" } else { "mtp" },
            mtp_desc(cfg, p)
        ),
    ];
    let margin = cfg.effective_vram_margin(p);
    if margin > 0 {
        parts.push(format!("reserve {margin} MiB"));
    }
    if let Some(host) = p.kv_host.as_deref().filter(|s| !s.is_empty()) {
        if is_llama {
            parts.push("no-kv-offload".into());
        } else {
            parts.push(format!("kv-host {host}"));
        }
    }
    if !is_llama && let Some(ple) = p.ple_rows.as_deref().filter(|s| !s.is_empty()) {
        parts.push(format!("ple {ple}"));
    }
    if let Some(spec) = p
        .spec_type
        .as_deref()
        .filter(|s| !s.is_empty() && *s != "none")
        .filter(|s| !is_llama || crate::server::is_llama_spec_type(s))
    {
        parts.push(format!("spec {spec}"));
    }
    if !is_llama {
        if p.pin {
            parts.push("pin".into());
        }
        if p.prefill_cpu {
            parts.push("prefill-cpu".into());
        }
        if p.fast_cpu {
            parts.push("fast-cpu".into());
        }
    }
    parts.join(" · ")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hw_rtx3060_desktop() -> HardwareProfile {
        HardwareProfile {
            gpu_name: "NVIDIA GeForce RTX 3060".into(),
            vram_total_mb: 12288,
            vram_reserved_mb: 360,
            vram_margin_mb: 2048,
            ai_budget_mb: 12288 - 2048,
            ram_total_mb: 31744,
            cores: 6,
            has_igpu: false,
            has_mtp: true,
            is_llama: false,
        }
    }

    fn hw_rtx3050_laptop() -> HardwareProfile {
        HardwareProfile {
            gpu_name: "NVIDIA GeForce RTX 3050 Laptop GPU".into(),
            vram_total_mb: 4096,
            vram_reserved_mb: 306,
            vram_margin_mb: 0,
            ai_budget_mb: 4096 - 306,
            ram_total_mb: 16384,
            cores: 8,
            has_igpu: true,
            has_mtp: true,
            is_llama: false,
        }
    }

    fn default_opts() -> TuneOptions {
        TuneOptions {
            kvs: vec!["q2".into(), "q4".into()],
            contexts_k: vec![16, 32, 64, 128, 256],
            mtp_on: true,
            mtp_off: true,
            host_kv: false,
            find_max_ctx: true,
        }
    }

    #[test]
    fn recommended_margin_differs_between_desktop_and_laptop() {
        assert_eq!(hw_rtx3060_desktop().recommended_vram_margin_mb(), 2048);
        assert_eq!(hw_rtx3050_laptop().recommended_vram_margin_mb(), 0);
    }

    #[test]
    fn ai_vram_budget_matches_total_minus_reserve() {
        let info = SysInfo {
            vram_total: 12288,
            vram_reserved: 360,
            ..SysInfo::default()
        };
        assert_eq!(info.ai_vram_budget(2048), 10240);
        assert_eq!(crate::sys::mib(info.ai_vram_budget(2048)), "10.0 GiB");
        assert_eq!(info.ai_vram_budget(0), 12288 - 360);
    }

    #[test]
    fn generated_profiles_respect_kv_filter_and_mtp_variants() {
        let hw = hw_rtx3060_desktop();
        let opts = default_opts();
        let profiles = generate_profiles(&hw, &opts);
        assert_eq!(profiles.len(), 2 * 5 * 5); // 2 KVs * 5 contexts * (3 MTP on + 2 MTP off)

        let mut seen = std::collections::HashSet::new();
        for p in &profiles {
            assert!(seen.insert(p.name.clone()), "duplicate profile {}", p.name);
            assert!(p.kv == "q2" || p.kv == "q4");
            assert!(p.kv != "q8" && p.kv != "f16");
        }
        assert!(profiles.iter().any(|p| p.name == "Q4-32K-D"));
        assert!(profiles.iter().any(|p| p.name == "Q4-128K-P"));
        assert!(profiles.iter().any(|p| p.name == "Q4-128K-0"));
        assert!(profiles.iter().any(|p| p.name == "Q4-128K-0-P"));

        // Enabling Q8/F16 + HostKV includes them.
        let wide_opts = TuneOptions {
            kvs: vec!["q8".into(), "f16".into()],
            contexts_k: vec![32, 64],
            mtp_on: true,
            mtp_off: false,
            host_kv: true,
            find_max_ctx: false,
        };
        let wide = generate_profiles(&hw_rtx3050_laptop(), &wide_opts);
        assert!(wide.iter().any(|p| p.kv == "q8"));
        assert!(wide.iter().any(|p| p.kv == "f16"));
        assert!(wide.iter().any(|p| p.name == "Q8-64K-HostKV"));
        assert!(wide.iter().all(|p| p.mtp));
    }

    #[test]
    fn parses_strata_bench_v1_json() {
        let json = r#"{
            "schema": "strata.bench.v1",
            "backend": "cuda",
            "results": [
                {"pp": 512, "prefill_tok_s": {"mean": 1100.5}, "decode_tok_s": {"mean": 62.3}},
                {"pp": 2048, "prefill_tok_s": {"mean": 1450.2}, "decode_tok_s": {"mean": 58.7}}
            ]
        }"#;
        let (pp, tg) = parse_bench_json(json).unwrap();
        assert_eq!(pp, 1450.2);
        assert_eq!(tg, 58.7);
    }

    #[test]
    fn classifies_oom_errors_cleanly() {
        assert_eq!(
            classify_bench_error("error: prefill buffer: DriverError(CUDA_ERROR_OUT_OF_MEMORY)"),
            "Out of VRAM (within reserve)"
        );
        assert_eq!(
            classify_bench_error("0.04.144 E CUDA error: out of memory\nggml_cuda_pool_vmm::alloc"),
            "Out of VRAM (within reserve)"
        );
        assert_eq!(
            classify_bench_error("KV format 'q2' is not supported by llama-server"),
            "Unsupported KV or feature"
        );
    }

    #[test]
    fn llama_generated_profiles_skip_invalid_kv_and_rustingstrata_fields() {
        let mut hw = hw_rtx3060_desktop();
        hw.is_llama = true;
        let opts = TuneOptions {
            kvs: vec!["q2".into(), "turbo4".into(), "q4_0".into(), "q8_0".into()],
            contexts_k: vec![64, 128],
            mtp_on: true,
            mtp_off: false,
            host_kv: false,
            find_max_ctx: false,
        };
        let profiles = generate_profiles(&hw, &opts);
        assert!(!profiles.is_empty());
        assert!(profiles.iter().all(|p| p.kv == "q4_0" || p.kv == "q8_0"));
        assert!(profiles.iter().all(|p| p.ple_rows.is_none() && !p.pin));
        assert!(profiles.iter().all(|p| p.mtp_drafts == Some(4)));
        assert!(profiles.iter().any(|p| p.ctx == 131072 && p.chunk == 512));
        assert!(profiles.iter().any(|p| p.ctx == 65536 && p.chunk == 1024));
    }

    #[test]
    fn goal_comparators_pick_intended_winners() {
        let fast_decode = Profile {
            ctx: 32768,
            prefill_tok_s: 500.0,
            decode_tok_s: 92.0,
            quality_pct: 100.0,
            ..Profile::default()
        };
        let fast_prefill = Profile {
            ctx: 65536,
            prefill_tok_s: 1850.0,
            decode_tok_s: 74.0,
            quality_pct: 100.0,
            ..Profile::default()
        };
        let huge_ctx = Profile {
            ctx: 262144,
            prefill_tok_s: 420.0,
            decode_tok_s: 45.0,
            quality_pct: 97.4,
            ..Profile::default()
        };
        assert!(is_better(&TuneMode::MaxSpeed, &fast_decode, &fast_prefill));
        assert!(is_better(
            &TuneMode::MaxPrefill,
            &fast_prefill,
            &fast_decode
        ));
        assert!(is_better(&TuneMode::MaxContext, &huge_ctx, &fast_prefill));
    }

    #[test]
    fn pareto_prunes_dominated_chunks_and_keeps_tradeoffs() {
        let mk = |chunk: u32, prefill: f64, decode: f64| Profile {
            ctx: 65536,
            kv: "q4".into(),
            chunk,
            mtp: true,
            prefill_tok_s: prefill,
            decode_tok_s: decode,
            quality_pct: 100.0,
            works: true,
            ..Profile::default()
        };

        // chunk 512 is strictly dominated by chunk 1024 (same decode, much higher prefill).
        let pruned = prune_pareto(vec![mk(512, 480.0, 50.0), mk(1024, 920.0, 50.0)]);
        assert_eq!(pruned.len(), 1);
        assert_eq!(pruned[0].chunk, 1024);

        // Genuine tradeoffs: fast decode (128), balanced (1024), fast prefill (2048).
        let frontier = prune_pareto(vec![
            mk(128, 220.0, 56.0),
            mk(512, 480.0, 50.0),
            mk(1024, 920.0, 50.0),
            mk(2048, 1450.0, 42.0),
        ]);
        assert_eq!(frontier.len(), 3);
        let named = name_pareto_frontier(frontier, "Q4", 64, true);
        let names: Vec<&str> = named.iter().map(|p| p.name.as_str()).collect();
        assert!(names.contains(&"Q4-64K"));
        assert!(names.contains(&"Q4-64K-D"));
        assert!(names.contains(&"Q4-64K-P"));

        // Near-duplicate frontier points collapse to one.
        let collapsed = prune_pareto(vec![mk(512, 900.0, 50.0), mk(1024, 920.0, 49.5)]);
        assert_eq!(collapsed.len(), 1);
    }

    #[test]
    fn detects_nvrtc_compile_timeouts_as_unsupported() {
        assert!(is_kv_unsupported_error(
            "Kernel compile timed out (NVRTC) — KV format unsupported on this GPU/engine"
        ));
        assert!(is_kv_unsupported_error("Unsupported KV or feature"));
        assert!(!is_kv_unsupported_error("Out of VRAM (within reserve)"));
    }

    #[test]
    fn realistic_bench_prompt_is_substantial_and_resolves() {
        assert!(REALISTIC_BENCH_PROMPT.len() >= 15_000);
        let cfg_on = Config {
            tune_realistic_prompt: true,
            bench_prompt_file: None,
            ..Config::default()
        };
        let path = resolve_bench_prompt_file(&cfg_on).expect("should resolve prompt file");
        let text = std::fs::read_to_string(&path).expect("prompt file should be readable");
        assert_eq!(text, REALISTIC_BENCH_PROMPT);

        let cfg_off = Config {
            tune_realistic_prompt: false,
            bench_prompt_file: None,
            ..Config::default()
        };
        assert!(resolve_bench_prompt_file(&cfg_off).is_none());
    }

    #[test]
    fn bench_profile_mode_title() {
        assert_eq!(
            TuneMode::BenchProfile("Q4-128K".into()).title(),
            "Bench Q4-128K"
        );
        assert_eq!(
            TuneMode::ExtendedProfile("Q4-64K".into()).title(),
            "Extended Tune Q4-64K"
        );
    }

    #[test]
    fn is_better_for_goal_respects_profile_goal() {
        let fast_decode = Profile {
            ctx: 65536,
            prefill_tok_s: 500.0,
            decode_tok_s: 80.0,
            quality_pct: 100.0,
            works: true,
            ..Profile::default()
        };
        let fast_prefill = Profile {
            ctx: 65536,
            prefill_tok_s: 1900.0,
            decode_tok_s: 55.0,
            quality_pct: 100.0,
            works: true,
            ..Profile::default()
        };
        assert!(is_better_for_goal("max-speed", &fast_decode, &fast_prefill));
        assert!(!is_better_for_goal(
            "max-speed",
            &fast_prefill,
            &fast_decode
        ));
        assert!(is_better_for_goal(
            "max-prefill",
            &fast_prefill,
            &fast_decode
        ));
        assert!(!is_better_for_goal(
            "max-prefill",
            &fast_decode,
            &fast_prefill
        ));
        assert!(is_better_for_goal("balanced", &fast_prefill, &fast_decode));
        assert!(is_better_for_goal("custom", &fast_prefill, &fast_decode));
        assert!(is_better_for_goal(
            "  MAX-SPEED ",
            &fast_decode,
            &fast_prefill
        ));

        let high_ctx = Profile {
            ctx: 131072,
            prefill_tok_s: 300.0,
            decode_tok_s: 40.0,
            quality_pct: 97.4,
            works: true,
            ..Profile::default()
        };
        let high_qual = Profile {
            ctx: 65536,
            prefill_tok_s: 300.0,
            decode_tok_s: 40.0,
            quality_pct: 100.0,
            works: true,
            ..Profile::default()
        };
        assert!(is_better_for_goal("max-context", &high_ctx, &high_qual));
        assert!(!is_better_for_goal("max-context", &high_qual, &high_ctx));
        assert!(is_better_for_goal("max-quality", &high_qual, &high_ctx));
        assert!(!is_better_for_goal("max-quality", &high_ctx, &high_qual));
    }

    #[test]
    fn single_profile_is_better_respects_profile_goal() {
        let mode = TuneMode::SingleProfile("256K".into());
        let speed_base = Profile {
            ctx: 262144,
            goal: "max-speed".into(),
            prefill_tok_s: 900.0,
            decode_tok_s: 54.0,
            quality_pct: 100.0,
            works: true,
            ..Profile::default()
        };
        let faster_decode = Profile {
            prefill_tok_s: 300.0,
            decode_tok_s: 57.0,
            ..speed_base.clone()
        };
        assert!(is_better(&mode, &faster_decode, &speed_base));
        assert!(!is_better(&mode, &speed_base, &faster_decode));

        let prefill_base = Profile {
            goal: "max-prefill".into(),
            prefill_tok_s: 500.0,
            decode_tok_s: 60.0,
            ..speed_base
        };
        let faster_prefill = Profile {
            prefill_tok_s: 1400.0,
            decode_tok_s: 52.0,
            ..prefill_base.clone()
        };
        assert!(is_better(&mode, &faster_prefill, &prefill_base));
        assert!(!is_better(&mode, &prefill_base, &faster_prefill));
    }

    #[test]
    fn single_and_extended_candidates_respect_goal_and_preserve_pin() {
        let hw = hw_rtx3060_desktop();
        let speed_profile = Profile {
            ctx: 262144,
            kv: "q4".into(),
            chunk: 2048,
            mtp: true,
            mtp_drafts: Some(1),
            pin: false,
            goal: "max-speed".into(),
            ..Profile::default()
        };
        let single_speed = optimize_single_candidates(&speed_profile, &hw);
        assert!(single_speed.iter().any(|p| p.chunk == 128));
        assert!(single_speed.iter().any(|p| p.mtp_drafts == Some(3)));
        assert!(single_speed.iter().all(|p| !p.pin));

        let prefill_profile = Profile {
            goal: "max-prefill".into(),
            ..speed_profile
        };
        let single_prefill = optimize_single_candidates(&prefill_profile, &hw);
        assert!(single_prefill.iter().any(|p| p.chunk == 4096));
        assert!(single_prefill.iter().all(|p| !p.pin));

        assert!(extended_gpu_chunks(&hw, TuneDepth::Quick, "max-speed").contains(&128));
        assert!(!extended_gpu_chunks(&hw, TuneDepth::Quick, "balanced").contains(&128));
        assert!(extended_host_chunks(&hw, TuneDepth::Standard, "max-speed").contains(&128));
        assert!(extended_host_chunks(&hw, TuneDepth::Standard, "max-speed").contains(&256));
        assert!(extended_host_chunks(&hw, TuneDepth::Standard, "max-prefill").contains(&4096));
    }

    #[test]
    fn extended_key_deduplicates_tunable_knobs_only() {
        let mut p1 = Profile {
            name: "Q4-64K".into(),
            ctx: 65536,
            kv: "q4".into(),
            chunk: 512,
            kv_host: None,
            mtp: true,
            mtp_drafts: Some(1),
            ple_rows: Some("auto".into()),
            spec_type: None,
            pin: true,
            prefill_cpu: false,
            fast_cpu: false,
            ..Profile::default()
        };
        let mut p2 = p1.clone();
        p2.spec_type = Some("none".into());
        assert_eq!(extended_key(&p1), extended_key(&p2));

        p2.mtp = false;
        p2.mtp_drafts = Some(3);
        p1.mtp = false;
        p1.mtp_drafts = None;
        assert_eq!(extended_key(&p1), extended_key(&p2));

        p2.fast_cpu = true;
        assert_ne!(extended_key(&p1), extended_key(&p2));
    }

    #[test]
    fn tune_history_persists_per_model_and_matches_candidates() {
        let dir =
            std::env::temp_dir().join(format!("brain-tune-history-test-{}", std::process::id()));
        let path = dir.join("tune-history.json");
        let _ = std::fs::remove_dir_all(&dir);

        let p_best = Profile {
            name: "Q4-64K".into(),
            ctx: 65536,
            kv: "q4".into(),
            chunk: 1024,
            mtp: true,
            mtp_drafts: Some(1),
            prefill_tok_s: 900.0,
            decode_tok_s: 52.0,
            works: true,
            goal: "balanced".into(),
            ..Profile::default()
        };
        let p_alt = Profile {
            name: "Q4-64K-c256-m2".into(),
            chunk: 256,
            mtp_drafts: Some(2),
            prefill_tok_s: 420.0,
            decode_tok_s: 55.0,
            ..p_best.clone()
        };
        let p_same_diff_name = Profile {
            name: "Q4-64K-c1024-m1".into(),
            ..p_best.clone()
        };
        assert!(is_same_candidate(&p_best, &p_same_diff_name));
        assert!(!is_same_candidate(&p_best, &p_alt));
        assert_eq!(full_suite_trial_name(&p_alt), "Q4-64K-c256-m2");

        let mut entry = TuneHistoryEntry::default();
        entry.apply(&TuneEvent::Started {
            mode: "Full Matrix + Max Ctx".into(),
            total: 2,
        });
        entry.apply(&TuneEvent::Trial(TrialRecord {
            label: "Q4 64K c1024 m1".into(),
            kv: "Q4".into(),
            mtp_desc: "×1".into(),
            prefill_tok_s: 900.0,
            decode_tok_s: 52.0,
            vram_used_mb: Some(10240),
            ok: true,
            targets_met: true,
            detail: "OK".into(),
            profile: Some(Box::new(p_same_diff_name)),
            prefill_spread_pct: None,
            decode_spread_pct: None,
            expert_hit_pct: None,
            draft_accept_pct: None,
            confirmed: false,
        }));
        entry.apply(&TuneEvent::Trial(TrialRecord {
            label: "Q4 64K c256 m2".into(),
            kv: "Q4".into(),
            mtp_desc: "×2".into(),
            prefill_tok_s: 420.0,
            decode_tok_s: 55.0,
            vram_used_mb: Some(10240),
            ok: true,
            targets_met: true,
            detail: "OK".into(),
            profile: Some(Box::new(p_alt.clone())),
            prefill_spread_pct: None,
            decode_spread_pct: None,
            expert_hit_pct: None,
            draft_accept_pct: None,
            confirmed: false,
        }));
        entry.apply(&TuneEvent::Best(Box::new(p_best)));
        entry.apply(&TuneEvent::Finished {
            summary: "Done".into(),
            ok: true,
            cancelled: false,
        });

        save_tune_history_to(&path, "/models/a.gguf", &entry).unwrap();
        let loaded = load_tune_history_from(&path, "/models/a.gguf").unwrap();
        assert_eq!(loaded.trials.len(), 2);
        assert_eq!(loaded.trials[1].profile.as_ref().unwrap().chunk, 256);
        assert!(load_tune_history_from(&path, "/models/b.gguf").is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn capped_prefill_target_prefers_faster_decode_above_floor() {
        let targets = TuneTargets {
            min_prefill_tok_s: Some(600.0),
            prefill_optional_above_min: true,
            ..TuneTargets::default()
        };
        let high_prefill = Profile {
            ctx: 262144,
            prefill_tok_s: 800.0,
            decode_tok_s: 54.8,
            quality_pct: 100.0,
            works: true,
            ..Profile::default()
        };
        let sweet_spot = Profile {
            prefill_tok_s: 620.0,
            decode_tok_s: 56.5,
            ..high_prefill.clone()
        };
        let below_floor = Profile {
            prefill_tok_s: 450.0,
            decode_tok_s: 58.0,
            ..high_prefill.clone()
        };
        let same_decode_more_prefill = Profile {
            prefill_tok_s: 800.0,
            decode_tok_s: 56.5,
            ..high_prefill.clone()
        };

        // Above the 600 floor, faster decode wins across balanced, max-speed, and max-prefill.
        assert!(is_better_for_goal_with(
            "balanced",
            &targets,
            &sweet_spot,
            &high_prefill
        ));
        assert!(is_better_for_goal_with(
            "max-speed",
            &targets,
            &sweet_spot,
            &high_prefill
        ));
        assert!(is_better_for_goal_with(
            "max-prefill",
            &targets,
            &sweet_spot,
            &high_prefill
        ));
        // Missing the 600 floor loses even with faster decode.
        assert!(is_better_for_goal_with(
            "max-speed",
            &targets,
            &high_prefill,
            &below_floor
        ));
        assert!(is_better_for_goal_with(
            "balanced",
            &targets,
            &sweet_spot,
            &below_floor
        ));
        // Extra prefill still breaks exact decode ties.
        assert!(is_better_for_goal_with(
            "balanced",
            &targets,
            &same_decode_more_prefill,
            &sweet_spot
        ));
        // Infeasible Pareto point never dominates a feasible one.
        let frontier = prune_pareto_with(vec![below_floor.clone(), sweet_spot.clone()], &targets);
        assert!(frontier.iter().any(|p| p.prefill_tok_s == 620.0));
        // When no candidate meets the floor, closer shortfall wins.
        let almost = Profile {
            prefill_tok_s: 590.0,
            decode_tok_s: 54.0,
            ..high_prefill
        };
        assert!(is_better_for_goal_with(
            "balanced",
            &targets,
            &almost,
            &below_floor
        ));
        // Bench parameter overrides clamp pp safely to context.
        let custom = TuneTargets {
            bench_pp: Some(4096),
            bench_tg: Some(128),
            bench_reps: Some(3),
            ..TuneTargets::default()
        };
        assert_eq!(
            effective_bench_params(TuneDepth::Quick, &custom, 2048),
            (1792, 128, 3)
        );
    }

    #[test]
    fn robust_rate_recovers_exact_median_and_trimmed_mean() {
        // 3 samples: [50.0, 68.0, 69.0] -> mean = 62.333..., exact median = 68.0
        let med = robust_rate((50.0 + 68.0 + 69.0) / 3.0, Some(50.0), Some(69.0), 3);
        assert!((med - 68.0).abs() < 1e-6, "expected 68.0, got {med}");

        // 4 samples: [40.0, 67.0, 69.0, 80.0] -> trimmed mean of middle 2 = 68.0
        let trim = robust_rate((40.0 + 67.0 + 69.0 + 80.0) / 4.0, Some(40.0), Some(80.0), 4);
        assert!((trim - 68.0).abs() < 1e-6, "expected 68.0, got {trim}");

        // Rounding safety: clamped to [min, max]
        let clamped = robust_rate(60.0, Some(59.9), Some(60.1), 3);
        assert!((59.9..=60.1).contains(&clamped));

        // reps <= 2 falls back to mean
        assert_eq!(robust_rate(62.5, Some(60.0), Some(65.0), 2), 62.5);
        assert_eq!(robust_rate(62.5, None, None, 3), 62.5);
    }

    #[test]
    fn samples_robust_rate_rejects_outliers_and_reports_spread() {
        let (r3, lo3, hi3, sp3) = samples_robust_rate(&[45.0, 68.0, 69.0]);
        assert!((r3 - 68.0).abs() < 1e-6);
        assert_eq!(lo3, Some(45.0));
        assert_eq!(hi3, Some(69.0));
        assert!(sp3.unwrap() > 30.0);

        let (r4, _, _, sp4) = samples_robust_rate(&[40.0, 67.0, 69.0, 90.0]);
        assert!((r4 - 68.0).abs() < 1e-6);
        assert!(sp4.unwrap() > 70.0);

        let (r1, _, _, sp1) = samples_robust_rate(&[65.0]);
        assert_eq!(r1, 65.0);
        assert!(sp1.is_none());
    }

    #[test]
    fn parses_full_strata_bench_v1_report_with_robust_stats_and_telemetry() {
        let json = r#"{
            "schema": "strata.bench.v1",
            "backend": "cuda",
            "chunk": 1536,
            "reps": 3,
            "drafts": {"accepted": 75, "made": 100},
            "expert": {"hit_rate_pct": 89.5, "resident": 3580, "total": 10496},
            "results": [{
                "pp": 2048,
                "prefill_tok_s": {"min": 650.0, "mean": 730.0, "max": 780.0},
                "decode_tok_s": {"min": 52.0, "mean": 60.0, "max": 64.5}
            }]
        }"#;
        let report = parse_bench_report(json).unwrap();
        // Exact medians: 3*730 - 650 - 780 = 760; 3*60 - 52 - 64.5 = 63.5
        assert!((report.prefill_tok_s - 760.0).abs() < 1e-6);
        assert!((report.decode_tok_s - 63.5).abs() < 1e-6);
        assert_eq!(report.actual_chunk, Some(1536));
        assert_eq!(report.expert_hit_pct, Some(89.5));
        assert_eq!(report.experts_resident, Some(3580));
        assert_eq!(report.experts_total, Some(10496));
        assert_eq!(report.draft_accept_pct, Some(75.0));
        assert!(report.decode_spread_pct.unwrap() > 19.0);
        // Hybrid MoE offload (3580/10496 resident) allows deterministic cold->warm decode ramp up to 55%,
        // while flagging true prefill jitter (>15%) or dense/llama decode jitter (>12%).
        assert!(report.is_noisy()); // prefill spread is (780-650)/760 = 17.1% > 15%

        let clean_moe = BenchResult {
            prefill_spread_pct: Some(4.8),
            decode_spread_pct: Some(32.0),
            ..report.clone()
        };
        assert!(!clean_moe.is_noisy());

        let noisy_dense = BenchResult {
            experts_resident: Some(10496),
            experts_total: Some(10496),
            prefill_spread_pct: Some(3.0),
            decode_spread_pct: Some(16.0),
            ..report
        };
        assert!(noisy_dense.is_noisy());
    }

    #[test]
    fn complexity_hysteresis_blocks_noise_flips_and_allows_real_wins() {
        let targets = TuneTargets {
            min_prefill_tok_s: Some(500.0),
            prefill_optional_above_min: true,
            ..TuneTargets::default()
        };
        let clean = Profile {
            ctx: 131072,
            prefill_tok_s: 700.0,
            decode_tok_s: 62.0,
            quality_pct: 100.0,
            works: true,
            ..Profile::default()
        };
        // +0.5% jitter must NOT enable intrusive `--fast-cpu`
        let noisy_fast_cpu = Profile {
            fast_cpu: true,
            decode_tok_s: 62.3,
            ..clean.clone()
        };
        assert!(!should_adopt_candidate(
            "balanced",
            &targets,
            &noisy_fast_cpu,
            &clean
        ));

        // +3.2% real speedup SHOULD enable `--fast-cpu`
        let strong_fast_cpu = Profile {
            fast_cpu: true,
            decode_tok_s: 64.0,
            ..clean.clone()
        };
        assert!(should_adopt_candidate(
            "balanced",
            &targets,
            &strong_fast_cpu,
            &clean
        ));

        // Unlocking a missed floor constraint adopts immediately even with intrusive flag
        let misses_floor = Profile {
            prefill_tok_s: 480.0,
            decode_tok_s: 65.0,
            ..clean.clone()
        };
        let meets_floor_with_pcpu = Profile {
            prefill_cpu: true,
            prefill_tok_s: 520.0,
            decode_tok_s: 61.0,
            ..clean.clone()
        };
        assert!(should_adopt_candidate(
            "balanced",
            &targets,
            &meets_floor_with_pcpu,
            &misses_floor
        ));

        // Removing an intrusive flag when performance improves is always adopted
        let cleaner_better = Profile {
            fast_cpu: false,
            decode_tok_s: 64.1,
            ..strong_fast_cpu.clone()
        };
        assert!(should_adopt_candidate(
            "balanced",
            &targets,
            &cleaner_better,
            &strong_fast_cpu
        ));
    }

    #[test]
    fn boundary_midpoint_and_neighbor_refinement_pick_intermediate_chunks() {
        let targets = TuneTargets {
            min_prefill_tok_s: Some(500.0),
            prefill_optional_above_min: true,
            ..TuneTargets::default()
        };
        let mk = |chunk: u32, pp: f64| {
            (
                chunk,
                Profile {
                    chunk,
                    prefill_tok_s: pp,
                    decode_tok_s: 60.0,
                    works: true,
                    ..Profile::default()
                },
            )
        };
        let mut tested = vec![mk(512, 460.0), mk(1024, 610.0), mk(2048, 760.0)];
        assert_eq!(boundary_midpoint_chunk(&tested, &targets, None), Some(768));

        // Second bisection step narrows 512..768 -> 640
        tested.push(mk(768, 535.0));
        assert_eq!(boundary_midpoint_chunk(&tested, &targets, None), Some(640));

        // Respects OOM ceiling
        assert_eq!(
            boundary_midpoint_chunk(&[mk(1024, 480.0), mk(2048, 720.0)], &targets, Some(1536)),
            None
        );
        assert_eq!(
            boundary_midpoint_chunk(&[mk(1024, 480.0), mk(2048, 720.0)], &targets, Some(2048)),
            Some(1536)
        );

        // Half-step neighbors skip already tested chunks and OOM ceiling
        assert_eq!(
            neighbor_refine_chunks(2048, None, &[1024, 2048]),
            vec![1536, 3072]
        );
        assert_eq!(
            neighbor_refine_chunks(2048, Some(3072), &[1024, 2048]),
            vec![1536]
        );
    }

    #[test]
    fn bench_cache_session_isolates_routing_profiles_without_mutating_source() {
        let src = std::env::temp_dir().join(format!(
            "brain-cache-iso-src-{}-{}",
            std::process::id(),
            BENCH_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&src).unwrap();
        std::fs::write(src.join("strata-demo.json"), r#"{"ok":true}"#).unwrap();
        std::fs::write(src.join("profile-demo.f32"), b"original-profile").unwrap();
        std::fs::write(src.join("kernel-123.cubin"), b"cubin-binary").unwrap();

        let session = BenchCacheSession::from_source_dir(&src).unwrap();
        let root_path = session.root.clone();
        {
            let env1 = session.prepare_trial().unwrap();
            let trial_strata = env1.xdg_cache_home.join("rusting_strata");
            assert!(trial_strata.join("strata-demo.json").is_file());
            assert!(trial_strata.join("profile-demo.f32").is_file());
            // Cubins stay in the shared source directory, never duplicated per trial.
            assert!(!trial_strata.join("kernel-123.cubin").exists());
            assert_eq!(env1.cubin_cache_dir, src);

            // Simulate rustingstrata bench overwriting profile-*.f32 in the trial dir.
            std::fs::write(trial_strata.join("profile-demo.f32"), b"mutated").unwrap();
            assert_eq!(
                std::fs::read(src.join("profile-demo.f32")).unwrap(),
                b"original-profile"
            );
        }
        // Second trial still gets the pristine snapshot.
        {
            let env2 = session.prepare_trial().unwrap();
            assert_eq!(
                std::fs::read(env2.xdg_cache_home.join("rusting_strata/profile-demo.f32")).unwrap(),
                b"original-profile"
            );
        }
        drop(session);
        assert!(!root_path.exists());
        let _ = std::fs::remove_dir_all(&src);
    }

    #[test]
    fn max_context_comparator_and_speed_candidates_honor_targets() {
        let targets = TuneTargets {
            min_prefill_tok_s: Some(500.0),
            ..TuneTargets::default()
        };
        let huge_too_slow = Profile {
            ctx: 262144,
            prefill_tok_s: 320.0,
            decode_tok_s: 45.0,
            quality_pct: 100.0,
            works: true,
            ..Profile::default()
        };
        let smaller_meets_floor = Profile {
            ctx: 131072,
            prefill_tok_s: 610.0,
            decode_tok_s: 58.0,
            quality_pct: 100.0,
            works: true,
            ..Profile::default()
        };
        assert!(is_better_with(
            &TuneMode::MaxContext,
            &targets,
            &smaller_meets_floor,
            &huge_too_slow
        ));

        let hw = hw_rtx3060_desktop();
        let opts = default_opts();
        let speed_cands = speed_candidates_for("q4", 128, &hw, &opts, &targets);
        assert!(speed_cands.iter().any(|p| p.chunk == 1024));
        assert!(speed_cands.iter().any(|p| p.chunk == 2048));
    }

    #[test]
    fn realistic_bench_prompt_spans_diverse_domains_for_deep_prompts() {
        assert!(REALISTIC_BENCH_PROMPT.len() >= 35_000);
        for marker in [
            "```rust",
            "```sql",
            "```python",
            "```tsx",
            "```go",
            "```yaml",
            "```promql",
            "```dockerfile",
            "```diff",
            "Assistant:",
        ] {
            assert!(
                REALISTIC_BENCH_PROMPT.contains(marker),
                "bench prompt missing expected domain marker: {marker}"
            );
        }
    }

    #[test]
    fn parse_llama_timings_extracts_rates_and_draft_acceptance() {
        let v = serde_json::json!({
            "timings": {
                "prompt_per_second": 1420.5,
                "predicted_per_second": 88.2,
                "draft_n": 80,
                "draft_n_accepted": 62
            }
        });
        assert_eq!(parse_llama_timings(&v), Some((1420.5, 88.2, 80, 62)));

        let fallback = serde_json::json!({
            "timings": {
                "prompt_n": 2048.0,
                "prompt_ms": 2000.0,
                "predicted_n": 96.0,
                "predicted_ms": 1200.0
            }
        });
        let (p, d, dm, da) = parse_llama_timings(&fallback).unwrap();
        assert!((p - 1024.0).abs() < 1e-6);
        assert!((d - 80.0).abs() < 1e-6);
        assert_eq!((dm, da), (0, 0));
    }
}
