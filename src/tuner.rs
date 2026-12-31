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
            Self::Quick => 32,
            Self::Standard => 64,
            Self::Thorough => 128,
        }
    }

    pub fn reps(self) -> u32 {
        match self {
            Self::Quick => 1,
            Self::Standard => 2,
            Self::Thorough => 3,
        }
    }

    pub fn timeout(self) -> Duration {
        match self {
            Self::Quick => Duration::from_secs(150),
            Self::Standard => Duration::from_secs(270),
            Self::Thorough => Duration::from_secs(480),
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
    let home = std::env::var("HOME").unwrap_or_else(|_| "/home/ed".to_string());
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

/// Measurement returned by one `rustingstrata bench` invocation.
#[derive(Debug, Clone)]
pub struct BenchResult {
    pub prefill_tok_s: f64,
    pub decode_tok_s: f64,
    pub vram_used_mb: Option<u64>,
}

/// Outcome of one candidate benchmark.
#[derive(Debug, Clone)]
enum BenchOutcome {
    Ok(BenchResult),
    Failed(String),
    Cancelled,
}

/// Parse `strata.bench.v1` JSON output written by `rustingstrata bench --json-out`.
pub fn parse_bench_json(text: &str) -> Result<(f64, f64)> {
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
    // Prefer the longest prompt result when multiple --pp lengths exist.
    let row = results
        .iter()
        .max_by_key(|r| r.get("pp").and_then(Value::as_u64).unwrap_or(0))
        .unwrap();
    let prefill = row
        .get("prefill_tok_s")
        .and_then(|o| o.get("mean"))
        .and_then(Value::as_f64)
        .context("missing prefill_tok_s.mean")?;
    let decode = row
        .get("decode_tok_s")
        .and_then(|o| o.get("mean"))
        .and_then(Value::as_f64)
        .context("missing decode_tok_s.mean")?;
    Ok((prefill, decode))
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
        TuneMode::MaxContext => {
            if !candidate.works {
                return false;
            }
            if !best.works || !best.is_measured() {
                return candidate.is_measured();
            }
            (
                candidate.ctx,
                (candidate.quality_pct * 10.0) as i64,
                (candidate.decode_tok_s * 10.0) as i64,
            ) > (
                best.ctx,
                (best.quality_pct * 10.0) as i64,
                (best.decode_tok_s * 10.0) as i64,
            )
        }
        TuneMode::Balanced | TuneMode::FullSuite => {
            is_better_for_goal_with("balanced", targets, candidate, best)
        }
        TuneMode::SingleProfile(_) | TuneMode::ExtendedProfile(_) => {
            is_better_for_goal_with(&best.goal, targets, candidate, best)
        }
        TuneMode::AllProfiles | TuneMode::BenchProfile(_) | TuneMode::Calibrate => false,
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
    if let Some(pid) = crate::sys::server_pid() {
        emit(TuneEvent::Log(format!(
            "Stopping running server (PID {pid}) to free GPU VRAM for benchmarking…"
        )));
        crate::server::stop_pid(pid)?;
        match crate::opencode::revert() {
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

    match mode {
        TuneMode::Calibrate => run_calibrate(cfg, &hw, &opts, cancel, emit_tracked),
        TuneMode::MaxContext => run_max_context(cfg, &hw, &opts, depth, cancel, emit_tracked),
        TuneMode::FullSuite => run_full_suite(cfg, &hw, &opts, depth, cancel, emit_tracked),
        TuneMode::MaxSpeed | TuneMode::MaxPrefill | TuneMode::Balanced => {
            run_per_context_sweep(cfg, &hw, &opts, &mode, depth, cancel, emit_tracked)
        }
        TuneMode::SingleProfile(name) => {
            run_profile_list(cfg, &hw, Some(name), depth, cancel, emit_tracked)
        }
        TuneMode::ExtendedProfile(name) => {
            run_extended_profile(cfg, &hw, name, depth, cancel, emit_tracked)
        }
        TuneMode::BenchProfile(name) => {
            run_bench_profile(cfg, &hw, name, depth, cancel, emit_tracked)
        }
        TuneMode::AllProfiles => run_profile_list(cfg, &hw, None, depth, cancel, emit_tracked),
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
    cancel: Arc<AtomicBool>,
    mut emit: F,
) -> Result<Config>
where
    F: FnMut(TuneEvent),
{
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
                    let detail = trial_detail(&cfg, &candidate);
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
                            emit(TuneEvent::Trial(TrialRecord {
                                label,
                                kv: kv_badge(&candidate),
                                mtp_desc: mtp_desc(&cfg, &candidate),
                                prefill_tok_s: 0.0,
                                decode_tok_s: 0.0,
                                vram_used_mb: None,
                                ok: false,
                                targets_met: false,
                                detail: reason.clone(),
                                profile: None,
                            }));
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
                            emit(TuneEvent::Trial(TrialRecord {
                                label,
                                kv: kv_badge(&candidate),
                                mtp_desc: mtp_desc(&cfg, &candidate),
                                prefill_tok_s: candidate.prefill_tok_s,
                                decode_tok_s: candidate.decode_tok_s,
                                vram_used_mb: candidate.vram_used_mb,
                                ok: true,
                                targets_met,
                                detail: verdict,
                                profile: Some(Box::new(trial_profile)),
                            }));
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
                    cfg.upsert_profile(s.clone());
                    if best.as_ref().is_none_or(|b| {
                        is_better_with(&TuneMode::Balanced, &cfg.tune_targets, &s, b)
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
                if best
                    .as_ref()
                    .is_none_or(|b| is_better(&TuneMode::MaxContext, &winner, b))
                {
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
                    &mut step,
                    &mut est_total,
                    &cancel,
                    &mut emit,
                );
                if let Some(winner) = winner_opt {
                    saved += 1;
                    succeeded += 1;
                    if best
                        .as_ref()
                        .is_none_or(|b| is_better(&TuneMode::MaxContext, &winner, b))
                    {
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
fn run_per_context_sweep<F>(
    mut cfg: Config,
    hw: &HardwareProfile,
    opts: &TuneOptions,
    mode: &TuneMode,
    depth: TuneDepth,
    cancel: Arc<AtomicBool>,
    mut emit: F,
) -> Result<Config>
where
    F: FnMut(TuneEvent),
{
    let mut est_total = 0usize;
    for kv in &opts.kvs {
        for &ctx_k in &opts.contexts_k {
            est_total += candidates_for(mode, kv, ctx_k, hw, opts).len();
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
            let candidates = candidates_for(mode, kv, ctx_k, hw, opts);
            let mut ctx_best: Option<Profile> = None;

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

                step += 1;
                let label = trial_label(&candidate, false);
                let detail = trial_detail(&cfg, &candidate);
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
                        emit(TuneEvent::Trial(TrialRecord {
                            label,
                            kv: kv_badge(&candidate),
                            mtp_desc: mtp_desc(&cfg, &candidate),
                            prefill_tok_s: 0.0,
                            decode_tok_s: 0.0,
                            vram_used_mb: None,
                            ok: false,
                            targets_met: false,
                            detail: reason.clone(),
                            profile: None,
                        }));
                        if unsupported {
                            emit(TuneEvent::Log(format!("Skipping {kv_up}: {reason}")));
                            kv_unsupported = true;
                            break;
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

                        emit(TuneEvent::Trial(TrialRecord {
                            label,
                            kv: kv_badge(&candidate),
                            mtp_desc: mtp_desc(&cfg, &candidate),
                            prefill_tok_s: candidate.prefill_tok_s,
                            decode_tok_s: candidate.decode_tok_s,
                            vram_used_mb: candidate.vram_used_mb,
                            ok: true,
                            targets_met,
                            detail: verdict,
                            profile: Some(Box::new(winner.clone())),
                        }));

                        if ctx_best
                            .as_ref()
                            .is_none_or(|b| is_better_with(mode, &cfg.tune_targets, &candidate, b))
                        {
                            ctx_best = Some(winner.clone());
                            cfg.upsert_profile(winner.clone());
                            if !hw.gpu_name.is_empty() {
                                cfg.gpu_profile = hw.gpu_name.clone();
                            }
                            let _ = cfg.save();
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
) -> Vec<Profile> {
    match mode {
        TuneMode::MaxSpeed => speed_candidates_for(kv, ctx_k, hw, opts),
        TuneMode::MaxPrefill => prefill_candidates_for(kv, ctx_k, hw, opts),
        TuneMode::Balanced => balanced_candidates_for(kv, ctx_k, hw, opts),
        _ => Vec::new(),
    }
}

/// Optimize a single profile or benchmark every saved profile in `config.profiles`.
fn run_profile_list<F>(
    mut cfg: Config,
    hw: &HardwareProfile,
    target_name: Option<String>,
    depth: TuneDepth,
    cancel: Arc<AtomicBool>,
    mut emit: F,
) -> Result<Config>
where
    F: FnMut(TuneEvent),
{
    let (mode, target_goal, start_log, candidates) = match &target_name {
        Some(name) => {
            let base = cfg
                .profile(name)
                .cloned()
                .with_context(|| format!("Profile '{name}' not found"))?;
            let goal_label = effective_goal_label(&base.goal);
            let log = format!(
                "Optimize {name}: fixed ctx {} · kv {} · reserve {} MiB · goal {goal_label}",
                ctx_k_label(base.ctx),
                kv_badge(&base),
                cfg.effective_vram_margin(&base),
            );
            (
                TuneMode::SingleProfile(name.clone()),
                Some(base.goal.clone()),
                Some(log),
                optimize_single_candidates(&base, hw),
            )
        }
        None => (TuneMode::AllProfiles, None, None, cfg.profiles.clone()),
    };

    let total = candidates.len();
    emit(TuneEvent::Started {
        mode: mode.title(),
        total,
    });
    if let Some(log) = start_log {
        emit(TuneEvent::Log(log));
    }
    if target_name.is_some() && !cfg.tune_targets.is_default() {
        emit(TuneEvent::Log(format!(
            "Targets: {}",
            cfg.tune_targets.summary()
        )));
    }

    let mut best: Option<Profile> = None;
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

        let label = trial_label(&candidate, target_name.is_none());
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
                emit(TuneEvent::Trial(TrialRecord {
                    label,
                    kv: kv_badge(&candidate),
                    mtp_desc: mtp_desc(&cfg, &candidate),
                    prefill_tok_s: 0.0,
                    decode_tok_s: 0.0,
                    vram_used_mb: None,
                    ok: false,
                    targets_met: false,
                    detail: reason.clone(),
                    profile: None,
                }));
                if target_name.is_none() {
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
            }
            BenchOutcome::Ok(res) => {
                succeeded += 1;
                candidate.works = true;
                candidate.prefill_tok_s = round1(res.prefill_tok_s);
                candidate.decode_tok_s = round1(res.decode_tok_s);
                candidate.vram_used_mb = res.vram_used_mb;
                candidate.tuned_gpu = Some(hw.gpu_name.clone());

                let mut trial_profile = candidate.clone();
                if let Some(ref save_name) = target_name {
                    trial_profile.name = save_name.clone();
                    trial_profile.goal = target_goal.as_deref().unwrap_or("").to_string();
                }
                let (targets_met, verdict) = trial_verdict(&trial_profile, &cfg.tune_targets);

                emit(TuneEvent::Trial(TrialRecord {
                    label,
                    kv: kv_badge(&candidate),
                    mtp_desc: mtp_desc(&cfg, &candidate),
                    prefill_tok_s: candidate.prefill_tok_s,
                    decode_tok_s: candidate.decode_tok_s,
                    vram_used_mb: candidate.vram_used_mb,
                    ok: true,
                    targets_met,
                    detail: verdict,
                    profile: Some(Box::new(trial_profile.clone())),
                }));

                if target_name.is_some() {
                    let goal = target_goal.as_deref().unwrap_or("");
                    let better = best.as_ref().is_none_or(|b| {
                        is_better_for_goal_with(goal, &cfg.tune_targets, &trial_profile, b)
                    });
                    if better {
                        best = Some(trial_profile.clone());
                        cfg.upsert_profile(trial_profile.clone());
                        if !hw.gpu_name.is_empty() {
                            cfg.gpu_profile = hw.gpu_name.clone();
                        }
                        let _ = cfg.save();
                        saved = 1;
                        emit(TuneEvent::Best(Box::new(trial_profile.clone())));
                        emit(TuneEvent::ProfileUpdated(Box::new(trial_profile)));
                    }
                } else {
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
    }

    let summary = match (&target_name, &best) {
        (Some(name), Some(winner)) => format!(
            "Saved {name} ({}): {} ctx · {} · chunk {} · {:.1} prefill / {:.1} decode tok/s",
            effective_goal_label(&winner.goal),
            ctx_k_label(winner.ctx),
            kv_badge(winner),
            winner.chunk,
            winner.prefill_tok_s,
            winner.decode_tok_s
        ),
        (Some(name), None) => format!("No working configuration found for {name} within reserve"),
        (None, _) => format!("Benchmarked {total} profiles ({succeeded} passed, {saved} saved)"),
    };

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

/// Extended tuning for one profile using staged coordinate descent.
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
    let parallel_fixed = base.parallel.unwrap_or(1) > 1;
    let base_is_host_kv = base.kv_host.as_deref().is_some_and(|h| !h.is_empty());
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
    let ple_steps = if hw.is_llama { 0 } else { 3 };
    let spec_steps = if targets.allow_spec_sweep { 3 } else { 0 };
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

    let eval_candidate = |mut candidate: Profile,
                          cfg: &mut Config,
                          emit: &mut F,
                          step: &mut usize,
                          est_total: &mut usize,
                          visited: &mut std::collections::HashSet<ExtendedKey>,
                          best: &mut Option<Profile>,
                          succeeded: &mut usize,
                          cancelled: &mut bool|
     -> Option<bool> {
        if cancel.load(Ordering::Relaxed) {
            *cancelled = true;
            return None;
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
            return Some(false);
        }

        *step += 1;
        *est_total = (*est_total).max(*step);
        let label = extended_trial_label(&candidate);
        let detail = trial_detail(cfg, &candidate);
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
        ) {
            BenchOutcome::Cancelled => {
                *cancelled = true;
                None
            }
            BenchOutcome::Failed(reason) => {
                let is_oom = reason.to_ascii_lowercase().contains("out of vram");
                emit(TuneEvent::Trial(TrialRecord {
                    label,
                    kv: kv_badge(&candidate),
                    mtp_desc: mtp_desc(cfg, &candidate),
                    prefill_tok_s: 0.0,
                    decode_tok_s: 0.0,
                    vram_used_mb: None,
                    ok: false,
                    targets_met: false,
                    detail: reason,
                    profile: None,
                }));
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
                emit(TuneEvent::Trial(TrialRecord {
                    label,
                    kv: kv_badge(&candidate),
                    mtp_desc: mtp_desc(cfg, &candidate),
                    prefill_tok_s: candidate.prefill_tok_s,
                    decode_tok_s: candidate.decode_tok_s,
                    vram_used_mb: candidate.vram_used_mb,
                    ok: true,
                    targets_met,
                    detail: verdict,
                    profile: Some(Box::new(candidate.clone())),
                }));

                let better = best
                    .as_ref()
                    .is_none_or(|b| is_better_for_goal_with(&goal, &targets, &candidate, b));
                if better {
                    *best = Some(candidate.clone());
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

    // Stage 0: Baseline
    emit(TuneEvent::Log("Stage 0/6: Baseline profile".into()));
    let _ = eval_candidate(
        base.clone(),
        &mut cfg,
        &mut emit,
        &mut step,
        &mut est_total,
        &mut visited,
        &mut best,
        &mut succeeded,
        &mut cancelled,
    );

    // Stage 1: Prefill chunk & KV placement
    if !cancelled {
        emit(TuneEvent::Log(format!(
            "Stage 1/6: Prefill chunk & KV placement (goal: {goal_label})"
        )));
        let start = best.clone().unwrap_or_else(|| base.clone());
        let mut gpu_oom_at: Option<u32> = None;
        for &chunk in &gpu_chunks {
            if cancelled {
                break;
            }
            if let Some(oom) = gpu_oom_at
                && chunk >= oom
            {
                continue;
            }
            let mut c = start.clone();
            c.kv_host = None;
            c.chunk = chunk;
            if let Some(is_oom) = eval_candidate(
                c,
                &mut cfg,
                &mut emit,
                &mut step,
                &mut est_total,
                &mut visited,
                &mut best,
                &mut succeeded,
                &mut cancelled,
            ) && is_oom
            {
                gpu_oom_at = Some(gpu_oom_at.map_or(chunk, |prev| prev.min(chunk)));
            }
        }
        for &chunk in &host_chunks {
            if cancelled {
                break;
            }
            let mut c = start.clone();
            c.kv_host = Some("all".into());
            c.chunk = chunk;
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
            );
        }
    }

    // Stage 2: MTP & draft count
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
        );
        for &drafts in &mtp_drafts {
            if cancelled {
                break;
            }
            let mut c = start.clone();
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
            );
        }
    }

    // Stage 3: PLE rows (RustingStrata only)
    if !cancelled && !hw.is_llama {
        emit(TuneEvent::Log("Stage 3/6: PLE n-gram row placement".into()));
        let start = best.clone().unwrap_or_else(|| base.clone());
        for ple in ["auto", "ram", "disk"] {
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
            );
        }
    }

    // Stage 5: CPU tuning flags (RustingStrata only)
    if !cancelled && targets.allow_cpu_sweep && !hw.is_llama {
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
            );
        }
    }

    // Stage 6: Refinement pass — re-check neighboring chunks & draft counts around the winner
    // to catch interactions with PLE, speculative lookup, and CPU tuning flags.
    if !cancelled
        && targets.refine_pass
        && let Some(winner) = best.clone()
    {
        emit(TuneEvent::Log(
            "Stage 6/6: Refinement pass around best winner".into(),
        ));
        let grid = if winner.kv_host.as_deref().is_some_and(|h| !h.is_empty()) {
            &host_chunks
        } else {
            &gpu_chunks
        };
        let mut neighbor_chunks = Vec::new();
        if let Some(pos) = grid.iter().position(|&c| c == winner.chunk) {
            if pos > 0 {
                neighbor_chunks.push(grid[pos - 1]);
            }
            if pos + 1 < grid.len() {
                neighbor_chunks.push(grid[pos + 1]);
            }
        }
        for chunk in neighbor_chunks {
            if cancelled {
                break;
            }
            let mut c = best.clone().unwrap_or_else(|| winner.clone());
            c.chunk = chunk;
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
            );
        }
        if !cancelled && winner.mtp && !mtp_drafts.is_empty() {
            let cur_drafts = winner.mtp_drafts.unwrap_or(if hw.is_llama { 4 } else { 1 });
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
                let mut c = best.clone().unwrap_or_else(|| winner.clone());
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
                );
            }
        }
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
    cancel: Arc<AtomicBool>,
    mut emit: F,
) -> Result<Config>
where
    F: FnMut(TuneEvent),
{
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
            emit(TuneEvent::Trial(TrialRecord {
                label,
                kv: kv_badge(&candidate),
                mtp_desc: mtp_desc(&cfg, &candidate),
                prefill_tok_s: 0.0,
                decode_tok_s: 0.0,
                vram_used_mb: None,
                ok: false,
                targets_met: false,
                detail: reason.clone(),
                profile: None,
            }));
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
            emit(TuneEvent::Trial(TrialRecord {
                label,
                kv: kv_badge(&candidate),
                mtp_desc: mtp_desc(&cfg, &candidate),
                prefill_tok_s: candidate.prefill_tok_s,
                decode_tok_s: candidate.decode_tok_s,
                vram_used_mb: candidate.vram_used_mb,
                ok: true,
                targets_met,
                detail: verdict,
                profile: Some(Box::new(candidate.clone())),
            }));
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
            if best
                .as_ref()
                .is_none_or(|b| is_better(&TuneMode::MaxContext, &winner, b))
            {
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
/// down to 8K granularity. Returns `(winner, kv_unsupported)`.
#[allow(clippy::too_many_arguments)]
fn probe_max_context_track<F>(
    cfg: &mut Config,
    hw: &HardwareProfile,
    depth: TuneDepth,
    track: &ContextTrack,
    start_after_k: u32,
    step: &mut usize,
    est_total: &mut usize,
    cancel: &AtomicBool,
    emit: &mut F,
) -> (Option<Profile>, bool)
where
    F: FnMut(TuneEvent),
{
    const LADDER: &[u32] = &[
        32, 64, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512, 640, 768, 896, 1024, 1280, 1536,
        2048,
    ];
    const COARSE_CHUNKS: &[u32] = &[2048, 1024, 512, 256, 128, 64];
    const REFINE_CHUNKS: &[u32] = &[1024, 512, 256, 128, 64];

    let ple = (!hw.is_llama).then(|| default_ple(hw)).flatten();
    let pin = !hw.is_llama && hw.cores >= 6;
    let pp = depth.pp().min(512);
    let tg = depth.tg().min(32);

    let mut try_ctx = |ctx_k: u32, chunks: &[u32]| -> (Option<Profile>, bool) {
        for &chunk in chunks {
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
            let label = format!("{} {}K c{chunk}", track.label, ctx_k);
            emit(TuneEvent::Step {
                index: *step,
                total: *est_total,
                label: label.clone(),
                detail: trial_detail(cfg, &candidate),
            });

            match bench_candidate(cfg, &candidate, pp, tg, 1, depth.timeout(), cancel) {
                BenchOutcome::Cancelled => return (None, false),
                BenchOutcome::Ok(res) => {
                    candidate.works = true;
                    candidate.prefill_tok_s = round1(res.prefill_tok_s);
                    candidate.decode_tok_s = round1(res.decode_tok_s);
                    candidate.vram_used_mb = res.vram_used_mb;
                    let (targets_met, verdict) = trial_verdict(&candidate, &cfg.tune_targets);
                    emit(TuneEvent::Trial(TrialRecord {
                        label,
                        kv: kv_badge(&candidate),
                        mtp_desc: mtp_desc(cfg, &candidate),
                        prefill_tok_s: candidate.prefill_tok_s,
                        decode_tok_s: candidate.decode_tok_s,
                        vram_used_mb: candidate.vram_used_mb,
                        ok: true,
                        targets_met,
                        detail: verdict,
                        profile: Some(Box::new(candidate.clone())),
                    }));
                    return (Some(candidate), false);
                }
                BenchOutcome::Failed(reason) => {
                    let unsupported = is_kv_unsupported_error(&reason);
                    emit(TuneEvent::Trial(TrialRecord {
                        label,
                        kv: kv_badge(&candidate),
                        mtp_desc: mtp_desc(cfg, &candidate),
                        prefill_tok_s: 0.0,
                        decode_tok_s: 0.0,
                        vram_used_mb: None,
                        ok: false,
                        targets_met: false,
                        detail: reason.clone(),
                        profile: None,
                    }));
                    if unsupported {
                        emit(TuneEvent::Log(format!(
                            "Skipping {} max-context probe: {reason}",
                            track.kv.to_uppercase()
                        )));
                        return (None, true);
                    }
                }
            }
        }
        (None, false)
    };

    let mut pass_k = start_after_k;
    let mut fail_k: Option<u32> = None;
    let mut best: Option<Profile> = None;

    for &ctx_k in LADDER {
        if ctx_k <= start_after_k {
            continue;
        }
        if cancel.load(Ordering::Relaxed) {
            return (best, false);
        }
        let (res, unsupported) = try_ctx(ctx_k, COARSE_CHUNKS);
        if unsupported {
            return (best, true);
        }
        if let Some(p) = res {
            pass_k = ctx_k;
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
            let (res, unsupported) = try_ctx(mid, REFINE_CHUNKS);
            if unsupported {
                return (best, true);
            }
            if let Some(p) = res {
                lo = mid;
                best = Some(p);
            } else {
                hi = mid;
            }
        }
    }

    if let Some(winner) = best.clone() {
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

/// Run `rustingstrata calibrate` for the active model & VRAM reserve.
fn run_calibrate<F>(
    cfg: Config,
    hw: &HardwareProfile,
    opts: &TuneOptions,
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
    if crate::server::Engine::for_model(Path::new(&first)) == crate::server::Engine::LlamaServer {
        let label = crate::server::Engine::label_for_model(Path::new(&first));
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
    let kv = opts.primary_kv();
    let mut cmd = Command::new("rustingstrata");
    cmd.arg("calibrate")
        .arg("--model")
        .arg(&model)
        .arg("--backend")
        .arg("cuda")
        .arg("--device")
        .arg("0")
        .arg("--kv")
        .arg(kv)
        .arg("--ctx")
        .arg("16384")
        .arg("--minutes")
        .arg("10");
    if cfg.vram_margin_mb > 0 {
        cmd.arg("--vram-margin").arg(cfg.vram_margin_mb.to_string());
    }
    if cfg.ram_margin_mb > 0 {
        cmd.arg("--ram-margin").arg(cfg.ram_margin_mb.to_string());
    }
    if cfg.mtp
        && let Some(mtp) = cfg.profile_mtp_model(&Profile::default())
    {
        cmd.arg("--mtp-model").arg(mtp);
    }
    cmd.stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .stdin(Stdio::null());
    crate::server::clear_proxy(&mut cmd);

    emit(TuneEvent::Step {
        index: 1,
        total: 1,
        label: format!("Calibrating on {}", hw.gpu_name),
        detail: format!("kv {kv} · vram-margin {} MiB", cfg.vram_margin_mb),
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
) -> Vec<Profile> {
    let kv_lo = kv.to_ascii_lowercase();
    let ple = (!hw.is_llama).then(|| default_ple(hw)).flatten();
    let pin = !hw.is_llama && hw.cores >= 6;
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
            if opts.host_kv {
                push(512, true, 4, Some("all"));
            }
        } else {
            push(512, true, 1, None);
            push(512, true, 2, None);
            push(256, true, 2, None);
            push(512, true, 3, None);
            if opts.host_kv {
                push(512, true, 2, Some("all"));
            }
        }
        pushed_mtp = true;
    }
    if opts.mtp_off || !pushed_mtp {
        push(512, false, 0, None);
        push(if hw.is_llama { 1024 } else { 256 }, false, 0, None);
        if opts.host_kv && !pushed_mtp {
            push(512, false, 0, Some("all"));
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

fn bench_candidate(
    cfg: &Config,
    profile: &Profile,
    pp: u32,
    tg: u32,
    reps: u32,
    timeout: Duration,
    cancel: &AtomicBool,
) -> BenchOutcome {
    let seq = BENCH_SEQ.fetch_add(1, Ordering::Relaxed);
    let json_path: PathBuf =
        std::env::temp_dir().join(format!("brain-bench-{}-{seq}.json", std::process::id()));
    let _ = std::fs::remove_file(&json_path);

    let model = cfg.profile_model(profile);
    let first = crate::models::first_shard(Path::new(&model));
    if crate::server::Engine::for_model(Path::new(&first)) == crate::server::Engine::LlamaServer {
        return bench_candidate_llama(cfg, profile, pp, tg, reps, timeout, cancel);
    }
    let mut cmd = Command::new("rustingstrata");
    cmd.arg("bench")
        .arg("--model")
        .arg(crate::models::first_shard(Path::new(&model)))
        .arg("--pp")
        .arg(pp.to_string())
        .arg("--tg")
        .arg(tg.to_string())
        .arg("--reps")
        .arg(reps.to_string())
        .arg("--json-out")
        .arg(&json_path);
    if let Some(prompt_path) = resolve_bench_prompt_file(cfg) {
        cmd.arg("--prompt-file").arg(&prompt_path);
    }
    for arg in crate::server::engine_args(cfg, profile) {
        cmd.arg(arg);
    }
    for arg in crate::server::sampling_args(&cfg.profile_sampling(profile)) {
        cmd.arg(arg);
    }
    cmd.stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .stdin(Stdio::null());
    crate::server::clear_proxy(&mut cmd);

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

    let started = Instant::now();
    let mut last_vram_poll = Instant::now();
    let mut peak_vram_mb: Option<u64> = None;

    let status = loop {
        if cancel.load(Ordering::Relaxed) {
            let _ = child.kill();
            let _ = child.wait();
            for r in readers {
                let _ = r.join();
            }
            let _ = std::fs::remove_file(&json_path);
            return BenchOutcome::Cancelled;
        }
        if started.elapsed() > timeout {
            let _ = child.kill();
            let _ = child.wait();
            for r in readers {
                let _ = r.join();
            }
            let _ = std::fs::remove_file(&json_path);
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
        if last_vram_poll.elapsed() >= Duration::from_secs(1) {
            last_vram_poll = Instant::now();
            if let Some(mb) = process_vram_mb(child_pid) {
                peak_vram_mb = Some(peak_vram_mb.map_or(mb, |prev| prev.max(mb)));
            }
        }
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => std::thread::sleep(Duration::from_millis(150)),
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                for r in readers {
                    let _ = r.join();
                }
                let _ = std::fs::remove_file(&json_path);
                return BenchOutcome::Failed(format!("Waiting on bench failed: {e}"));
            }
        }
    };

    for r in readers {
        let _ = r.join();
    }
    let combined = captured.lock().map(|g| g.clone()).unwrap_or_default();
    let json_text = std::fs::read_to_string(&json_path).ok();
    let _ = std::fs::remove_file(&json_path);

    if !status.success() {
        return BenchOutcome::Failed(classify_bench_error(&combined));
    }

    let Some(text) = json_text else {
        return BenchOutcome::Failed(classify_bench_error(&combined));
    };

    match parse_bench_json(&text) {
        Ok((prefill_tok_s, decode_tok_s)) => BenchOutcome::Ok(BenchResult {
            prefill_tok_s,
            decode_tok_s,
            vram_used_mb: peak_vram_mb.or_else(|| parse_gpu_memory_log(&combined)),
        }),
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

/// Benchmark one profile on `llama-server` (or `llama-puli` for `TQ1_G`):
/// starts on a spare port with the exact profile flags (never silently dropping
/// DFlash or capping context), runs `reps` uncached completions, records peak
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
    let bin = crate::server::llama_server_cmd_for(first_path);
    let label = crate::server::Engine::label_for_model(first_path);
    if crate::server::llama_gpu_devices(&bin).is_empty() {
        return BenchOutcome::Failed(format!(
            "{label} has no GPU backend installed (install ggml-cuda)"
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
                std::thread::sleep(Duration::from_millis(500));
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

    // about `pp` tokens of the benchmark prompt (roughly four characters a token)
    let prompt_text = resolve_bench_prompt_file(cfg)
        .and_then(|path| std::fs::read_to_string(path).ok())
        .unwrap_or_else(|| REALISTIC_BENCH_PROMPT.to_string());
    let target_chars = (pp as usize).saturating_mul(4).max(64);
    let mut content = String::with_capacity(target_chars + prompt_text.len());
    while content.chars().count() < target_chars {
        content.push_str(&prompt_text);
    }
    content = content.chars().take(target_chars).collect();

    let body = serde_json::json!({
        "model": cfg.profile_model_id(profile),
        "messages": [{"role": "user", "content": content}],
        "max_tokens": tg.max(1),
        "temperature": 0.0,
        "stream": false,
        "cache_prompt": false
    });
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

    let reps = reps.max(1);
    let mut prefill_sum = 0.0;
    let mut decode_sum = 0.0;
    for _ in 0..reps {
        if cancel.load(Ordering::Relaxed) {
            stop_all(&mut child, readers);
            return BenchOutcome::Cancelled;
        }
        let response = match client
            .post(format!("{base}/v1/chat/completions"))
            .json(&body)
            .send()
        {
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
        let timings = value.get("timings");
        let prefill = timings
            .and_then(|t| t.get("prompt_per_second"))
            .and_then(Value::as_f64)
            .unwrap_or(0.);
        let decode = timings
            .and_then(|t| t.get("predicted_per_second"))
            .and_then(Value::as_f64)
            .unwrap_or(0.);
        if prefill <= 0. || decode <= 0. {
            stop_all(&mut child, readers);
            return BenchOutcome::Failed(format!("{label} returned no timings"));
        }
        prefill_sum += prefill;
        decode_sum += decode;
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
    BenchOutcome::Ok(BenchResult {
        prefill_tok_s: prefill_sum / reps as f64,
        decode_tok_s: decode_sum / reps as f64,
        vram_used_mb: peak_vram_mb,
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
}
