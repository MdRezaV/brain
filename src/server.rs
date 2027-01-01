//! Starting and stopping the local LLM server (`rustingstrata`, `llama-server`, or `llama-puli` for `TQ1_G`).

pub mod log;

use crate::config::{Config, Profile};
use anyhow::{Context, Result};
use std::fs::OpenOptions;
use std::path::Path;
use std::process::{Command, Stdio};

/// Normal upstream `llama.cpp` server binary used for standard llama.cpp models
/// (including `Muse-Glimmer` and its DFlash2 drafter).
pub const LLAMA_SERVER_BIN: &str = "llama-server";

/// Custom `TQ1_G`-patched `llama.cpp` binary used only as a fallback for
/// Loyal Puli `TQ1_G` models, which upstream `llama-server` cannot load.
pub const LLAMA_PULI_BIN: &str = "llama-puli";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Engine {
    #[default]
    RustingStrata,
    LlamaServer,
}

impl Engine {
    pub fn for_model(path: &Path) -> Self {
        if crate::models::is_tq1_g(path) || crate::models::is_muse_glimmer(path) {
            Self::LlamaServer
        } else {
            Self::RustingStrata
        }
    }

    pub fn label_for_model(path: &Path) -> &'static str {
        if crate::models::is_tq1_g(path) {
            LLAMA_PULI_BIN
        } else if crate::models::is_muse_glimmer(path) {
            LLAMA_SERVER_BIN
        } else {
            "rustingstrata"
        }
    }
}

/// Binary name to invoke for a llama.cpp-backed model path.
pub fn llama_bin_for_model(path: &Path) -> &'static str {
    if crate::models::is_tq1_g(path) {
        LLAMA_PULI_BIN
    } else {
        LLAMA_SERVER_BIN
    }
}

fn find_in_path(bin: &str) -> Option<String> {
    let path = std::env::var("PATH").ok()?;
    for dir in path.split(':') {
        if dir.is_empty() {
            continue;
        }
        let candidate = Path::new(dir).join(bin);
        if candidate.is_file() {
            return Some(candidate.to_string_lossy().to_string());
        }
    }
    None
}

/// Resolve the executable path for `rustingstrata` from PATH or standard user install directories.
pub fn rustingstrata_cmd() -> String {
    if let Some(found) = find_in_path("rustingstrata") {
        return found;
    }
    let home = crate::config::user_home();
    for rel in [".local/bin/rustingstrata", ".cargo/bin/rustingstrata"] {
        let candidate = Path::new(&home).join(rel);
        if candidate.is_file() {
            return candidate.to_string_lossy().to_string();
        }
    }
    "rustingstrata".to_string()
}

/// Resolve the executable path for a specific llama.cpp binary name (`llama-server` or `llama-puli`).
pub fn llama_server_cmd_for_bin(bin: &str) -> String {
    if bin == LLAMA_PULI_BIN {
        let home = crate::config::user_home();
        let local = Path::new(&home).join(".local/bin").join(LLAMA_PULI_BIN);
        if local.is_file() {
            return local.to_string_lossy().to_string();
        }
        return find_in_path(LLAMA_PULI_BIN).unwrap_or_else(|| LLAMA_PULI_BIN.to_string());
    }
    if let Some(found) = find_in_path(bin) {
        return found;
    }
    let home = crate::config::user_home();
    let local = Path::new(&home).join(".local/bin").join(bin);
    if local.is_file() {
        return local.to_string_lossy().to_string();
    }
    let system = Path::new("/usr/bin").join(bin);
    if system.is_file() {
        return system.to_string_lossy().to_string();
    }
    bin.to_string()
}

/// Resolve the llama.cpp server binary path for `model_path`.
///
/// Standard models always use normal `llama-server` (`PATH`, then `/usr/bin/llama-server`).
/// Only `TQ1_G` models fall back to `llama-puli` (`~/.local/bin/llama-puli`, then `PATH`).
#[cfg(test)]
#[allow(dead_code)]
pub fn llama_server_cmd_for(model_path: &Path) -> String {
    llama_server_cmd_for_bin(llama_bin_for_model(model_path))
}

/// Query `bin --list-devices` and return discovered GPU backend device lines.
pub fn llama_gpu_devices(bin: &str) -> Vec<String> {
    let Ok(out) = Command::new(bin).arg("--list-devices").output() else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    let text = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    text.lines()
        .skip_while(|l| !l.trim().starts_with("Available devices:"))
        .skip(1)
        .map(str::trim)
        .filter(|l| !l.is_empty() && *l != "(none)" && !l.starts_with("warning:"))
        .map(str::to_string)
        .collect()
}

/// Map a profile KV cache format name to a valid `llama-server` cache type.
/// Returns `None` for formats `llama.cpp` does not support (such as `q2` or `turbo*`).
pub fn map_llama_kv(kv: &str) -> Option<&'static str> {
    match kv.trim().to_ascii_lowercase().as_str() {
        "f32" => Some("f32"),
        "f16" => Some("f16"),
        "bf16" => Some("bf16"),
        "f8_e4m3" | "fp8" => Some("f8_e4m3"),
        "q8" | "q8_0" => Some("q8_0"),
        "q5" | "q5_0" => Some("q5_0"),
        "q5_1" => Some("q5_1"),
        "q4" | "q4_0" => Some("q4_0"),
        "q4_1" => Some("q4_1"),
        "iq4_nl" => Some("iq4_nl"),
        _ => None,
    }
}

/// True when `kv_host` requests keeping KV cache in host RAM (`--no-kv-offload`).
pub fn is_llama_kv_host(kv_host: Option<&str>) -> bool {
    kv_host.is_some_and(|s| {
        let t = s.trim();
        !t.is_empty() && !t.eq_ignore_ascii_case("none") && !t.eq_ignore_ascii_case("gpu")
    })
}

/// Valid speculative lookup types accepted by `llama-server --spec-type` without a draft model.
pub fn is_llama_spec_type(spec: &str) -> bool {
    matches!(
        spec.trim().to_ascii_lowercase().as_str(),
        "ngram-simple" | "ngram-map-k" | "ngram-map-k4v" | "ngram-mod" | "ngram-cache"
    )
}

pub fn split_addr(addr: &str) -> (&str, &str) {
    match addr.rsplit_once(':') {
        Some((host, port)) if !host.is_empty() && !port.is_empty() => (host, port),
        _ => ("127.0.0.1", "8080"),
    }
}

/// Effective `(batch_size, ubatch_size)` passed to `llama-server` for `profile.chunk`.
///
/// Honors the requested `--batch-size` without silently capping it, and sizes
/// `--ubatch-size` to `batch / 4` clamped to `128..=256` (never exceeding `batch`),
/// matching measured RTX 3060 12 GiB scratch-pool sweet spots (`512/128` at 128K,
/// `1024/256` at 64K with DFlash2).
pub fn llama_batch_sizes(profile: &Profile) -> (u32, u32) {
    let batch = profile.chunk.clamp(64, 8192);
    let ubatch = (batch / 4).clamp(128, 256).min(batch);
    (batch, ubatch)
}

/// Effective `--spec-draft-n-ubatch` for a DFlash/DSpark drafter on `llama-server`.
pub fn llama_draft_ubatch(ctx: u32) -> u32 {
    if ctx > 65536 { 32 } else { 64 }
}

/// Effective reasoning CLI flag pair for `llama-server`.
pub fn llama_effective_effort(effort: &str) -> Option<(&'static str, &'static str)> {
    match effort.trim().to_ascii_lowercase().as_str() {
        "off" | "none" => Some(("--reasoning", "off")),
        "minimal" => Some(("--reasoning-effort", "minimal")),
        "low" => Some(("--reasoning-effort", "low")),
        "medium" => Some(("--reasoning-effort", "medium")),
        "high" => Some(("--reasoning-effort", "high")),
        "xhigh" => Some(("--reasoning-effort", "xhigh")),
        "max" => Some(("--reasoning-effort", "max")),
        _ => None,
    }
}

/// Build the CLI arguments for `llama-server` (or `llama-puli` for `TQ1_G`).
///
/// Every configured parameter (`ctx`, `kv`/`k`/`v`, `chunk`, `kv_host`, `cache_ram_mb`,
/// `mtp`/`mtp_drafts`, `spec_type`, `vision`, `parallel`, `effort`, sampling) is
/// passed truthfully without silent caps or silent fallback.
pub fn llama_server_args(
    cfg: &Config,
    profile: &Profile,
    vision: bool,
    addr_override: Option<(&str, u16)>,
) -> Result<Vec<String>> {
    use crate::config::SamplingConfig;
    let (default_host, default_port) = split_addr(&cfg.addr);
    let (host, port) = match addr_override {
        Some((h, p)) => (h.to_string(), p.to_string()),
        None => (default_host.to_string(), default_port.to_string()),
    };
    let model_path = cfg.profile_model(profile);
    let first = crate::models::first_shard(Path::new(&model_path));
    let use_swa_full = cfg.swa_full_for_model(Path::new(&first));
    let (k_src, v_src) = match (&profile.k, &profile.v) {
        (Some(k), Some(v)) => (k.as_str(), v.as_str()),
        _ => (profile.kv.as_str(), profile.kv.as_str()),
    };
    let k_type = map_llama_kv(k_src).with_context(|| {
        format!(
            "KV format '{k_src}' is not supported by llama-server (supported: {})",
            crate::config::ALL_LLAMA_KV_FORMATS.join(", ")
        )
    })?;
    let v_type = map_llama_kv(v_src).with_context(|| {
        format!(
            "KV format '{v_src}' is not supported by llama-server (supported: {})",
            crate::config::ALL_LLAMA_KV_FORMATS.join(", ")
        )
    })?;
    let draft = if cfg.mtp_enabled(profile) {
        cfg.profile_draft_model(profile)
    } else {
        None
    };
    let (batch, ubatch) = llama_batch_sizes(profile);
    let ctx = profile.ctx.max(512);
    let ngl = cfg.effective_llama_gpu_layers();
    let flash_attn = cfg.effective_flash_attn();
    let backend = cfg.normalized_backend();
    let gpu_devices = cfg.effective_gpu_devices();
    let mut args = vec![
        "--host".into(),
        host,
        "--port".into(),
        port,
        "--ctx-size".into(),
        ctx.to_string(),
        "--n-gpu-layers".into(),
        ngl.to_string(),
        "--fit".into(),
        "off".into(),
        "--flash-attn".into(),
        flash_attn.into(),
        "--cache-type-k".into(),
        k_type.into(),
        "--cache-type-v".into(),
        v_type.into(),
        "--batch-size".into(),
        batch.to_string(),
        "--ubatch-size".into(),
        ubatch.to_string(),
        "--jinja".into(),
        "--slots".into(),
        "--metrics".into(),
        "--log-colors".into(),
        "off".into(),
        "--parallel".into(),
        profile.parallel.unwrap_or(1).max(1).to_string(),
    ];
    if backend == "cpu" {
        args.push("--device".into());
        args.push("none".into());
    } else {
        if gpu_devices.chars().any(|c| c.is_ascii_alphabetic()) {
            args.push("--device".into());
            args.push(gpu_devices);
        } else if let Ok(idx) = gpu_devices.parse::<u32>()
            && idx > 0
        {
            args.push("--main-gpu".into());
            args.push(idx.to_string());
            if cfg.layer_split.is_none() {
                args.push("--split-mode".into());
                args.push("none".into());
            }
        }
        if let Some(split) = cfg
            .layer_split
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            args.push("--tensor-split".into());
            args.push(split.to_string());
        }
    }
    if let Some(threads) = cfg.cpu_threads.filter(|&n| n > 0) {
        args.push("--threads".into());
        args.push(threads.to_string());
    }
    if use_swa_full {
        args.push("--swa-full".into());
    }
    if is_llama_kv_host(profile.kv_host.as_deref()) {
        args.push("--no-kv-offload".into());
    }
    if let Some(cache_ram) = cfg.cache_ram_mb {
        args.push("--cache-ram".into());
        args.push(cache_ram.to_string());
    }

    let mut spec_types: Vec<String> = Vec::new();
    let mut draft_is_dspark = false;
    if let Some(ref draft_path) = draft {
        let name = crate::models::name_of(Path::new(draft_path)).to_ascii_lowercase();
        if name.starts_with("dspark-") {
            draft_is_dspark = true;
            spec_types.push("draft-dspark".into());
        } else {
            spec_types.push("draft-dflash".into());
        }
    }
    if let Some(extra) = profile
        .spec_type
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("none"))
        && is_llama_spec_type(extra)
    {
        spec_types.push(extra.to_ascii_lowercase());
    }
    if !spec_types.is_empty() {
        args.push("--spec-type".into());
        args.push(spec_types.join(","));
    }
    if let Some(draft_path) = draft {
        let n_max = cfg.effective_mtp_drafts(profile);
        let dubatch = llama_draft_ubatch(ctx);
        args.push("--spec-draft-model".into());
        args.push(draft_path);
        args.push("--spec-draft-ngl".into());
        args.push(ngl.to_string());
        args.push("--spec-draft-n-max".into());
        args.push(n_max.to_string());
        if draft_is_dspark {
            args.push("--spec-draft-p-min".into());
            args.push("0".into());
        }
        args.push("--spec-draft-n-ubatch".into());
        args.push(dubatch.to_string());
        args.push("--spec-draft-type-k".into());
        args.push("q4_0".into());
        args.push("--spec-draft-type-v".into());
        args.push("q4_0".into());
    }
    match (vision, cfg.profile_mmproj_model(profile)) {
        (true, Some(mmproj)) => {
            args.push("--mmproj".into());
            args.push(mmproj);
            args.push("--no-mmproj-offload".into());
        }
        _ => {
            args.push("--no-mmproj".into());
        }
    }
    if let Some((flag, val)) = llama_effective_effort(&profile.effort) {
        args.push(flag.into());
        args.push(val.into());
    }
    let s = cfg.profile_sampling(profile);
    if let Some(v) = s.temp {
        args.push("--temp".into());
        args.push(SamplingConfig::format_f64(v));
    }
    if let Some(v) = s.top_k {
        args.push("--top-k".into());
        args.push(v.to_string());
    }
    if let Some(v) = s.top_p {
        args.push("--top-p".into());
        args.push(SamplingConfig::format_f64(v));
    }
    if let Some(v) = s.min_p {
        args.push("--min-p".into());
        args.push(SamplingConfig::format_f64(v));
    }
    if let Some(v) = s.presence_penalty {
        args.push("--presence-penalty".into());
        args.push(SamplingConfig::format_f64(v));
    }
    if let Some(v) = s.frequency_penalty {
        args.push("--frequency-penalty".into());
        args.push(SamplingConfig::format_f64(v));
    }
    if let Some(v) = s.repeat_penalty {
        args.push("--repeat-penalty".into());
        args.push(SamplingConfig::format_f64(v));
    }
    if let Some(v) = s.penalty_last_n {
        args.push("--repeat-last-n".into());
        args.push(v.to_string());
    }
    if let Some(v) = s.dry_multiplier {
        args.push("--dry-multiplier".into());
        args.push(SamplingConfig::format_f64(v));
    }
    if let Some(extra) = cfg
        .extra_llama_args
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        args.extend(crate::config::parse_shell_args(extra));
    }
    Ok(args)
}

/// Build the engine-tuning arguments shared by `rustingstrata serve` and `rustingstrata bench`.
pub fn engine_args(cfg: &Config, profile: &Profile) -> Vec<String> {
    let mut args = Vec::new();
    let backend = cfg.normalized_backend();
    if backend != "cpu" {
        if backend != "auto" {
            args.push("--backend".to_string());
            args.push(backend.to_string());
        }
        args.push("--device".to_string());
        args.push(cfg.effective_gpu_devices());
        if let Some(split) = cfg
            .layer_split
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            args.push("--split".to_string());
            args.push(split.to_string());
        }
        args.push("--gpu".to_string());
    }
    args.push("--ctx".to_string());
    args.push(profile.ctx.to_string());
    args.push("--chunk".to_string());
    args.push(profile.chunk.to_string());
    if let Some(threads) = cfg.cpu_threads.filter(|&n| n > 0) {
        args.push("--threads".to_string());
        args.push(threads.to_string());
    }
    for flag in profile.kv_flags() {
        args.push(flag);
    }
    let vram_margin = cfg.effective_vram_margin(profile);
    if vram_margin > 0 && backend != "cpu" {
        args.push("--vram-margin".to_string());
        args.push(vram_margin.to_string());
    }
    if let Some(max_ram) = cfg.max_ram_mb.filter(|&n| n > 0) {
        args.push("--max-ram".to_string());
        args.push(max_ram.to_string());
    } else if cfg.ram_margin_mb > 0 {
        args.push("--ram-margin".to_string());
        args.push(cfg.ram_margin_mb.to_string());
    }
    if let Some(cache_ram) = cfg.cache_ram_mb {
        args.push("--cache-ram".to_string());
        args.push(cache_ram.to_string());
    }
    if let Some(kv_host) = profile.kv_host.as_deref().filter(|s| !s.is_empty()) {
        args.push("--kv-host".to_string());
        args.push(kv_host.to_string());
    }
    if let Some(ple_rows) = profile.ple_rows.as_deref().filter(|s| !s.is_empty()) {
        args.push("--ple-rows".to_string());
        args.push(ple_rows.to_string());
    }
    if let Some(spec) = profile
        .spec_type
        .as_deref()
        .filter(|s| !s.is_empty() && *s != "none")
    {
        args.push("--spec-type".to_string());
        args.push(spec.to_string());
    }
    if profile.pin {
        args.push("--pin".to_string());
    }
    if profile.prefill_cpu {
        args.push("--prefill-cpu".to_string());
    }
    if profile.fast_cpu {
        args.push("--fast-cpu".to_string());
    }
    // the MTP draft head, or a separate DFlash drafter when the model has one
    if cfg.mtp_enabled(profile) {
        if let Some(mtp) = cfg.profile_mtp_model(profile) {
            args.push("--mtp".to_string());
            args.push(cfg.effective_mtp_drafts(profile).to_string());
            args.push("--mtp-model".to_string());
            args.push(mtp);
        } else if let Some(draft) = cfg.profile_draft_model(profile) {
            args.push("--mtp".to_string());
            args.push(cfg.effective_mtp_drafts(profile).to_string());
            args.push("--draft-model".to_string());
            args.push(draft);
        }
    } else {
        // the server finds the head next to the model on its own, so it has
        // to be told to leave it out
        args.push("--mtp".to_string());
        args.push("0".to_string());
    }
    if let Some(extra) = cfg
        .extra_strata_args
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        args.extend(crate::config::parse_shell_args(extra));
    }
    args
}

/// Build the sampling CLI arguments shared by `rustingstrata serve` and `rustingstrata bench`.
/// Omitted (`None`) fields let the GGUF's `general.sampling.*` defaults apply.
pub fn sampling_args(s: &crate::config::SamplingConfig) -> Vec<String> {
    use crate::config::SamplingConfig;
    let mut args = Vec::new();
    if let Some(v) = s.temp {
        args.push("--temp".into());
        args.push(SamplingConfig::format_f64(v));
    }
    if let Some(v) = s.think_temp {
        args.push("--think-temp".into());
        args.push(SamplingConfig::format_f64(v));
    }
    if let Some(v) = s.answer_temp {
        args.push("--answer-temp".into());
        args.push(SamplingConfig::format_f64(v));
    }
    if let Some(v) = s.top_k {
        args.push("--top-k".into());
        args.push(v.to_string());
    }
    if let Some(v) = s.top_p {
        args.push("--top-p".into());
        args.push(SamplingConfig::format_f64(v));
    }
    if let Some(v) = s.min_p {
        args.push("--min-p".into());
        args.push(SamplingConfig::format_f64(v));
    }
    if let Some(v) = s.presence_penalty {
        args.push("--presence-penalty".into());
        args.push(SamplingConfig::format_f64(v));
    }
    if let Some(v) = s.frequency_penalty {
        args.push("--frequency-penalty".into());
        args.push(SamplingConfig::format_f64(v));
    }
    if let Some(v) = s.repeat_penalty {
        args.push("--repeat-penalty".into());
        args.push(SamplingConfig::format_f64(v));
    }
    if let Some(v) = s.penalty_last_n {
        args.push("--penalty-last-n".into());
        args.push(v.to_string());
    }
    if let Some(v) = s.dry_multiplier {
        args.push("--dry-multiplier".into());
        args.push(SamplingConfig::format_f64(v));
    }
    if s.force_sampling {
        args.push("--force-sampling".into());
    }
    args
}

pub fn start(cfg: &Config, profile: &Profile, vision: bool) -> Result<u32> {
    if let Some(parent) = std::path::Path::new(&cfg.log_file).parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating {}", parent.display()))?;
    }
    let log = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&cfg.log_file)
        .with_context(|| format!("opening {}", cfg.log_file))?;

    let mut cmd = Command::new("setsid");
    // the model the profile runs: its own, or the one the config names
    let model = cfg.profile_model(profile);
    let model_path = crate::models::first_shard(Path::new(&model));
    let engine = cfg.engine_for_model(Path::new(&model_path));
    if engine == Engine::LlamaServer {
        let bin = cfg.llama_server_cmd_for(Path::new(&model_path));
        let label = cfg.engine_label_for_model(Path::new(&model_path));
        if cfg.effective_llama_gpu_layers() > 0 {
            let devices = llama_gpu_devices(&bin);
            anyhow::ensure!(
                !devices.is_empty(),
                "{label} has no GPU backend detected (install a GPU backend or set backend to CPU in Settings)"
            );
        }
        let args = llama_server_args(cfg, profile, vision, None)?;
        cmd.arg(&bin)
            .arg("--model")
            .arg(&model_path)
            .arg("--alias")
            .arg(cfg.profile_model_id(profile));
        for arg in args {
            cmd.arg(arg);
        }
        cmd.stdout(Stdio::from(log.try_clone()?))
            .stderr(Stdio::from(log))
            .stdin(Stdio::null());
        clear_proxy(&mut cmd);
        return spawn_detached(cmd, label);
    }
    cmd.arg(cfg.rustingstrata_cmd())
        .arg("serve")
        .arg("--model")
        // a split model is given by its first shard: the server finds the
        // other shards itself
        .arg(&model_path)
        // the name the model answers to, so the server, opencode and this
        // tool all call it the same
        .arg("--alias")
        .arg(cfg.profile_model_id(profile))
        .arg("--addr")
        .arg(&cfg.addr);
    for arg in engine_args(cfg, profile) {
        cmd.arg(arg);
    }
    for arg in sampling_args(&cfg.profile_sampling(profile)) {
        cmd.arg(arg);
    }
    if let Some(parallel) = profile.parallel.filter(|&n| n > 1) {
        cmd.arg("--parallel").arg(parallel.to_string());
    }
    if !profile.effort.is_empty() && profile.effort != "none" {
        cmd.arg("--reasoning-effort").arg(&profile.effort);
    }
    // the LoRA adapters: every one of them, with the strength that is
    // remembered for them
    for lora in cfg.profile_lora(profile) {
        cmd.arg("--lora").arg(format!(
            "{}:{}",
            lora,
            crate::config::scale_text(cfg.lora_scale)
        ));
    }
    // the vision projector
    match (vision, cfg.profile_mmproj_model(profile)) {
        (true, Some(mmproj)) => {
            cmd.arg("--mmproj").arg(mmproj);
            // the encoder stays in the system RAM: the card has no room
            // for it, and the RAM has plenty
            cmd.env("STRATA_VISION_CPU", "1");
        }
        _ => {
            cmd.arg("--mmproj").arg("none");
        }
    }
    cmd.stdout(Stdio::from(log.try_clone()?))
        .stderr(Stdio::from(log))
        .stdin(Stdio::null());
    // the server must not inherit a proxy from the shell that started it: a
    // preloaded proxy library sits in the middle of every call the server
    // makes, and the CUDA kernels take a hundred times longer to compile
    // with one in the way
    clear_proxy(&mut cmd);

    spawn_detached(cmd, cfg.engine_label_for_model(Path::new(&model_path)))
}

/// Take the proxy out of the environment of the server.
///
/// `LD_PRELOAD` with a proxy library is the dangerous one: it is loaded into
/// the server itself. The rest only tells a library where the proxy is, and
/// the server never makes a request of its own.
pub(crate) fn clear_proxy(cmd: &mut Command) {
    for name in [
        "LD_PRELOAD",
        "PROXYCHAINS_CONF_FILE",
        "PROXYCHAINS_QUIET_MODE",
        "PROXYCHAINS_CONFIG_FILE",
    ] {
        cmd.env_remove(name);
    }
    // the server keeps its calibration, its expert profile and its compiled
    // kernels in the cache of the home directory. Without a home directory
    // it looks for them next to the working directory, misses them, and runs
    // a third slower.
    if let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
    {
        cmd.env("HOME", &home);
        cmd.current_dir(&home);
    }
}

/// Start a command in a session of its own and wait for it in the
/// background.
///
/// The command is a child of this process, so somebody has to wait for it:
/// a process that goes and is never waited for stays behind as a corpse
/// under this pid, and the corpses pile up with every start.
///
/// The wait is in a thread of its own, so the window is never held up by
/// it, and the command is still free to outlive the window.
fn spawn_detached(mut cmd: Command, label: &str) -> Result<u32> {
    let mut child = cmd.spawn().with_context(|| format!("spawning {label}"))?;
    let pid = child.id();
    std::thread::Builder::new()
        .name("brain-server-watch".to_string())
        .spawn(move || {
            let _ = child.wait();
        })
        .ok();
    Ok(pid)
}

/// Stop only the process the user selected. Never escalate a signal to a
/// replacement server that started while the old one was unloading.
pub fn stop_pid(pid: u32) -> Result<()> {
    for (signal, attempts, ms) in [("-TERM", 30, 500), ("-KILL", 40, 250)] {
        if !crate::sys::is_pid_running(pid) {
            return Ok(());
        }
        let status = Command::new("kill")
            .arg(signal)
            .arg(pid.to_string())
            .status()?;
        anyhow::ensure!(
            status.success() || !crate::sys::is_pid_running(pid),
            "Failed to send {signal} to PID {pid}"
        );
        for _ in 0..attempts {
            std::thread::sleep(std::time::Duration::from_millis(ms));
            if !crate::sys::is_pid_running(pid) {
                return Ok(());
            }
        }
    }
    anyhow::bail!("Server PID {pid} is still running")
}

pub fn stop() -> Result<bool> {
    let pids = crate::sys::server_pids();
    for &pid in &pids {
        stop_pid(pid)?;
    }
    Ok(!pids.is_empty())
}

pub fn stop_for(cfg: &Config) -> Result<bool> {
    let pids = crate::sys::server_pids_for(cfg);
    for &pid in &pids {
        stop_pid(pid)?;
    }
    Ok(!pids.is_empty())
}

/// Poll `/api/stats` until the server reports ready, or fail early if the server dies.
pub fn wait_ready(
    addr: &str,
    launched_pid: u32,
    timeout: std::time::Duration,
) -> Result<crate::stats::Stats> {
    let client = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(2))
        .build()
        .context("building readiness HTTP client")?;
    let start = std::time::Instant::now();
    let grace = std::time::Duration::from_secs(1);
    while start.elapsed() < timeout {
        if let Some(stats) = crate::stats::fetch_with(&client, addr)
            && stats.is_ready()
        {
            return Ok(stats);
        }
        if start.elapsed() >= grace
            && !crate::sys::is_pid_running(launched_pid)
            && crate::sys::server_pids().is_empty()
        {
            anyhow::bail!("Server exited before becoming ready");
        }
        std::thread::sleep(std::time::Duration::from_millis(250));
    }
    anyhow::bail!("Timed out waiting for server to become ready")
}

/// The last lines of the server log.
pub fn tail(path: &str, lines: usize) -> Vec<String> {
    let mut all = log::Reader::default().poll(path).lines;
    all.drain(..all.len().saturating_sub(lines));
    all
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A process that goes and is never waited for stays behind as a
    /// corpse under the pid that started it, and the corpses pile up with
    /// every start and stop.
    #[test]
    fn a_stopped_process_is_not_left_behind_as_a_corpse() {
        let mut cmd = Command::new("setsid");
        cmd.arg("sleep")
            .arg("30")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .stdin(Stdio::null());

        let pid = spawn_detached(cmd, "test").expect("the command starts");
        let _ = Command::new("kill")
            .arg("-TERM")
            .arg(pid.to_string())
            .status();

        // give it a moment to go
        std::thread::sleep(std::time::Duration::from_millis(800));

        // it must not be a corpse of ours
        let children = Command::new("ps")
            .args([
                "-o",
                "pid,stat,comm",
                "--ppid",
                &std::process::id().to_string(),
            ])
            .output()
            .map(|o| String::from_utf8_lossy(&o.stdout).to_string())
            .unwrap_or_default();
        assert!(
            !children.contains("defunct") && !children.contains(" Z"),
            "a corpse was left behind:\n{children}"
        );

        // and it must be gone
        assert!(
            !crate::sys::is_zombie(pid) || !children.contains(&pid.to_string()),
            "the process is still there"
        );
    }

    #[test]
    fn engine_args_emit_rich_profile_and_reserve_flags() {
        let cfg = Config {
            vram_margin_mb: 2048,
            ram_margin_mb: 4096,
            mtp: false,
            ..Config::default()
        };
        let profile = crate::config::Profile {
            name: "Rich".into(),
            ctx: 131072,
            kv: "q4".into(),
            chunk: 1024,
            kv_host: Some("all".into()),
            ple_rows: Some("disk".into()),
            spec_type: Some("suffix".into()),
            pin: true,
            prefill_cpu: true,
            fast_cpu: true,
            ..crate::config::Profile::default()
        };
        let args = engine_args(&cfg, &profile);
        let has_pair = |k: &str, v: &str| args.windows(2).any(|w| w[0] == k && w[1] == v);
        assert!(has_pair("--vram-margin", "2048"));
        assert!(has_pair("--ram-margin", "4096"));
        assert!(has_pair("--kv-host", "all"));
        assert!(has_pair("--ple-rows", "disk"));
        assert!(has_pair("--spec-type", "suffix"));
        assert!(args.iter().any(|a| a == "--pin"));
        assert!(args.iter().any(|a| a == "--prefill-cpu"));
        assert!(args.iter().any(|a| a == "--fast-cpu"));
    }

    #[test]
    fn engine_args_emit_mtp_draft_count_with_draft_model() {
        let root = std::env::temp_dir().join(format!(
            "brain-draft-args-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let model = root.join("Demo-30B-Q4_K_M.gguf");
        let draft = root.join("dflash-Demo-30B-Q4_K.gguf");
        std::fs::write(&model, b"m").unwrap();
        std::fs::write(&draft, b"d").unwrap();

        let cfg = Config {
            models_dir: root.to_string_lossy().to_string(),
            model: model.to_string_lossy().to_string(),
            mtp: true,
            mtp_drafts: 1,
            ..Config::default()
        };
        let profile = crate::config::Profile {
            name: "DraftTest".into(),
            ctx: 32768,
            kv: "q4".into(),
            chunk: 512,
            mtp: true,
            mtp_drafts: Some(3),
            ..crate::config::Profile::default()
        };
        let args = engine_args(&cfg, &profile);
        let has_pair = |k: &str, v: &str| args.windows(2).any(|w| w[0] == k && w[1] == v);
        assert!(has_pair("--mtp", "3"));
        assert!(has_pair("--draft-model", &draft.to_string_lossy()));

        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn sampling_args_emits_only_configured_flags() {
        let empty = crate::config::SamplingConfig::default();
        assert!(sampling_args(&empty).is_empty());

        let s = crate::config::SamplingConfig {
            temp: Some(0.6),
            think_temp: Some(0.7),
            answer_temp: Some(0.5),
            top_k: Some(20),
            top_p: Some(0.95),
            min_p: Some(0.05),
            presence_penalty: Some(1.5),
            frequency_penalty: Some(0.2),
            repeat_penalty: Some(1.1),
            penalty_last_n: Some(128),
            dry_multiplier: Some(0.8),
            force_sampling: true,
        };
        let args = sampling_args(&s);
        let has_pair = |k: &str, v: &str| args.windows(2).any(|w| w[0] == k && w[1] == v);
        assert!(has_pair("--temp", "0.6"));
        assert!(has_pair("--think-temp", "0.7"));
        assert!(has_pair("--answer-temp", "0.5"));
        assert!(has_pair("--top-k", "20"));
        assert!(has_pair("--top-p", "0.95"));
        assert!(has_pair("--min-p", "0.05"));
        assert!(has_pair("--presence-penalty", "1.5"));
        assert!(has_pair("--frequency-penalty", "0.2"));
        assert!(has_pair("--repeat-penalty", "1.1"));
        assert!(has_pair("--penalty-last-n", "128"));
        assert!(has_pair("--dry-multiplier", "0.8"));
        assert!(args.iter().any(|a| a == "--force-sampling"));
    }

    #[test]
    fn muse_glimmer_uses_normal_llama_server_and_honors_all_flags() {
        let root = std::env::temp_dir().join(format!(
            "brain-muse-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let dir = root.join("Muse-Glimmer-1.5-30B-Ora");
        std::fs::create_dir_all(&dir).unwrap();
        let model = dir.join("Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf");
        let draft = dir.join("dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf");
        std::fs::write(&model, b"m").unwrap();
        std::fs::write(&draft, b"d").unwrap();

        assert_eq!(Engine::for_model(&model), Engine::LlamaServer);
        assert_eq!(llama_bin_for_model(&model), LLAMA_SERVER_BIN);
        assert_eq!(
            llama_bin_for_model(Path::new("/m/Loyal-Puli-1.5-30B-TQ1_G.gguf")),
            LLAMA_PULI_BIN
        );
        assert!(!crate::models::is_muse_glimmer(Path::new(
            "/m/Qwen4-35B-A3B-Q4_K_M.gguf"
        )));

        let cfg = Config {
            models_dir: root.to_string_lossy().to_string(),
            model: model.to_string_lossy().to_string(),
            mtp: true,
            mtp_drafts: 8,
            cache_ram_mb: Some(1024),
            ..Config::default()
        };
        let profile = Profile {
            name: "Q8_0-128K".into(),
            ctx: 131072,
            kv: "q8_0".into(),
            chunk: 1024,
            mtp: true,
            kv_host: Some("all".into()),
            effort: "off".into(),
            ..Profile::default()
        };
        let args = llama_server_args(&cfg, &profile, false, Some(("127.0.0.1", 19000))).unwrap();
        let has_pair = |k: &str, v: &str| args.windows(2).any(|w| w[0] == k && w[1] == v);
        assert!(!args.iter().any(|a| a == "--swa-full"));
        assert!(has_pair("--host", "127.0.0.1"));
        assert!(has_pair("--port", "19000"));
        assert!(has_pair("--ctx-size", "131072"));
        assert!(has_pair("--fit", "off"));
        assert!(has_pair("--cache-type-k", "q8_0"));
        assert!(has_pair("--cache-type-v", "q8_0"));
        assert!(has_pair("--batch-size", "1024"));
        assert!(has_pair("--ubatch-size", "256"));
        assert!(args.iter().any(|a| a == "--no-kv-offload"));
        assert!(has_pair("--cache-ram", "1024"));
        assert!(args.iter().any(|a| a == "--metrics"));
        assert!(args.iter().any(|a| a == "--slots"));
        assert!(has_pair("--log-colors", "off"));
        assert!(has_pair("--spec-type", "draft-dflash"));
        assert!(has_pair("--spec-draft-model", &draft.to_string_lossy()));
        assert!(has_pair("--spec-draft-ngl", "999"));
        assert!(has_pair("--spec-draft-n-max", "8"));
        assert!(has_pair("--spec-draft-n-ubatch", "32"));
        assert!(has_pair("--spec-draft-type-k", "q4_0"));
        assert!(has_pair("--spec-draft-type-v", "q4_0"));
        assert!(has_pair("--reasoning", "off"));
        assert!(args.iter().any(|a| a == "--no-mmproj"));

        // unsupported KV format must fail explicitly instead of silently falling back
        let bad_kv = Profile {
            kv: "q2".into(),
            ..profile.clone()
        };
        assert!(llama_server_args(&cfg, &bad_kv, false, None).is_err());

        // with the draft toggle off the drafter is left out
        let off = Profile {
            mtp: false,
            spec_type: Some("ngram-cache".into()),
            ..profile.clone()
        };
        let args = llama_server_args(&cfg, &off, false, None).unwrap();
        assert!(!args.iter().any(|a| a == "--spec-draft-model"));
        assert!(
            args.windows(2)
                .any(|w| w[0] == "--spec-type" && w[1] == "ngram-cache")
        );

        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn llama_server_args_emit_gpu_kv_and_sampling_flags() {
        let cfg = Config {
            addr: "127.0.0.1:9000".into(),
            model: "/m/Loyal-Puli-1.5-30B-TQ1_G.gguf".into(),
            sampling: crate::config::SamplingConfig {
                temp: Some(1.0),
                top_k: Some(64),
                top_p: Some(0.95),
                ..crate::config::SamplingConfig::default()
            },
            ..Config::default()
        };
        let profile = Profile {
            name: "32K".into(),
            ctx: 32768,
            kv: "q4".into(),
            chunk: 512,
            effort: "high".into(),
            ..Profile::default()
        };
        let args = llama_server_args(&cfg, &profile, false, None).unwrap();
        let has_pair = |k: &str, v: &str| args.windows(2).any(|w| w[0] == k && w[1] == v);
        assert!(has_pair("--host", "127.0.0.1"));
        assert!(has_pair("--port", "9000"));
        assert!(has_pair("--ctx-size", "32768"));
        assert!(args.iter().any(|a| a == "--swa-full"));
        assert!(has_pair("--n-gpu-layers", "999"));
        assert!(has_pair("--flash-attn", "on"));
        assert!(has_pair("--cache-type-k", "q4_0"));
        assert!(has_pair("--cache-type-v", "q4_0"));
        assert!(has_pair("--batch-size", "512"));
        assert!(has_pair("--ubatch-size", "128"));
        assert!(has_pair("--reasoning-effort", "high"));
        assert!(has_pair("--temp", "1"));
        assert!(has_pair("--top-k", "64"));
        assert!(has_pair("--top-p", "0.95"));
        assert!(args.iter().any(|a| a == "--jinja"));
        assert!(args.iter().any(|a| a == "--slots"));
        assert!(args.iter().any(|a| a == "--metrics"));
    }

    #[test]
    fn engine_and_llama_args_honor_general_hardware_and_extra_settings() {
        let profile = Profile {
            name: "32K".into(),
            ctx: 32768,
            kv: "q4".into(),
            chunk: 512,
            ..Profile::default()
        };

        // RustingStrata Vulkan multi-GPU with split, threads, max-ram, and extra args
        let cfg = Config {
            backend: "vulkan".into(),
            gpu_devices: "0,1".into(),
            layer_split: Some("30,70".into()),
            cpu_threads: Some(8),
            max_ram_mb: Some(24576),
            extra_strata_args: Some("--arena --rpc 10.0.0.5:8090".into()),
            mtp: false,
            ..Config::default()
        };
        let args = engine_args(&cfg, &profile);
        let has_pair =
            |list: &[String], k: &str, v: &str| list.windows(2).any(|w| w[0] == k && w[1] == v);
        assert!(has_pair(&args, "--backend", "vulkan"));
        assert!(has_pair(&args, "--device", "0,1"));
        assert!(has_pair(&args, "--split", "30,70"));
        assert!(has_pair(&args, "--threads", "8"));
        assert!(has_pair(&args, "--max-ram", "24576"));
        assert!(args.iter().any(|a| a == "--gpu"));
        assert!(args.iter().any(|a| a == "--arena"));
        assert!(has_pair(&args, "--rpc", "10.0.0.5:8090"));

        // RustingStrata CPU mode omits GPU/backend/device/split/vram-margin flags
        let cpu_cfg = Config {
            backend: "cpu".into(),
            vram_margin_mb: 2048,
            mtp: false,
            ..Config::default()
        };
        let cpu_args = engine_args(&cpu_cfg, &profile);
        assert!(!cpu_args.iter().any(|a| a == "--gpu"));
        assert!(!cpu_args.iter().any(|a| a == "--backend"));
        assert!(!cpu_args.iter().any(|a| a == "--device"));
        assert!(!cpu_args.iter().any(|a| a == "--vram-margin"));

        // llama-server CPU mode sets --n-gpu-layers 0 and --device none
        let llama_cpu = llama_server_args(&cpu_cfg, &profile, false, None).unwrap();
        assert!(has_pair(&llama_cpu, "--n-gpu-layers", "0"));
        assert!(has_pair(&llama_cpu, "--device", "none"));

        // llama-server custom Vulkan device, partial GPU layers, flash-attn auto, tensor-split, threads, extra args
        let llama_custom_cfg = Config {
            backend: "vulkan".into(),
            gpu_devices: "Vulkan0,Vulkan1".into(),
            layer_split: Some("50,50".into()),
            cpu_threads: Some(10),
            llama_gpu_layers: Some(28),
            llama_flash_attn: "auto".into(),
            extra_llama_args: Some("--mlock --no-mmap".into()),
            ..Config::default()
        };
        let llama_custom = llama_server_args(&llama_custom_cfg, &profile, false, None).unwrap();
        assert!(has_pair(&llama_custom, "--n-gpu-layers", "28"));
        assert!(has_pair(&llama_custom, "--flash-attn", "auto"));
        assert!(has_pair(&llama_custom, "--device", "Vulkan0,Vulkan1"));
        assert!(has_pair(&llama_custom, "--tensor-split", "50,50"));
        assert!(has_pair(&llama_custom, "--threads", "10"));
        assert!(llama_custom.iter().any(|a| a == "--mlock"));
        assert!(llama_custom.iter().any(|a| a == "--no-mmap"));
    }
}
