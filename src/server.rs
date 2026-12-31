//! Starting and stopping the RustingStrata server.

pub mod log;

use crate::config::{Config, Profile};
use anyhow::{Context, Result};
use std::fs::OpenOptions;
use std::path::Path;
use std::process::{Command, Stdio};

pub const LLAMA_SERVER_BIN: &str = "llama-puli";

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

    pub fn label(self) -> &'static str {
        match self {
            Self::RustingStrata => "rustingstrata",
            Self::LlamaServer => "llama-puli",
        }
    }
}

pub fn llama_server_cmd() -> String {
    if let Ok(home) = std::env::var("HOME") {
        let local = Path::new(&home).join(".local/bin").join(LLAMA_SERVER_BIN);
        if local.is_file() {
            return local.to_string_lossy().to_string();
        }
    }
    LLAMA_SERVER_BIN.to_string()
}

pub fn map_llama_kv(kv: &str) -> &'static str {
    match kv.to_ascii_lowercase().as_str() {
        "f16" | "bf16" => "f16",
        "q8" | "q8_0" => "q8_0",
        _ => "q4_0",
    }
}

pub fn split_addr(addr: &str) -> (&str, &str) {
    match addr.rsplit_once(':') {
        Some((host, port)) if !host.is_empty() && !port.is_empty() => (host, port),
        _ => ("127.0.0.1", "8080"),
    }
}

/// Cap `llama-puli` context on 12 GB GPUs so full-size SWA KV cache (`--swa-full`)
/// stays resident in VRAM alongside the repacked TQ2_G weights and desktop apps.
pub fn llama_effective_ctx(ctx: u32) -> u32 {
    ctx.min(65536)
}

/// Rough VRAM (MiB) the model, the DFlash drafter and the K/V cache need on
/// the llama engine: the weights, the drafter, a fixed sliding-window cache
/// plus a per-token part for the global attention layers, and the runtime
/// buffers. Measured on a 12 GiB RTX 3060 with the 2.5bpw model and the
/// INT4 Q4_K drafter at 64K q4_0 KV: ~10.3 GiB on the card, ~10.4 GiB by
/// this estimate (free VRAM was ~10.6 GiB before launch).
fn muse_draft_vram_mb(cfg: &Config, profile: &Profile, draft: &Path) -> u64 {
    let model = cfg.profile_model(profile);
    let model_mb = crate::models::model_size(Path::new(&model)) / (1024 * 1024);
    let draft_mb = std::fs::metadata(draft).map(|m| m.len()).unwrap_or(0) / (1024 * 1024);
    let ctx = llama_effective_ctx(profile.ctx) as u64;
    let kv_mb = 128
        + match profile.kv.to_ascii_lowercase().as_str() {
            "q8" | "q8_0" => ctx * 7 / 1024,
            "q4" | "q4_0" | "q2" => ctx * 4 / 1024,
            _ => ctx * 13 / 1024,
        };
    // keep 128 MiB spare so the first decode does not OOM on the CUDA graph
    model_mb + draft_mb + kv_mb + 128
}

/// True when the free VRAM can hold the model, the DFlash drafter and the
/// K/V cache together. On a 12 GiB card this fits with q4_0 KV at 64K; f16 KV
/// needs more room than the desktop session leaves free.
pub fn draft_fits(cfg: &Config, profile: &Profile, free_vram_mb: u64) -> bool {
    let Some(draft) = cfg.profile_draft_model(profile) else {
        return false;
    };
    muse_draft_vram_mb(cfg, profile, Path::new(&draft)) <= free_vram_mb
}

/// Build the CLI arguments for `llama-puli` (CUDA llama.cpp backend).
///
/// Loyal Puli's `TQ1_G` needs `--swa-full` and keeps the full SWA cache in
/// VRAM. Muse-Glimmer runs with the standard sliding-window cache and, when
/// the draft toggle is on, its `dflash-*` drafter is on disk and the free
/// VRAM holds it, speculative decoding through the DFlash2 drafter.
pub fn llama_server_args(
    cfg: &Config,
    profile: &Profile,
    free_vram_mb: Option<u64>,
) -> Vec<String> {
    use crate::config::SamplingConfig;
    let (host, port) = split_addr(&cfg.addr);
    let model_path = cfg.profile_model(profile);
    let muse = crate::models::is_muse_glimmer(Path::new(&model_path));
    let (k_src, v_src) = match (&profile.k, &profile.v) {
        (Some(k), Some(v)) => (k.as_str(), v.as_str()),
        _ => (profile.kv.as_str(), profile.kv.as_str()),
    };
    let draft = if muse && cfg.mtp_enabled(profile) {
        cfg.profile_draft_model(profile)
            .filter(|_| free_vram_mb.is_none_or(|free| draft_fits(cfg, profile, free)))
    } else {
        None
    };
    // the drafter leaves little VRAM for CUDA graphs on a 12 GiB card, so
    // keep the batch buffers small when it runs
    let batch = if draft.is_some() {
        profile.chunk.clamp(128, 512)
    } else {
        profile.chunk.clamp(128, 2048)
    };
    let ubatch = if draft.is_some() {
        profile.chunk.clamp(128, 128)
    } else {
        profile.chunk.clamp(128, 256)
    };
    let mut args = vec![
        "--host".into(),
        host.into(),
        "--port".into(),
        port.into(),
        "--ctx-size".into(),
        llama_effective_ctx(profile.ctx).to_string(),
        "--n-gpu-layers".into(),
        "999".into(),
        "--flash-attn".into(),
        "on".into(),
        "--cache-type-k".into(),
        map_llama_kv(k_src).into(),
        "--cache-type-v".into(),
        map_llama_kv(v_src).into(),
        "--batch-size".into(),
        batch.to_string(),
        "--ubatch-size".into(),
        ubatch.to_string(),
        "--jinja".into(),
        "--slots".into(),
        "--parallel".into(),
        profile.parallel.unwrap_or(1).max(1).to_string(),
    ];
    if !muse {
        args.push("--swa-full".into());
    }
    if let Some(draft) = draft {
        args.push("--spec-type".into());
        args.push("draft-dflash".into());
        args.push("--spec-draft-model".into());
        args.push(draft);
        args.push("--spec-draft-ngl".into());
        args.push("999".into());
        args.push("--spec-draft-n-max".into());
        args.push("4".into());
        // a small draft batch and q4_0 draft K/V keep the first decode from
        // OOMing on the CUDA graph alongside the 8.3 GiB target model
        args.push("--spec-draft-n-ubatch".into());
        args.push("64".into());
        args.push("--spec-draft-type-k".into());
        args.push("q4_0".into());
        args.push("--spec-draft-type-v".into());
        args.push("q4_0".into());
    }
    if matches!(profile.effort.as_str(), "low" | "medium" | "high" | "xhigh") {
        args.push("--reasoning-effort".into());
        args.push(profile.effort.clone());
    }
    let s = &cfg.sampling;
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
    args
}

/// Start the server in its own session so it survives the window closing and
/// does not get the terminal's Ctrl-C. Its output goes to the log file.
///
/// `vision` loads the projector, so the server can read a picture. The
/// encoder is kept on the CPU: the card has no room for it, and the
/// system RAM has plenty. The flag is always given, because the server
/// would otherwise pick up a projector file next to the model on its own
/// and take the VRAM it needs for the context.
/// Build the engine-tuning arguments shared by `rustingstrata serve` and `rustingstrata bench`.
pub fn engine_args(cfg: &Config, profile: &Profile) -> Vec<String> {
    let mut args = vec![
        "--backend".to_string(),
        "cuda".to_string(),
        "--device".to_string(),
        "0".to_string(),
        "--gpu".to_string(),
        "--ctx".to_string(),
        profile.ctx.to_string(),
        "--chunk".to_string(),
        profile.chunk.to_string(),
    ];
    for flag in profile.kv_flags() {
        args.push(flag);
    }
    let vram_margin = cfg.effective_vram_margin(profile);
    if vram_margin > 0 {
        args.push("--vram-margin".to_string());
        args.push(vram_margin.to_string());
    }
    if cfg.ram_margin_mb > 0 {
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
            args.push("--draft-model".to_string());
            args.push(draft);
        }
    } else {
        // the server finds the head next to the model on its own, so it has
        // to be told to leave it out
        args.push("--mtp".to_string());
        args.push("0".to_string());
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
    let engine = Engine::for_model(Path::new(&model_path));
    if engine == Engine::LlamaServer {
        cmd.arg(llama_server_cmd())
            .arg("--model")
            .arg(&model_path)
            .arg("--alias")
            .arg(cfg.profile_model_id(profile));
        let free_vram_mb = crate::sys::SysInfo::probe(cfg).vram_free();
        for arg in llama_server_args(cfg, profile, Some(free_vram_mb)) {
            cmd.arg(arg);
        }
        if vision && let Some(mmproj) = cfg.profile_mmproj_model(profile) {
            cmd.arg("--mmproj").arg(mmproj);
        }
        cmd.stdout(Stdio::from(log.try_clone()?))
            .stderr(Stdio::from(log))
            .stdin(Stdio::null());
        clear_proxy(&mut cmd);
        return spawn_detached(cmd, engine.label());
    }
    cmd.arg("rustingstrata")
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
    for arg in sampling_args(&cfg.sampling) {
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

    spawn_detached(cmd, engine.label())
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
        if !crate::sys::server_pids().contains(&pid) {
            return Ok(());
        }
        let status = Command::new("kill")
            .arg(signal)
            .arg(pid.to_string())
            .status()?;
        anyhow::ensure!(
            status.success() || !crate::sys::server_pids().contains(&pid),
            "Failed to send {signal} to PID {pid}"
        );
        for _ in 0..attempts {
            std::thread::sleep(std::time::Duration::from_millis(ms));
            if !crate::sys::server_pids().contains(&pid) {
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
    fn muse_glimmer_uses_llama_engine_and_dflash_drafter() {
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
        assert!(!crate::models::is_muse_glimmer(Path::new(
            "/m/Qwen4-35B-A3B-Q4_K_M.gguf"
        )));

        let cfg = Config {
            models_dir: root.to_string_lossy().to_string(),
            model: model.to_string_lossy().to_string(),
            mtp: true,
            ..Config::default()
        };
        let profile = Profile {
            name: "Q8-64K".into(),
            ctx: 131072,
            kv: "q8".into(),
            chunk: 1024,
            mtp: true,
            ..Profile::default()
        };
        let args = llama_server_args(&cfg, &profile, None);
        let has_pair = |k: &str, v: &str| args.windows(2).any(|w| w[0] == k && w[1] == v);
        assert!(!args.iter().any(|a| a == "--swa-full"));
        assert!(has_pair("--ctx-size", "65536"));
        assert!(has_pair("--spec-type", "draft-dflash"));
        assert!(has_pair("--spec-draft-model", &draft.to_string_lossy()));
        assert!(has_pair("--spec-draft-ngl", "999"));
        assert!(has_pair("--spec-draft-n-max", "4"));
        assert!(has_pair("--spec-draft-n-ubatch", "64"));
        assert!(has_pair("--spec-draft-type-k", "q4_0"));
        assert!(has_pair("--spec-draft-type-v", "q4_0"));
        assert!(has_pair("--batch-size", "512"));
        assert!(has_pair("--ubatch-size", "128"));
        // the drafter needs the model + drafter + K/V + runtime buffers
        assert!(draft_fits(&cfg, &profile, 20_000));
        let tight = llama_server_args(&cfg, &profile, Some(500));
        assert!(!tight.iter().any(|a| a == "--spec-draft-model"));

        // realistic sizes: q4_0 at 64K fits the 12 GiB card's free VRAM,
        // q8_0 and f16 do not
        std::fs::OpenOptions::new()
            .write(true)
            .open(&model)
            .unwrap()
            .set_len(8_878_616_000)
            .unwrap();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&draft)
            .unwrap()
            .set_len(1_883_980_192)
            .unwrap();
        let q4 = Profile {
            kv: "q4".into(),
            ..profile.clone()
        };
        assert!(draft_fits(&cfg, &q4, 10_897));
        assert!(!draft_fits(&cfg, &profile, 10_897));
        let f16 = Profile {
            kv: "f16".into(),
            ..profile.clone()
        };
        assert!(!draft_fits(&cfg, &f16, 10_897));

        // with the draft toggle off the drafter is left out
        let off = Profile {
            mtp: false,
            ..profile.clone()
        };
        let args = llama_server_args(&cfg, &off, None);
        assert!(!args.iter().any(|a| a == "--spec-draft-model"));

        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn llama_server_args_emit_gpu_kv_and_sampling_flags() {
        let cfg = Config {
            addr: "127.0.0.1:9000".into(),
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
            chunk: 1024,
            effort: "high".into(),
            ..Profile::default()
        };
        let args = llama_server_args(&cfg, &profile, None);
        let has_pair = |k: &str, v: &str| args.windows(2).any(|w| w[0] == k && w[1] == v);
        assert!(has_pair("--host", "127.0.0.1"));
        assert!(has_pair("--port", "9000"));
        assert!(has_pair("--ctx-size", "32768"));
        assert!(args.iter().any(|a| a == "--swa-full"));
        assert!(has_pair("--n-gpu-layers", "999"));
        assert!(has_pair("--flash-attn", "on"));
        assert!(has_pair("--cache-type-k", "q4_0"));
        assert!(has_pair("--cache-type-v", "q4_0"));
        assert!(has_pair("--batch-size", "1024"));
        assert!(has_pair("--ubatch-size", "256"));
        assert_eq!(llama_effective_ctx(131072), 65536);
        assert!(has_pair("--reasoning-effort", "high"));
        assert!(has_pair("--temp", "1"));
        assert!(has_pair("--top-k", "64"));
        assert!(has_pair("--top-p", "0.95"));
        assert!(args.iter().any(|a| a == "--jinja"));
        assert!(args.iter().any(|a| a == "--slots"));
    }
}
