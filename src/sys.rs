//! Probes for what the machine is doing right now.

use crate::config::Config;
use std::process::Command;

#[derive(Debug, Clone)]
pub struct ServerInfo {
    pub pid: u32,
    pub engine: crate::server::Engine,
    pub binary: String,
    pub ctx: Option<u32>,
    pub kv: Option<String>,
    pub chunk: Option<u32>,
    pub ubatch: Option<u32>,
    pub profile: Option<String>,
    /// the server has a vision projector loaded
    pub vision: bool,
    /// the model file the server was given
    pub model: Option<String>,
    /// the adapters the server was given
    pub lora: Vec<String>,
    /// the server uses the MTP draft head (or a DFlash drafter)
    pub mtp: bool,
    /// the DFlash/DFlash2 drafter the llama engine was given
    draft_model: Option<String>,
    effort: String,
    lora_scales: Vec<String>,
    drafts: u32,
    vram_margin_mb: u64,
    cache_ram_mb: Option<u64>,
    kv_host: Option<String>,
    ple_rows: Option<String>,
    parallel: u32,
    spec_type: Option<String>,
    pin: bool,
    prefill_cpu: bool,
    fast_cpu: bool,
    sampling: crate::config::SamplingConfig,
}

impl ServerInfo {
    /// Compare launch settings, including changes made on the Models and Tune pages.
    pub fn matches(&self, cfg: &Config, p: &crate::config::Profile, vision: bool) -> bool {
        let model = cfg.profile_model(p);
        let path = crate::models::first_shard(std::path::Path::new(&model));
        let want_engine = cfg.engine_for_model(std::path::Path::new(&path));
        if self.engine != want_engine {
            return false;
        }
        let want_parallel = p.parallel.unwrap_or(1).max(1);
        if want_engine == crate::server::Engine::LlamaServer {
            let want_bin = cfg.llama_bin_for_model(std::path::Path::new(&path));
            if self.binary != want_bin {
                return false;
            }
            let (k_src, v_src) = match (&p.k, &p.v) {
                (Some(k), Some(v)) => (k.as_str(), v.as_str()),
                _ => (p.kv.as_str(), p.kv.as_str()),
            };
            let (Some(k_mapped), Some(v_mapped)) = (
                crate::server::map_llama_kv(k_src),
                crate::server::map_llama_kv(v_src),
            ) else {
                return false;
            };
            let want_kv = if k_mapped.eq_ignore_ascii_case(v_mapped) {
                k_mapped.to_string()
            } else {
                format!("{k_mapped}-{v_mapped}")
            };
            let want_effort = match crate::server::llama_effective_effort(&p.effort) {
                Some(("--reasoning", "off")) => "off",
                Some((_, val)) => val,
                None => "",
            };
            let want_samp = crate::config::SamplingConfig {
                think_temp: None,
                answer_temp: None,
                force_sampling: false,
                ..cfg.profile_sampling(p)
            };
            let want_draft = if cfg.mtp_enabled(p) {
                cfg.profile_draft_model(p)
            } else {
                None
            };
            let want_drafts = if want_draft.is_some() {
                cfg.effective_mtp_drafts(p)
            } else {
                0
            };
            let want_vision = vision && cfg.profile_mmproj_model(p).is_some();
            let (want_batch, want_ubatch) = crate::server::llama_batch_sizes(p);
            let want_kv_host = crate::server::is_llama_kv_host(p.kv_host.as_deref());
            let want_lookup = p
                .spec_type
                .as_deref()
                .map(str::trim)
                .filter(|s| crate::server::is_llama_spec_type(s))
                .map(|s| s.to_ascii_lowercase());
            let running_lookup = self.spec_type.as_deref().and_then(|raw| {
                raw.split(',')
                    .map(str::trim)
                    .find(|s| crate::server::is_llama_spec_type(s))
                    .map(|s| s.to_ascii_lowercase())
            });
            return self.ctx == Some(p.ctx.max(512))
                && self.kv.as_deref() == Some(want_kv.as_str())
                && self.chunk == Some(want_batch)
                && self.ubatch == Some(want_ubatch)
                && self.effort == want_effort
                && self.model.as_deref() == Some(path.as_str())
                && self.vision == want_vision
                && self.parallel == want_parallel
                && crate::server::is_llama_kv_host(self.kv_host.as_deref()) == want_kv_host
                && self.cache_ram_mb == cfg.cache_ram_mb
                && self.mtp == want_draft.is_some()
                && self.draft_model == want_draft
                && (want_draft.is_none() || self.drafts == want_drafts)
                && running_lookup == want_lookup
                && self.sampling.approx_eq(&want_samp);
        }
        let scale = crate::config::scale_text(cfg.lora_scale);
        let want_kv_host = p.kv_host.as_deref().filter(|s| !s.is_empty());
        let want_ple = p.ple_rows.as_deref().filter(|s| !s.is_empty());
        let want_spec = p
            .spec_type
            .as_deref()
            .filter(|s| !s.is_empty() && *s != "none");
        self.ctx == Some(p.ctx)
            && self.kv.as_deref() == Some(p.kv.as_str())
            && self.chunk == Some(p.chunk)
            && self.effort == if p.effort == "none" { "" } else { &p.effort }
            && self.model.as_deref() == Some(path.as_str())
            && self.vision == vision
            && self.mtp == cfg.mtp_enabled(p)
            && (!self.mtp || self.drafts == cfg.effective_mtp_drafts(p))
            && self.vram_margin_mb == cfg.effective_vram_margin(p)
            && self.kv_host.as_deref() == want_kv_host
            && self.ple_rows.as_deref() == want_ple
            && self.parallel == want_parallel
            && self.spec_type.as_deref() == want_spec
            && self.pin == p.pin
            && self.prefill_cpu == p.prefill_cpu
            && self.fast_cpu == p.fast_cpu
            && self.sampling.approx_eq(&cfg.profile_sampling(p))
            && self.lora == cfg.profile_lora(p)
            && self.lora_scales.iter().all(|s| s == &scale)
    }
}

#[derive(Debug, Clone, Default)]
pub struct SysInfo {
    pub server: Option<ServerInfo>,
    /// detected NVIDIA GPU model name (e.g. "NVIDIA GeForce RTX 3060")
    pub gpu_name: String,
    /// true when a non-NVIDIA integrated GPU (Intel/AMD) is also present
    pub has_igpu: bool,
    pub vram_used: u64,
    pub vram_total: u64,
    /// the memory the driver keeps for itself
    pub vram_reserved: u64,
    /// a display is attached to this card
    pub display_attached: bool,
    pub vram_clients: Vec<(String, String)>,
    pub kwin_on_dgpu: bool,
    pub ram_used: u64,
    pub ram_total: u64,
    pub ram_cache: u64,
    pub ram_free: u64,
    pub ram_available: u64,
    pub model_cached_pct: Option<u64>,
    pub model_size: u64,
    pub swap_used: u64,
    pub pcie_gen: String,
    pub pcie_width: String,
    /// the link generation right now: an idle card drops to gen 1
    pub pcie_gen_now: String,
    /// the width the card is allowed to use, in lanes
    pub pcie_width_max: String,
    /// the generation the card and the host say they could do
    pub pcie_gen_capable: u32,
    /// how busy the card is, in percent
    pub gpu_util: u32,
    pub cpu: String,
    pub cores: String,
    pub kernel: String,
    pub uptime: String,
    /// the last thing the server said went wrong
    pub last_error: Option<String>,
    /// how much VRAM the adapters take, in MB, as the server says it
    pub lora_vram_mb: Option<u64>,
    /// how much VRAM the server holds for the model, in MB
    pub server_vram_mb: Option<u64>,
    /// live GPU and CPU power, frequency, and thermal state
    pub power: crate::power::PowerState,
}

fn sh(cmd: &str) -> String {
    Command::new("sh")
        .arg("-c")
        .arg(cmd)
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default()
}

fn nvidia_smi(args: &str) -> String {
    let out = Command::new("nvidia-smi")
        .args(args.split_whitespace())
        .output();
    match out {
        Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout).to_string(),
        _ => String::new(),
    }
}

/// The link can only run as fast as the slower endpoint.
fn pcie_link_capability(long: &str) -> u32 {
    long.lines()
        .map(str::trim)
        .skip_while(|line| !line.starts_with("GPU Link Info"))
        .take_while(|line| !line.starts_with("Link Width"))
        .filter(|line| line.starts_with("Device Max") || line.starts_with("Host Max"))
        .map(value)
        .filter(|&n| n > 0)
        .min()
        .unwrap_or(0)
}

/// The number at the end of a "Name : 4" line.
fn value(rest: &str) -> u32 {
    rest.rsplit(':')
        .next()
        .unwrap_or("")
        .trim()
        .parse()
        .unwrap_or(0)
}

/// A number out of something like "8" or "x8".
pub fn num(text: &str) -> u32 {
    text.trim()
        .trim_start_matches(['x', 'X'])
        .parse()
        .unwrap_or(0)
}

impl SysInfo {
    pub fn probe(cfg: &Config) -> Self {
        let mut info = SysInfo::default();

        // ---- the server ----------------------------------------------------
        if let Some(pid) = server_pid_for(cfg) {
            let cmdline = cmdline_of(pid);
            let (engine, binary) = engine_of(pid, &cmdline, cfg);
            let is_llama = engine == crate::server::Engine::LlamaServer;
            let ctx = flag_value(&cmdline, if is_llama { "--ctx-size" } else { "--ctx" })
                .or_else(|| is_llama.then(|| flag_value(&cmdline, "-c")).flatten())
                .and_then(|v| v.parse().ok());
            let kv = if is_llama {
                let k =
                    flag_value(&cmdline, "--cache-type-k").or_else(|| flag_value(&cmdline, "-ctk"));
                let v =
                    flag_value(&cmdline, "--cache-type-v").or_else(|| flag_value(&cmdline, "-ctv"));
                match (k, v) {
                    (Some(k), Some(v)) if k.eq_ignore_ascii_case(&v) => Some(k),
                    (Some(k), Some(v)) => Some(format!("{k}-{v}")),
                    (Some(k), None) | (None, Some(k)) => Some(k),
                    (None, None) => None,
                }
            } else {
                flag_value(&cmdline, "--kv").or_else(|| {
                    match (flag_value(&cmdline, "--k"), flag_value(&cmdline, "--v")) {
                        (Some(k), Some(v)) if k.eq_ignore_ascii_case(&v) => Some(k),
                        (Some(k), Some(v)) => Some(format!("{k}-{v}")),
                        (Some(k), None) | (None, Some(k)) => Some(k),
                        (None, None) => None,
                    }
                })
            };
            let chunk = flag_value(&cmdline, if is_llama { "--batch-size" } else { "--chunk" })
                .or_else(|| is_llama.then(|| flag_value(&cmdline, "-b")).flatten())
                .and_then(|v| v.parse().ok());
            let ubatch = if is_llama {
                flag_value(&cmdline, "--ubatch-size")
                    .or_else(|| flag_value(&cmdline, "-ub"))
                    .and_then(|v| v.parse().ok())
            } else {
                None
            };
            // the projector is loaded when --mmproj names a file
            let vision = flag_value(&cmdline, "--mmproj")
                .or_else(|| is_llama.then(|| flag_value(&cmdline, "-mm")).flatten())
                .map(|v| !v.is_empty() && v != "none")
                .unwrap_or(false);
            // the model the server was given
            let model = flag_value(&cmdline, "--model")
                .or_else(|| is_llama.then(|| flag_value(&cmdline, "-m")).flatten());
            // the adapters: every --lora is "path:scale"
            let lora: Vec<String> = if is_llama {
                Vec::new()
            } else {
                flag_values(&cmdline, "--lora")
                    .into_iter()
                    .map(|v| match v.rsplit_once(':') {
                        // the value is "path:scale": the scale is a number
                        Some((path, scale)) if scale.parse::<f64>().is_ok() => path.to_string(),
                        _ => v,
                    })
                    .collect()
            };
            // the draft head (or DFlash drafter) is used when the server was told to use it
            let draft_model = flag_value(&cmdline, "--spec-draft-model")
                .or_else(|| flag_value(&cmdline, "--model-draft"))
                .or_else(|| flag_value(&cmdline, "-md"))
                .filter(|s| !s.is_empty());
            let mtp = if is_llama {
                draft_model.is_some()
            } else {
                match flag_value(&cmdline, "--mtp") {
                    Some(v) => v.parse::<u32>().map(|n| n > 0).unwrap_or(true),
                    None => flag_value(&cmdline, "--mtp-model").is_some(),
                }
            };
            let drafts = if is_llama {
                if draft_model.is_some() {
                    flag_value(&cmdline, "--spec-draft-n-max")
                        .and_then(|n| n.parse().ok())
                        .unwrap_or(3)
                } else {
                    0
                }
            } else {
                flag_value(&cmdline, "--mtp")
                    .and_then(|n| n.parse().ok())
                    .unwrap_or(1)
            };
            let kv_host = if is_llama {
                (has_cmdline_flag(&cmdline, "--no-kv-offload")
                    || has_cmdline_flag(&cmdline, "-nkvo"))
                .then(|| "all".to_string())
            } else {
                flag_value(&cmdline, "--kv-host").filter(|s| !s.is_empty())
            };
            let ple_rows = if is_llama {
                None
            } else {
                flag_value(&cmdline, "--ple-rows").filter(|s| !s.is_empty())
            };
            let cache_ram_mb = flag_value(&cmdline, "--cache-ram")
                .or_else(|| is_llama.then(|| flag_value(&cmdline, "-cram")).flatten())
                .and_then(|v| v.parse().ok());
            let parallel = flag_value(&cmdline, "--parallel")
                .or_else(|| is_llama.then(|| flag_value(&cmdline, "-np")).flatten())
                .and_then(|n| n.parse().ok())
                .unwrap_or(1u32)
                .max(1);
            let spec_type =
                flag_value(&cmdline, "--spec-type").filter(|s| !s.is_empty() && s != "none");
            let vram_margin_mb = if is_llama {
                0
            } else {
                flag_value(&cmdline, "--vram-margin")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(0)
            };
            let effort = if is_llama {
                let reasoning =
                    flag_value(&cmdline, "--reasoning").or_else(|| flag_value(&cmdline, "-rea"));
                if reasoning.as_deref() == Some("off") {
                    "off".to_string()
                } else {
                    flag_value(&cmdline, "--reasoning-effort").unwrap_or_default()
                }
            } else {
                flag_value(&cmdline, "--reasoning-effort").unwrap_or_default()
            };
            let pin = !is_llama && has_cmdline_flag(&cmdline, "--pin");
            let prefill_cpu = !is_llama && has_cmdline_flag(&cmdline, "--prefill-cpu");
            let fast_cpu = !is_llama && has_cmdline_flag(&cmdline, "--fast-cpu");
            let sampling = crate::config::SamplingConfig {
                temp: flag_value(&cmdline, "--temp").and_then(|v| v.parse().ok()),
                think_temp: if is_llama {
                    None
                } else {
                    flag_value(&cmdline, "--think-temp").and_then(|v| v.parse().ok())
                },
                answer_temp: if is_llama {
                    None
                } else {
                    flag_value(&cmdline, "--answer-temp").and_then(|v| v.parse().ok())
                },
                top_k: flag_value(&cmdline, "--top-k").and_then(|v| v.parse().ok()),
                top_p: flag_value(&cmdline, "--top-p").and_then(|v| v.parse().ok()),
                min_p: flag_value(&cmdline, "--min-p").and_then(|v| v.parse().ok()),
                presence_penalty: flag_value(&cmdline, "--presence-penalty")
                    .and_then(|v| v.parse().ok()),
                frequency_penalty: flag_value(&cmdline, "--frequency-penalty")
                    .and_then(|v| v.parse().ok()),
                repeat_penalty: flag_value(&cmdline, "--repeat-penalty")
                    .and_then(|v| v.parse().ok()),
                penalty_last_n: flag_value(
                    &cmdline,
                    if is_llama {
                        "--repeat-last-n"
                    } else {
                        "--penalty-last-n"
                    },
                )
                .and_then(|v| v.parse().ok()),
                dry_multiplier: flag_value(&cmdline, "--dry-multiplier")
                    .and_then(|v| v.parse().ok()),
                force_sampling: !is_llama && has_cmdline_flag(&cmdline, "--force-sampling"),
            };
            let profile = if is_llama {
                match (ctx, kv.as_deref(), chunk) {
                    (Some(c), Some(k), Some(ch)) => cfg
                        .profiles
                        .iter()
                        .filter(|p| {
                            let pk = crate::server::map_llama_kv(&p.kv).unwrap_or("");
                            p.ctx.max(512) == c
                                && pk.eq_ignore_ascii_case(k)
                                && crate::server::llama_batch_sizes(p).0 == ch
                        })
                        .min_by_key(|p| {
                            let want_host = crate::server::is_llama_kv_host(p.kv_host.as_deref());
                            let run_host = crate::server::is_llama_kv_host(kv_host.as_deref());
                            let draft_mismatch = mtp && cfg.effective_mtp_drafts(p) != drafts;
                            (
                                p.mtp != mtp,
                                want_host != run_host,
                                draft_mismatch,
                                p.name != cfg.serve_profile,
                            )
                        })
                        .map(|p| p.name.clone()),
                    _ => None,
                }
            } else {
                match (ctx, kv.as_deref(), chunk) {
                    (Some(c), Some(k), Some(ch)) => cfg
                        .profile_of_detailed(c, k, ch, mtp, kv_host.as_deref(), Some(drafts))
                        .map(|p| p.name.clone()),
                    _ => None,
                }
            };
            info.server = Some(ServerInfo {
                pid,
                engine,
                binary,
                ctx,
                kv,
                chunk,
                ubatch,
                profile,
                vision,
                model,
                lora,
                mtp,
                draft_model,
                effort,
                lora_scales: flag_values(&cmdline, "--lora")
                    .iter()
                    .map(|arg| {
                        arg.rsplit_once(':')
                            .map_or("1", |(_, scale)| scale)
                            .to_string()
                    })
                    .collect(),
                drafts,
                vram_margin_mb,
                cache_ram_mb,
                kv_host,
                ple_rows,
                parallel,
                spec_type,
                pin,
                prefill_cpu,
                fast_cpu,
                sampling,
            });
        }

        // ---- vram & gpu identity -------------------------------------------
        info.has_igpu = has_igpu();
        info.gpu_name = nvidia_smi("--query-gpu=name --format=csv,noheader")
            .lines()
            .next()
            .unwrap_or("")
            .trim()
            .to_string();
        let vram = nvidia_smi("--query-gpu=memory.used,memory.total --format=csv,noheader,nounits");
        if let Some(line) = vram.lines().next() {
            let mut parts = line.split(',').map(|s| s.trim());
            info.vram_used = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0);
            info.vram_total = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0);
        }
        if info.vram_total > 0 {
            let clients =
                nvidia_smi("--query-compute-apps=process_name,used_memory --format=csv,noheader");
            for line in clients.lines() {
                let mut parts = line.split(',').map(|s| s.trim());
                if let (Some(name), Some(mem)) = (parts.next(), parts.next()) {
                    info.vram_clients.push((name.to_string(), mem.to_string()));
                }
            }
            // what the driver keeps for itself is not ours to use
            let gpu_detail = nvidia_smi("-q");
            let (reserved, attached) = card_display(&gpu_detail);
            info.vram_reserved = reserved;
            info.display_attached = attached;
            // nvidia-smi is setuid-root, so its process table shows the graphics
            // clients too - that is how we see the compositor on the dGPU.
            info.kwin_on_dgpu = nvidia_smi("")
                .lines()
                .any(|l| l.contains("kwin") && l.contains('|'));
            let pcie = nvidia_smi(
                "--query-gpu=pcie.link.gen.max,pcie.link.width.max,pcie.link.width.current,pcie.link.gen.current --format=csv,noheader",
            );
            let mut p = pcie.split(',').map(|s| s.trim());
            info.pcie_gen = p.next().unwrap_or("?").to_string();
            info.pcie_width_max = p.next().unwrap_or("?").to_string();
            info.pcie_width = p.next().unwrap_or("?").to_string();
            info.pcie_gen_now = p.next().unwrap_or("?").to_string();
            info.pcie_gen_capable = pcie_link_capability(&gpu_detail);
            let util = nvidia_smi("--query-gpu=utilization.gpu --format=csv,noheader,nounits");
            info.gpu_util = util.trim().parse().unwrap_or(0);
        } else if let Some(drm) = probe_drm_gpu() {
            if info.gpu_name.is_empty() {
                info.gpu_name = drm.name;
            }
            info.vram_total = drm.vram_total_mib;
            info.vram_used = drm.vram_used_mib;
            info.gpu_util = drm.gpu_util;
        }

        // ---- ram -----------------------------------------------------------
        let mem = sh("free -b | awk '/^Mem:/ {print $2, $3, $4, $6, $7}'");
        let mut f = mem.split_whitespace();
        info.ram_total = f.next().and_then(|v| v.parse().ok()).unwrap_or(0);
        info.ram_used = f.next().and_then(|v| v.parse().ok()).unwrap_or(0);
        info.ram_free = f.next().and_then(|v| v.parse().ok()).unwrap_or(0);
        info.ram_cache = f.next().and_then(|v| v.parse().ok()).unwrap_or(0);
        info.ram_available = f.next().and_then(|v| v.parse().ok()).unwrap_or(0);

        // ---- the model file ------------------------------------------------
        // a split model is read together, so the size is the size of all
        // its shards
        if !cfg.model.is_empty() {
            info.model_size = crate::models::model_size(std::path::Path::new(&cfg.model));
            let resident = Command::new("fincore")
                .args(["--bytes", "--noheadings", "--output", "RES", "--"])
                .arg(&cfg.model)
                .output()
                .ok()
                .filter(|o| o.status.success())
                .map(|o| String::from_utf8_lossy(&o.stdout).to_string())
                .unwrap_or_default();
            if let Ok(res) = resident.trim().parse::<u64>()
                && info.model_size > 0
            {
                info.model_cached_pct = Some(res * 100 / info.model_size);
            }
        }

        // ---- the log ------------------------------------------------------
        // what the server said about the adapters, and what went wrong
        let log = crate::server::tail(&cfg.log_file, 400);
        info.last_error = log
            .iter()
            .rev()
            .find(|l| {
                let lower = l.to_ascii_lowercase();
                lower.contains("error:") || lower.contains("cuda error") || lower.contains(" e ")
            })
            .map(|l| {
                let text = l
                    .split_once("error:")
                    .or_else(|| l.split_once("CUDA error:"))
                    .map(|(_, r)| r.trim())
                    .unwrap_or(l.trim());
                text.trim_end_matches(')').to_string()
            });
        info.lora_vram_mb = log.iter().rev().find_map(|l| {
            if !l.contains("lora: applying to") {
                return None;
            }
            let inside = l.split('(').nth(1)?;
            let number = inside.split_whitespace().next()?;
            number.parse::<u64>().ok()
        });
        info.server_vram_mb = log.iter().rev().find_map(|l| {
            if !l.contains("GPU memory:") {
                return None;
            }
            let after = l.split("GPU memory:").nth(1)?;
            let number = after.split_whitespace().next()?;
            number.parse::<u64>().ok()
        });

        // ---- the machine ---------------------------------------------------
        let sw = sh("free -b | awk '/^Swap:/ {print $3}'");
        info.swap_used = sw.trim().parse().unwrap_or(0);
        info.cpu = sh("lscpu | sed -n 's/^Model name:[[:space:]]*//p' | head -1");
        info.cores = sh("nproc | tr -d ' '");
        info.kernel = sh("uname -r");
        info.uptime = sh("uptime -p | sed 's/^up //'");
        info.power = crate::power::PowerState::probe();
        if info.power.cpu.model.is_empty() {
            info.power.cpu.model = info.cpu.clone();
        }

        info
    }
}

/// What the driver says about the card's display.
///
/// The long answer of nvidia-smi names the memory the driver holds for
/// the display, and says whether a display is attached to the card at
/// all. The quick answer says neither: it only counts the memory that
/// some process is using.
fn card_display(long: &str) -> (u64, bool) {
    let mut reserved = 0;
    let mut attached = false;
    let mut in_fb = false;
    for line in long.lines() {
        let text = line.trim();
        if text.starts_with("FB Memory Usage") {
            in_fb = true;
            continue;
        }
        if in_fb {
            if text.starts_with("BAR1 Memory Usage") {
                in_fb = false;
                continue;
            }
            if let Some(rest) = text.strip_prefix("Reserved") {
                // "306 MiB", or "Not Supported"
                let value = rest.rsplit(':').next().unwrap_or("").trim();
                let digits: String = value
                    .chars()
                    .take_while(|c| c.is_ascii_digit() || *c == ' ')
                    .collect();
                reserved = digits.trim().parse().unwrap_or(0);
            }
            continue;
        }
        if let Some(rest) = text.strip_prefix("Display Attached") {
            let value = rest.rsplit(':').next().unwrap_or("").trim();
            attached = value.eq_ignore_ascii_case("yes");
        }
    }
    (reserved, attached)
}

impl SysInfo {
    /// The VRAM that is there for the model.
    ///
    /// The driver holds a piece of the card for itself - not for a display,
    /// but for its own overhead - and that is taken out of the pool before
    /// CUDA gets it, so the card is not all ours even when nothing is
    /// running on it.
    pub fn vram_usable(&self) -> u64 {
        self.vram_total.saturating_sub(self.vram_reserved)
    }

    /// The VRAM that is free for the model right now.
    pub fn vram_free(&self) -> u64 {
        self.vram_usable().saturating_sub(self.vram_used)
    }

    /// The VRAM budget available for AI inference.
    ///
    /// When a desktop reserve is configured, subtract it directly from total
    /// VRAM (the reserve already accounts for driver/desktop overhead). When
    /// using the engine default (0), fall back to driver-reported usable VRAM.
    pub fn ai_vram_budget(&self, margin_mb: u64) -> u64 {
        if margin_mb > 0 {
            self.vram_total.saturating_sub(margin_mb)
        } else {
            self.vram_usable()
        }
    }

    /// The VRAM the server holds on the card.
    ///
    /// This is what the card is being used for right now: the model, its
    /// cache, the adapters and the state of the request being answered.
    pub fn server_vram(&self) -> u64 {
        self.vram_clients
            .iter()
            .filter(|(name, _)| {
                name.contains("rustingstrata")
                    || name.contains(crate::server::LLAMA_SERVER_BIN)
                    || name.contains(crate::server::LLAMA_PULI_BIN)
            })
            .filter_map(|(_, mem)| {
                mem.split_whitespace()
                    .next()
                    .and_then(|v| v.parse::<u64>().ok())
            })
            .sum()
    }
}

/// True if a flag appears as its own argument in a NUL-separated `/proc/<pid>/cmdline`.
fn has_cmdline_flag(cmdline: &str, flag: &str) -> bool {
    cmdline.split('\0').any(|arg| arg == flag)
}

struct DrmGpuInfo {
    name: String,
    vram_total_mib: u64,
    vram_used_mib: u64,
    gpu_util: u32,
}

/// Probe non-NVIDIA GPUs (AMD `amdgpu` and Intel `xe`/`i915` DRM cards) via Linux sysfs.
fn probe_drm_gpu() -> Option<DrmGpuInfo> {
    let entries = std::fs::read_dir("/sys/class/drm").ok()?;
    let mut best: Option<DrmGpuInfo> = None;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if !name.starts_with("card") || name.contains('-') {
            continue;
        }
        let dev = entry.path().join("device");
        let vendor = std::fs::read_to_string(dev.join("vendor"))
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        let total_bytes = std::fs::read_to_string(dev.join("mem_info_vram_total"))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(0);
        let used_bytes = std::fs::read_to_string(dev.join("mem_info_vram_used"))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(0);
        if total_bytes == 0 && vendor != "0x1002" && vendor != "0x8086" {
            continue;
        }
        let vram_total_mib = total_bytes / (1024 * 1024);
        let vram_used_mib = used_bytes / (1024 * 1024);
        let gpu_util = std::fs::read_to_string(dev.join("gpu_busy_percent"))
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(0);
        let gpu_name = std::fs::read_to_string(dev.join("product_name"))
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .or_else(|| {
                let uevent = std::fs::read_to_string(dev.join("uevent")).ok()?;
                let slot = uevent
                    .lines()
                    .find_map(|l| l.strip_prefix("PCI_SLOT_NAME="))?;
                let out = Command::new("lspci").args(["-s", slot]).output().ok()?;
                let line = String::from_utf8_lossy(&out.stdout);
                line.split_once(": ")
                    .map(|(_, desc)| desc.trim().to_string())
                    .filter(|s| !s.is_empty())
            })
            .unwrap_or_else(|| match vendor.as_str() {
                "0x1002" => "AMD Radeon GPU".to_string(),
                "0x8086" => "Intel GPU".to_string(),
                _ => "Linux DRM GPU".to_string(),
            });
        let candidate = DrmGpuInfo {
            name: gpu_name,
            vram_total_mib,
            vram_used_mib,
            gpu_util,
        };
        if best
            .as_ref()
            .is_none_or(|b| candidate.vram_total_mib > b.vram_total_mib)
        {
            best = Some(candidate);
        }
    }
    best
}

/// Detect whether the machine has a dual-GPU topology (an integrated Intel/AMD
/// GPU alongside a discrete GPU) rather than a single-GPU desktop.
pub fn has_igpu() -> bool {
    let mut vendors: Vec<String> = Vec::new();
    if let Ok(entries) = std::fs::read_dir("/sys/class/drm") {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if !name.starts_with("card") || name.contains('-') {
                continue;
            }
            let vendor = std::fs::read_to_string(entry.path().join("device/vendor"))
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase();
            if !vendor.is_empty() {
                vendors.push(vendor);
            }
        }
    }
    if vendors.len() >= 2 {
        return vendors.iter().any(|v| v == "0x8086" || v == "0x1002");
    }
    // Single DRM card: only treat as dual-GPU if an NVIDIA GPU is present alongside an Intel ICD.
    let has_nvidia = vendors.iter().any(|v| v == "0x10de");
    has_nvidia && crate::gpu::has_icd(crate::gpu::Renderer::Intel)
}

/// Parse the active desktop OpenGL renderer from `glxinfo -B` (handles both
/// Mesa `Device:` and NVIDIA proprietary `OpenGL renderer string:`).
fn parse_glx_renderer(output: &str) -> String {
    for prefix in ["Device:", "OpenGL renderer string:"] {
        if let Some(line) = output.lines().find(|l| l.trim_start().starts_with(prefix)) {
            let value = line.trim_start().trim_start_matches(prefix).trim();
            if !value.is_empty() {
                return value.to_string();
            }
        }
    }
    String::new()
}

/// Pull "--flag value" or "--flag=value" out of a command line.
fn flag_value(cmdline: &str, flag: &str) -> Option<String> {
    let parts: Vec<&str> = cmdline.split('\0').collect();
    let mut i = 0;
    while i < parts.len() {
        if parts[i] == flag {
            return parts.get(i + 1).map(|s| s.to_string());
        }
        if let Some(rest) = parts[i].strip_prefix(&format!("{flag}=")) {
            return Some(rest.to_string());
        }
        i += 1;
    }
    None
}

/// Every value of a flag that may be given more than once.
fn flag_values(cmdline: &str, flag: &str) -> Vec<String> {
    let parts: Vec<&str> = cmdline.split('\0').collect();
    let mut out: Vec<String> = Vec::new();
    let mut i = 0;
    while i < parts.len() {
        if parts[i] == flag {
            if let Some(v) = parts.get(i + 1) {
                out.push(v.to_string());
            }
            i += 2;
            continue;
        }
        if let Some(rest) = parts[i].strip_prefix(&format!("{flag}=")) {
            out.push(rest.to_string());
        }
        i += 1;
    }
    out
}

/// The pid of a running rustingstrata server, if any.
///
/// pgrep -x also matches a zombie (a process that has exited but whose
/// parent has not reaped it yet), so those are skipped: they hold no VRAM
/// and they are not a server.
pub fn server_pid() -> Option<u32> {
    server_pids().first().copied()
}

pub fn server_pid_for(cfg: &Config) -> Option<u32> {
    server_pids_for(cfg).first().copied()
}

/// Every serving backend process (`rustingstrata serve`, `llama-server`, or `llama-puli`).
///
/// Only the servers are counted: rustingstrata also has other commands,
/// and a calibration or a benchmark running is not a server.
pub fn server_pids() -> Vec<u32> {
    server_pids_with(&[])
}

/// Every serving backend process, also checking any custom binary names from `cfg`.
pub fn server_pids_for(cfg: &Config) -> Vec<u32> {
    let extra = cfg.custom_server_bins();
    server_pids_with(&extra)
}

fn server_pids_with(extra_bins: &[String]) -> Vec<u32> {
    let mut pids = Vec::new();
    let mut strata_names = vec!["rustingstrata".to_string()];
    let mut llama_names = vec![
        crate::server::LLAMA_SERVER_BIN.to_string(),
        crate::server::LLAMA_PULI_BIN.to_string(),
    ];
    for name in extra_bins {
        if name.contains("strata") {
            if !strata_names.contains(name) {
                strata_names.push(name.clone());
            }
        } else if !llama_names.contains(name) {
            llama_names.push(name.clone());
        }
    }
    for bin in &strata_names {
        if let Ok(out) = Command::new("pgrep").args(["-x", bin]).output() {
            let text = String::from_utf8_lossy(&out.stdout);
            for line in text.lines() {
                let Ok(pid) = line.trim().parse::<u32>() else {
                    continue;
                };
                if is_zombie(pid) || pids.contains(&pid) {
                    continue;
                }
                if cmdline_of(pid).split('\0').nth(1) != Some("serve") {
                    continue;
                }
                pids.push(pid);
            }
        }
    }
    for bin in &llama_names {
        if let Ok(out) = Command::new("pgrep").args(["-x", bin]).output() {
            let text = String::from_utf8_lossy(&out.stdout);
            for line in text.lines() {
                let Ok(pid) = line.trim().parse::<u32>() else {
                    continue;
                };
                if !is_zombie(pid) && !pids.contains(&pid) {
                    pids.push(pid);
                }
            }
        }
    }
    pids
}

fn engine_of(pid: u32, cmdline: &str, cfg: &Config) -> (crate::server::Engine, String) {
    let comm = std::fs::read_to_string(format!("/proc/{pid}/comm")).unwrap_or_default();
    let comm = comm.trim();
    let argv0 = cmdline.split('\0').next().unwrap_or_default();
    let puli_custom = cfg
        .llama_puli_bin
        .as_deref()
        .and_then(|p| std::path::Path::new(p).file_name())
        .and_then(|n| n.to_str());
    let llama_custom = cfg
        .llama_server_bin
        .as_deref()
        .and_then(|p| std::path::Path::new(p).file_name())
        .and_then(|n| n.to_str());
    if comm == crate::server::LLAMA_PULI_BIN
        || argv0.ends_with(crate::server::LLAMA_PULI_BIN)
        || puli_custom.is_some_and(|c| comm == c || argv0.ends_with(c))
    {
        (
            crate::server::Engine::LlamaServer,
            crate::server::LLAMA_PULI_BIN.to_string(),
        )
    } else if comm == crate::server::LLAMA_SERVER_BIN
        || argv0.ends_with(crate::server::LLAMA_SERVER_BIN)
        || llama_custom.is_some_and(|c| comm == c || argv0.ends_with(c))
    {
        (
            crate::server::Engine::LlamaServer,
            crate::server::LLAMA_SERVER_BIN.to_string(),
        )
    } else {
        (
            crate::server::Engine::RustingStrata,
            "rustingstrata".to_string(),
        )
    }
}

/// Keep the argument boundaries so paths containing spaces remain intact.
fn cmdline_of(pid: u32) -> String {
    std::fs::read_to_string(format!("/proc/{pid}/cmdline")).unwrap_or_default()
}

/// True when the process has already exited (state Z in /proc/<pid>/stat).
pub fn is_zombie(pid: u32) -> bool {
    let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat")) else {
        return true;
    };
    // the comm field is in brackets and may contain spaces
    let Some(rest) = stat.rsplit_once(')').map(|(_, r)| r) else {
        return true;
    };
    rest.trim_start().starts_with('Z')
}

/// True when `/proc/<pid>` exists and is not a zombie.
pub fn is_pid_running(pid: u32) -> bool {
    std::path::Path::new(&format!("/proc/{pid}")).exists() && !is_zombie(pid)
}

pub fn gib(bytes: u64) -> f64 {
    bytes as f64 / 1024.0 / 1024.0 / 1024.0
}

/// A size in GiB, said the way a person would: "4.0 GiB" or "512 MiB".
pub fn size_text(gib: f64) -> String {
    if gib >= 1.0 {
        format!("{gib:.1} GiB")
    } else if gib > 0.0 {
        format!("{:.0} MiB", gib * 1024.0)
    } else {
        "0 MiB".to_string()
    }
}

pub fn mib(mib: u64) -> String {
    if mib >= 1024 {
        format!("{:.1} GiB", mib as f64 / 1024.0)
    } else {
        format!("{mib} MiB")
    }
}

// ---------------------------------------------------------------------------
// doctor
// ---------------------------------------------------------------------------

use crate::help::HelpTopic;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckCategory {
    System,
    Hardware,
    Compute,
    Models,
    Server,
    Integrations,
}

impl CheckCategory {
    pub const ALL: [CheckCategory; 6] = [
        CheckCategory::System,
        CheckCategory::Hardware,
        CheckCategory::Compute,
        CheckCategory::Models,
        CheckCategory::Server,
        CheckCategory::Integrations,
    ];

    pub fn title(self) -> &'static str {
        match self {
            CheckCategory::System => "System & OS",
            CheckCategory::Hardware => "GPU & Drivers",
            CheckCategory::Compute => "Compute & Engines",
            CheckCategory::Models => "Models & Config",
            CheckCategory::Server => "Server & Network",
            CheckCategory::Integrations => "Integrations",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckState {
    Pass,
    Warn,
    Fail,
}

#[derive(Debug, Clone)]
pub struct Check {
    pub category: CheckCategory,
    pub name: String,
    pub state: CheckState,
    pub detail: String,
    pub extra: Option<String>,
    pub fix: Option<String>,
    pub help_topic: Option<HelpTopic>,
}

fn check(
    category: CheckCategory,
    name: &str,
    state: CheckState,
    detail: impl Into<String>,
    extra: Option<String>,
    fix: Option<String>,
    help_topic: Option<HelpTopic>,
) -> Check {
    Check {
        category,
        name: name.to_string(),
        state,
        detail: detail.into(),
        extra: extra.filter(|s| !s.trim().is_empty()),
        fix: fix.filter(|s| !s.trim().is_empty()),
        help_topic,
    }
}

/// Comprehensive diagnostics for the OS, GPU drivers, compute toolkits,
/// inference engines, models/config, local server, and OpenCode integration.
pub fn doctor(cfg: &Config) -> Vec<Check> {
    let mut out = Vec::new();
    let info = SysInfo::probe(cfg);
    let backend = cfg.normalized_backend();
    let gpu = info.gpu_name.as_str();
    let serve = cfg
        .profiles
        .iter()
        .find(|p| p.name == cfg.serve_profile)
        .cloned()
        .unwrap_or_default();
    let model_path = cfg.profile_model(&serve);
    let first_model = crate::models::first_shard(std::path::Path::new(&model_path));
    let engine = cfg.engine_for_model(std::path::Path::new(&first_model));
    let found = cfg.found();
    let adapters = cfg.found_adapters();

    // =========================================================================
    // 1. System & OS
    // =========================================================================
    let os_name = std::fs::read_to_string("/etc/os-release")
        .ok()
        .and_then(|s| parse_os_pretty_name(&s))
        .unwrap_or_else(|| "Linux".into());
    let os_detail = if info.kernel.is_empty() {
        os_name
    } else {
        format!("{os_name} · Kernel {}", info.kernel)
    };
    let cpu_extra = {
        let mut parts = Vec::new();
        if !info.cpu.is_empty() {
            if info.cores.is_empty() {
                parts.push(info.cpu.clone());
            } else {
                parts.push(format!("{} ({} threads)", info.cpu, info.cores));
            }
        }
        if let Some(t) = cfg.cpu_threads {
            parts.push(format!("Configured --threads {t}"));
        }
        (!parts.is_empty()).then(|| parts.join(" · "))
    };
    out.push(check(
        CheckCategory::System,
        "OS & CPU",
        CheckState::Pass,
        os_detail,
        cpu_extra,
        None,
        None,
    ));

    // Host RAM & swap
    if info.ram_total == 0 {
        out.push(check(
            CheckCategory::System,
            "Host RAM",
            CheckState::Warn,
            "Could not read host RAM (is `free` from procps installed?)",
            None,
            Some("Install procps / procps-ng so Brain can monitor host RAM.".into()),
            Some(HelpTopic::Engines),
        ));
    } else {
        let avail_gib = gib(info.ram_available);
        let total_gib = gib(info.ram_total);
        let swap_gib = gib(info.swap_used);
        let vram_bytes = info.vram_total.saturating_mul(1024 * 1024);
        let needs_ram_offload = info.model_size > 0
            && (backend == "cpu" || vram_bytes == 0 || info.model_size > vram_bytes);
        let (ram_state, ram_fix, ram_topic) = if avail_gib < 2.0 {
            (
                CheckState::Warn,
                Some(
                    "Low free RAM (< 2 GiB). Close heavy apps, lower RAM reserve, or pick a smaller quant."
                        .into(),
                ),
                Some(HelpTopic::Config),
            )
        } else if needs_ram_offload && swap_gib >= 2.0 {
            (
                CheckState::Warn,
                Some(
                    "High swap usage while model needs host RAM offload. Free memory so weights stay out of swap."
                        .into(),
                ),
                Some(HelpTopic::Troubleshooting),
            )
        } else {
            (CheckState::Pass, None, None)
        };
        let mut ram_notes = Vec::new();
        if cfg.ram_margin_mb > 0 {
            ram_notes.push(format!("Reserve {} MiB", cfg.ram_margin_mb));
        }
        if let Some(cap) = cfg.max_ram_mb {
            ram_notes.push(format!("Max RAM cap {cap} MiB"));
        }
        if let Some(cache) = cfg.cache_ram_mb {
            ram_notes.push(if cache == 0 {
                "Prefix cache off".into()
            } else {
                format!("Prefix cache {cache} MiB")
            });
        }
        out.push(check(
            CheckCategory::System,
            "Host RAM",
            ram_state,
            format!(
                "{} available of {} · Swap {} used",
                size_text(avail_gib),
                size_text(total_gib),
                size_text(swap_gib)
            ),
            (!ram_notes.is_empty()).then(|| ram_notes.join(" · ")),
            ram_fix,
            ram_topic,
        ));
    }

    // Disk space (state/logs & models partitions)
    let state_probe = existing_ancestor(std::path::Path::new(&cfg.state_dir));
    let models_probe = existing_ancestor(std::path::Path::new(&cfg.models_dir));
    let state_fs = state_probe.as_deref().and_then(free_disk_bytes);
    let models_fs = models_probe.as_deref().and_then(free_disk_bytes);
    if let Some((s_avail, s_total, s_id)) = state_fs {
        let same_fs = models_fs.is_some_and(|(_, _, m_id)| m_id == s_id);
        let m_avail = models_fs.map(|(a, _, _)| a).unwrap_or(s_avail);
        let s_gib = gib(s_avail);
        let m_gib = gib(m_avail);
        let (disk_state, disk_fix, disk_topic) = if s_gib < 1.0 {
            (
                CheckState::Fail,
                Some("State/log filesystem has < 1 GiB free. Free disk space or move log_file in Settings.".into()),
                Some(HelpTopic::Config),
            )
        } else if m_gib < 5.0 {
            (
                CheckState::Warn,
                Some("Models filesystem has < 5 GiB free. Free space or add a model folder on another drive (`brain models dir add <dir>`).".into()),
                Some(HelpTopic::Models),
            )
        } else {
            (CheckState::Pass, None, None)
        };
        let detail = if same_fs || models_fs.is_none() {
            format!("{} free of {}", size_text(s_gib), size_text(gib(s_total)))
        } else {
            format!(
                "Models {} free · State {} free",
                size_text(m_gib),
                size_text(s_gib)
            )
        };
        out.push(check(
            CheckCategory::System,
            "Disk space",
            disk_state,
            detail,
            None,
            disk_fix,
            disk_topic,
        ));
    }

    // Required & optional Linux utilities
    let req_bins = ["setsid", "pgrep", "kill"];
    let missing_req: Vec<&str> = req_bins
        .into_iter()
        .filter(|b| which(b).is_none())
        .collect();
    let opt_bins = [
        ("pkexec", "power limits"),
        ("fincore", "page cache %"),
        ("glxinfo", "GL check"),
        ("lspci", "PCI names"),
    ];
    let missing_opt: Vec<String> = opt_bins
        .into_iter()
        .filter(|(b, _)| which(b).is_none())
        .map(|(b, role)| format!("{b} ({role})"))
        .collect();
    let needs_pkexec = !cfg.power.is_empty() && which("pkexec").is_none();
    let (util_state, util_detail, util_extra, util_fix, util_topic) = if !missing_req.is_empty() {
        (
            CheckState::Fail,
            format!("Missing required: {}", missing_req.join(", ")),
            (!missing_opt.is_empty())
                .then(|| format!("Optional missing: {}", missing_opt.join(", "))),
            Some("Install util-linux and procps-ng / procps (see Engines guide).".into()),
            Some(HelpTopic::Engines),
        )
    } else if needs_pkexec {
        (
            CheckState::Warn,
            "Required utilities installed · pkexec missing".into(),
            (!missing_opt.is_empty())
                .then(|| format!("Optional missing: {}", missing_opt.join(", "))),
            Some("Install polkit (`pkexec`) so saved Power limits can be applied.".into()),
            Some(HelpTopic::Engines),
        )
    } else {
        (
            CheckState::Pass,
            "setsid, pgrep, kill ready".into(),
            (!missing_opt.is_empty())
                .then(|| format!("Optional missing: {}", missing_opt.join(", "))),
            None,
            None,
        )
    };
    out.push(check(
        CheckCategory::System,
        "System utilities",
        util_state,
        util_detail,
        util_extra,
        util_fix,
        util_topic,
    ));

    // Process limits & environment (RLIMIT_NOFILE, LD_PRELOAD proxy hooks)
    let fd_lim = open_file_limit();
    let ld_preload = std::env::var("LD_PRELOAD").ok();
    let proxy_preload = detect_ld_preload_proxy(ld_preload.as_deref());
    let session_type = std::env::var("XDG_SESSION_TYPE")
        .ok()
        .filter(|s| !s.is_empty());
    let (env_state, env_detail, env_extra, env_fix, env_topic) = if let Some(proxy) = proxy_preload
    {
        (
            CheckState::Warn,
            format!("LD_PRELOAD contains proxy hook ({proxy})"),
            fd_lim.map(|(s, h)| format!("FD limit {s} (hard {h})")),
            Some(
                "Unset LD_PRELOAD before starting brain or rustingstrata; proxy hooks can break CUDA/NVRTC and local HTTP stats."
                    .into(),
            ),
            Some(HelpTopic::Troubleshooting),
        )
    } else if let Some((soft, hard)) = fd_lim
        && soft < 1024
    {
        (
            CheckState::Warn,
            format!("Low open-file limit: {soft} (hard {hard})"),
            session_type.map(|s| format!("Session {s}")),
            Some(
                "Raise file descriptor limit (`ulimit -n 4096`) to avoid EMFILE with split models."
                    .into(),
            ),
            Some(HelpTopic::Troubleshooting),
        )
    } else {
        let detail = match fd_lim {
            Some((s, h)) => format!("FD limit {s} (hard {h})"),
            None => "Environment clean".into(),
        };
        (
            CheckState::Pass,
            detail,
            session_type.map(|s| format!("Session {s}")),
            None,
            None,
        )
    };
    out.push(check(
        CheckCategory::System,
        "Process limits & env",
        env_state,
        env_detail,
        env_extra,
        env_fix,
        env_topic,
    ));

    // =========================================================================
    // 2. GPU & Drivers
    // =========================================================================
    let req_renderer = crate::gpu::Renderer::from_text(&cfg.renderer);
    let mut installed_icds = Vec::new();
    for (r, label) in [
        (crate::gpu::Renderer::Software, "llvmpipe"),
        (crate::gpu::Renderer::Nvidia, "NVIDIA"),
        (crate::gpu::Renderer::Amd, "AMD"),
        (crate::gpu::Renderer::Intel, "Intel"),
    ] {
        if crate::gpu::has_icd(r) {
            installed_icds.push(label);
        }
    }
    let icd_summary = if installed_icds.is_empty() {
        "No Vulkan ICDs found".to_string()
    } else {
        format!("Vulkan ICDs: {}", installed_icds.join(", "))
    };
    if installed_icds.is_empty() {
        out.push(check(
            CheckCategory::Hardware,
            "Window renderer",
            CheckState::Fail,
            "No Vulkan ICD files found in /usr/share/vulkan/icd.d",
            Some(format!("Configured renderer: {}", req_renderer.as_str())),
            Some(
                "Install Mesa Vulkan drivers (vulkan-swrast / mesa-vulkan-drivers) so the desktop GUI can render."
                    .into(),
            ),
            Some(HelpTopic::Drivers),
        ));
    } else if req_renderer == crate::gpu::Renderer::Software {
        if crate::gpu::has_icd(crate::gpu::Renderer::Software) {
            out.push(check(
                CheckCategory::Hardware,
                "Window renderer",
                CheckState::Pass,
                "Software (llvmpipe) · window uses 0 MiB VRAM",
                Some(icd_summary),
                None,
                None,
            ));
        } else {
            out.push(check(
                CheckCategory::Hardware,
                "Window renderer",
                CheckState::Warn,
                "Software (llvmpipe) configured, but lvp_icd is missing",
                Some(format!("Falling back to session renderer · {icd_summary}")),
                Some(
                    "Install vulkan-swrast / mesa-vulkan-drivers for zero-VRAM UI, or run `brain config --renderer auto`."
                        .into(),
                ),
                Some(HelpTopic::Drivers),
            ));
        }
    } else if req_renderer != crate::gpu::Renderer::Auto && !crate::gpu::has_icd(req_renderer) {
        out.push(check(
            CheckCategory::Hardware,
            "Window renderer",
            CheckState::Warn,
            format!(
                "Configured '{}' Vulkan ICD not installed",
                req_renderer.as_str()
            ),
            Some(format!("Falling back to session renderer · {icd_summary}")),
            Some(
                "Install the vendor Vulkan ICD package or switch Settings → UI renderer to software / auto."
                    .into(),
            ),
            Some(HelpTopic::Drivers),
        ));
    } else {
        let gl_out = sh("glxinfo -B 2>/dev/null");
        let renderer = parse_glx_renderer(&gl_out);
        let intel = renderer.to_lowercase().contains("intel");
        let expect_intel = info.has_igpu && cfg.renderer.eq_ignore_ascii_case("intel");
        let (r_state, r_detail, r_extra, r_fix, r_topic) = if expect_intel
            && !intel
            && !renderer.is_empty()
        {
            (
                CheckState::Fail,
                renderer,
                Some(format!("Expected Intel iGPU · {icd_summary}")),
                Some("Desktop GL is not on the Intel iGPU. Switch Settings → UI renderer to software (0 VRAM) or auto.".into()),
                Some(HelpTopic::Drivers),
            )
        } else if renderer.is_empty() {
            (
                CheckState::Pass,
                format!("Configured: {}", req_renderer.as_str()),
                Some(icd_summary),
                None,
                None,
            )
        } else {
            let note = if !info.has_igpu {
                format!("Single-GPU desktop · {icd_summary}")
            } else {
                icd_summary
            };
            (CheckState::Pass, renderer, Some(note), None, None)
        };
        out.push(check(
            CheckCategory::Hardware,
            "Window renderer",
            r_state,
            r_detail,
            r_extra,
            r_fix,
            r_topic,
        ));
    }

    // GPU driver & device node access
    let has_nv_pci = has_drm_vendor("0x10de");
    let has_amd_pci = has_drm_vendor("0x1002");
    let has_intel_pci = has_drm_vendor("0x8086");
    let nv_driver = nvidia_smi("--query-gpu=driver_version --format=csv,noheader")
        .lines()
        .next()
        .unwrap_or("")
        .trim()
        .to_string();
    let nv_smi_header = if !nv_driver.is_empty() {
        nvidia_smi("")
    } else {
        String::new()
    };
    let nv_driver_cuda = parse_nvidia_smi_cuda_version(&nv_smi_header);
    let is_nvidia = !nv_driver.is_empty();
    let render_access = render_node_status();

    if is_nvidia {
        let nv_dev_ok = path_rw(std::path::Path::new("/dev/nvidia0"));
        let detail = match nv_driver_cuda {
            Some(ref cv) => format!("NVIDIA driver {nv_driver} · Driver CUDA {cv}"),
            None => format!("NVIDIA driver {nv_driver}"),
        };
        if nv_dev_ok {
            out.push(check(
                CheckCategory::Hardware,
                "GPU driver",
                CheckState::Pass,
                detail,
                Some("/dev/nvidia0 accessible".into()),
                None,
                None,
            ));
        } else {
            out.push(check(
                CheckCategory::Hardware,
                "GPU driver",
                CheckState::Fail,
                detail,
                Some("/dev/nvidia0 missing or permission denied".into()),
                Some(
                    "Check NVIDIA kernel module loading (`lsmod | grep nvidia`) and video group permissions, then reboot."
                        .into(),
                ),
                Some(HelpTopic::Drivers),
            ));
        }
    } else if has_nv_pci {
        out.push(check(
            CheckCategory::Hardware,
            "GPU driver",
            CheckState::Fail,
            "NVIDIA GPU detected on PCI bus, but nvidia-smi / driver is unavailable",
            None,
            Some(
                "Install the NVIDIA driver (nvidia-open / nvidia-dkms / akmod-nvidia) and reboot."
                    .into(),
            ),
            Some(HelpTopic::Drivers),
        ));
    } else if has_amd_pci || has_intel_pci {
        let vendor_label = match (has_amd_pci, has_intel_pci) {
            (true, true) => "AMD + Intel DRM",
            (true, false) => "AMD (amdgpu DRM)",
            (false, true) => "Intel (i915 / xe DRM)",
            (false, false) => unreachable!(),
        };
        match render_access {
            RenderNodeStatus::Accessible(node) => out.push(check(
                CheckCategory::Hardware,
                "GPU driver",
                CheckState::Pass,
                format!("{vendor_label} · {node} accessible"),
                (!gpu.is_empty()).then(|| gpu.to_string()),
                None,
                None,
            )),
            RenderNodeStatus::Denied(node) => out.push(check(
                CheckCategory::Hardware,
                "GPU driver",
                CheckState::Fail,
                format!("{vendor_label} · {node} permission denied"),
                None,
                Some(
                    "Add your user to the render and video groups: `sudo usermod -aG render,video \"$USER\"` and re-login."
                        .into(),
                ),
                Some(HelpTopic::Drivers),
            )),
            RenderNodeStatus::Missing => out.push(check(
                CheckCategory::Hardware,
                "GPU driver",
                CheckState::Warn,
                format!("{vendor_label} · no /dev/dri/renderD* node"),
                None,
                Some("Ensure kernel DRM graphics driver is loaded and reboot.".into()),
                Some(HelpTopic::Drivers),
            )),
        }
    } else if backend == "cpu" {
        out.push(check(
            CheckCategory::Hardware,
            "GPU driver",
            CheckState::Pass,
            "CPU-only mode configured (no GPU driver required)",
            None,
            None,
            None,
        ));
    } else {
        out.push(check(
            CheckCategory::Hardware,
            "GPU driver",
            CheckState::Warn,
            "No GPU driver or DRM render device detected",
            None,
            Some(
                "Install your GPU driver (see GPU Drivers guide) or switch to CPU mode (`brain config --backend cpu`)."
                    .into(),
            ),
            Some(HelpTopic::Drivers),
        ));
    }

    // GPU memory & desktop compositor sharing
    let mut gpu_detail = format!("{} MiB free", info.vram_free());
    for (name, mem) in &info.vram_clients {
        gpu_detail.push_str(&format!(" · {name} {mem}"));
    }
    let shared_desktop = !info.has_igpu || !cfg.renderer.eq_ignore_ascii_case("intel");
    let (gpu_state, gpu_extra, gpu_fix, gpu_topic) = if info.vram_total == 0 {
        if backend == "cpu" {
            (
                CheckState::Pass,
                Some("Running in CPU mode (configured in Settings)".into()),
                None,
                None,
            )
        } else {
            (
                CheckState::Warn,
                None,
                Some("No discrete VRAM detected. Switch Settings → Compute backend to CPU if this PC has no discrete GPU.".into()),
                Some(HelpTopic::Toolkits),
            )
        }
    } else if info.kwin_on_dgpu && !shared_desktop {
        (
            CheckState::Warn,
            Some("KWin is using discrete GPU memory".into()),
            Some(
                "Move the desktop compositor to the iGPU or set Desktop VRAM reserve ≥ 1,024 MiB."
                    .into(),
            ),
            Some(HelpTopic::Drivers),
        )
    } else if info.kwin_on_dgpu && cfg.vram_margin_mb < 1024 {
        (
            CheckState::Warn,
            Some("Desktop compositor shares this GPU".into()),
            Some("Set Desktop VRAM reserve ≥ 1,024 MiB (`brain config --vram-margin 2048` or `brain config --auto`).".into()),
            Some(HelpTopic::Drivers),
        )
    } else if info.kwin_on_dgpu {
        (
            CheckState::Pass,
            Some(format!(
                "Desktop shares this GPU · {} MiB reserved for desktop apps",
                cfg.vram_margin_mb
            )),
            None,
            None,
        )
    } else {
        (CheckState::Pass, None, None, None)
    };
    out.push(check(
        CheckCategory::Hardware,
        if gpu.is_empty() {
            if backend == "cpu" { "Compute" } else { "GPU" }
        } else {
            gpu
        },
        gpu_state,
        if info.vram_total == 0 {
            if backend == "cpu" {
                format!("CPU ({} threads)", info.cores)
            } else {
                "No discrete GPU VRAM detected".into()
            }
        } else {
            gpu_detail
        },
        gpu_extra,
        gpu_fix,
        gpu_topic,
    ));

    if info.vram_total > 0 {
        let usable = info.vram_usable();
        let reserve = cfg.vram_margin_mb;
        let budget = info.ai_vram_budget(reserve);
        let (state, detail, extra, fix, topic) = if reserve > 0 {
            let low = budget < 2048;
            (
                if low { CheckState::Warn } else { CheckState::Pass },
                format!(
                    "{} MiB AI budget · {} MiB reserve ({} MiB driver)",
                    budget, reserve, info.vram_reserved
                ),
                info.display_attached.then(|| "Display connected".into()),
                low.then(|| {
                    "Desktop reserve leaves < 2 GiB for inference. Lower VRAM reserve (`brain config --vram-margin 1024`)."
                        .into()
                }),
                low.then_some(HelpTopic::Config),
            )
        } else {
            (
                CheckState::Pass,
                format!(
                    "{} MiB usable · {} MiB driver · Default engine margin (512 MiB)",
                    usable, info.vram_reserved
                ),
                info.display_attached.then(|| "Display connected".into()),
                None,
                None,
            )
        };
        out.push(check(
            CheckCategory::Hardware,
            "VRAM budget",
            state,
            detail,
            extra,
            fix,
            topic,
        ));
    }

    // PCIe link speed
    let gen_now = num(&info.pcie_gen_now);
    let negotiated = num(&info.pcie_gen);
    let width_now = num(&info.pcie_width);
    let width_max = num(&info.pcie_width_max);
    let capable = info.pcie_gen_capable;
    let busy = info.gpu_util >= 50;
    if capable > 0 && gen_now > 0 {
        let link = format!("Gen {gen_now} ×{width_now} · Maximum Gen {capable} ×{width_max}");
        let (state, note, fix, topic) = if busy && gen_now < capable {
            (
                CheckState::Fail,
                Some(format!("Low link speed at {}% GPU usage", info.gpu_util)),
                Some("Switch OS power profile to Performance, check BIOS PCIe generation, or reseat the GPU.".into()),
                Some(HelpTopic::Troubleshooting),
            )
        } else if !busy && negotiated > 0 && negotiated < capable {
            (
                CheckState::Warn,
                Some(format!("Negotiated limit is Gen {negotiated}")),
                Some("Verify BIOS PCIe slot mode (Auto/Gen3/Gen4) and disable aggressive ASPM if decode is slow.".into()),
                Some(HelpTopic::Troubleshooting),
            )
        } else {
            (CheckState::Pass, None, None, None)
        };
        out.push(check(
            CheckCategory::Hardware,
            "PCIe link",
            state,
            link,
            note,
            fix,
            topic,
        ));
    }

    // Thermals (GPU & CPU)
    if info.power.gpu.temp_c.is_some() || info.power.cpu.temp_c.is_some() {
        let mut parts = Vec::new();
        if let Some(t) = info.power.gpu.temp_c {
            parts.push(format!("GPU {t:.0} °C"));
        }
        if let Some(t) = info.power.cpu.temp_c {
            parts.push(format!("CPU {t:.0} °C"));
        }
        let hot_fail = info.power.gpu.temp_c.is_some_and(|t| t >= 88.0)
            || info.power.cpu.temp_c.is_some_and(|t| t >= 95.0);
        let hot_warn = info.power.gpu.temp_c.is_some_and(|t| t >= 80.0)
            || info.power.cpu.temp_c.is_some_and(|t| t >= 85.0);
        let (t_state, t_fix, t_topic) = if hot_fail {
            (
                CheckState::Fail,
                Some("Thermal throttling risk. Check airflow/fans or lower GPU/CPU wattage limits on the Power tab.".into()),
                Some(HelpTopic::Troubleshooting),
            )
        } else if hot_warn {
            (
                CheckState::Warn,
                Some("Running warm. Consider capping GPU/CPU wattage on the Power tab (`brain power`).".into()),
                Some(HelpTopic::Config),
            )
        } else {
            (CheckState::Pass, None, None)
        };
        out.push(check(
            CheckCategory::Hardware,
            "Thermals",
            t_state,
            parts.join(" · "),
            None,
            t_fix,
            t_topic,
        ));
    }

    // =========================================================================
    // 3. Compute & Engines
    // =========================================================================
    let cuda_toolkit = has_cuda_toolkit();
    let nvrtc_linker = has_libnvrtc_in_linker();
    let nvcc_ver = detect_nvcc_version();
    let vulkan_ok = has_vulkan_loader();
    let hip_ok = has_rocm_hip();
    let mut rt_list = Vec::new();
    if cuda_toolkit {
        rt_list.push(match nvcc_ver {
            Some(ref v) => format!("CUDA {v}"),
            None => "CUDA".into(),
        });
    }
    if vulkan_ok {
        rt_list.push("Vulkan".into());
    }
    if hip_ok {
        rt_list.push("ROCm/HIP".into());
    }
    let rt_summary = if rt_list.is_empty() {
        "None detected".to_string()
    } else {
        rt_list.join(" · ")
    };

    let needs_cuda = backend == "cuda"
        || (backend == "auto" && is_nvidia && engine == crate::server::Engine::RustingStrata);
    let (rt_state, rt_detail, rt_extra, rt_fix, rt_topic) = if backend == "cpu" {
        (
            CheckState::Pass,
            "CPU mode (no GPU toolkit required)".into(),
            (!rt_list.is_empty()).then(|| format!("Installed: {rt_summary}")),
            None,
            None,
        )
    } else if needs_cuda {
        if !cuda_toolkit {
            (
                CheckState::Fail,
                "CUDA toolkit / NVRTC not found".into(),
                Some(format!("Other runtimes: {rt_summary}")),
                Some(
                    "Install the CUDA toolkit and run `sudo ldconfig`, or switch backend to Vulkan (`brain config --backend vulkan`)."
                        .into(),
                ),
                Some(HelpTopic::Toolkits),
            )
        } else if !nvrtc_linker {
            (
                CheckState::Warn,
                format!("CUDA found, but libnvrtc.so not in ldconfig cache ({rt_summary})"),
                None,
                Some(
                    "Add your CUDA lib64 dir to /etc/ld.so.conf.d/cuda.conf and run `sudo ldconfig`."
                        .into(),
                ),
                Some(HelpTopic::Toolkits),
            )
        } else {
            (
                CheckState::Pass,
                format!("NVRTC ready · {rt_summary}"),
                None,
                None,
                None,
            )
        }
    } else if backend == "vulkan" {
        if vulkan_ok {
            (
                CheckState::Pass,
                format!("Vulkan loader ready · {rt_summary}"),
                None,
                None,
                None,
            )
        } else {
            (
                CheckState::Fail,
                "Vulkan loader (libvulkan.so.1) not found".into(),
                None,
                Some("Install vulkan-icd-loader / libvulkan1 and your vendor Vulkan ICD.".into()),
                Some(HelpTopic::Toolkits),
            )
        }
    } else if backend == "hip" {
        if hip_ok {
            (
                CheckState::Pass,
                format!("ROCm / HIP ready · {rt_summary}"),
                None,
                None,
                None,
            )
        } else {
            (
                CheckState::Fail,
                "ROCm / HIP runtime (libamdhip64.so) not found".into(),
                None,
                Some("Install hip-runtime-amd / ROCm or switch backend to Vulkan (`brain config --backend vulkan`).".into()),
                Some(HelpTopic::Toolkits),
            )
        }
    } else if !rt_list.is_empty() {
        (
            CheckState::Pass,
            format!("Auto ({rt_summary})"),
            None,
            None,
            None,
        )
    } else {
        (
            CheckState::Warn,
            "No GPU compute runtime (CUDA, Vulkan, or ROCm) detected".into(),
            None,
            Some("Install CUDA, Vulkan, or ROCm, or switch backend to CPU (`brain config --backend cpu`).".into()),
            Some(HelpTopic::Toolkits),
        )
    };
    out.push(check(
        CheckCategory::Compute,
        "Compute runtime",
        rt_state,
        rt_detail,
        rt_extra,
        rt_fix,
        rt_topic,
    ));

    // Backend & multi-GPU config consistency
    if backend == "cuda" && !is_nvidia {
        out.push(check(
            CheckCategory::Compute,
            "Backend config",
            CheckState::Fail,
            "Backend is set to CUDA, but no NVIDIA driver is active",
            None,
            Some("Switch Settings → Compute backend to vulkan, hip, or cpu (`brain config --backend vulkan`).".into()),
            Some(HelpTopic::Toolkits),
        ));
    } else if backend == "hip" && !has_amd_pci {
        out.push(check(
            CheckCategory::Compute,
            "Backend config",
            CheckState::Warn,
            "Backend is set to ROCm/HIP, but no AMD GPU was detected",
            None,
            Some("Switch Settings → Compute backend to auto, cuda, vulkan, or cpu.".into()),
            Some(HelpTopic::Toolkits),
        ));
    } else if let Some(ref split) = cfg.layer_split
        && !split.trim().is_empty()
        && !cfg.gpu_devices.contains(',')
    {
        out.push(check(
            CheckCategory::Compute,
            "Multi-GPU split",
            CheckState::Warn,
            format!("layer_split = '{split}' configured with single device '{}'", cfg.gpu_devices),
            None,
            Some("Specify multiple devices (`brain config --device 0,1`) or clear split (`brain config --split auto`).".into()),
            Some(HelpTopic::Config),
        ));
    }

    // RustingStrata binary
    let strata_bin = cfg.rustingstrata_cmd();
    let strata_exists = std::path::Path::new(&strata_bin).is_file() || which(&strata_bin).is_some();
    let strata_ver = if strata_exists {
        binary_version(&strata_bin)
    } else {
        String::new()
    };
    let strata_active = engine == crate::server::Engine::RustingStrata;
    let (st_state, st_detail, st_extra, st_fix, st_topic) = if !strata_exists
        || strata_ver.is_empty()
    {
        if strata_active {
            (
                CheckState::Fail,
                format!("rustingstrata not found ({strata_bin})"),
                Some("Active engine for selected model".into()),
                Some("Install rustingstrata into ~/.local/bin/rustingstrata or set its path in Settings (`brain config --strata-bin <path>`).".into()),
                Some(HelpTopic::Engines),
            )
        } else {
            (
                CheckState::Pass,
                "Not installed (active model uses llama.cpp)".into(),
                None,
                None,
                None,
            )
        }
    } else {
        (
            CheckState::Pass,
            format!("{strata_ver} · backend {backend}"),
            Some(if strata_active {
                "Active engine".into()
            } else {
                "Secondary engine".into()
            }),
            None,
            None,
        )
    };
    out.push(check(
        CheckCategory::Compute,
        "RustingStrata",
        st_state,
        st_detail,
        st_extra,
        st_fix,
        st_topic,
    ));

    // llama.cpp (`llama-server` / `llama-puli`)
    let llama_active = engine == crate::server::Engine::LlamaServer;
    let llama_bin = if llama_active {
        cfg.llama_server_cmd_for(std::path::Path::new(&first_model))
    } else {
        cfg.llama_server_cmd_for(std::path::Path::new(""))
    };
    let llama_label = if llama_active {
        cfg.engine_label_for_model(std::path::Path::new(&first_model))
    } else {
        crate::server::LLAMA_SERVER_BIN
    };
    let llama_exists = std::path::Path::new(&llama_bin).is_file() || which(&llama_bin).is_some();
    let llama_ver = if llama_exists {
        binary_version(&llama_bin)
    } else {
        String::new()
    };
    let need_gpu = cfg.effective_llama_gpu_layers() > 0;
    let llama_devices = if llama_exists {
        crate::server::llama_gpu_devices(&llama_bin)
    } else {
        Vec::new()
    };
    let (ll_state, ll_detail, ll_extra, ll_fix, ll_topic) = if !llama_exists {
        if llama_active {
            let fix = if llama_label == crate::server::LLAMA_PULI_BIN {
                "TQ1_G models require the patched llama-puli binary. Install it or set its path in Settings (`brain config --puli-bin <path>`)."
            } else {
                "Install llama.cpp (`llama-server`) or set its path in Settings (`brain config --llama-bin <path>`)."
            };
            (
                CheckState::Fail,
                format!("{llama_label} not found ({llama_bin})"),
                Some("Active engine for selected model".into()),
                Some(fix.into()),
                Some(HelpTopic::Engines),
            )
        } else {
            (
                CheckState::Pass,
                "Not installed (optional; active model uses RustingStrata)".into(),
                None,
                None,
                None,
            )
        }
    } else if need_gpu && llama_devices.is_empty() {
        (
            if llama_active {
                CheckState::Fail
            } else {
                CheckState::Warn
            },
            if llama_ver.is_empty() {
                format!("{llama_label} · no GPU backend detected")
            } else {
                format!("{llama_label} · {llama_ver}")
            },
            Some("`--list-devices` returned no GPU devices".into()),
            Some("Rebuild/install llama-server with CUDA, Vulkan, or HIP support, or switch backend to CPU (`brain config --backend cpu`).".into()),
            Some(HelpTopic::Engines),
        )
    } else {
        let ver_text = if llama_ver.is_empty() {
            llama_bin.clone()
        } else {
            format!("{llama_label} · {llama_ver}")
        };
        let extra = if !need_gpu {
            "CPU mode (--n-gpu-layers 0)".to_string()
        } else {
            llama_devices.join(" · ")
        };
        (CheckState::Pass, ver_text, Some(extra), None, None)
    };
    out.push(check(
        CheckCategory::Compute,
        "llama.cpp",
        ll_state,
        ll_detail,
        ll_extra,
        ll_fix,
        ll_topic,
    ));

    // =========================================================================
    // 4. Models & Config
    // =========================================================================
    let cfg_path = Config::path();
    let state_writable = state_probe.as_deref().is_some_and(dir_writable);
    let log_parent = std::path::Path::new(&cfg.log_file)
        .parent()
        .and_then(existing_ancestor);
    let log_writable = log_parent.as_deref().is_some_and(dir_writable);
    let models_dir_exists = std::path::Path::new(&cfg.models_dir).is_dir();
    let missing_extra_dirs: Vec<&String> = cfg
        .extra_models_dirs
        .iter()
        .filter(|d| !std::path::Path::new(d.as_str()).is_dir())
        .collect();
    let missing_bench_prompt = cfg
        .bench_prompt_file
        .as_deref()
        .filter(|p| !p.trim().is_empty())
        .filter(|p| !std::path::Path::new(p).is_file());
    let base_count = found
        .iter()
        .filter(|m| m.kind == crate::models::Kind::Base)
        .count();

    let (dir_state, dir_detail, dir_extra, dir_fix, dir_topic) = if !state_writable || !log_writable
    {
        (
            CheckState::Fail,
            "State or log directory is not writable".into(),
            Some(format!("state_dir {} · log_file {}", cfg.state_dir, cfg.log_file)),
            Some("Fix directory permissions or change log_file in Settings (`brain config --log-file <path>`).".into()),
            Some(HelpTopic::Config),
        )
    } else if !models_dir_exists {
        (
            CheckState::Warn,
            format!("Models folder missing · {}", cfg.models_dir),
            Some(format!("Config {}", cfg_path.display())),
            Some(format!(
                "Create the folder (`mkdir -p {}`) or point Brain at your GGUF folder (`brain models dir set <dir>`).",
                cfg.models_dir
            )),
            Some(HelpTopic::Models),
        )
    } else if !missing_extra_dirs.is_empty() {
        (
            CheckState::Warn,
            format!("{} extra model folder(s) missing", missing_extra_dirs.len()),
            Some(
                missing_extra_dirs
                    .iter()
                    .map(|s| s.as_str())
                    .collect::<Vec<_>>()
                    .join(", "),
            ),
            Some("Remove stale folders via Models tab or `brain models dir remove <dir>`.".into()),
            Some(HelpTopic::Models),
        )
    } else if let Some(prompt_path) = missing_bench_prompt {
        (
            CheckState::Warn,
            format!("Custom bench prompt file missing · {prompt_path}"),
            None,
            Some("Restore the prompt file or reset to built-in (`brain config --bench-prompt default`).".into()),
            Some(HelpTopic::Config),
        )
    } else {
        (
            CheckState::Pass,
            format!(
                "{base_count} {} · {} {}",
                if base_count == 1 { "model" } else { "models" },
                adapters.len(),
                if adapters.len() == 1 {
                    "adapter"
                } else {
                    "adapters"
                }
            ),
            Some(format!("{} · {}", cfg.models_dir, cfg_path.display())),
            None,
            None,
        )
    };
    out.push(check(
        CheckCategory::Models,
        "Config & folders",
        dir_state,
        dir_detail,
        dir_extra,
        dir_fix,
        dir_topic,
    ));

    // Active model, shard completeness & KV compatibility
    let model_ok = !model_path.is_empty() && std::path::Path::new(&model_path).is_file();
    let found_model = found
        .iter()
        .find(|m| m.path == std::path::Path::new(&model_path));
    let shards = found_model.map(|m| m.shards.len()).unwrap_or(1);
    let expected_shards = expected_shard_count(&first_model);
    let missing_shards = expected_shards.is_some_and(|exp| shards < exp);
    let unsupported_llama_kv = llama_active && crate::server::map_llama_kv(&serve.kv).is_none();

    let mut model_notes = Vec::new();
    if info.model_size > 0 {
        let mut sz = size_text(gib(info.model_size));
        if let Some(pct) = info.model_cached_pct {
            sz.push_str(&format!(" ({pct}% in RAM cache)"));
        }
        model_notes.push(sz);
    }
    model_notes.push(format!(
        "Engine {}",
        cfg.engine_label_for_model(std::path::Path::new(&first_model))
    ));
    if unsupported_llama_kv {
        model_notes.push(format!("Unsupported KV '{}' for llama-server", serve.kv));
    }

    let (m_state, m_detail, m_fix, m_topic) = if !model_ok {
        (
            CheckState::Fail,
            if model_path.is_empty() {
                "No base model selected".into()
            } else {
                format!("Missing model file · {model_path}")
            },
            Some("Place a .gguf model in your models folder and select it on Models, or run `brain models add <file.gguf> --select`.".into()),
            Some(HelpTopic::Models),
        )
    } else if missing_shards {
        (
            CheckState::Fail,
            format!(
                "{} · incomplete split ({shards} of {} shards found)",
                cfg.profile_model_id(&serve),
                expected_shards.unwrap_or(shards)
            ),
            Some("Download all remaining GGUF shard files into the same directory.".into()),
            Some(HelpTopic::Models),
        )
    } else if unsupported_llama_kv {
        (
            CheckState::Fail,
            format!(
                "{} · KV '{}' unsupported by llama-server",
                cfg.profile_model_id(&serve),
                serve.kv
            ),
            Some(
                "Edit the active profile to use f16, q8, or q4 KV cache, or regenerate profiles."
                    .into(),
            ),
            Some(HelpTopic::Config),
        )
    } else {
        (
            CheckState::Pass,
            format!(
                "{} · {shards} {}",
                cfg.profile_model_id(&serve),
                if shards == 1 { "file" } else { "shards" }
            ),
            None,
            None,
        )
    };
    out.push(check(
        CheckCategory::Models,
        "Active model",
        m_state,
        m_detail,
        (!model_notes.is_empty()).then(|| model_notes.join(" · ")),
        m_fix,
        m_topic,
    ));

    // Draft head (MTP / DFlash)
    let mtp = cfg.mtp_enabled(&serve);
    let head = if llama_active {
        cfg.profile_draft_model(&serve)
    } else {
        cfg.profile_mtp_model(&serve)
            .or_else(|| cfg.profile_draft_model(&serve))
    };
    let dup_draft = llama_active
        && crate::models::has_duplicate_draft(&found, std::path::Path::new(&first_model));
    let (draft_state, draft_detail, draft_extra, draft_fix, draft_topic) = if mtp && head.is_none()
    {
        (
            CheckState::Warn,
            "Enabled on profile, but no draft file found".into(),
            None,
            Some("Place companion mtp-*.gguf / dflash-*.gguf beside the model, set it in Models → Edit, or turn MTP off on the profile.".into()),
            Some(HelpTopic::Models),
        )
    } else if dup_draft {
        (
            CheckState::Warn,
            head.as_deref()
                .map(|p| format!("{p} (×{})", cfg.effective_mtp_drafts(&serve)))
                .unwrap_or_else(|| "Duplicate draft file".into()),
            Some("Multiple matching draft copies found (clean filename selected)".into()),
            Some("Remove the duplicate draft GGUF copy from your models folder.".into()),
            Some(HelpTopic::Models),
        )
    } else if mtp {
        (
            CheckState::Pass,
            format!(
                "{} (×{})",
                head.unwrap_or_default(),
                cfg.effective_mtp_drafts(&serve)
            ),
            None,
            None,
            None,
        )
    } else {
        (CheckState::Pass, "Disabled".into(), None, None, None)
    };
    out.push(check(
        CheckCategory::Models,
        "Draft head",
        draft_state,
        draft_detail,
        draft_extra,
        draft_fix,
        draft_topic,
    ));

    // Vision projector (mmproj)
    let mmproj = cfg.profile_mmproj_model(&serve);
    let (vis_state, vis_detail, vis_fix, vis_topic) = match (cfg.vision, mmproj) {
        (true, None) => (
            CheckState::Warn,
            "Vision enabled, but no mmproj GGUF found".into(),
            Some(
                "Place mmproj-*.gguf beside the model, set it in Models → Edit, or disable Vision."
                    .into(),
            ),
            Some(HelpTopic::Models),
        ),
        (on, Some(path)) => {
            let fname = std::path::Path::new(&path)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(&path);
            (
                CheckState::Pass,
                format!(
                    "{fname} · {}",
                    if on { "enabled" } else { "available (off)" }
                ),
                None,
                None,
            )
        }
        (false, None) => (CheckState::Pass, "Text only (no mmproj)".into(), None, None),
    };
    out.push(check(
        CheckCategory::Models,
        "Vision projector",
        vis_state,
        vis_detail,
        None,
        vis_fix,
        vis_topic,
    ));

    // LoRA adapters
    let loras = cfg.profile_lora(&serve);
    if !loras.is_empty() {
        let missing_loras: Vec<&String> = loras
            .iter()
            .filter(|p| !std::path::Path::new(p.as_str()).is_file())
            .collect();
        let names: Vec<String> = loras
            .iter()
            .map(|p| {
                std::path::Path::new(p)
                    .file_stem()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_default()
            })
            .collect();
        let did_not_fit = info
            .last_error
            .as_deref()
            .map(|e| e.to_lowercase().contains("out of memory") || e.contains("VRAM margin"))
            .unwrap_or(false)
            && info.server.is_none();
        let (l_state, l_extra, l_fix, l_topic) = if !missing_loras.is_empty() {
            (
                CheckState::Fail,
                Some(format!(
                    "{} adapter file(s) missing on disk",
                    missing_loras.len()
                )),
                Some(
                    "Restore the missing adapter file(s) in lora_dir or disable them on Models."
                        .into(),
                ),
                Some(HelpTopic::Models),
            )
        } else if did_not_fit {
            (
                CheckState::Fail,
                Some("Last launch ran out of VRAM with adapters active".into()),
                Some(
                    "Disable an adapter, lower context size, or switch to a smaller KV format."
                        .into(),
                ),
                Some(HelpTopic::Troubleshooting),
            )
        } else {
            (
                CheckState::Pass,
                info.lora_vram_mb.map(|mb| format!("{mb} MB of VRAM")),
                None,
                None,
            )
        };
        out.push(check(
            CheckCategory::Models,
            "LoRA adapters",
            l_state,
            format!("LoRA ({}) · {}", loras.len(), names.join(", ")),
            l_extra,
            l_fix,
            l_topic,
        ));
    }

    // Calibration (RustingStrata)
    if strata_active {
        let calibration = format!(
            "{}/.cache/rusting_strata/strata-{}.json",
            home(),
            cfg.profile_model_id(&serve)
        );
        let calibrated = std::path::Path::new(&calibration).exists()
            || std::fs::read_dir(format!("{}/.cache/rusting_strata", home()))
                .ok()
                .map(|dir| {
                    dir.filter_map(|e| e.ok()).any(|e| {
                        e.file_name()
                            .to_str()
                            .map(|n| {
                                n.starts_with(&format!("strata-{}", cfg.profile_model_id(&serve)))
                            })
                            .unwrap_or(false)
                    })
                })
                .unwrap_or(false);
        out.push(check(
            CheckCategory::Models,
            "Calibration",
            if calibrated {
                CheckState::Pass
            } else {
                CheckState::Warn
            },
            if calibrated {
                "Calibration found"
            } else {
                "No calibration file for this model"
            },
            Some(calibration),
            (!calibrated).then(|| {
                format!(
                    "Run `rustingstrata calibrate --model {}` or click Calibrate on the Tune tab.",
                    if first_model.is_empty() {
                        "<model.gguf>"
                    } else {
                        &first_model
                    }
                )
            }),
            (!calibrated).then_some(HelpTopic::Engines),
        ));
    }

    // Profiles vs hardware
    let measured = cfg.profiles.iter().filter(|p| p.is_measured()).count();
    let gpu_mismatch = !gpu.is_empty()
        && ((cfg.gpu_profile.is_empty() && info.vram_total >= 8000)
            || (!cfg.gpu_profile.is_empty() && cfg.gpu_profile != gpu));
    let (p_state, p_detail, p_extra, p_fix, p_topic) = if cfg.profiles.is_empty() {
        (
            CheckState::Fail,
            "No profiles configured for this model".into(),
            None,
            Some("Run `brain profiles generate --replace` or open Tune to generate starter profiles.".into()),
            Some(HelpTopic::Config),
        )
    } else if gpu_mismatch {
        (
            CheckState::Warn,
            if cfg.gpu_profile.is_empty() {
                format!("{} profiles · Default starter table", cfg.profiles.len())
            } else {
                format!(
                    "{} profiles for {} · {} benchmarked",
                    cfg.profiles.len(),
                    cfg.gpu_profile,
                    measured
                )
            },
            Some(format!("Current GPU is {gpu}")),
            Some(format!(
                "Run `brain profiles generate --replace` or open Tune to generate profiles for {gpu}."
            )),
            Some(HelpTopic::Config),
        )
    } else {
        (
            CheckState::Pass,
            if cfg.gpu_profile.is_empty() {
                format!("{} profiles · {} benchmarked", cfg.profiles.len(), measured)
            } else {
                format!(
                    "{} profiles for {} · {} benchmarked",
                    cfg.profiles.len(),
                    cfg.gpu_profile,
                    measured
                )
            },
            (measured == 0)
                .then(|| "Run Auto-Tune once weights are ready to measure speeds".into()),
            None,
            None,
        )
    };
    out.push(check(
        CheckCategory::Models,
        "Profiles",
        p_state,
        p_detail,
        p_extra,
        p_fix,
        p_topic,
    ));

    // =========================================================================
    // 5. Server & Network
    // =========================================================================
    let stats = crate::stats::fetch(&cfg.addr);
    match (&info.server, &stats) {
        (Some(s), Some(_)) => out.push(check(
            CheckCategory::Server,
            "Server",
            CheckState::Pass,
            format!("http://{}", cfg.addr),
            Some(format!(
                "{} · PID {} · {}",
                s.profile.as_deref().unwrap_or("Custom"),
                s.pid,
                s.binary
            )),
            None,
            None,
        )),
        (Some(s), None) => out.push(check(
            CheckCategory::Server,
            "Server",
            CheckState::Warn,
            format!("http://{} · PID {} waiting for HTTP stats", cfg.addr, s.pid),
            Some(s.binary.clone()),
            Some("Wait for model loading to finish or check Logs for startup errors.".into()),
            Some(HelpTopic::Troubleshooting),
        )),
        (None, Some(_)) => out.push(check(
            CheckCategory::Server,
            "Server",
            CheckState::Pass,
            format!("http://{}", cfg.addr),
            Some("Responding · external or non-local process".into()),
            None,
            None,
        )),
        (None, None) => match std::net::TcpListener::bind(&cfg.addr) {
            Ok(_listener) => out.push(check(
                CheckCategory::Server,
                "Server",
                CheckState::Warn,
                format!("http://{} · Offline (port available)", cfg.addr),
                None,
                Some("Start the server from the Profiles tab or run `brain serve`.".into()),
                Some(HelpTopic::QuickStart),
            )),
            Err(err) if err.kind() == std::io::ErrorKind::AddrInUse => out.push(check(
                CheckCategory::Server,
                "Server & port",
                CheckState::Fail,
                format!("Port {} is already in use by another process", cfg.addr),
                None,
                Some("Inspect with `ss -tlnp`, stop the conflicting service, or change Settings → Bind address (`brain config --addr 127.0.0.1:8081`).".into()),
                Some(HelpTopic::Troubleshooting),
            )),
            Err(err) => out.push(check(
                CheckCategory::Server,
                "Server & port",
                CheckState::Fail,
                format!("Cannot bind {} ({err})", cfg.addr),
                None,
                Some("Set a valid local bind address in Settings (`brain config --addr 127.0.0.1:8080`).".into()),
                Some(HelpTopic::Config),
            )),
        },
    }

    // Last server error from serve.log (diagnosed with targeted fix)
    if let Some(ref err) = info.last_error
        && info.server.is_none()
    {
        let (err_state, err_fix, err_topic) = suggest_log_error_fix(err);
        out.push(check(
            CheckCategory::Server,
            "Last server error",
            err_state,
            err.clone(),
            Some(cfg.log_file.clone()),
            Some(err_fix.to_string()),
            Some(err_topic),
        ));
    }

    // Live VRAM headroom
    let server_mib: u64 = info.server_vram();
    if server_mib > 0 && info.vram_usable() > 0 {
        let free = info.vram_free();
        let target_floor = cfg.effective_vram_margin(&serve).max(512);
        let state = if free >= target_floor {
            CheckState::Pass
        } else if free >= 512 {
            CheckState::Warn
        } else {
            CheckState::Fail
        };
        let low = free < target_floor;
        out.push(check(
            CheckCategory::Server,
            "VRAM headroom",
            state,
            format!(
                "{free} MiB free · Server using {server_mib} MiB · Target reserve {target_floor} MiB"
            ),
            low.then(|| format!("Below {target_floor} MiB reserve target")),
            low.then(|| {
                "Lower context size, pick a smaller KV format (q4/q2), or raise Desktop VRAM reserve in Settings."
                    .into()
            }),
            low.then_some(HelpTopic::Troubleshooting),
        ));
    }

    // Decode speed vs benchmark
    if let Some(expected) = info
        .server
        .as_ref()
        .and_then(|s| s.profile.as_deref())
        .and_then(|name| cfg.profile(name))
        .map(|p| p.decode_tok_s)
        && expected > 0.
        && let Some(stats) = &stats
        && stats.decode_rate() > 0.
    {
        let recent = stats.decode_rate();
        let share = recent * 100. / expected;
        let slow = share < 85.;
        out.push(check(
            CheckCategory::Server,
            "Decode speed",
            if share < 60. {
                CheckState::Fail
            } else if slow {
                CheckState::Warn
            } else {
                CheckState::Pass
            },
            format!("{recent:.1} tok/s · Profile benchmark {expected:.1} tok/s"),
            slow.then(|| format!("{share:.0}% of benchmark")),
            slow.then(|| {
                "Check PCIe link speed under load, GPU/CPU thermals on Power, or re-run calibration / Auto-Tune."
                    .into()
            }),
            slow.then_some(HelpTopic::Troubleshooting),
        ));
    }

    // =========================================================================
    // 6. Integrations (OpenCode)
    // =========================================================================
    let opencode_custom = cfg.opencode_config_path.as_deref();
    let opencode = cfg.opencode_config_path_buf().to_string_lossy().to_string();
    let mut base_url = String::new();
    let mut model = String::new();
    let mut model_ids: Vec<String> = Vec::new();
    let mut effort = String::new();
    let mut opencode_json_err: Option<String> = None;

    match std::fs::read_to_string(&opencode) {
        Ok(text) if !text.trim().is_empty() => {
            match serde_json::from_str::<serde_json::Value>(&text) {
                Ok(json) => {
                    if let Some(p) = json.get("providers").and_then(|p| p.get("strata")) {
                        base_url = p
                            .get("settings")
                            .and_then(|s| s.get("baseURL"))
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        if let Some(models) = p.get("models").and_then(|m| m.as_object()) {
                            model_ids = models.keys().cloned().collect();
                            if let Some((id, m)) = models.iter().next() {
                                model = id.clone();
                                effort = m
                                    .get("capabilities")
                                    .and_then(|c| c.get("reasoning"))
                                    .and_then(|r| r.get("effort"))
                                    .and_then(|e| e.as_array())
                                    .map(|a| {
                                        a.iter()
                                            .filter_map(|v| v.as_str())
                                            .collect::<Vec<_>>()
                                            .join(", ")
                                    })
                                    .unwrap_or_default();
                            }
                        }
                    }
                }
                Err(e) => {
                    opencode_json_err = Some(e.to_string());
                }
            }
        }
        _ => {}
    }

    let wanted = format!("http://{}/v1", cfg.addr);
    let server_running = info.server.is_some() || stats.is_some();
    let server_ready = stats.as_ref().is_some_and(|s| s.is_ready());
    let backup_active = crate::opencode::has_backup();
    let active_model = crate::opencode::active_model_with(opencode_custom);
    let model_detail = format!(
        "{model}{}",
        if effort.is_empty() {
            String::new()
        } else {
            format!(" · Effort {effort}")
        }
    );

    if let Some(parse_err) = opencode_json_err {
        out.push(check(
            CheckCategory::Integrations,
            "OpenCode",
            CheckState::Fail,
            format!("Invalid JSON in {opencode}"),
            Some(parse_err),
            Some(
                "Fix JSON syntax in opencode.json or run `brain sync --revert` if a backup exists."
                    .into(),
            ),
            Some(HelpTopic::OpenCode),
        ));
    } else if !server_running {
        if backup_active {
            out.push(check(
                CheckCategory::Integrations,
                "OpenCode",
                CheckState::Warn,
                "Pending revert (server offline)",
                None,
                Some("Run `brain stop` or `brain sync --revert` to restore your previous OpenCode config.".into()),
                Some(HelpTopic::OpenCode),
            ));
        } else if cfg.opencode_auto && base_url.is_empty() {
            out.push(check(
                CheckCategory::Integrations,
                "OpenCode",
                CheckState::Pass,
                "Auto-configure on ready",
                Some("Adds strata provider and switches model when server is ready".into()),
                None,
                None,
            ));
        } else if base_url == wanted {
            let extra = if cfg.opencode_auto {
                format!("{model_detail} · Auto-configure on ready · Reverts on stop")
            } else {
                model_detail.clone()
            };
            out.push(check(
                CheckCategory::Integrations,
                "OpenCode",
                CheckState::Pass,
                base_url.clone(),
                Some(extra),
                None,
                None,
            ));
        } else if !base_url.is_empty() {
            out.push(check(
                CheckCategory::Integrations,
                "OpenCode",
                CheckState::Fail,
                base_url.clone(),
                Some(format!("Expected {wanted}")),
                Some(
                    "Run `brain sync` to update OpenCode baseURL to match Brain's server address."
                        .into(),
                ),
                Some(HelpTopic::OpenCode),
            ));
        } else {
            out.push(check(
                CheckCategory::Integrations,
                "OpenCode",
                CheckState::Warn,
                "Strata provider missing",
                Some(opencode.clone()),
                Some("Run `brain sync` or enable OpenCode auto-sync in Settings.".into()),
                Some(HelpTopic::OpenCode),
            ));
        }
    } else if !server_ready && cfg.opencode_auto && !backup_active {
        out.push(check(
            CheckCategory::Integrations,
            "OpenCode",
            CheckState::Pass,
            "Waiting for server ready",
            Some("Will configure OpenCode once loading finishes".into()),
            None,
            None,
        ));
    } else if base_url.is_empty() {
        out.push(check(
            CheckCategory::Integrations,
            "OpenCode",
            CheckState::Warn,
            "Strata provider missing",
            Some(opencode.clone()),
            Some("Run `brain sync` to register the strata provider in OpenCode.".into()),
            Some(HelpTopic::OpenCode),
        ));
    } else if base_url == wanted {
        let running_model = stats
            .as_ref()
            .map(|s| s.model.as_str())
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| cfg.profile_model_id(&serve));
        let expected_model = format!("strata/{running_model}");
        if server_ready && !model_ids.iter().any(|id| id == &running_model) {
            out.push(check(
                CheckCategory::Integrations,
                "OpenCode",
                CheckState::Warn,
                format!("Model missing in OpenCode · Expected {running_model}"),
                None,
                Some("Run `brain sync` to register the active model in OpenCode.".into()),
                Some(HelpTopic::OpenCode),
            ));
        } else if cfg.opencode_auto && active_model.as_deref() != Some(expected_model.as_str()) {
            out.push(check(
                CheckCategory::Integrations,
                "OpenCode",
                CheckState::Warn,
                format!(
                    "Active model is {} · Expected {expected_model}",
                    active_model.as_deref().unwrap_or("unset")
                ),
                None,
                Some("Run `brain sync` to switch OpenCode to the active model.".into()),
                Some(HelpTopic::OpenCode),
            ));
        } else {
            out.push(check(
                CheckCategory::Integrations,
                "OpenCode",
                CheckState::Pass,
                base_url.clone(),
                Some(model_detail),
                None,
                None,
            ));
        }
    } else {
        out.push(check(
            CheckCategory::Integrations,
            "OpenCode",
            CheckState::Fail,
            base_url.clone(),
            Some(format!("Expected {wanted}")),
            Some("Run `brain sync` to align OpenCode baseURL with Brain.".into()),
            Some(HelpTopic::OpenCode),
        ));
    }

    let check_opencode_limits =
        server_ready || (!cfg.opencode_auto && !base_url.is_empty()) || backup_active;

    if check_opencode_limits {
        let limit = crate::opencode::context_limit_with(opencode_custom);
        let running_ctx = info.server.as_ref().and_then(|s| s.ctx);
        match (limit, running_ctx) {
            (Some(limit), Some(ctx)) if limit != ctx as u64 => {
                out.push(check(
                    CheckCategory::Integrations,
                    "OpenCode context",
                    CheckState::Warn,
                    format!("OpenCode {limit} · Server {ctx}"),
                    None,
                    Some("Run `brain sync` to update OpenCode context limit.".into()),
                    Some(HelpTopic::OpenCode),
                ));
            }
            (Some(limit), Some(ctx)) => {
                out.push(check(
                    CheckCategory::Integrations,
                    "OpenCode context",
                    CheckState::Pass,
                    format!("OpenCode {limit} · Server {ctx}"),
                    None,
                    None,
                    None,
                ));
            }
            (None, _) => {
                out.push(check(
                    CheckCategory::Integrations,
                    "OpenCode context",
                    CheckState::Warn,
                    "Missing context limit",
                    None,
                    Some("Run `brain sync` to set the context limit.".into()),
                    Some(HelpTopic::OpenCode),
                ));
            }
            _ => {}
        }

        let running_vision = info
            .server
            .as_ref()
            .map(|s| s.vision)
            .unwrap_or_else(|| cfg.vision && cfg.profile_mmproj_model(&serve).is_some());
        let told = crate::opencode::takes_images_with(opencode_custom);
        match (running_vision, told) {
            (false, false) => out.push(check(
                CheckCategory::Integrations,
                "OpenCode images",
                CheckState::Pass,
                "Text only",
                None,
                None,
                None,
            )),
            (true, true) => out.push(check(
                CheckCategory::Integrations,
                "OpenCode images",
                CheckState::Pass,
                "Text and images",
                None,
                None,
                None,
            )),
            (false, true) => out.push(check(
                CheckCategory::Integrations,
                "OpenCode images",
                CheckState::Warn,
                "OpenCode accepts images without a server projector",
                None,
                Some("Run `brain sync` to disable image input in OpenCode.".into()),
                Some(HelpTopic::OpenCode),
            )),
            (true, false) => out.push(check(
                CheckCategory::Integrations,
                "OpenCode images",
                CheckState::Warn,
                "Image input disabled in OpenCode",
                None,
                Some("Run `brain sync` to enable image input in OpenCode.".into()),
                Some(HelpTopic::OpenCode),
            )),
        }

        let output = crate::opencode::output_limit_with(opencode_custom);
        let running_profile = info
            .server
            .as_ref()
            .and_then(|s| {
                if let Some(name) = &s.profile
                    && let Some(found) = cfg.profile(name)
                {
                    return Some(found);
                }
                match (s.ctx, s.kv.as_deref(), s.chunk) {
                    (Some(ctx), Some(kv), Some(chunk))
                        if s.engine == crate::server::Engine::LlamaServer =>
                    {
                        cfg.profiles.iter().find(|p| {
                            p.ctx.max(512) == ctx
                                && crate::server::map_llama_kv(&p.kv)
                                    .is_some_and(|mk| mk.eq_ignore_ascii_case(kv))
                                && crate::server::llama_batch_sizes(p).0 == chunk
                        })
                    }
                    (Some(ctx), Some(kv), Some(chunk)) => cfg.profile_of(ctx, kv, chunk, s.mtp),
                    _ => None,
                }
            })
            .or_else(|| cfg.profile(&cfg.serve_profile));
        let wanted_output = running_profile.map(|p| cfg.opencode_output(p));
        match (output, wanted_output) {
            (Some(output), Some(wanted)) if output != wanted as u64 => out.push(check(
                CheckCategory::Integrations,
                "OpenCode output",
                CheckState::Warn,
                format!("OpenCode {output} · Profile {wanted}"),
                None,
                Some("Run `brain sync` to update OpenCode output cap.".into()),
                Some(HelpTopic::OpenCode),
            )),
            (Some(output), Some(_)) => out.push(check(
                CheckCategory::Integrations,
                "OpenCode output",
                CheckState::Pass,
                format!("{output} tokens per reply"),
                None,
                None,
                None,
            )),
            (None, _) => out.push(check(
                CheckCategory::Integrations,
                "OpenCode output",
                CheckState::Warn,
                "Missing output limit",
                None,
                Some("Run `brain sync` to set the reply token limit.".into()),
                Some(HelpTopic::OpenCode),
            )),
            (_, None) => {}
        }
    }

    out
}

/// The home directory of the user we run as.
fn home() -> String {
    crate::config::user_home()
}

fn binary_version(bin: &str) -> String {
    Command::new(bin)
        .arg("--version")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| {
            let stdout = String::from_utf8_lossy(&o.stdout);
            let src = if stdout.trim().is_empty() {
                String::from_utf8_lossy(&o.stderr)
            } else {
                stdout
            };
            src.lines().next().unwrap_or("").trim().to_string()
        })
        .unwrap_or_default()
}

fn parse_os_pretty_name(os_release: &str) -> Option<String> {
    for line in os_release.lines() {
        if let Some(rest) = line.strip_prefix("PRETTY_NAME=") {
            let cleaned = rest.trim().trim_matches('"').trim_matches('\'');
            if !cleaned.is_empty() {
                return Some(cleaned.to_string());
            }
        }
    }
    None
}

fn parse_nvidia_smi_cuda_version(output: &str) -> Option<String> {
    let idx = output.find("CUDA Version:")?;
    let rest = &output[idx + "CUDA Version:".len()..];
    let token = rest.split_whitespace().next()?;
    let cleaned = token.trim_matches('|').trim();
    (!cleaned.is_empty()).then(|| cleaned.to_string())
}

fn detect_nvcc_version() -> Option<String> {
    let mut candidates: Vec<String> = Vec::new();
    if let Some(p) = which("nvcc") {
        candidates.push(p);
    }
    if let Ok(cuda_home) = std::env::var("CUDA_HOME") {
        candidates.push(format!("{}/bin/nvcc", cuda_home.trim_end_matches('/')));
    }
    candidates.push("/opt/cuda/bin/nvcc".into());
    candidates.push("/usr/local/cuda/bin/nvcc".into());
    for bin in candidates {
        if !std::path::Path::new(&bin).is_file() {
            continue;
        }
        if let Ok(o) = Command::new(&bin).arg("--version").output()
            && o.status.success()
        {
            let text = String::from_utf8_lossy(&o.stdout);
            if let Some(idx) = text.find("release ") {
                let ver = text[idx + "release ".len()..]
                    .split([',', ' ', '\n'])
                    .next()
                    .unwrap_or("")
                    .trim();
                if !ver.is_empty() {
                    return Some(ver.to_string());
                }
            }
        }
    }
    None
}

fn has_drm_vendor(hex_vendor: &str) -> bool {
    let Ok(entries) = std::fs::read_dir("/sys/class/drm") else {
        return false;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if !name.starts_with("card") || name.contains('-') {
            continue;
        }
        if let Ok(v) = std::fs::read_to_string(entry.path().join("device/vendor"))
            && v.trim().eq_ignore_ascii_case(hex_vendor)
        {
            return true;
        }
    }
    false
}

enum RenderNodeStatus {
    Accessible(String),
    Denied(String),
    Missing,
}

fn render_node_status() -> RenderNodeStatus {
    let Ok(entries) = std::fs::read_dir("/dev/dri") else {
        return RenderNodeStatus::Missing;
    };
    let mut nodes: Vec<std::path::PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("renderD"))
        })
        .collect();
    nodes.sort();
    let Some(first) = nodes.first() else {
        return RenderNodeStatus::Missing;
    };
    for node in &nodes {
        if path_rw(node) {
            return RenderNodeStatus::Accessible(node.to_string_lossy().to_string());
        }
    }
    RenderNodeStatus::Denied(first.to_string_lossy().to_string())
}

fn path_rw(path: &std::path::Path) -> bool {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let Ok(c_path) = CString::new(path.as_os_str().as_bytes()) else {
        return false;
    };
    unsafe { libc::access(c_path.as_ptr(), libc::R_OK | libc::W_OK) == 0 }
}

fn dir_writable(path: &std::path::Path) -> bool {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let Ok(c_path) = CString::new(path.as_os_str().as_bytes()) else {
        return false;
    };
    unsafe { libc::access(c_path.as_ptr(), libc::W_OK | libc::X_OK) == 0 }
}

fn existing_ancestor(path: &std::path::Path) -> Option<std::path::PathBuf> {
    let mut cur = path;
    loop {
        if cur.exists() {
            return Some(cur.to_path_buf());
        }
        cur = cur.parent()?;
    }
}

#[allow(clippy::unnecessary_cast)]
fn free_disk_bytes(path: &std::path::Path) -> Option<(u64, u64, u64)> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let c_path = CString::new(path.as_os_str().as_bytes()).ok()?;
    let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::statvfs(c_path.as_ptr(), &mut stat) };
    if rc != 0 {
        return None;
    }
    let frsize = if stat.f_frsize > 0 {
        stat.f_frsize as u64
    } else {
        stat.f_bsize as u64
    };
    let avail = (stat.f_bavail as u64).saturating_mul(frsize);
    let total = (stat.f_blocks as u64).saturating_mul(frsize);
    let fsid = stat.f_fsid as u64;
    Some((avail, total, fsid))
}

#[allow(clippy::unnecessary_cast)]
fn open_file_limit() -> Option<(u64, u64)> {
    let mut lim = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    let rc = unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut lim) };
    if rc != 0 {
        return None;
    }
    Some((lim.rlim_cur as u64, lim.rlim_max as u64))
}

fn detect_ld_preload_proxy(val: Option<&str>) -> Option<String> {
    let raw = val?.trim();
    if raw.is_empty() {
        return None;
    }
    let lower = raw.to_ascii_lowercase();
    for needle in ["proxychains", "torsocks", "tsocks"] {
        if lower.contains(needle) {
            return Some(needle.to_string());
        }
    }
    None
}

fn expected_shard_count(path: &str) -> Option<usize> {
    let stem = std::path::Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())?;
    let lower = stem.to_ascii_lowercase();
    let (_, total_str) = lower.rsplit_once("-of-")?;
    if total_str.len() < 2 || !total_str.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let total = total_str.parse::<usize>().ok()?;
    (total > 1).then_some(total)
}

fn suggest_log_error_fix(err: &str) -> (CheckState, &'static str, HelpTopic) {
    let lower = err.to_ascii_lowercase();
    if lower.contains("out of memory")
        || lower.contains("vram margin")
        || lower.contains("failed to allocate")
        || lower.contains("oom")
    {
        (
            CheckState::Fail,
            "Out of VRAM/RAM. Reduce context size, switch KV to q4/q2, enable HostKV, lower chunk to 256, or disable LoRA/MTP.",
            HelpTopic::Troubleshooting,
        )
    } else if lower.contains("nvrtc")
        || lower.contains("libnvrtc")
        || lower.contains("cuda")
        || lower.contains("no cuda-capable")
    {
        (
            CheckState::Fail,
            "CUDA/NVRTC runtime error. Verify CUDA toolkit (`ldconfig -p | grep nvrtc`), NVIDIA driver, or switch backend to Vulkan.",
            HelpTopic::Toolkits,
        )
    } else if lower.contains("address already in use") || lower.contains("eaddrinuse") {
        (
            CheckState::Fail,
            "Port conflict. Stop the service holding the port (`ss -tlnp`) or change Settings → Bind address.",
            HelpTopic::Troubleshooting,
        )
    } else if lower.contains("--mmproj") || lower.contains("mmproj") {
        (
            CheckState::Warn,
            "Vision projector required for image prompts. Place mmproj-*.gguf beside the model or disable Vision in OpenCode (`brain sync`).",
            HelpTopic::Models,
        )
    } else if lower.contains("unknown")
        || lower.contains("unrecognized")
        || lower.contains("unexpected argument")
    {
        (
            CheckState::Fail,
            "Engine rejected a flag. Check Settings → Extra engine arguments or update your engine binary.",
            HelpTopic::Engines,
        )
    } else {
        (
            CheckState::Warn,
            "Inspect the Logs tab for full error details and check the Fixes guide.",
            HelpTopic::Troubleshooting,
        )
    }
}

fn has_lib_prefix_in(dirs: &[&str], prefix: &str) -> bool {
    for dir in dirs {
        if let Ok(entries) = std::fs::read_dir(dir)
            && entries.flatten().any(|e| {
                e.file_name()
                    .to_str()
                    .is_some_and(|n| n.starts_with(prefix))
            })
        {
            return true;
        }
    }
    false
}

fn has_libnvrtc_in_linker() -> bool {
    if let Ok(o) = Command::new("ldconfig").arg("-p").output()
        && o.status.success()
        && String::from_utf8_lossy(&o.stdout).contains("libnvrtc.so")
    {
        return true;
    }
    if std::path::Path::new("/etc/ld.so.conf.d/cuda.conf").exists() {
        return true;
    }
    has_lib_prefix_in(
        &["/usr/lib", "/usr/lib64", "/usr/lib/x86_64-linux-gnu"],
        "libnvrtc.so",
    )
}

fn has_cuda_toolkit() -> bool {
    if which("nvcc").is_some()
        || std::path::Path::new("/opt/cuda/bin/nvcc").exists()
        || std::path::Path::new("/usr/local/cuda/bin/nvcc").exists()
        || std::path::Path::new("/etc/ld.so.conf.d/cuda.conf").exists()
    {
        return true;
    }
    if let Ok(cuda_home) = std::env::var("CUDA_HOME")
        && std::path::Path::new(&cuda_home).join("bin/nvcc").exists()
    {
        return true;
    }
    has_lib_prefix_in(
        &[
            "/usr/lib",
            "/usr/lib64",
            "/usr/lib/x86_64-linux-gnu",
            "/usr/local/cuda/lib64",
            "/opt/cuda/lib64",
        ],
        "libnvrtc.so",
    )
}

fn has_vulkan_loader() -> bool {
    which("vulkaninfo").is_some()
        || has_lib_prefix_in(
            &[
                "/usr/lib",
                "/usr/lib64",
                "/usr/lib/x86_64-linux-gnu",
                "/usr/local/lib",
            ],
            "libvulkan.so",
        )
}

fn has_rocm_hip() -> bool {
    which("rocminfo").is_some()
        || std::path::Path::new("/opt/rocm/bin/rocminfo").exists()
        || has_lib_prefix_in(
            &[
                "/usr/lib",
                "/usr/lib64",
                "/usr/lib/x86_64-linux-gnu",
                "/opt/rocm/lib",
                "/opt/rocm/lib64",
            ],
            "libamdhip64.so",
        )
}

fn which(bin: &str) -> Option<String> {
    let path = std::env::var("PATH").ok()?;
    for dir in path.split(':') {
        let candidate = std::path::Path::new(dir).join(bin);
        if candidate.exists() {
            return Some(candidate.to_string_lossy().to_string());
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pcie_uses_the_slower_endpoint() {
        let data = "GPU Link Info\n Device Max : 4\n Host Max : 3\n Link Width\n Device Max : 16";
        assert_eq!(pcie_link_capability(data), 3);
    }

    #[test]
    fn process_arguments_preserve_spaces_and_repeatable_flags() {
        let args = "rustingstrata\0serve\0--model\0a b.gguf\0--lora=a b:1\0--lora\0c:1\0";
        assert_eq!(flag_value(args, "--model").as_deref(), Some("a b.gguf"));
        assert_eq!(flag_values(args, "--lora"), ["a b:1", "c:1"]);
    }

    #[test]
    fn parses_both_mesa_and_nvidia_glxinfo_renderers() {
        let mesa = "Extended renderer info:\n    Device: Mesa Intel(R) Iris(R) Xe Graphics\n";
        assert_eq!(
            parse_glx_renderer(mesa),
            "Mesa Intel(R) Iris(R) Xe Graphics"
        );
        let nv = "direct rendering: Yes\nOpenGL vendor string: NVIDIA Corporation\nOpenGL renderer string: NVIDIA GeForce RTX 3060/PCIe/SSE2\n";
        assert_eq!(parse_glx_renderer(nv), "NVIDIA GeForce RTX 3060/PCIe/SSE2");
    }

    #[test]
    fn parses_os_pretty_name_and_nvidia_cuda_version() {
        let os = "NAME=\"Arch Linux\"\nPRETTY_NAME=\"CachyOS Linux\"\nID=cachyos\n";
        assert_eq!(parse_os_pretty_name(os).as_deref(), Some("CachyOS Linux"));
        let smi = "| NVIDIA-SMI 570.124.04   Driver Version: 570.124.04   CUDA Version: 12.8   |";
        assert_eq!(parse_nvidia_smi_cuda_version(smi).as_deref(), Some("12.8"));
    }

    #[test]
    fn detects_ld_preload_proxy_and_split_shards_and_error_fixes() {
        assert_eq!(
            detect_ld_preload_proxy(Some("/usr/lib/libproxychains4.so")).as_deref(),
            Some("proxychains")
        );
        assert_eq!(
            detect_ld_preload_proxy(Some("/usr/lib/libjemalloc.so")),
            None
        );
        assert_eq!(
            expected_shard_count("/models/Qwen-00001-of-00003.gguf"),
            Some(3)
        );
        assert_eq!(expected_shard_count("/models/Qwen-Q4_K_M.gguf"), None);

        let (st, _, topic) = suggest_log_error_fix("CUDA error: out of memory allocating KV");
        assert_eq!(st, CheckState::Fail);
        assert_eq!(topic, HelpTopic::Troubleshooting);

        let (st2, _, topic2) = suggest_log_error_fix("failed to load libnvrtc.so.12");
        assert_eq!(st2, CheckState::Fail);
        assert_eq!(topic2, HelpTopic::Toolkits);
    }
}
