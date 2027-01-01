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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckState {
    Pass,
    Warn,
    Fail,
}

#[derive(Debug, Clone)]
pub struct Check {
    pub name: String,
    pub state: CheckState,
    pub detail: String,
    pub extra: Option<String>,
}

fn check(name: &str, state: CheckState, detail: String, extra: Option<String>) -> Check {
    Check {
        name: name.to_string(),
        state,
        detail,
        extra,
    }
}

/// Diagnostics for the selected profile, local server and OpenCode.
pub fn doctor(cfg: &Config) -> Vec<Check> {
    let mut out = Vec::new();
    let info = SysInfo::probe(cfg);

    let software = crate::gpu::Renderer::from_text(&cfg.renderer) == crate::gpu::Renderer::Software;
    if software {
        // The window renders on the CPU (llvmpipe): the desktop GL renderer
        // is irrelevant, and no VRAM is used for the window.
        out.push(check(
            "Desktop renderer",
            CheckState::Pass,
            "Software (llvmpipe) · window renders on CPU, no VRAM".into(),
            None,
        ));
    } else {
        let gl_out = sh("glxinfo -B 2>/dev/null");
        let renderer = parse_glx_renderer(&gl_out);
        let intel = renderer.to_lowercase().contains("intel");
        let expect_intel = info.has_igpu && cfg.renderer.eq_ignore_ascii_case("intel");
        out.push(check(
            "Desktop renderer",
            if renderer.is_empty() {
                CheckState::Warn
            } else if !expect_intel || intel {
                CheckState::Pass
            } else {
                CheckState::Fail
            },
            if renderer.is_empty() {
                "Could not detect the renderer with glxinfo".into()
            } else {
                renderer.clone()
            },
            if expect_intel && !intel && !renderer.is_empty() {
                Some("Expected the Intel iGPU".into())
            } else if !info.has_igpu && !renderer.is_empty() {
                Some("Single-GPU desktop".into())
            } else {
                None
            },
        ));
    }

    let gpu = info.gpu_name.as_str();
    let backend = cfg.normalized_backend();
    let mut detail = format!("{} MiB free", info.vram_free());
    for (name, mem) in &info.vram_clients {
        detail.push_str(&format!(" · {name} {mem}"));
    }
    let shared_desktop = !info.has_igpu || !cfg.renderer.eq_ignore_ascii_case("intel");
    let (gpu_state, gpu_extra) = if info.vram_total == 0 {
        if backend == "cpu" {
            (
                CheckState::Pass,
                Some("Running in CPU mode (configured in Settings)".into()),
            )
        } else {
            (
                CheckState::Warn,
                Some(
                    "No discrete VRAM detected — use CPU backend in Settings if this PC has no GPU"
                        .into(),
                ),
            )
        }
    } else if info.kwin_on_dgpu && !shared_desktop {
        (CheckState::Warn, Some("KWin is using GPU memory".into()))
    } else if info.kwin_on_dgpu && cfg.vram_margin_mb < 1024 {
        (
            CheckState::Warn,
            Some(
                "Desktop shares this GPU · Set Desktop VRAM reserve ≥ 1,024 MiB in Settings".into(),
            ),
        )
    } else if info.kwin_on_dgpu {
        (
            CheckState::Pass,
            Some(format!(
                "Desktop shares this GPU · {} MiB reserved for desktop apps",
                cfg.vram_margin_mb
            )),
        )
    } else {
        (CheckState::Pass, None)
    };
    out.push(check(
        if gpu.is_empty() {
            if backend == "cpu" { "Compute" } else { "GPU" }
        } else {
            gpu
        },
        gpu_state,
        if info.vram_total == 0 {
            if backend == "cpu" {
                format!("CPU ({} cores)", info.cores)
            } else {
                "No discrete GPU VRAM detected".into()
            }
        } else {
            detail
        },
        gpu_extra,
    ));

    if info.vram_total > 0 {
        let usable = info.vram_usable();
        let reserve = cfg.vram_margin_mb;
        let budget = info.ai_vram_budget(reserve);
        let (state, detail, extra) = if reserve > 0 {
            let state = if budget < 2048 {
                CheckState::Warn
            } else {
                CheckState::Pass
            };
            (
                state,
                format!(
                    "{} MiB AI budget · {} MiB reserve ({} MiB driver)",
                    budget, reserve, info.vram_reserved
                ),
                if budget < 2048 {
                    Some("Desktop reserve leaves less than 2 GiB for inference".into())
                } else {
                    info.display_attached.then(|| "Display connected".into())
                },
            )
        } else {
            (
                CheckState::Pass,
                format!(
                    "{} MiB usable · {} MiB driver · Default engine margin (512 MiB)",
                    usable, info.vram_reserved
                ),
                info.display_attached.then(|| "Display connected".into()),
            )
        };
        out.push(check("VRAM budget", state, detail, extra));
    }

    // PCIe power management can downshift an idle GPU.
    let gen_now = num(&info.pcie_gen_now);
    let negotiated = num(&info.pcie_gen);
    let width_now = num(&info.pcie_width);
    let width_max = num(&info.pcie_width_max);
    let capable = info.pcie_gen_capable;
    let busy = info.gpu_util >= 50;
    if capable > 0 && gen_now > 0 {
        let link = format!("Gen {gen_now} ×{width_now} · Maximum Gen {capable} ×{width_max}");
        let (state, note) = if busy && gen_now < capable {
            (
                CheckState::Fail,
                Some(format!("Low link speed at {}% GPU usage", info.gpu_util)),
            )
        } else if !busy && negotiated > 0 && negotiated < capable {
            (
                CheckState::Warn,
                Some(format!("Negotiated limit is Gen {negotiated}")),
            )
        } else {
            (CheckState::Pass, None)
        };
        out.push(check("PCIe link", state, link, note));
    }

    let stats = crate::stats::fetch(&cfg.addr);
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
        out.push(check(
            "Decode speed",
            if share < 60. {
                CheckState::Fail
            } else if share < 85. {
                CheckState::Warn
            } else {
                CheckState::Pass
            },
            format!("{recent:.1} tok/s · Profile benchmark {expected:.1} tok/s"),
            (share < 85.)
                .then(|| format!("{share:.0}% of benchmark. Check PCIe speed under load.")),
        ));
    }

    let serve = cfg
        .profiles
        .iter()
        .find(|p| p.name == cfg.serve_profile)
        .cloned()
        .unwrap_or_default();
    let model_path = cfg.profile_model(&serve);
    let first_model = crate::models::first_shard(std::path::Path::new(&model_path));
    let engine = cfg.engine_for_model(std::path::Path::new(&first_model));

    if engine == crate::server::Engine::LlamaServer {
        let bin = cfg.llama_server_cmd_for(std::path::Path::new(&first_model));
        let label = cfg.engine_label_for_model(std::path::Path::new(&first_model));
        let bin_exists = std::path::Path::new(&bin).is_file() || which(&bin).is_some();
        let version = if bin_exists {
            Command::new(&bin)
                .arg("--version")
                .output()
                .ok()
                .map(|o| {
                    let out = String::from_utf8_lossy(&o.stdout);
                    let src = if out.trim().is_empty() {
                        String::from_utf8_lossy(&o.stderr)
                    } else {
                        out
                    };
                    src.lines().next().unwrap_or("").trim().to_string()
                })
                .unwrap_or_default()
        } else {
            String::new()
        };
        let need_gpu = cfg.effective_llama_gpu_layers() > 0;
        let devices = if bin_exists {
            crate::server::llama_gpu_devices(&bin)
        } else {
            Vec::new()
        };
        out.push(check(
            "Engine",
            if !bin_exists || (need_gpu && devices.is_empty()) {
                CheckState::Fail
            } else {
                CheckState::Pass
            },
            if !bin_exists {
                format!("{label} not found")
            } else if version.is_empty() {
                bin.clone()
            } else {
                format!("{label} · {version}")
            },
            if !bin_exists {
                Some(if label == crate::server::LLAMA_PULI_BIN {
                    "TQ1_G requires the patched llama-puli binary (or set path in Settings)".into()
                } else {
                    "Install llama.cpp or set the binary path in Settings".into()
                })
            } else if need_gpu && devices.is_empty() {
                Some(
                    "No GPU backend detected — install CUDA/Vulkan/ROCm backend or switch backend to CPU in Settings"
                        .into(),
                )
            } else if !need_gpu {
                Some("CPU mode (--n-gpu-layers 0)".into())
            } else {
                Some(devices.join(" · "))
            },
        ));
    } else {
        let strata_bin = cfg.rustingstrata_cmd();
        let version = Command::new(&strata_bin)
            .arg("--version")
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .unwrap_or_default();
        let needs_cuda =
            backend == "cuda" || (backend == "auto" && gpu.to_ascii_lowercase().contains("nvidia"));
        if needs_cuda {
            let toolkit = has_cuda_toolkit();
            out.push(check(
                "Engine · CUDA",
                if version.is_empty() || gpu.is_empty() || !toolkit {
                    CheckState::Fail
                } else {
                    CheckState::Pass
                },
                if version.is_empty() {
                    format!("rustingstrata not found ({strata_bin})")
                } else {
                    version
                },
                (!toolkit)
                    .then(|| "CUDA toolkit / NVRTC not found (switch to Vulkan/CPU in Settings if not using CUDA)".into()),
            ));
        } else {
            out.push(check(
                "Engine",
                if version.is_empty() {
                    CheckState::Fail
                } else {
                    CheckState::Pass
                },
                if version.is_empty() {
                    format!("rustingstrata not found ({strata_bin})")
                } else {
                    format!("{version} · backend {backend}")
                },
                version
                    .is_empty()
                    .then(|| "Install rustingstrata or set its path in Settings".into()),
            ));
        }
    }

    let model_ok = std::path::Path::new(&model_path).is_file();
    let found = cfg.found();
    let shards = found
        .iter()
        .find(|m| m.path == std::path::Path::new(&model_path))
        .map(|m| m.shards.len())
        .unwrap_or(1);
    let mut extra = Vec::new();
    let mut engine_ok = true;
    if engine == crate::server::Engine::LlamaServer {
        let bin = cfg.llama_server_cmd_for(std::path::Path::new(&first_model));
        let label = cfg.engine_label_for_model(std::path::Path::new(&first_model));
        engine_ok = std::path::Path::new(&bin).is_file() || which(label).is_some();
        extra.push(if engine_ok {
            format!("Engine · {label}")
        } else {
            format!("Engine missing · {label}")
        });
        if crate::server::map_llama_kv(&serve.kv).is_none() {
            extra.push(format!("Unsupported KV '{}' for llama-server", serve.kv));
        }
        if crate::models::has_duplicate_draft(&found, std::path::Path::new(&first_model)) {
            extra.push("Duplicate draft copy detected (clean filename preferred)".into());
        }
        if cfg.profile_mmproj_model(&serve).is_none() {
            extra.push("No vision projector".to_string());
        }
    } else {
        match cfg.profile_mtp_model(&serve) {
            Some(_m) => extra.push(format!(
                "MTP {}",
                if cfg.mtp_enabled(&serve) { "on" } else { "off" }
            )),
            None => extra.push("MTP file missing".to_string()),
        }
        let loras = cfg.profile_lora(&serve);
        if loras.is_empty() {
            extra.push("No adapters".to_string());
        } else {
            let names: Vec<String> = loras
                .iter()
                .map(|p| {
                    std::path::Path::new(p)
                        .file_stem()
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_default()
                })
                .collect();
            extra.push(format!("LoRA ({}) · {}", loras.len(), names.join(", ")));
        }
        if cfg.profile_mmproj_model(&serve).is_none() {
            extra.push("No vision projector".to_string());
        }
    }
    out.push(check(
        "Model files",
        if model_ok && engine_ok {
            CheckState::Pass
        } else {
            CheckState::Fail
        },
        if model_ok {
            format!(
                "{} · {shards} {}",
                cfg.profile_model_id(&serve),
                if shards == 1 { "file" } else { "shards" }
            )
        } else {
            format!("Missing model file · {model_path}")
        },
        Some(extra.join(" · ")),
    ));

    let server_detail = match (&info.server, &stats) {
        (Some(s), Some(_)) => format!(
            "{} · PID {}",
            s.profile.as_deref().unwrap_or("Custom"),
            s.pid
        ),
        (Some(s), None) => format!("PID {} · Waiting for stats", s.pid),
        (None, Some(_)) => "Responding · No local process found".into(),
        (None, None) => "Offline".into(),
    };
    out.push(check(
        "Server",
        if stats.is_some() {
            CheckState::Pass
        } else {
            CheckState::Warn
        },
        format!("http://{}", cfg.addr),
        Some(server_detail),
    ));

    // 7 - opencode has to talk to this server
    let opencode_custom = cfg.opencode_config_path.as_deref();
    let opencode = cfg.opencode_config_path_buf().to_string_lossy().to_string();
    let mut base_url = String::new();
    let mut model = String::new();
    let mut model_ids: Vec<String> = Vec::new();
    let mut effort = String::new();
    if let Ok(text) = std::fs::read_to_string(&opencode)
        && let Ok(json) = serde_json::from_str::<serde_json::Value>(&text)
        && let Some(p) = json.get("providers").and_then(|p| p.get("strata"))
    {
        base_url = p
            .get("settings")
            .and_then(|s| s.get("baseURL"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        if let Some(models) = p.get("models").and_then(|m| m.as_object()) {
            model_ids = models.keys().cloned().collect();
            // the first model of the provider is the one opencode uses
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

    if !server_running {
        if backup_active {
            out.push(check(
                "OpenCode",
                CheckState::Warn,
                "Pending revert (server offline)".into(),
                Some("Run brain stop or brain sync --revert".into()),
            ));
        } else if cfg.opencode_auto && base_url.is_empty() {
            out.push(check(
                "OpenCode",
                CheckState::Pass,
                "Auto-configure on ready".into(),
                Some("Adds strata provider and switches model when server is ready".into()),
            ));
        } else if base_url == wanted {
            let extra = if cfg.opencode_auto {
                format!("{model_detail} · Auto-configure on ready · Reverts on stop")
            } else {
                model_detail.clone()
            };
            out.push(check(
                "OpenCode",
                CheckState::Pass,
                base_url.clone(),
                Some(extra),
            ));
        } else if !base_url.is_empty() {
            out.push(check(
                "OpenCode",
                CheckState::Fail,
                base_url.clone(),
                Some(format!("Expected {wanted}")),
            ));
        } else {
            out.push(check(
                "OpenCode",
                CheckState::Warn,
                "Strata provider missing".into(),
                Some(opencode),
            ));
        }
    } else if !server_ready && cfg.opencode_auto && !backup_active {
        out.push(check(
            "OpenCode",
            CheckState::Pass,
            "Waiting for server ready".into(),
            Some("Will configure OpenCode once loading finishes".into()),
        ));
    } else if base_url.is_empty() {
        out.push(check(
            "OpenCode",
            CheckState::Warn,
            "Strata provider missing".into(),
            Some(opencode),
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
                "OpenCode",
                CheckState::Warn,
                format!("Model missing in OpenCode · Expected {running_model}"),
                Some("Run brain sync to configure OpenCode".into()),
            ));
        } else if cfg.opencode_auto && active_model.as_deref() != Some(expected_model.as_str()) {
            out.push(check(
                "OpenCode",
                CheckState::Warn,
                format!(
                    "Active model is {} · Expected {expected_model}",
                    active_model.as_deref().unwrap_or("unset")
                ),
                Some("Run brain sync to configure OpenCode".into()),
            ));
        } else {
            out.push(check(
                "OpenCode",
                CheckState::Pass,
                base_url.clone(),
                Some(model_detail),
            ));
        }
    } else {
        out.push(check(
            "OpenCode",
            CheckState::Fail,
            base_url.clone(),
            Some(format!("Expected {wanted}")),
        ));
    }

    let check_opencode_limits =
        server_ready || (!cfg.opencode_auto && !base_url.is_empty()) || backup_active;

    if check_opencode_limits {
        // 8 - opencode has to allow the context the server runs with
        let limit = crate::opencode::context_limit_with(opencode_custom);
        let running_ctx = info.server.as_ref().and_then(|s| s.ctx);
        match (limit, running_ctx) {
            (Some(limit), Some(ctx)) if limit != ctx as u64 => {
                out.push(check(
                    "OpenCode context",
                    CheckState::Warn,
                    format!("OpenCode {limit} · Server {ctx}"),
                    Some("Run brain sync to update OpenCode".into()),
                ));
            }
            (Some(limit), Some(ctx)) => {
                out.push(check(
                    "OpenCode context",
                    CheckState::Pass,
                    format!("OpenCode {limit} · Server {ctx}"),
                    None,
                ));
            }
            (None, _) => {
                out.push(check(
                    "OpenCode context",
                    CheckState::Warn,
                    "Missing context limit".into(),
                    Some("Run brain sync to set the limit".into()),
                ));
            }
            _ => {}
        }

        // 9 - opencode has to know what the model can take. The picture comes
        // from a projector file next to the model; without it the server ends
        // the request with "image input needs --mmproj"
        let running_vision = info
            .server
            .as_ref()
            .map(|s| s.vision)
            .unwrap_or_else(|| cfg.vision && cfg.profile_mmproj_model(&serve).is_some());
        let told = crate::opencode::takes_images_with(opencode_custom);
        match (running_vision, told) {
            (false, false) => out.push(check(
                "OpenCode images",
                CheckState::Pass,
                "Text only".into(),
                None,
            )),
            (true, true) => out.push(check(
                "OpenCode images",
                CheckState::Pass,
                "Text and images".into(),
                None,
            )),
            (false, true) => out.push(check(
                "OpenCode images",
                CheckState::Warn,
                "OpenCode accepts images without a server projector".into(),
                Some("Run brain sync to disable images".into()),
            )),
            (true, false) => out.push(check(
                "OpenCode images",
                CheckState::Warn,
                "Image input disabled in OpenCode".into(),
                Some("Run brain sync to enable images".into()),
            )),
        }

        // 10 - opencode has to allow a reply that is long enough for a tool
        // call. opencode sends this limit as max_tokens, and the reasoning
        // tokens come out of the same budget, so a cap that is too small cuts
        // a tool call in the middle of its arguments and the call is lost.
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
                "OpenCode output",
                CheckState::Warn,
                format!("OpenCode {output} · Profile {wanted}"),
                Some("Run brain sync to update OpenCode".into()),
            )),
            (Some(output), Some(_)) => out.push(check(
                "OpenCode output",
                CheckState::Pass,
                format!("{output} tokens per reply"),
                None,
            )),
            (None, _) => out.push(check(
                "OpenCode output",
                CheckState::Warn,
                "Missing output limit".into(),
                Some("Run brain sync to set the limit".into()),
            )),
            (_, None) => {}
        }
    }

    // 11 - the calibration of the model
    //
    // The file is named after the model the server was given, and for a
    // split model that is the first shard, so the name can end in
    // "-00001-of-00003". Any file that starts with the name of the model
    // counts.
    if engine == crate::server::Engine::RustingStrata {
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
            "Calibration",
            if calibrated {
                CheckState::Pass
            } else {
                CheckState::Warn
            },
            calibration.clone(),
            Some(if calibrated {
                "Calibration found".into()
            } else {
                "Run rustingstrata calibrate".into()
            }),
        ));
    }

    // 12 - the adapters and the card
    //
    // The adapters take VRAM that the model does not leave, so on a small
    // card they are the difference between a server that starts and one
    // that does not.
    let loras = cfg.profile_lora(&serve);
    if !loras.is_empty() {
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
        out.push(check(
            "Adapters",
            if did_not_fit {
                CheckState::Fail
            } else {
                CheckState::Pass
            },
            format!("LoRA ({}) · {}", loras.len(), names.join(", ")),
            Some(if did_not_fit {
                "Out of VRAM. Disable an adapter or reduce the context.".to_string()
            } else {
                match info.lora_vram_mb {
                    Some(mb) => format!("{mb} MB of VRAM"),
                    None => String::new(),
                }
            }),
        ));
    }

    let mtp = cfg.mtp_enabled(&serve);
    let head = if engine == crate::server::Engine::LlamaServer {
        cfg.profile_draft_model(&serve)
    } else {
        cfg.profile_mtp_model(&serve)
            .or_else(|| cfg.profile_draft_model(&serve))
    };
    let dup_draft = engine == crate::server::Engine::LlamaServer
        && crate::models::has_duplicate_draft(&found, std::path::Path::new(&first_model));
    out.push(check(
        "Draft head",
        if (mtp && head.is_none()) || dup_draft {
            CheckState::Warn
        } else {
            CheckState::Pass
        },
        if mtp {
            match head {
                Some(path) => format!("{path} (×{})", cfg.effective_mtp_drafts(&serve)),
                None => "Missing draft file".into(),
            }
        } else {
            "Disabled".into()
        },
        dup_draft.then(|| "Duplicate draft file found (clean filename selected)".into()),
    ));

    let measured = cfg.profiles.iter().filter(|p| p.is_measured()).count();
    let gpu_mismatch = !gpu.is_empty()
        && ((cfg.gpu_profile.is_empty() && info.vram_total >= 8000)
            || (!cfg.gpu_profile.is_empty() && cfg.gpu_profile != gpu));
    out.push(check(
        "Profiles",
        if gpu_mismatch {
            CheckState::Warn
        } else {
            CheckState::Pass
        },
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
        if gpu_mismatch {
            Some(format!(
                "Open Tune or run brain profiles generate --replace for {gpu}"
            ))
        } else if measured == 0 {
            Some("Generated for this GPU · Run Auto-Tune once weights are ready".into())
        } else {
            None
        },
    ));

    let server_mib: u64 = info.server_vram();
    if server_mib > 0 && info.vram_usable() > 0 {
        // what the driver holds for itself is not ours to give away
        let free = info.vram_free();
        let target_floor = cfg.effective_vram_margin(&serve).max(512);
        let state = if free >= target_floor {
            CheckState::Pass
        } else if free >= 512 {
            CheckState::Warn
        } else {
            CheckState::Fail
        };
        out.push(check(
            "VRAM headroom",
            state,
            format!(
                "{free} MiB free · Server using {server_mib} MiB · Target reserve {target_floor} MiB"
            ),
            (free < target_floor).then(|| format!("Below {target_floor} MiB reserve target")),
        ));
    }

    out
}

/// The home directory of the user we run as.
fn home() -> String {
    crate::config::user_home()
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
    for dir in [
        "/usr/lib",
        "/usr/lib64",
        "/usr/lib/x86_64-linux-gnu",
        "/usr/local/cuda/lib64",
        "/opt/cuda/lib64",
    ] {
        if let Ok(entries) = std::fs::read_dir(dir)
            && entries.flatten().any(|e| {
                e.file_name()
                    .to_str()
                    .is_some_and(|n| n.starts_with("libnvrtc.so"))
            })
        {
            return true;
        }
    }
    false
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
}
