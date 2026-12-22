//! Probes for what the machine is doing right now.

use crate::config::Config;
use std::process::Command;

#[derive(Debug, Clone)]
pub struct ServerInfo {
    pub pid: u32,
    pub ctx: Option<u32>,
    pub kv: Option<String>,
    pub chunk: Option<u32>,
    pub profile: Option<String>,
    /// the server has a vision projector loaded
    pub vision: bool,
    /// the model file the server was given
    pub model: Option<String>,
    /// the adapters the server was given
    pub lora: Vec<String>,
    /// the server uses the MTP draft head
    pub mtp: bool,
    effort: String,
    lora_scales: Vec<String>,
    drafts: u32,
}

impl ServerInfo {
    /// Compare launch settings, including changes made on the Models page.
    pub fn matches(&self, cfg: &Config, p: &crate::config::Profile, vision: bool) -> bool {
        let model = cfg.profile_model(p);
        let path = crate::models::first_shard(std::path::Path::new(&model));
        let scale = crate::config::scale_text(cfg.lora_scale);
        self.ctx == Some(p.ctx)
            && self.kv.as_deref() == Some(p.kv.as_str())
            && self.chunk == Some(p.chunk)
            && self.effort == if p.effort == "none" { "" } else { &p.effort }
            && self.model.as_deref() == Some(path.as_str())
            && self.vision == vision
            && self.mtp == cfg.mtp_enabled(p)
            && (!self.mtp || self.drafts == cfg.mtp_drafts.max(1))
            && self.lora == cfg.profile_lora(p)
            && self.lora_scales.iter().all(|s| s == &scale)
    }
}

#[derive(Debug, Clone, Default)]
pub struct SysInfo {
    pub server: Option<ServerInfo>,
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
        if let Some(pid) = server_pid() {
            let cmdline = cmdline_of(pid);
            let ctx = flag_value(&cmdline, "--ctx").and_then(|v| v.parse().ok());
            let kv = flag_value(&cmdline, "--kv");
            let chunk = flag_value(&cmdline, "--chunk").and_then(|v| v.parse().ok());
            // the projector is loaded when --mmproj names a file
            let vision = flag_value(&cmdline, "--mmproj")
                .map(|v| v != "none")
                .unwrap_or(false);
            // the model the server was given
            let model = flag_value(&cmdline, "--model");
            // the adapters: every --lora is "path:scale"
            let lora: Vec<String> = flag_values(&cmdline, "--lora")
                .into_iter()
                .map(|v| match v.rsplit_once(':') {
                    // the value is "path:scale": the scale is a number
                    Some((path, scale)) if scale.parse::<f64>().is_ok() => path.to_string(),
                    _ => v,
                })
                .collect();
            // the draft head is used when the server was told to use it
            let mtp = match flag_value(&cmdline, "--mtp") {
                Some(v) => v.parse::<u32>().map(|n| n > 0).unwrap_or(true),
                None => flag_value(&cmdline, "--mtp-model").is_some(),
            };
            let profile = match (ctx, kv.as_deref(), chunk) {
                (Some(c), Some(k), Some(ch)) => {
                    cfg.profile_of(c, k, ch, mtp).map(|p| p.name.clone())
                }
                _ => None,
            };
            info.server = Some(ServerInfo {
                pid,
                ctx,
                kv,
                chunk,
                profile,
                vision,
                model,
                lora,
                mtp,
                effort: flag_value(&cmdline, "--reasoning-effort").unwrap_or_default(),
                lora_scales: flag_values(&cmdline, "--lora")
                    .iter()
                    .map(|arg| {
                        arg.rsplit_once(':')
                            .map_or("1", |(_, scale)| scale)
                            .to_string()
                    })
                    .collect(),
                drafts: flag_value(&cmdline, "--mtp")
                    .and_then(|n| n.parse().ok())
                    .unwrap_or(1),
            });
        }

        // ---- vram ----------------------------------------------------------
        let vram = nvidia_smi("--query-gpu=memory.used,memory.total --format=csv,noheader,nounits");
        if let Some(line) = vram.lines().next() {
            let mut parts = line.split(',').map(|s| s.trim());
            info.vram_used = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0);
            info.vram_total = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0);
        }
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
        info.last_error = log.iter().rev().find(|l| l.contains("error:")).map(|l| {
            let text = l.split_once("error:").map(|(_, r)| r.trim()).unwrap_or(l);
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
        // the card drops its link to gen 1 when it is idle, so the headline
        // number is what the card can do and the current one is kept apart
        let pcie = nvidia_smi(
            "--query-gpu=pcie.link.gen.max,pcie.link.width.max,pcie.link.width.current,pcie.link.gen.current --format=csv,noheader",
        );
        let mut p = pcie.split(',').map(|s| s.trim());
        info.pcie_gen = p.next().unwrap_or("?").to_string();
        info.pcie_width_max = p.next().unwrap_or("?").to_string();
        info.pcie_width = p.next().unwrap_or("?").to_string();
        info.pcie_gen_now = p.next().unwrap_or("?").to_string();
        // what the card and the host say they could do, which is more than
        // the driver admits to in the quick answer
        info.pcie_gen_capable = pcie_link_capability(&gpu_detail);
        let util = nvidia_smi("--query-gpu=utilization.gpu --format=csv,noheader,nounits");
        info.gpu_util = util.trim().parse().unwrap_or(0);
        info.cpu = sh("lscpu | sed -n 's/^Model name:[[:space:]]*//p' | head -1");
        info.cores = sh("nproc | tr -d ' '");
        info.kernel = sh("uname -r");
        info.uptime = sh("uptime -p | sed 's/^up //'");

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

    /// The VRAM the server holds on the card.
    ///
    /// This is what the card is being used for right now: the model, its
    /// cache, the adapters and the state of the request being answered.
    pub fn server_vram(&self) -> u64 {
        self.vram_clients
            .iter()
            .filter(|(name, _)| name.contains("rustingstrata"))
            .filter_map(|(_, mem)| {
                mem.split_whitespace()
                    .next()
                    .and_then(|v| v.parse::<u64>().ok())
            })
            .sum()
    }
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

/// Every rustingstrata that is serving.
///
/// Only the servers are counted: rustingstrata also has other commands,
/// and a calibration or a benchmark running is not a server.
pub fn server_pids() -> Vec<u32> {
    let Ok(out) = Command::new("pgrep").args(["-x", "rustingstrata"]).output() else {
        return Vec::new();
    };
    let text = String::from_utf8_lossy(&out.stdout);
    let mut pids = Vec::new();
    for line in text.lines() {
        let Ok(pid) = line.trim().parse::<u32>() else {
            continue;
        };
        if is_zombie(pid) {
            continue;
        }
        if cmdline_of(pid).split('\0').nth(1) != Some("serve") {
            continue;
        }
        pids.push(pid);
    }
    pids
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

    let gl = sh("glxinfo -B 2>/dev/null | grep -m1 'Device:'");
    let renderer = gl.trim_start_matches("Device:").trim();
    let intel = renderer.to_lowercase().contains("intel");
    out.push(check(
        "Desktop renderer",
        if renderer.is_empty() {
            CheckState::Warn
        } else if intel {
            CheckState::Pass
        } else {
            CheckState::Fail
        },
        if renderer.is_empty() {
            "Could not detect the renderer with glxinfo".into()
        } else {
            renderer.into()
        },
        (!intel && !renderer.is_empty()).then(|| "Expected the Intel iGPU".into()),
    ));

    let info = SysInfo::probe(cfg);
    let gpu = nvidia_smi("--query-gpu=name --format=csv,noheader");
    let gpu = gpu.lines().next().unwrap_or("");
    let mut detail = format!("{} MiB free", info.vram_free());
    for (name, mem) in &info.vram_clients {
        detail.push_str(&format!(" · {name} {mem}"));
    }
    out.push(check(
        if gpu.is_empty() { "NVIDIA GPU" } else { gpu },
        if info.vram_total == 0 {
            CheckState::Fail
        } else if info.kwin_on_dgpu {
            CheckState::Warn
        } else {
            CheckState::Pass
        },
        if info.vram_total == 0 {
            "No memory data from nvidia-smi".into()
        } else {
            detail
        },
        info.kwin_on_dgpu.then(|| "KWin is using GPU memory".into()),
    ));

    if info.vram_reserved > 0 {
        out.push(check(
            "Driver reservation",
            CheckState::Pass,
            format!(
                "{} MiB reserved · {} MiB usable",
                info.vram_reserved,
                info.vram_usable()
            ),
            info.display_attached.then(|| "Display connected".into()),
        ));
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

    let version = sh("rustingstrata --version 2>/dev/null");
    let nvcc = std::path::Path::new("/opt/cuda/bin/nvcc").exists() || which("nvcc").is_some();
    let toolkit = nvrc_ok(nvcc);
    out.push(check(
        "CUDA",
        if version.is_empty() || gpu.is_empty() || !toolkit {
            CheckState::Fail
        } else {
            CheckState::Pass
        },
        if version.is_empty() {
            "RustingStrata unavailable".into()
        } else {
            version
        },
        (!toolkit).then(|| "CUDA toolkit missing. RustingStrata needs NVRTC.".into()),
    ));

    let serve = cfg
        .profiles
        .iter()
        .find(|p| p.name == cfg.serve_profile)
        .cloned()
        .unwrap_or_default();
    let model_path = cfg.profile_model(&serve);
    let model_ok = std::path::Path::new(&model_path).is_file();
    let found = cfg.found();
    let shards = found
        .iter()
        .find(|m| m.path == std::path::Path::new(&model_path))
        .map(|m| m.shards.len())
        .unwrap_or(1);
    let mut extra = Vec::new();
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
    out.push(check(
        "Model files",
        if model_ok {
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
    let opencode = format!("{}/.config/opencode/opencode.json", home());
    let mut base_url = String::new();
    let mut model = String::new();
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
    if base_url.is_empty() {
        out.push(check(
            "OpenCode",
            CheckState::Warn,
            "Strata provider missing".into(),
            Some(opencode),
        ));
    } else if base_url == wanted {
        out.push(check(
            "OpenCode",
            CheckState::Pass,
            base_url.clone(),
            Some(format!(
                "{model}{}",
                if effort.is_empty() {
                    String::new()
                } else {
                    format!(" · Effort {effort}")
                }
            )),
        ));
    } else {
        out.push(check(
            "OpenCode",
            CheckState::Fail,
            base_url.clone(),
            Some(format!("Expected {wanted}")),
        ));
    }

    // 8 - opencode has to allow the context the server runs with
    let limit = crate::opencode::context_limit();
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
    let told = crate::opencode::takes_images();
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
    let output = crate::opencode::output_limit();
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

    // 11 - the calibration of the model
    //
    // The file is named after the model the server was given, and for a
    // split model that is the first shard, so the name can end in
    // "-00001-of-00003". Any file that starts with the name of the model
    // counts.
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
                        .map(|n| n.starts_with(&format!("strata-{}", cfg.profile_model_id(&serve))))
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
    let head = cfg.profile_mtp_model(&serve);
    out.push(check(
        "MTP draft head",
        if mtp && head.is_none() {
            CheckState::Warn
        } else {
            CheckState::Pass
        },
        if mtp {
            head.unwrap_or_else(|| "Missing MTP file".into())
        } else {
            "Disabled".into()
        },
        None,
    ));

    let server_mib: u64 = info.server_vram();
    if server_mib > 0 && info.vram_usable() > 0 {
        // what the driver holds for itself is not ours to give away
        let free = info.vram_free();
        let state = if free >= 512 {
            CheckState::Pass
        } else if free > 0 {
            CheckState::Warn
        } else {
            CheckState::Fail
        };
        out.push(check(
            "VRAM headroom",
            state,
            format!("{free} MiB free · Server using {server_mib} MiB"),
            (free < 512).then(|| "Less than 512 MiB available".into()),
        ));
    }

    out
}

/// The home directory of the user we run as.
fn home() -> String {
    std::env::var("HOME").unwrap_or_else(|_| "/home/ed".to_string())
}

fn nvrc_ok(nvcc_present: bool) -> bool {
    nvcc_present || std::path::Path::new("/etc/ld.so.conf.d/cuda.conf").exists()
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
}
