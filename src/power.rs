//! Hardware power limiting for NVIDIA GPUs (`nvidia-smi -pl`) and Linux CPUs
//! (Intel RAPL PL1/PL2, cpufreq `scaling_max_freq`, turbo/boost, and EPP).

use std::path::Path;
use std::process::Command;

use anyhow::{Context, Result, bail};

use crate::config::PowerConfig;

const RAPL_DIR: &str = "/sys/class/powercap/intel-rapl:0";
const INTEL_NO_TURBO: &str = "/sys/devices/system/cpu/intel_pstate/no_turbo";
const CPUFREQ_BOOST: &str = "/sys/devices/system/cpu/cpufreq/boost";

/// Live power and thermal state of the primary NVIDIA GPU.
#[derive(Debug, Clone, Default)]
pub struct GpuPowerState {
    pub available: bool,
    pub name: String,
    pub draw_w: Option<f64>,
    pub limit_w: Option<f64>,
    pub default_w: Option<f64>,
    pub min_w: Option<f64>,
    pub max_w: Option<f64>,
    pub temp_c: Option<f64>,
}

/// Live power, frequency, and thermal state of the CPU package.
#[derive(Debug, Clone, Default)]
pub struct CpuPowerState {
    pub model: String,
    pub cores: u32,
    pub rapl_available: bool,
    pub rapl_enabled: bool,
    pub pl1_w: Option<u32>,
    pub pl2_w: Option<u32>,
    pub tdp_w: Option<u32>,
    pub freq_min_mhz: Option<u32>,
    pub freq_max_mhz: Option<u32>,
    pub freq_cap_mhz: Option<u32>,
    pub freq_cur_mhz: Option<u32>,
    pub turbo_available: bool,
    pub turbo_is_intel: bool,
    pub turbo_enabled: Option<bool>,
    pub epp_current: Option<String>,
    pub epp_available: Vec<String>,
    pub temp_c: Option<f64>,
}

/// Combined GPU and CPU power state snapshot.
#[derive(Debug, Clone, Default)]
pub struct PowerState {
    pub gpu: GpuPowerState,
    pub cpu: CpuPowerState,
}

impl PowerState {
    /// Probe live GPU and CPU power interfaces on the host.
    pub fn probe() -> Self {
        Self {
            gpu: probe_gpu(),
            cpu: probe_cpu(),
        }
    }
}

fn probe_gpu() -> GpuPowerState {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,power.draw,power.limit,power.default_limit,power.min_limit,power.max_limit,temperature.gpu",
            "--format=csv,noheader,nounits",
        ])
        .output();
    match out {
        Ok(o) if o.status.success() => {
            let text = String::from_utf8_lossy(&o.stdout);
            text.lines()
                .next()
                .and_then(parse_nvidia_power_csv)
                .unwrap_or_default()
        }
        _ => GpuPowerState::default(),
    }
}

/// Parse one CSV line from `nvidia-smi --query-gpu=name,power.draw,... --format=csv,noheader,nounits`.
pub fn parse_nvidia_power_csv(line: &str) -> Option<GpuPowerState> {
    let parts: Vec<&str> = line.split(',').map(str::trim).collect();
    if parts.len() < 7 {
        return None;
    }
    let parse_opt = |s: &str| -> Option<f64> {
        let lower = s.to_ascii_lowercase();
        if lower.is_empty() || lower.contains("n/a") || lower.contains("not supported") {
            return None;
        }
        s.parse::<f64>().ok().filter(|v| v.is_finite())
    };
    Some(GpuPowerState {
        available: true,
        name: parts[0].to_string(),
        draw_w: parse_opt(parts[1]),
        limit_w: parse_opt(parts[2]),
        default_w: parse_opt(parts[3]),
        min_w: parse_opt(parts[4]),
        max_w: parse_opt(parts[5]),
        temp_c: parse_opt(parts[6]),
    })
}

fn read_trimmed(path: impl AsRef<Path>) -> Option<String> {
    std::fs::read_to_string(path)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn read_u64(path: impl AsRef<Path>) -> Option<u64> {
    read_trimmed(path)?.parse::<u64>().ok()
}

fn probe_cpu() -> CpuPowerState {
    let mut cpu = CpuPowerState::default();

    // Online CPU count and average current frequency from sysfs.
    let mut cur_sum_khz: u64 = 0;
    let mut cur_count: u64 = 0;
    let mut cores: u32 = 0;
    if let Ok(entries) = std::fs::read_dir("/sys/devices/system/cpu") {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            let Some(rest) = name.strip_prefix("cpu") else {
                continue;
            };
            if rest.is_empty() || !rest.chars().all(|c| c.is_ascii_digit()) {
                continue;
            }
            cores += 1;
            if let Some(khz) = read_u64(entry.path().join("cpufreq/scaling_cur_freq")) {
                cur_sum_khz += khz;
                cur_count += 1;
            }
        }
    }
    cpu.cores = cores;
    cpu.freq_cur_mhz = cur_sum_khz
        .checked_div(cur_count)
        .map(|khz| (khz / 1000) as u32);

    let cpufreq0 = Path::new("/sys/devices/system/cpu/cpu0/cpufreq");
    cpu.freq_min_mhz = read_u64(cpufreq0.join("cpuinfo_min_freq")).map(|v| (v / 1000) as u32);
    cpu.freq_max_mhz = read_u64(cpufreq0.join("cpuinfo_max_freq")).map(|v| (v / 1000) as u32);
    cpu.freq_cap_mhz = read_u64(cpufreq0.join("scaling_max_freq")).map(|v| (v / 1000) as u32);
    cpu.epp_current = read_trimmed(cpufreq0.join("energy_performance_preference"));
    cpu.epp_available = read_trimmed(cpufreq0.join("energy_performance_available_preferences"))
        .map(|s| s.split_whitespace().map(String::from).collect())
        .unwrap_or_default();

    // Turbo / Boost state.
    if let Some(val) = read_trimmed(INTEL_NO_TURBO) {
        cpu.turbo_available = true;
        cpu.turbo_is_intel = true;
        cpu.turbo_enabled = Some(val == "0");
    } else if let Some(val) = read_trimmed(CPUFREQ_BOOST) {
        cpu.turbo_available = true;
        cpu.turbo_is_intel = false;
        cpu.turbo_enabled = Some(val == "1");
    }

    // Intel RAPL package-0 constraints.
    let rapl = Path::new(RAPL_DIR);
    if rapl.join("constraint_0_power_limit_uw").exists() {
        cpu.rapl_available = true;
        cpu.rapl_enabled = read_trimmed(rapl.join("enabled")).as_deref() == Some("1");
        cpu.pl1_w = read_u64(rapl.join("constraint_0_power_limit_uw"))
            .map(|uw| (uw / 1_000_000) as u32)
            .filter(|&w| w > 0);
        cpu.pl2_w = read_u64(rapl.join("constraint_1_power_limit_uw"))
            .map(|uw| (uw / 1_000_000) as u32)
            .filter(|&w| w > 0);
        cpu.tdp_w = read_u64(rapl.join("constraint_0_max_power_uw"))
            .map(|uw| (uw / 1_000_000) as u32)
            .filter(|&w| w > 0);
    }

    cpu.temp_c = probe_cpu_temp();
    cpu
}

fn probe_cpu_temp() -> Option<f64> {
    let entries = std::fs::read_dir("/sys/class/hwmon").ok()?;
    for entry in entries.flatten() {
        let dir = entry.path();
        let Some(name) = read_trimmed(dir.join("name")) else {
            continue;
        };
        if matches!(
            name.as_str(),
            "coretemp" | "k10temp" | "zenpower" | "cpu_thermal"
        ) && let Some(millideg) = read_u64(dir.join("temp1_input"))
        {
            return Some(millideg as f64 / 1000.0);
        }
    }
    None
}

/// Build validated shell commands to apply configured GPU and CPU power limits.
pub fn build_apply_commands(cfg: &PowerConfig, state: &PowerState) -> Result<Vec<String>> {
    let mut cmds = Vec::new();

    if let Some(w) = cfg.gpu_limit_w
        && state.gpu.available
    {
        let lo = state.gpu.min_w.map(|v| v.ceil() as u32).unwrap_or(50);
        let hi = state.gpu.max_w.map(|v| v.floor() as u32).unwrap_or(600);
        let clamped = w.clamp(lo, hi.max(lo));
        cmds.push(format!("nvidia-smi -i 0 -pl {clamped}"));
    }

    if state.cpu.rapl_available && (cfg.cpu_pl1_w.is_some() || cfg.cpu_pl2_w.is_some()) {
        cmds.push(format!("printf '%s' 1 > {RAPL_DIR}/enabled"));
        if let Some(pl1) = cfg.cpu_pl1_w {
            let max_pl1 = state.cpu.tdp_w.map_or(250, |t| (t * 2).max(125));
            let clamped = pl1.clamp(10, max_pl1);
            cmds.push(format!(
                "printf '%s' {} > {RAPL_DIR}/constraint_0_power_limit_uw",
                u64::from(clamped) * 1_000_000
            ));
        }
        if let Some(pl2) = cfg.cpu_pl2_w {
            let max_pl2 = state.cpu.tdp_w.map_or(300, |t| (t * 3).max(150));
            let clamped = pl2.clamp(10, max_pl2);
            cmds.push(format!(
                "printf '%s' {} > {RAPL_DIR}/constraint_1_power_limit_uw",
                u64::from(clamped) * 1_000_000
            ));
        }
    }

    if let Some(mhz) = cfg.cpu_max_freq_mhz
        && let (Some(lo), Some(hi)) = (state.cpu.freq_min_mhz, state.cpu.freq_max_mhz)
    {
        let clamped = mhz.clamp(lo, hi.max(lo));
        let khz = u64::from(clamped) * 1000;
        cmds.push(format!(
            "for f in /sys/devices/system/cpu/cpu*/cpufreq/scaling_max_freq; do [ -w \"$f\" ] && printf '%s' {khz} > \"$f\"; done"
        ));
    }

    if let Some(on) = cfg.cpu_turbo
        && state.cpu.turbo_available
    {
        if state.cpu.turbo_is_intel {
            let val = if on { 0 } else { 1 };
            cmds.push(format!("printf '%s' {val} > {INTEL_NO_TURBO}"));
        } else {
            let val = if on { 1 } else { 0 };
            cmds.push(format!("printf '%s' {val} > {CPUFREQ_BOOST}"));
        }
    }

    if let Some(ref epp) = cfg.cpu_epp {
        if epp.is_empty() || !epp.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
            bail!("Invalid energy performance preference '{epp}'");
        }
        if !state.cpu.epp_available.is_empty() && !state.cpu.epp_available.iter().any(|a| a == epp)
        {
            bail!(
                "Unsupported EPP '{epp}' (available: {})",
                state.cpu.epp_available.join(", ")
            );
        }
        cmds.push(format!(
            "for f in /sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference; do [ -w \"$f\" ] && printf '%s' {epp} > \"$f\"; done"
        ));
    }

    Ok(cmds)
}

/// Build shell commands to restore GPU and CPU hardware power limits to defaults.
pub fn build_reset_commands(state: &PowerState) -> Vec<String> {
    let mut cmds = Vec::new();

    if state.gpu.available
        && let Some(def) = state.gpu.default_w
    {
        cmds.push(format!("nvidia-smi -i 0 -pl {}", def.round() as u32));
    }

    if state.cpu.rapl_available
        && let Some(tdp) = state.cpu.tdp_w.filter(|&w| w >= 15)
    {
        cmds.push(format!("printf '%s' 1 > {RAPL_DIR}/enabled"));
        cmds.push(format!(
            "printf '%s' {} > {RAPL_DIR}/constraint_0_power_limit_uw",
            u64::from(tdp) * 1_000_000
        ));
        cmds.push(format!(
            "printf '%s' {} > {RAPL_DIR}/constraint_1_power_limit_uw",
            u64::from(tdp * 5 / 4) * 1_000_000
        ));
    }

    if let Some(max_mhz) = state.cpu.freq_max_mhz {
        let khz = u64::from(max_mhz) * 1000;
        cmds.push(format!(
            "for f in /sys/devices/system/cpu/cpu*/cpufreq/scaling_max_freq; do [ -w \"$f\" ] && printf '%s' {khz} > \"$f\"; done"
        ));
    }

    if state.cpu.turbo_available {
        if state.cpu.turbo_is_intel {
            cmds.push(format!("printf '%s' 0 > {INTEL_NO_TURBO}"));
        } else {
            cmds.push(format!("printf '%s' 1 > {CPUFREQ_BOOST}"));
        }
    }

    if state
        .cpu
        .epp_available
        .iter()
        .any(|e| e == "balance_performance")
    {
        cmds.push(
            "for f in /sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference; do [ -w \"$f\" ] && printf '%s' balance_performance > \"$f\"; done"
                .to_string(),
        );
    }

    cmds
}

fn is_root() -> bool {
    Command::new("id")
        .arg("-u")
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim() == "0")
        .unwrap_or(false)
}

/// Run a list of validated hardware-limit commands with root privileges (direct if
/// already root, otherwise through `pkexec`).
pub fn run_privileged_commands(commands: &[String]) -> Result<()> {
    if commands.is_empty() {
        bail!("No power limits selected to apply");
    }
    let script = commands.join(" && ");
    let output = if is_root() {
        Command::new("sh")
            .args(["-c", &script])
            .output()
            .context("executing power limit script")?
    } else {
        Command::new("pkexec")
            .args(["sh", "-c", &script])
            .output()
            .context("running pkexec to apply power limits")?
    };

    if output.status.success() {
        return Ok(());
    }
    if matches!(output.status.code(), Some(126 | 127)) {
        bail!("Authentication cancelled");
    }
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
    if stderr.is_empty() {
        bail!("Failed to apply power limits (status {})", output.status);
    }
    bail!("Failed to apply power limits: {stderr}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_state() -> PowerState {
        PowerState {
            gpu: GpuPowerState {
                available: true,
                name: "NVIDIA GeForce RTX 3060".into(),
                draw_w: Some(44.72),
                limit_w: Some(150.0),
                default_w: Some(170.0),
                min_w: Some(100.0),
                max_w: Some(212.0),
                temp_c: Some(50.0),
            },
            cpu: CpuPowerState {
                model: "Intel i5-9400F".into(),
                cores: 6,
                rapl_available: true,
                rapl_enabled: false,
                pl1_w: Some(4095),
                pl2_w: Some(4095),
                tdp_w: Some(65),
                freq_min_mhz: Some(800),
                freq_max_mhz: Some(4100),
                freq_cap_mhz: Some(4100),
                freq_cur_mhz: Some(3900),
                turbo_available: true,
                turbo_is_intel: true,
                turbo_enabled: Some(true),
                epp_current: Some("balance_performance".into()),
                epp_available: vec![
                    "default".into(),
                    "performance".into(),
                    "balance_performance".into(),
                    "balance_power".into(),
                    "power".into(),
                ],
                temp_c: Some(46.0),
            },
        }
    }

    #[test]
    fn parses_nvidia_smi_power_csv() {
        let line = "NVIDIA GeForce RTX 3060, 44.72, 150.00, 170.00, 100.00, 212.00, 50.44";
        let g = parse_nvidia_power_csv(line).unwrap();
        assert!(g.available);
        assert_eq!(g.name, "NVIDIA GeForce RTX 3060");
        assert_eq!(g.draw_w, Some(44.72));
        assert_eq!(g.limit_w, Some(150.0));
        assert_eq!(g.default_w, Some(170.0));
        assert_eq!(g.min_w, Some(100.0));
        assert_eq!(g.max_w, Some(212.0));
        assert_eq!(g.temp_c, Some(50.44));

        let na = "NVIDIA GPU, [N/A], 150.00, [N/A], 100.00, 212.00, 42";
        let g2 = parse_nvidia_power_csv(na).unwrap();
        assert!(g2.draw_w.is_none());
        assert!(g2.default_w.is_none());
        assert_eq!(g2.limit_w, Some(150.0));
    }

    #[test]
    fn build_apply_commands_clamps_and_validates() {
        let state = sample_state();
        let cfg = PowerConfig {
            gpu_limit_w: Some(50), // clamped to min 100
            cpu_pl1_w: Some(45),
            cpu_pl2_w: Some(65),
            cpu_max_freq_mhz: Some(5000), // clamped to max 4100
            cpu_turbo: Some(false),
            cpu_epp: Some("balance_power".into()),
        };
        let cmds = build_apply_commands(&cfg, &state).unwrap();
        assert!(cmds.iter().any(|c| c == "nvidia-smi -i 0 -pl 100"));
        assert!(
            cmds.iter()
                .any(|c| c.contains("constraint_0_power_limit_uw") && c.contains("45000000"))
        );
        assert!(
            cmds.iter()
                .any(|c| c.contains("constraint_1_power_limit_uw") && c.contains("65000000"))
        );
        assert!(
            cmds.iter()
                .any(|c| c.contains("scaling_max_freq") && c.contains("4100000"))
        );
        assert!(
            cmds.iter()
                .any(|c| c == "printf '%s' 1 > /sys/devices/system/cpu/intel_pstate/no_turbo")
        );
        assert!(
            cmds.iter()
                .any(|c| c.contains("energy_performance_preference") && c.contains("balance_power"))
        );

        let bad_epp = PowerConfig {
            cpu_epp: Some("power; rm -rf /".into()),
            ..PowerConfig::default()
        };
        assert!(build_apply_commands(&bad_epp, &state).is_err());

        let unknown_epp = PowerConfig {
            cpu_epp: Some("nonexistent".into()),
            ..PowerConfig::default()
        };
        assert!(build_apply_commands(&unknown_epp, &state).is_err());
    }

    #[test]
    fn build_reset_commands_restores_defaults() {
        let state = sample_state();
        let cmds = build_reset_commands(&state);
        assert!(cmds.iter().any(|c| c == "nvidia-smi -i 0 -pl 170"));
        assert!(
            cmds.iter()
                .any(|c| c.contains("constraint_0_power_limit_uw") && c.contains("65000000"))
        );
        assert!(
            cmds.iter()
                .any(|c| c.contains("scaling_max_freq") && c.contains("4100000"))
        );
        assert!(
            cmds.iter()
                .any(|c| c == "printf '%s' 0 > /sys/devices/system/cpu/intel_pstate/no_turbo")
        );
        assert!(cmds.iter().any(|c| c.contains("balance_performance")));
    }
}
