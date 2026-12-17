//! Starting and stopping the RustingStrata server.

use crate::config::{Config, Profile};
use anyhow::{Context, Result};
use std::fs::OpenOptions;
use std::process::{Command, Stdio};

/// Start the server in its own session so it survives the window closing and
/// does not get the terminal's Ctrl-C. Its output goes to the log file.
///
/// `vision` loads the projector, so the server can read a picture. The
/// encoder is kept on the CPU: the card has no room for it, and the
/// system RAM has plenty. The flag is always given, because the server
/// would otherwise pick up a projector file next to the model on its own
/// and take the VRAM it needs for the context.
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
    cmd.arg("rustingstrata")
        .arg("serve")
        .arg("--model")
        // a split model is given by its first shard: the server finds the
        // other shards itself
        .arg(crate::models::first_shard(std::path::Path::new(&model)))
        // the name the model answers to, so the server, opencode and this
        // tool all call it the same
        .arg("--alias")
        .arg(cfg.profile_model_id(profile))
        .arg("--backend")
        .arg("cuda")
        .arg("--device")
        .arg("0")
        .arg("--gpu")
        .arg("--ctx")
        .arg(profile.ctx.to_string())
        .arg("--chunk")
        .arg(profile.chunk.to_string())
        .arg("--addr")
        .arg(&cfg.addr);
    // the KV format: one flag, or one for each half when they differ
    for flag in profile.kv_flags() {
        cmd.arg(flag);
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
    // the MTP draft head
    if cfg.mtp_enabled(profile) {
        if let Some(mtp) = cfg.profile_mtp_model(profile) {
            cmd.arg("--mtp").arg(cfg.mtp_drafts.max(1).to_string());
            cmd.arg("--mtp-model").arg(mtp);
        }
    } else {
        // the server finds the head next to the model on its own, so it has
        // to be told to leave it out
        cmd.arg("--mtp").arg("0");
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

    spawn_detached(cmd)
}

/// Take the proxy out of the environment of the server.
///
/// `LD_PRELOAD` with a proxy library is the dangerous one: it is loaded into
/// the server itself. The rest only tells a library where the proxy is, and
/// the server never makes a request of its own.
fn clear_proxy(cmd: &mut Command) {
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
        && !home.is_empty() {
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
fn spawn_detached(mut cmd: Command) -> Result<u32> {
    let mut child = cmd.spawn().context("spawning rustingstrata")?;
    let pid = child.id();
    std::thread::Builder::new()
        .name("brain-server-watch".to_string())
        .spawn(move || {
            let _ = child.wait();
        })
        .ok();
    Ok(pid)
}

/// Ask the server to stop. It finishes the request that is in flight and
/// frees the card before it goes.
pub fn ask_to_stop() {
    signal(&["-TERM"]);
}

/// Make the server go now, without waiting for the request in flight.
pub fn kill() {
    signal(&["-KILL"]);
}

/// Send a signal to every server that is running.
///
/// Only the servers are signalled: rustingstrata has other commands, and
/// a calibration or a benchmark of the user's is not ours to kill.
fn signal(flags: &[&str]) {
    for pid in crate::sys::server_pids() {
        let _ = Command::new("kill")
            .arg(flags[0])
            .arg(pid.to_string())
            .status();
    }
}

/// Stop a running server and wait until the card is free again.
///
/// The server unloads the model before it exits, which takes a moment. If
/// it takes too long it is killed: the driver frees the VRAM either way.
pub fn stop() -> bool {
    let running = crate::sys::server_pid().is_some();
    if !running {
        return false;
    }
    ask_to_stop();
    for _ in 0..30 {
        std::thread::sleep(std::time::Duration::from_millis(500));
        if crate::sys::server_pid().is_none() {
            return true;
        }
    }
    kill();
    for _ in 0..40 {
        std::thread::sleep(std::time::Duration::from_millis(250));
        if crate::sys::server_pid().is_none() {
            return true;
        }
    }
    true
}

/// The last lines of the server log.
pub fn tail(path: &str, lines: usize) -> Vec<String> {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(_) => return Vec::new(),
    };
    let mut all: Vec<String> = text.lines().map(|l| l.to_string()).collect();
    if all.len() > lines {
        all = all.split_off(all.len() - lines);
    }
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

        let pid = spawn_detached(cmd).expect("the command starts");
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
}
