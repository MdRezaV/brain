//! Poll server telemetry independently of GPU probes and server shutdown.

use std::sync::atomic::AtomicBool;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_channel::Sender;

use crate::config::Config;
use crate::server::log::{Progress, Reader, Update};
use crate::stats::Stats;
use crate::sys::{Check, SysInfo};
use crate::tuner::{TuneDepth, TuneEvent, TuneMode};

pub enum Found {
    Sample(Instant, Option<Box<Stats>>, Progress),
    Machine(Box<SysInfo>),
    Log(Update),
    Doctor(Vec<Check>),
    Stopped(anyhow::Result<()>),
    Tune(TuneEvent),
    PowerApplied(anyhow::Result<String>),
}

pub enum Work {
    Refresh(Box<Config>),
    Doctor(Box<Config>),
    Stop(u32),
    ApplyPower(Vec<String>, String),
}

pub fn start(config: Config, tx: Sender<Found>) -> anyhow::Result<mpsc::Sender<Work>> {
    let (work, rx) = mpsc::channel();
    let shared_target = Arc::new(Mutex::new((config.addr.clone(), config.log_file.clone())));
    let mut machine = config.clone();
    let results = tx.clone();
    let machine_target = Arc::clone(&shared_target);
    std::thread::Builder::new()
        .name("brain-machine".into())
        .spawn(move || {
            loop {
                let info = SysInfo::probe(&machine);
                if results
                    .send_blocking(Found::Machine(Box::new(info)))
                    .is_err()
                {
                    break;
                }
                let found = match rx.recv_timeout(Duration::from_secs(2)) {
                    Ok(Work::Refresh(config)) => {
                        if let Ok(mut target) = machine_target.lock() {
                            *target = (config.addr.clone(), config.log_file.clone());
                        }
                        machine = *config;
                        continue;
                    }
                    Ok(Work::Doctor(config)) => Found::Doctor(crate::sys::doctor(&config)),
                    Ok(Work::Stop(pid)) => Found::Stopped(crate::server::stop_pid(pid)),
                    Ok(Work::ApplyPower(cmds, ok_msg)) => Found::PowerApplied(
                        crate::power::run_privileged_commands(&cmds).map(|()| ok_msg),
                    ),
                    Err(RecvTimeoutError::Timeout) => continue,
                    Err(RecvTimeoutError::Disconnected) => break,
                };
                if results.send_blocking(found).is_err() {
                    break;
                }
            }
        })?;

    std::thread::Builder::new()
        .name("brain-stats".into())
        .spawn(move || {
            let client = reqwest::blocking::Client::builder()
                .timeout(Duration::from_secs(3))
                .build()
                .ok();
            let mut log = Reader::default();
            while !tx.is_closed() {
                let start = Instant::now();
                let (addr, log_file) = shared_target
                    .lock()
                    .map(|g| g.clone())
                    .unwrap_or_else(|_| (config.addr.clone(), config.log_file.clone()));
                let update = log.poll(&log_file);
                if (update.reset || !update.lines.is_empty())
                    && tx.send_blocking(Found::Log(update)).is_err()
                {
                    break;
                }
                let mut stats = client
                    .as_ref()
                    .and_then(|client| crate::stats::fetch_with(client, &addr));
                if let Some(st) = stats.as_mut() {
                    log.apply_llama_stats(st);
                }
                if stats
                    .as_ref()
                    .is_some_and(|s| !s.busy || s.loading || s.unloaded)
                {
                    log.clear_progress();
                }
                let sample = Found::Sample(Instant::now(), stats.map(Box::new), log.progress());
                if tx.send_blocking(sample).is_err() {
                    break;
                }
                std::thread::sleep(Duration::from_secs(1).saturating_sub(start.elapsed()));
            }
        })?;
    Ok(work)
}

/// Spawn a cancellable background auto-tune thread that streams `TuneEvent`s back to the UI.
pub fn start_tune(
    config: Config,
    mode: TuneMode,
    depth: TuneDepth,
    cancel: Arc<AtomicBool>,
    tx: Sender<Found>,
) -> anyhow::Result<()> {
    std::thread::Builder::new()
        .name("brain-tuner".into())
        .spawn(move || {
            let emit_tx = tx.clone();
            let res = crate::tuner::run_tune(config, mode, depth, cancel, move |event| {
                let _ = emit_tx.send_blocking(Found::Tune(event));
            });
            if let Err(e) = res {
                let _ = tx.send_blocking(Found::Tune(TuneEvent::Finished {
                    summary: format!("Auto-tune error: {e}"),
                    ok: false,
                    cancelled: false,
                }));
            }
        })?;
    Ok(())
}
