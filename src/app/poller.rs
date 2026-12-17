//! The poller: a thread of its own that keeps an eye on the server.
//!
//! The window never waits for the server. Everything slow - the http calls,
//! the shell commands that look at the card, the reading of the log file -
//! happens here, and what is found is handed over through a channel.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use async_channel::Sender;

use crate::config::Config;
use crate::stats::{ModelMeta, Stats};
use crate::sys::{Check, SysInfo};

/// What the poller found.
pub enum Found {
    /// the server said something about itself
    Stats(Box<Stats>),
    /// the model the server answers to
    Meta(Box<ModelMeta>),
    /// the machine and the server process
    Machine(Box<SysInfo>),
    /// the lines of the server log
    Log(Vec<String>),
    /// the checks of the doctor
    Doctor(Vec<Check>),
}

/// Start the poller.
///
/// It runs until the flag is set, and the channel is closed when it stops, so
/// the window knows there is nothing more to wait for.
pub fn start(
    config: Config,
    tx: Sender<Found>,
    stop: Arc<AtomicBool>,
    doctor_wanted: Arc<AtomicBool>,
) {
    std::thread::Builder::new()
        .name("brain-poller".to_string())
        .spawn(move || {
            let client = reqwest::blocking::Client::builder()
                .timeout(Duration::from_secs(3))
                .build()
                .ok();

            let mut round: u32 = 0;
            while !stop.load(Ordering::SeqCst) {
                round += 1;

                // the server, once a second
                if let Some(client) = &client {
                    if let Some(stats) = crate::stats::fetch_with(client, &config.addr)
                        && tx.send_blocking(Found::Stats(Box::new(stats))).is_err()
                    {
                        return;
                    }
                    // the model list, now and then
                    if round % 5 == 1
                        && let Some(meta) = crate::stats::model_meta_with(client, &config.addr)
                        && tx.send_blocking(Found::Meta(Box::new(meta))).is_err()
                    {
                        return;
                    }
                }

                // the machine and the log: the first time right away, so the
                // window has something to show, then now and then
                if round.is_multiple_of(2) || round == 1 {
                    let info = SysInfo::probe(&config);
                    if tx.send_blocking(Found::Machine(Box::new(info))).is_err() {
                        return;
                    }
                    let lines = crate::server::tail(&config.log_file, 1000);
                    if tx.send_blocking(Found::Log(lines)).is_err() {
                        return;
                    }
                }

                // the doctor, when the window asks for it: the checks run
                // commands that take their time, so they are not run here
                if doctor_wanted.swap(false, Ordering::SeqCst) {
                    let checks = crate::sys::doctor(&config);
                    if tx.send_blocking(Found::Doctor(checks)).is_err() {
                        return;
                    }
                }

                std::thread::sleep(Duration::from_millis(1000));
            }
        })
        .ok();
}
