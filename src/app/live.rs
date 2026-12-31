//! Live throughput and the last minute of samples for the Profiles page.

use crate::server::log::Progress;
use crate::stats::Stats;
use std::collections::VecDeque;
use std::time::{Duration, Instant};

pub const SECONDS: usize = 60;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rates {
    pub prefill: Option<f64>,
    pub decode: Option<f64>,
}

#[derive(Default)]
pub struct Live {
    pub rates: Rates,
    samples: VecDeque<(Instant, Rates)>,
}

impl Live {
    pub fn update(
        &mut self,
        at: Instant,
        previous: Option<&Stats>,
        stats: &Stats,
        progress: Progress,
    ) {
        let mut rates = Rates::default();
        if let Some(prev) = previous
            && (prev.uptime_s > stats.uptime_s
                || prev.requests > stats.requests
                || prev.model != stats.model
                || prev.ctx != stats.ctx)
        {
            self.samples.clear();
        }

        if stats.busy && !stats.loading && !stats.unloaded {
            let same_request = previous.is_some_and(|prev| {
                prev.busy
                    && prev.requests == stats.requests
                    && match (prev.live_task_id, stats.live_task_id) {
                        (Some(a), Some(b)) => a == b,
                        (None, None) => true,
                        _ => false,
                    }
            });
            let elapsed = self
                .samples
                .back()
                .map(|(then, _)| at.duration_since(*then))
                .filter(|d| *d >= Duration::from_millis(50));

            // live_tokens counts generated tokens. Prefer live /slots deltas when
            // they advance, falling back to log progress (e.g. llama.cpp `tg_3s`).
            if stats.live_tokens == 0 {
                if let Progress::Prefill(rate) = progress {
                    rates.prefill = Some(rate);
                } else if let (Some(prev), Some(dt)) = (previous, elapsed)
                    && same_request
                    && stats.live_prefill_tokens > prev.live_prefill_tokens
                {
                    rates.prefill = Some(
                        (stats.live_prefill_tokens - prev.live_prefill_tokens) as f64
                            / dt.as_secs_f64(),
                    );
                }
            } else if let (Some(prev), Some(dt)) = (previous, elapsed)
                && same_request
                && prev.live_tokens > 0
                && stats.live_tokens > prev.live_tokens
            {
                rates.decode =
                    Some((stats.live_tokens - prev.live_tokens) as f64 / dt.as_secs_f64());
            } else if let Progress::Decode(rate) = progress {
                rates.decode = Some(rate);
            } else if let Some(prev) = previous
                && elapsed.is_some()
                && same_request
                && prev.live_tokens > 0
                && stats.live_tokens == prev.live_tokens
            {
                rates.decode = Some(0.0);
            }
        }

        self.rates = rates;
        self.samples.push_back((at, rates));
        while self
            .samples
            .front()
            .is_some_and(|(t, _)| at.duration_since(*t).as_secs() >= SECONDS as u64)
        {
            self.samples.pop_front();
        }
    }

    /// Keep a fixed time scale even during startup or after a delayed poll.
    pub fn history(&self, get: impl Fn(Rates) -> Option<f64>) -> [f32; SECONDS] {
        let mut values = [0.; SECONDS];
        if let Some((now, _)) = self.samples.back() {
            for &(at, sample) in &self.samples {
                let age = now.duration_since(at).as_secs_f64().round() as usize;
                if age < SECONDS {
                    values[SECONDS - 1 - age] = get(sample).unwrap_or_default() as f32;
                }
            }
        }
        values
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefill_is_live_only_until_decode_or_idle() {
        let mut live = Live::default();
        let now = Instant::now();
        let sec = Duration::from_secs(1);
        let mut stats = Stats {
            busy: true,
            prompt_tokens: 50000,
            ..Stats::default()
        };
        let report = Progress::Prefill(290.1);
        live.update(now, None, &stats, report);
        assert_eq!(live.rates.prefill, Some(290.1));
        assert_eq!(live.rates.decode, None);
        let prev = stats.clone();
        stats.live_tokens = 20;
        live.update(now + sec, Some(&prev), &stats, report);
        assert_eq!(live.rates.prefill, None);
        let prev = stats.clone();
        stats.live_tokens = 86;
        live.update(now + sec * 3, Some(&prev), &stats, Progress::None);
        assert_eq!(live.rates.decode, Some(33.));
        assert_eq!(live.history(|r| r.prefill)[SECONDS - 4], 290.1);
        stats.busy = false;
        live.update(now + sec * 4, Some(&prev), &stats, report);
        assert_eq!(live.rates, Rates::default());
        live.update(now + sec * 65, Some(&stats), &stats, Progress::None);
        assert_eq!(live.history(|r| r.decode), [0.; SECONDS]);
    }

    #[test]
    fn counters_do_not_cross_requests_or_restarts() {
        let now = Instant::now();
        let mut live = Live::default();
        let first = Stats {
            busy: true,
            requests: 9,
            live_tokens: 10,
            ..Stats::default()
        };
        let next = Stats {
            requests: 10,
            live_tokens: 100,
            ..first.clone()
        };
        live.update(now, None, &first, Progress::Decode(30.));
        live.update(
            now + Duration::from_secs(1),
            Some(&first),
            &next,
            Progress::None,
        );
        assert_eq!(live.rates.decode, None);
        live.update(
            now + Duration::from_secs(2),
            Some(&next),
            &first,
            Progress::None,
        );
        assert_eq!(live.history(|r| r.decode), [0.; SECONDS]);
    }

    #[test]
    fn tracks_llama_slot_prefill_and_decode_deltas_without_waiting_for_logs() {
        let now = Instant::now();
        let sec = Duration::from_secs(1);
        let mut live = Live::default();
        let p0 = Stats {
            backend: "llama.cpp".into(),
            busy: true,
            live_task_id: Some(7),
            live_prefill_tokens: 512,
            ..Stats::default()
        };
        let p1 = Stats {
            live_prefill_tokens: 912,
            ..p0.clone()
        };
        live.update(now, None, &p0, Progress::None);
        live.update(now + sec, Some(&p0), &p1, Progress::None);
        assert_eq!(live.rates.prefill, Some(400.));
        assert_eq!(live.rates.decode, None);

        // Stall during decode falls back to llama.cpp log tg_3s instead of 0.0.
        let d0 = Stats {
            live_tokens: 40,
            ..p1.clone()
        };
        let d1 = Stats {
            live_tokens: 40,
            ..d0.clone()
        };
        live.update(now + sec * 2, Some(&p1), &d0, Progress::None);
        live.update(now + sec * 3, Some(&d0), &d1, Progress::Decode(31.2));
        assert_eq!(live.rates.decode, Some(31.2));
    }
}
