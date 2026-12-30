//! GPU and CPU power, frequency, and thermal limiting controls.

use gpui::prelude::*;
use gpui::{AnyElement, Context, IntoElement, Styled, div, px};
use gpui_component::button::{Button, ButtonVariants};
use gpui_component::{Disableable, Icon};
use gpui_kit_assets::IconName;

use crate::app::{Brain, widgets};
use crate::config::PowerConfig;
use crate::theme;

fn fmt_pl(w: Option<u32>) -> String {
    match w {
        Some(v) if v > 500 => "Unlocked".into(),
        Some(v) => format!("{v} W"),
        None => "—".into(),
    }
}

fn fmt_temp(c: Option<f64>) -> String {
    c.map(|v| format!("{v:.0} °C"))
        .unwrap_or_else(|| "—".into())
}

fn temp_color(c: Option<f64>) -> gpui::Hsla {
    match c {
        Some(v) if v >= 85.0 => theme::danger(),
        Some(v) if v >= 75.0 => theme::warn(),
        Some(_) => theme::ok(),
        None => theme::text_muted(),
    }
}

fn gpu_quick_watts(min_w: u32, def_w: u32, max_w: u32) -> Vec<u32> {
    let mut vals = vec![min_w];
    for pct in [75u32, 85, 95] {
        let w = ((def_w as f64 * pct as f64 / 100.0) / 5.0).round() as u32 * 5;
        if w > min_w && w < max_w {
            vals.push(w);
        }
    }
    vals.push(def_w);
    if max_w > def_w {
        vals.push(max_w);
    }
    vals.sort_unstable();
    vals.dedup();
    vals
}

fn cpu_quick_freqs(min_mhz: u32, max_mhz: u32) -> Vec<u32> {
    let mut vals = Vec::new();
    for pct in [50u32, 65, 80, 90] {
        let mhz = ((max_mhz as f64 * pct as f64 / 100.0) / 100.0).round() as u32 * 100;
        if mhz > min_mhz && mhz < max_mhz {
            vals.push(mhz);
        }
    }
    vals.push(max_mhz);
    vals.sort_unstable();
    vals.dedup();
    vals
}

pub fn render(app: &mut Brain, cx: &mut Context<Brain>) -> AnyElement {
    let state = app.info.power.clone();
    let cfg = app.config.power.clone();
    let busy = app.power_applying;

    let gpu_power_text = match (state.gpu.draw_w, state.gpu.limit_w) {
        (Some(d), Some(l)) => format!("{d:.0} / {l:.0} W"),
        (Some(d), None) => format!("{d:.0} W"),
        (None, Some(l)) => format!("— / {l:.0} W"),
        (None, None) => "—".into(),
    };
    let gpu_power_color = match (state.gpu.draw_w, state.gpu.limit_w) {
        (Some(d), Some(l)) if l > 0.0 && d / l >= 0.92 => theme::warn(),
        (Some(_), _) => theme::accent(),
        _ => theme::text_muted(),
    };

    let cpu_freq_text = match state.cpu.freq_cur_mhz {
        Some(cur) => format!("{:.2} GHz", cur as f64 / 1000.0),
        None => "—".into(),
    };

    // Dynamic presets calculated from detected hardware limits.
    let gpu_min = state.gpu.min_w.map(|v| v.ceil() as u32).unwrap_or(100);
    let gpu_def = state.gpu.default_w.map(|v| v.round() as u32).unwrap_or(170);
    let gpu_max = state.gpu.max_w.map(|v| v.floor() as u32).unwrap_or(gpu_def);
    let cpu_tdp = state.cpu.tdp_w.filter(|&w| w >= 15).unwrap_or(65);
    let cpu_max_mhz = state.cpu.freq_max_mhz.unwrap_or(4000);
    let cpu_min_mhz = state.cpu.freq_min_mhz.unwrap_or(800);

    let eco_preset = PowerConfig {
        gpu_limit_w: state.gpu.available.then_some(gpu_min),
        cpu_pl1_w: state
            .cpu
            .rapl_available
            .then_some((cpu_tdp * 55 / 100).max(20)),
        cpu_pl2_w: state
            .cpu
            .rapl_available
            .then_some((cpu_tdp * 75 / 100).max(30)),
        cpu_max_freq_mhz: state
            .cpu
            .freq_max_mhz
            .map(|m| ((m * 75 / 100) / 100 * 100).max(cpu_min_mhz)),
        cpu_turbo: state.cpu.turbo_available.then_some(false),
        cpu_epp: state
            .cpu
            .epp_available
            .iter()
            .any(|e| e == "power")
            .then(|| "power".to_string()),
    };
    let bal_preset = PowerConfig {
        gpu_limit_w: state
            .gpu
            .available
            .then_some(((gpu_def * 85 / 100) / 5 * 5).clamp(gpu_min, gpu_max)),
        cpu_pl1_w: state.cpu.rapl_available.then_some(cpu_tdp),
        cpu_pl2_w: state.cpu.rapl_available.then_some(cpu_tdp * 5 / 4),
        cpu_max_freq_mhz: state.cpu.freq_max_mhz,
        cpu_turbo: state.cpu.turbo_available.then_some(true),
        cpu_epp: state
            .cpu
            .epp_available
            .iter()
            .any(|e| e == "balance_performance")
            .then(|| "balance_performance".to_string()),
    };
    let perf_preset = PowerConfig {
        gpu_limit_w: state.gpu.available.then_some(gpu_max),
        cpu_pl1_w: state.cpu.rapl_available.then_some(cpu_tdp * 3 / 2),
        cpu_pl2_w: state.cpu.rapl_available.then_some(cpu_tdp * 2),
        cpu_max_freq_mhz: state.cpu.freq_max_mhz,
        cpu_turbo: state.cpu.turbo_available.then_some(true),
        cpu_epp: state
            .cpu
            .epp_available
            .iter()
            .any(|e| e == "performance")
            .then(|| "performance".to_string()),
    };

    // ---- Top card: live telemetry, actions, and quick presets --------------
    let top_card = div()
        .flex()
        .flex_col()
        .gap_3()
        .px_4()
        .py_3()
        .w_full()
        .flex_shrink_0()
        .bg(theme::surface())
        .border_1()
        .border_color(theme::border())
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap_4()
                .flex_wrap()
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap_6()
                        .flex_wrap()
                        .child(widgets::figure("GPU Power", gpu_power_text, gpu_power_color))
                        .child(widgets::figure(
                            "GPU Temp",
                            fmt_temp(state.gpu.temp_c),
                            temp_color(state.gpu.temp_c),
                        ))
                        .child(widgets::figure(
                            "CPU PL1",
                            fmt_pl(state.cpu.pl1_w),
                            if state.cpu.pl1_w.is_some_and(|w| w <= 500) {
                                theme::accent()
                            } else {
                                theme::text_dim()
                            },
                        ))
                        .child(widgets::figure(
                            "CPU Freq",
                            cpu_freq_text,
                            theme::text(),
                        ))
                        .child(widgets::figure(
                            "CPU Temp",
                            fmt_temp(state.cpu.temp_c),
                            temp_color(state.cpu.temp_c),
                        )),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap_2()
                        .child(
                            Button::new("power-reset")
                                .secondary()
                                .compact()
                                .disabled(busy)
                                .label("Reset defaults")
                                .tooltip("Restore hardware default GPU power limit, CPU TDP, max clock, and turbo")
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.reset_hardware_power();
                                    cx.notify();
                                })),
                        )
                        .child(
                            Button::new("power-apply")
                                .primary()
                                .compact()
                                .disabled(busy || cfg.is_empty())
                                .icon(Icon::new(IconName::Check))
                                .label(if busy { "Applying…" } else { "Apply limits" })
                                .tooltip("Apply selected power limits now via Polkit authentication")
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.apply_power_limits();
                                    cx.notify();
                                })),
                        ),
                ),
        )
        .child(div().h(px(1.)).w_full().bg(theme::border_soft()))
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap_3()
                .flex_wrap()
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap_1()
                        .flex_wrap()
                        .child(
                            div()
                                .text_size(px(12.))
                                .text_color(theme::text_dim())
                                .mr_1()
                                .child("Presets"),
                        )
                        .child(widgets::chip(
                            "power-preset-eco",
                            "Eco / Quiet",
                            cfg == eco_preset,
                            cx.listener(move |this, _, _, cx| {
                                let p = eco_preset.clone();
                                this.update_power(
                                    "Loaded Eco / Quiet power preset — click Apply limits",
                                    |c| *c = p,
                                );
                                cx.notify();
                            }),
                        ))
                        .child(widgets::chip(
                            "power-preset-bal",
                            "Balanced",
                            cfg == bal_preset,
                            cx.listener(move |this, _, _, cx| {
                                let p = bal_preset.clone();
                                this.update_power(
                                    "Loaded Balanced power preset — click Apply limits",
                                    |c| *c = p,
                                );
                                cx.notify();
                            }),
                        ))
                        .child(widgets::chip(
                            "power-preset-perf",
                            "Performance",
                            cfg == perf_preset,
                            cx.listener(move |this, _, _, cx| {
                                let p = perf_preset.clone();
                                this.update_power(
                                    "Loaded Performance power preset — click Apply limits",
                                    |c| *c = p,
                                );
                                cx.notify();
                            }),
                        ))
                        .child(widgets::chip(
                            "power-preset-clear",
                            "Clear targets",
                            cfg.is_empty(),
                            cx.listener(|this, _, _, cx| {
                                this.update_power("Cleared pending power targets", |c| {
                                    *c = PowerConfig::default();
                                });
                                cx.notify();
                            }),
                        )),
                )
                .child(widgets::tag(
                    "Changes apply live via pkexec without restarting rustingstrata",
                )),
        );

    // ---- Left panel: GPU Power Limit --------------------------------------
    let gpu_body: AnyElement =
        if state.gpu.available {
            let ratio = match (state.gpu.draw_w, state.gpu.max_w.or(state.gpu.limit_w)) {
                (Some(d), Some(m)) if m > 0.0 => (d / m).clamp(0.0, 1.0) as f32,
                _ => 0.0,
            };
            let filled = (ratio * 100.0).round() as u64;
            let quick = gpu_quick_watts(gpu_min, gpu_def, gpu_max);
            let cur_target = cfg.gpu_limit_w;
            let target_label = cur_target
                .map(|w| format!("{w} W"))
                .unwrap_or_else(|| "Keep".into());

            div()
                .flex()
                .flex_col()
                .gap_3()
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap_2()
                        .p_2()
                        .bg(theme::surface_raised())
                        .border_1()
                        .border_color(theme::border_soft())
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .child(widgets::tag("Live draw vs max"))
                                .child(widgets::tag(format!(
                                    "Current limit: {}",
                                    state
                                        .gpu
                                        .limit_w
                                        .map(|w| format!("{w:.0} W"))
                                        .unwrap_or_else(|| "—".into())
                                ))),
                        )
                        .child(
                            div()
                                .flex()
                                .w_full()
                                .h(px(8.))
                                .bg(theme::border_soft())
                                .child(
                                    div()
                                        .h_full()
                                        .flex_grow(filled.max(1) as f32)
                                        .bg(gpu_power_color),
                                )
                                .child(
                                    div()
                                        .h_full()
                                        .flex_grow(100u64.saturating_sub(filled) as f32),
                                ),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap_2()
                        .px_2()
                        .py(px(8.))
                        .bg(theme::surface_raised())
                        .child(
                            div()
                                .text_size(px(12.))
                                .text_color(theme::text_dim())
                                .child("Power limit target"),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap_1()
                                .child(widgets::chip(
                                    "gpu-pl-keep",
                                    "Keep",
                                    cur_target.is_none(),
                                    cx.listener(|this, _, _, cx| {
                                        this.update_power("GPU power limit: Keep current", |c| {
                                            c.gpu_limit_w = None;
                                        });
                                        cx.notify();
                                    }),
                                ))
                                .child(
                                    Button::new("gpu-pl-down")
                                        .ghost()
                                        .compact()
                                        .icon(Icon::new(IconName::Minus))
                                        .accessibility_label("Decrease GPU power limit")
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            let base = this
                                                .config
                                                .power
                                                .gpu_limit_w
                                                .or_else(|| {
                                                    this.info
                                                        .power
                                                        .gpu
                                                        .limit_w
                                                        .map(|v| v.round() as u32)
                                                })
                                                .unwrap_or(gpu_def);
                                            let next =
                                                base.saturating_sub(5).clamp(gpu_min, gpu_max);
                                            this.update_power(
                                                format!("GPU power target: {next} W"),
                                                |c| c.gpu_limit_w = Some(next),
                                            );
                                            cx.notify();
                                        })),
                                )
                                .child(
                                    div()
                                        .w(px(58.))
                                        .text_center()
                                        .text_size(px(12.))
                                        .font_family(theme::MONO)
                                        .text_color(if cur_target.is_some() {
                                            theme::accent()
                                        } else {
                                            theme::text_muted()
                                        })
                                        .child(target_label),
                                )
                                .child(
                                    Button::new("gpu-pl-up")
                                        .ghost()
                                        .compact()
                                        .icon(Icon::new(IconName::Plus))
                                        .accessibility_label("Increase GPU power limit")
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            let base = this
                                                .config
                                                .power
                                                .gpu_limit_w
                                                .or_else(|| {
                                                    this.info
                                                        .power
                                                        .gpu
                                                        .limit_w
                                                        .map(|v| v.round() as u32)
                                                })
                                                .unwrap_or(gpu_def);
                                            let next = (base + 5).clamp(gpu_min, gpu_max);
                                            this.update_power(
                                                format!("GPU power target: {next} W"),
                                                |c| c.gpu_limit_w = Some(next),
                                            );
                                            cx.notify();
                                        })),
                                ),
                        ),
                )
                .child(div().flex().items_center().gap_1().flex_wrap().children(
                    quick.into_iter().map(|w| {
                        let label = if w == gpu_def {
                            format!("{w}W (Def)")
                        } else if w == gpu_min {
                            format!("{w}W (Min)")
                        } else if w == gpu_max && gpu_max > gpu_def {
                            format!("{w}W (Max)")
                        } else {
                            format!("{w}W")
                        };
                        widgets::chip(
                            format!("gpu-pl-{w}"),
                            label,
                            cur_target == Some(w),
                            cx.listener(move |this, _, _, cx| {
                                this.update_power(format!("GPU power target: {w} W"), |c| {
                                    c.gpu_limit_w = Some(w);
                                });
                                cx.notify();
                            }),
                        )
                    }),
                ))
                .child(widgets::kv(
                    "Hardware range",
                    format!("{gpu_min}–{gpu_max} W · Default {gpu_def} W"),
                ))
                .child(widgets::tag(
                    "Uses nvidia-smi -i 0 -pl <W>. Resets on reboot unless reapplied.",
                ))
                .into_any_element()
        } else {
            widgets::empty(
                IconName::Cpu,
                "No NVIDIA GPU power control detected (nvidia-smi unavailable)",
            )
        };

    let gpu_panel = widgets::panel(
        "GPU Power Limit",
        Some(if state.gpu.available {
            state.gpu.name.clone()
        } else {
            "Unavailable".into()
        }),
        gpu_body,
    );

    // ---- Right panel: CPU Power & Frequency -------------------------------
    let mut cpu_rows = div().flex().flex_col().gap_2();

    if state.cpu.rapl_available {
        let pl1_cur = cfg.cpu_pl1_w;
        let pl1_max = (cpu_tdp * 2).max(125);
        cpu_rows = cpu_rows.child(
            div()
                .flex()
                .flex_col()
                .gap_1()
                .px_2()
                .py(px(6.))
                .bg(theme::surface_raised())
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap_2()
                        .child(
                            div()
                                .text_size(px(12.))
                                .text_color(theme::text_dim())
                                .child("RAPL PL1 (Sustained)"),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap_1()
                                .child(widgets::chip(
                                    "cpu-pl1-keep",
                                    "Keep",
                                    pl1_cur.is_none(),
                                    cx.listener(|this, _, _, cx| {
                                        this.update_power("CPU PL1: Keep current", |c| {
                                            c.cpu_pl1_w = None;
                                        });
                                        cx.notify();
                                    }),
                                ))
                                .child(
                                    Button::new("cpu-pl1-down")
                                        .ghost()
                                        .compact()
                                        .icon(Icon::new(IconName::Minus))
                                        .accessibility_label("Decrease CPU PL1")
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            let base =
                                                this.config.power.cpu_pl1_w.unwrap_or(cpu_tdp);
                                            let next = base.saturating_sub(5).clamp(10, pl1_max);
                                            this.update_power(
                                                format!("CPU PL1 target: {next} W"),
                                                |c| c.cpu_pl1_w = Some(next),
                                            );
                                            cx.notify();
                                        })),
                                )
                                .child(
                                    div()
                                        .w(px(52.))
                                        .text_center()
                                        .text_size(px(12.))
                                        .font_family(theme::MONO)
                                        .text_color(if pl1_cur.is_some() {
                                            theme::accent()
                                        } else {
                                            theme::text_muted()
                                        })
                                        .child(
                                            pl1_cur
                                                .map(|w| format!("{w} W"))
                                                .unwrap_or_else(|| "Keep".into()),
                                        ),
                                )
                                .child(
                                    Button::new("cpu-pl1-up")
                                        .ghost()
                                        .compact()
                                        .icon(Icon::new(IconName::Plus))
                                        .accessibility_label("Increase CPU PL1")
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            let base =
                                                this.config.power.cpu_pl1_w.unwrap_or(cpu_tdp);
                                            let next = (base + 5).clamp(10, pl1_max);
                                            this.update_power(
                                                format!("CPU PL1 target: {next} W"),
                                                |c| c.cpu_pl1_w = Some(next),
                                            );
                                            cx.notify();
                                        })),
                                ),
                        ),
                )
                .child(
                    div().flex().items_center().gap_1().flex_wrap().children(
                        [25u32, 35, 45, 55, 65, 85]
                            .into_iter()
                            .filter(|&w| w <= pl1_max)
                            .map(|w| {
                                widgets::chip(
                                    format!("cpu-pl1-{w}"),
                                    if w == cpu_tdp {
                                        format!("{w}W (TDP)")
                                    } else {
                                        format!("{w}W")
                                    },
                                    pl1_cur == Some(w),
                                    cx.listener(move |this, _, _, cx| {
                                        this.update_power(format!("CPU PL1 target: {w} W"), |c| {
                                            c.cpu_pl1_w = Some(w);
                                        });
                                        cx.notify();
                                    }),
                                )
                            }),
                    ),
                ),
        );

        let pl2_cur = cfg.cpu_pl2_w;
        let pl2_max = (cpu_tdp * 3).max(150);
        cpu_rows = cpu_rows.child(
            div()
                .flex()
                .flex_col()
                .gap_1()
                .px_2()
                .py(px(6.))
                .bg(theme::surface_raised())
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap_2()
                        .child(
                            div()
                                .text_size(px(12.))
                                .text_color(theme::text_dim())
                                .child("RAPL PL2 (Burst)"),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap_1()
                                .child(widgets::chip(
                                    "cpu-pl2-keep",
                                    "Keep",
                                    pl2_cur.is_none(),
                                    cx.listener(|this, _, _, cx| {
                                        this.update_power("CPU PL2: Keep current", |c| {
                                            c.cpu_pl2_w = None;
                                        });
                                        cx.notify();
                                    }),
                                ))
                                .child(
                                    Button::new("cpu-pl2-down")
                                        .ghost()
                                        .compact()
                                        .icon(Icon::new(IconName::Minus))
                                        .accessibility_label("Decrease CPU PL2")
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            let base = this
                                                .config
                                                .power
                                                .cpu_pl2_w
                                                .unwrap_or(cpu_tdp * 5 / 4);
                                            let next = base.saturating_sub(5).clamp(10, pl2_max);
                                            this.update_power(
                                                format!("CPU PL2 target: {next} W"),
                                                |c| c.cpu_pl2_w = Some(next),
                                            );
                                            cx.notify();
                                        })),
                                )
                                .child(
                                    div()
                                        .w(px(52.))
                                        .text_center()
                                        .text_size(px(12.))
                                        .font_family(theme::MONO)
                                        .text_color(if pl2_cur.is_some() {
                                            theme::accent()
                                        } else {
                                            theme::text_muted()
                                        })
                                        .child(
                                            pl2_cur
                                                .map(|w| format!("{w} W"))
                                                .unwrap_or_else(|| "Keep".into()),
                                        ),
                                )
                                .child(
                                    Button::new("cpu-pl2-up")
                                        .ghost()
                                        .compact()
                                        .icon(Icon::new(IconName::Plus))
                                        .accessibility_label("Increase CPU PL2")
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            let base = this
                                                .config
                                                .power
                                                .cpu_pl2_w
                                                .unwrap_or(cpu_tdp * 5 / 4);
                                            let next = (base + 5).clamp(10, pl2_max);
                                            this.update_power(
                                                format!("CPU PL2 target: {next} W"),
                                                |c| c.cpu_pl2_w = Some(next),
                                            );
                                            cx.notify();
                                        })),
                                ),
                        ),
                )
                .child(
                    div().flex().items_center().gap_1().flex_wrap().children(
                        [35u32, 50, 65, 85, 110]
                            .into_iter()
                            .filter(|&w| w <= pl2_max)
                            .map(|w| {
                                widgets::chip(
                                    format!("cpu-pl2-{w}"),
                                    format!("{w}W"),
                                    pl2_cur == Some(w),
                                    cx.listener(move |this, _, _, cx| {
                                        this.update_power(format!("CPU PL2 target: {w} W"), |c| {
                                            c.cpu_pl2_w = Some(w);
                                        });
                                        cx.notify();
                                    }),
                                )
                            }),
                    ),
                ),
        );
    }

    if state.cpu.freq_min_mhz.is_some() && state.cpu.freq_max_mhz.is_some() {
        let freq_cur = cfg.cpu_max_freq_mhz;
        let freqs = cpu_quick_freqs(cpu_min_mhz, cpu_max_mhz);
        cpu_rows = cpu_rows.child(
            div()
                .flex()
                .flex_col()
                .gap_1()
                .px_2()
                .py(px(6.))
                .bg(theme::surface_raised())
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap_2()
                        .child(
                            div()
                                .text_size(px(12.))
                                .text_color(theme::text_dim())
                                .child("Max CPU Freq"),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap_1()
                                .child(widgets::chip(
                                    "cpu-freq-keep",
                                    "Keep",
                                    freq_cur.is_none(),
                                    cx.listener(|this, _, _, cx| {
                                        this.update_power("Max CPU freq: Keep current", |c| {
                                            c.cpu_max_freq_mhz = None;
                                        });
                                        cx.notify();
                                    }),
                                ))
                                .child(
                                    Button::new("cpu-freq-down")
                                        .ghost()
                                        .compact()
                                        .icon(Icon::new(IconName::Minus))
                                        .accessibility_label("Decrease max CPU frequency")
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            let base = this
                                                .config
                                                .power
                                                .cpu_max_freq_mhz
                                                .or(this.info.power.cpu.freq_cap_mhz)
                                                .unwrap_or(cpu_max_mhz);
                                            let next = base
                                                .saturating_sub(100)
                                                .clamp(cpu_min_mhz, cpu_max_mhz);
                                            this.update_power(
                                                format!("Max CPU freq target: {next} MHz"),
                                                |c| c.cpu_max_freq_mhz = Some(next),
                                            );
                                            cx.notify();
                                        })),
                                )
                                .child(
                                    div()
                                        .w(px(68.))
                                        .text_center()
                                        .text_size(px(12.))
                                        .font_family(theme::MONO)
                                        .text_color(if freq_cur.is_some() {
                                            theme::accent()
                                        } else {
                                            theme::text_muted()
                                        })
                                        .child(
                                            freq_cur
                                                .map(|m| format!("{:.1} GHz", m as f64 / 1000.0))
                                                .unwrap_or_else(|| "Keep".into()),
                                        ),
                                )
                                .child(
                                    Button::new("cpu-freq-up")
                                        .ghost()
                                        .compact()
                                        .icon(Icon::new(IconName::Plus))
                                        .accessibility_label("Increase max CPU frequency")
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            let base = this
                                                .config
                                                .power
                                                .cpu_max_freq_mhz
                                                .or(this.info.power.cpu.freq_cap_mhz)
                                                .unwrap_or(cpu_max_mhz);
                                            let next = (base + 100).clamp(cpu_min_mhz, cpu_max_mhz);
                                            this.update_power(
                                                format!("Max CPU freq target: {next} MHz"),
                                                |c| c.cpu_max_freq_mhz = Some(next),
                                            );
                                            cx.notify();
                                        })),
                                ),
                        ),
                )
                .child(div().flex().items_center().gap_1().flex_wrap().children(
                    freqs.into_iter().map(|m| {
                        let label = if m == cpu_max_mhz {
                            format!("{:.1}G (Max)", m as f64 / 1000.0)
                        } else {
                            format!("{:.1}G", m as f64 / 1000.0)
                        };
                        widgets::chip(
                            format!("cpu-freq-{m}"),
                            label,
                            freq_cur == Some(m),
                            cx.listener(move |this, _, _, cx| {
                                this.update_power(format!("Max CPU freq target: {m} MHz"), |c| {
                                    c.cpu_max_freq_mhz = Some(m)
                                });
                                cx.notify();
                            }),
                        )
                    }),
                )),
        );
    }

    if state.cpu.turbo_available {
        cpu_rows = cpu_rows.child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap_2()
                .px_2()
                .py(px(6.))
                .bg(theme::surface_raised())
                .child(
                    div()
                        .text_size(px(12.))
                        .text_color(theme::text_dim())
                        .child("Turbo Boost"),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap_1()
                        .child(widgets::chip(
                            "cpu-turbo-keep",
                            "Keep",
                            cfg.cpu_turbo.is_none(),
                            cx.listener(|this, _, _, cx| {
                                this.update_power("Turbo Boost: Keep current", |c| {
                                    c.cpu_turbo = None;
                                });
                                cx.notify();
                            }),
                        ))
                        .child(widgets::chip(
                            "cpu-turbo-on",
                            "On",
                            cfg.cpu_turbo == Some(true),
                            cx.listener(|this, _, _, cx| {
                                this.update_power("Turbo Boost target: On", |c| {
                                    c.cpu_turbo = Some(true);
                                });
                                cx.notify();
                            }),
                        ))
                        .child(widgets::chip(
                            "cpu-turbo-off",
                            "Off",
                            cfg.cpu_turbo == Some(false),
                            cx.listener(|this, _, _, cx| {
                                this.update_power("Turbo Boost target: Off", |c| {
                                    c.cpu_turbo = Some(false);
                                });
                                cx.notify();
                            }),
                        )),
                ),
        );
    }

    if !state.cpu.epp_available.is_empty() {
        cpu_rows = cpu_rows.child(
            div()
                .flex()
                .flex_col()
                .gap_1()
                .px_2()
                .py(px(6.))
                .bg(theme::surface_raised())
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child(
                            div()
                                .text_size(px(12.))
                                .text_color(theme::text_dim())
                                .child("Energy Preference"),
                        )
                        .child(widgets::tag(
                            state.cpu.epp_current.clone().unwrap_or_else(|| "—".into()),
                        )),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap_1()
                        .flex_wrap()
                        .child(widgets::chip(
                            "cpu-epp-keep",
                            "Keep",
                            cfg.cpu_epp.is_none(),
                            cx.listener(|this, _, _, cx| {
                                this.update_power("CPU EPP: Keep current", |c| {
                                    c.cpu_epp = None;
                                });
                                cx.notify();
                            }),
                        ))
                        .children(state.cpu.epp_available.iter().cloned().map(|epp| {
                            let active = cfg.cpu_epp.as_deref() == Some(epp.as_str());
                            let id = format!("cpu-epp-{epp}");
                            let label = epp.clone();
                            widgets::chip(
                                id,
                                label,
                                active,
                                cx.listener(move |this, _, _, cx| {
                                    let val = epp.clone();
                                    this.update_power(format!("CPU EPP target: {val}"), |c| {
                                        c.cpu_epp = Some(val);
                                    });
                                    cx.notify();
                                }),
                            )
                        })),
                ),
        );
    }

    let cpu_panel = widgets::panel(
        "CPU Power & Frequency",
        Some(if state.cpu.cores > 0 {
            format!("{} cores · TDP {cpu_tdp} W", state.cpu.cores)
        } else {
            "Linux sysfs".into()
        }),
        cpu_rows,
    );

    div()
        .flex()
        .flex_col()
        .gap_3()
        .p_4()
        .w_full()
        .child(top_card)
        .child(
            div()
                .flex()
                .gap_3()
                .w_full()
                .h(px(410.))
                .flex_shrink_0()
                .child(div().flex_1().min_w_0().child(gpu_panel))
                .child(div().flex_1().min_w_0().child(cpu_panel)),
        )
        .into_any_element()
}
