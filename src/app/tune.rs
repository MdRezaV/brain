//! Hardware budget controls, automatic profile generation, and live auto-tuning.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use gpui::prelude::*;
use gpui::{AnyElement, Context, FontWeight, IntoElement, Styled, div, px};
use gpui_component::button::{Button, ButtonVariants};
use gpui_component::{Disableable, Icon};
use gpui_kit_assets::IconName;

use crate::app::{Brain, ctx_text, widgets};
use crate::config::Profile;
use crate::theme;
use crate::tuner::{
    HardwareProfile, TrialRecord, TuneDepth, TuneEvent, TuneHistoryEntry, TuneMode,
};

/// Live state for the background auto-tuner.
pub struct TuneState {
    pub running: bool,
    pub cancel: Option<Arc<AtomicBool>>,
    pub depth: TuneDepth,
    pub targets_open: bool,
    pub mode_label: String,
    pub step_index: usize,
    pub step_total: usize,
    pub current_label: String,
    pub current_detail: String,
    pub best: Option<Profile>,
    pub picked_trial: Option<usize>,
    pub trials: Vec<TrialRecord>,
    pub logs: Vec<String>,
    pub summary: Option<(String, bool)>,
}

impl Default for TuneState {
    fn default() -> Self {
        Self {
            running: false,
            cancel: None,
            depth: TuneDepth::Standard,
            targets_open: true,
            mode_label: String::new(),
            step_index: 0,
            step_total: 0,
            current_label: String::new(),
            current_detail: String::new(),
            best: None,
            picked_trial: None,
            trials: Vec::new(),
            logs: Vec::new(),
            summary: None,
        }
    }
}

impl TuneState {
    pub fn reset_for(&mut self, mode: &TuneMode, cancel: Arc<AtomicBool>) {
        self.running = true;
        self.cancel = Some(cancel);
        self.mode_label = mode.title();
        self.step_index = 0;
        self.step_total = 0;
        self.current_label = "Preparing…".into();
        self.current_detail.clear();
        self.best = None;
        self.picked_trial = None;
        self.trials.clear();
        self.logs.clear();
        self.summary = None;
    }

    pub fn load_history(&mut self, entry: TuneHistoryEntry) {
        self.running = false;
        self.cancel = None;
        self.mode_label = entry.mode_label;
        self.step_index = entry.trials.len();
        self.step_total = entry.trials.len();
        self.current_label.clear();
        self.current_detail.clear();
        self.best = entry.best;
        self.picked_trial = entry.picked_trial;
        self.trials = entry.trials;
        self.logs.clear();
        self.summary = entry.summary;
    }

    pub fn clear_history(&mut self) {
        let depth = self.depth;
        let targets_open = self.targets_open;
        *self = Self {
            depth,
            targets_open,
            ..Self::default()
        };
    }

    pub fn to_history(&self) -> TuneHistoryEntry {
        TuneHistoryEntry {
            mode_label: self.mode_label.clone(),
            best: self.best.clone(),
            trials: self.trials.clone(),
            summary: self.summary.clone(),
            picked_trial: self.picked_trial,
        }
    }

    pub fn apply(&mut self, event: TuneEvent) -> Option<Profile> {
        match event {
            TuneEvent::Started { mode, total } => {
                self.mode_label = mode;
                self.step_total = total;
                self.step_index = 0;
                self.picked_trial = None;
                None
            }
            TuneEvent::Step {
                index,
                total,
                label,
                detail,
            } => {
                self.step_index = index;
                self.step_total = total;
                self.current_label = label;
                self.current_detail = detail;
                None
            }
            TuneEvent::Trial(record) => {
                self.trials.push(record);
                None
            }
            TuneEvent::Best(profile) => {
                self.best = Some(*profile);
                None
            }
            TuneEvent::ProfileUpdated(profile) => Some(*profile),
            TuneEvent::ProfilesSynced(_) => None,
            TuneEvent::Log(line) => {
                self.logs.push(line);
                let extra = self.logs.len().saturating_sub(200);
                self.logs.drain(..extra);
                None
            }
            TuneEvent::Finished {
                summary,
                ok,
                cancelled,
            } => {
                self.running = false;
                self.cancel = None;
                self.summary = Some((summary, ok && !cancelled));
                None
            }
        }
    }
}

pub fn render(app: &mut Brain, cx: &mut Context<Brain>) -> AnyElement {
    let hw = HardwareProfile::from_sys(&app.info, &app.config);
    let reserve = app.config.vram_margin_mb;
    let ram_reserve = app.config.ram_margin_mb;
    let renderer = app.config.renderer.clone();
    let enabled_kvs = app.config.enabled_tune_kvs();
    let enabled_ctxs = app.config.enabled_tune_contexts_k();
    let mtp_on_enabled = app.config.tune_mtp_on;
    let mtp_off_enabled = app.config.tune_mtp_off;
    let host_kv_enabled = app.config.tune_host_kv;
    let find_max_enabled = app.config.tune_find_max_ctx;
    let realistic_prompt = app.config.tune_realistic_prompt;
    let model_ready = !app.config.model_path().is_empty()
        && std::path::Path::new(&app.config.model_path()).is_file();
    let busy = app.tune.running || app.stopping;
    let selected_name = app.profile().name.clone();
    let selected_goal = app.profile().goal_label().unwrap_or("BALANCED");
    let total_profiles = app.config.profiles.len();
    let measured_profiles = app
        .config
        .profiles
        .iter()
        .filter(|p| p.is_measured())
        .count();

    // ---- Top card: Hardware identity & desktop reserves -------------------
    let vram_presets: &[(&str, u64)] = &[
        ("Off", 0),
        ("512M", 512),
        ("1G", 1024),
        ("2G", 2048),
        ("3G", 3072),
        ("4G", 4096),
    ];
    let ram_presets: &[(&str, u64)] = &[("512M", 512), ("2G", 2048), ("4G", 4096), ("8G", 8192)];

    let budget_color = if hw.ai_budget_mb >= 7_000 {
        theme::ok()
    } else if hw.ai_budget_mb >= 3_000 {
        theme::accent()
    } else {
        theme::warn()
    };

    let hw_card = div()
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
                .gap_3()
                .flex_wrap()
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap_1()
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap_2()
                                .child(widgets::lamp(if hw.vram_total_mb > 0 {
                                    theme::ok()
                                } else {
                                    theme::warn()
                                }))
                                .child(
                                    div()
                                        .text_size(px(14.))
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(theme::text())
                                        .child(hw.gpu_name.clone()),
                                )
                                .child(widgets::tag(hw.tier_label())),
                        )
                        .child(widgets::tag(format!(
                            "{} total · {} driver · {} RAM · {} cores · {}",
                            crate::sys::mib(hw.vram_total_mb),
                            crate::sys::mib(hw.vram_reserved_mb),
                            crate::sys::mib(hw.ram_total_mb),
                            hw.cores,
                            if hw.has_igpu {
                                "Dual-GPU (iGPU + dGPU)"
                            } else {
                                "Single-GPU desktop"
                            }
                        ))),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap_4()
                        .child(widgets::figure(
                            "AI VRAM budget",
                            crate::sys::mib(hw.ai_budget_mb),
                            budget_color,
                        ))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap_2()
                                .child(
                                    Button::new("auto-reserves")
                                        .secondary()
                                        .compact()
                                        .disabled(busy)
                                        .label("Auto reserves")
                                        .tooltip(format!(
                                            "Apply recommended {} MiB VRAM & {} MiB RAM reserves for this PC",
                                            hw.recommended_vram_margin_mb(),
                                            hw.recommended_ram_margin_mb()
                                        ))
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.apply_recommended_reserves();
                                            cx.notify();
                                        })),
                                )
                                .child(
                                    Button::new("gen-profiles")
                                        .primary()
                                        .compact()
                                        .disabled(busy)
                                        .icon(Icon::new(IconName::RefreshCw))
                                        .label("Generate profiles")
                                        .tooltip("Create a fresh hardware-tailored profile suite for this GPU and VRAM reserve")
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.generate_profiles(true);
                                            cx.notify();
                                        })),
                                ),
                        ),
                ),
        )
        .child(div().h(px(1.)).w_full().bg(theme::border_soft()))
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap_4()
                .flex_wrap()
                .child(
                    // Desktop VRAM reserve controls
                    div()
                        .flex()
                        .items_center()
                        .gap_2()
                        .flex_wrap()
                        .child(
                            div()
                                .text_size(px(12.))
                                .text_color(theme::text_dim())
                                .child("Desktop VRAM reserve"),
                        )
                        .child(
                            Button::new("vram-down")
                                .ghost()
                                .compact()
                                .disabled(busy || reserve == 0)
                                .icon(Icon::new(IconName::Minus))
                                .accessibility_label("Decrease VRAM reserve")
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.step_vram_margin(-256);
                                    cx.notify();
                                })),
                        )
                        .child(
                            div()
                                .w(px(74.))
                                .text_center()
                                .text_size(px(12.))
                                .font_family(theme::MONO)
                                .text_color(theme::accent())
                                .child(if reserve > 0 {
                                    format!("{} MiB", widgets::count(reserve))
                                } else {
                                    "Engine".into()
                                }),
                        )
                        .child(
                            Button::new("vram-up")
                                .ghost()
                                .compact()
                                .disabled(busy)
                                .icon(Icon::new(IconName::Plus))
                                .accessibility_label("Increase VRAM reserve")
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.step_vram_margin(256);
                                    cx.notify();
                                })),
                        )
                        .children(vram_presets.iter().map(|&(label, mb)| {
                            widgets::chip(
                                format!("vram-preset-{mb}"),
                                label,
                                reserve == mb,
                                cx.listener(move |this, _, _, cx| {
                                    if !this.tune.running {
                                        this.set_vram_margin(mb);
                                        cx.notify();
                                    }
                                }),
                            )
                        })),
                )
                .child(
                    // Host RAM reserve + window renderer
                    div()
                        .flex()
                        .items_center()
                        .gap_3()
                        .flex_wrap()
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap_1()
                                .child(
                                    div()
                                        .text_size(px(12.))
                                        .text_color(theme::text_dim())
                                        .mr_1()
                                        .child("RAM reserve"),
                                )
                                .children(ram_presets.iter().map(|&(label, mb)| {
                                    widgets::chip(
                                        format!("ram-preset-{mb}"),
                                        label,
                                        ram_reserve == mb,
                                        cx.listener(move |this, _, _, cx| {
                                            if !this.tune.running {
                                                this.set_ram_margin(mb);
                                                cx.notify();
                                            }
                                        }),
                                    )
                                })),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap_1()
                                .child(
                                    div()
                                        .text_size(px(12.))
                                        .text_color(theme::text_dim())
                                        .mr_1()
                                        .child("UI"),
                                )
                                .children(["software", "auto", "nvidia", "amd", "intel"].into_iter().map(|r| {
                                    let active = renderer.eq_ignore_ascii_case(r);
                                    let label = match r {
                                        "software" => "Software",
                                        "auto" => "Auto",
                                        "nvidia" => "NVIDIA",
                                        "amd" => "AMD",
                                        _ => "Intel",
                                    };
                                    widgets::chip(
                                        format!("renderer-{r}"),
                                        label,
                                        active,
                                        cx.listener(move |this, _, _, cx| {
                                            this.set_renderer(r);
                                            cx.notify();
                                        }),
                                    )
                                })),
                        ),
                ),
        )
        .child(div().h(px(1.)).w_full().bg(theme::border_soft()))
        .child(
            div()
                .flex()
                .flex_col()
                .gap_2()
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
                                        .child("KV quant"),
                                )
                                .children(
                                    (if hw.is_llama {
                                        crate::config::ALL_LLAMA_KV_FORMATS
                                    } else {
                                        crate::config::ALL_KV_FORMATS
                                    })
                                    .iter()
                                    .map(|&kv| {
                                        let active = enabled_kvs
                                            .iter()
                                            .any(|k| k.eq_ignore_ascii_case(kv));
                                        widgets::chip(
                                            format!("tune-kv-{kv}"),
                                            kv.to_uppercase(),
                                            active,
                                            cx.listener(move |this, _, _, cx| {
                                                if !this.tune.running {
                                                    this.toggle_tune_kv(kv);
                                                    cx.notify();
                                                }
                                            }),
                                        )
                                    }),
                                ),
                        )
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
                                        .child("Variants"),
                                )
                                .child(widgets::chip(
                                    "tune-mtp-on",
                                    if hw.is_llama { "DFlash ON" } else { "MTP ON" },
                                    mtp_on_enabled,
                                    cx.listener(|this, _, _, cx| {
                                        if !this.tune.running {
                                            this.toggle_tune_mtp(true);
                                            cx.notify();
                                        }
                                    }),
                                ))
                                .child(widgets::chip(
                                    "tune-mtp-off",
                                    if hw.is_llama { "DFlash OFF" } else { "MTP OFF" },
                                    mtp_off_enabled,
                                    cx.listener(|this, _, _, cx| {
                                        if !this.tune.running {
                                            this.toggle_tune_mtp(false);
                                            cx.notify();
                                        }
                                    }),
                                ))
                                .child(widgets::chip(
                                    "tune-host-kv",
                                    "HostKV",
                                    host_kv_enabled,
                                    cx.listener(|this, _, _, cx| {
                                        if !this.tune.running {
                                            this.toggle_tune_host_kv();
                                            cx.notify();
                                        }
                                    }),
                                ))
                                .child(widgets::chip(
                                    "tune-find-max",
                                    "Find Max Ctx",
                                    find_max_enabled,
                                    cx.listener(|this, _, _, cx| {
                                        if !this.tune.running {
                                            this.toggle_tune_find_max_ctx();
                                            cx.notify();
                                        }
                                    }),
                                ))
                                .child(widgets::chip(
                                    "tune-realistic-prompt",
                                    "Realistic Prompt",
                                    realistic_prompt,
                                    cx.listener(|this, _, _, cx| {
                                        if !this.tune.running {
                                            this.toggle_tune_realistic_prompt();
                                            cx.notify();
                                        }
                                    }),
                                )),
                        ),
                )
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
                                .child("Contexts"),
                        )
                        .children(crate::config::ALL_CONTEXTS_K.iter().map(|&ctx_k| {
                            let active = enabled_ctxs.contains(&ctx_k);
                            widgets::chip(
                                format!("tune-ctx-{ctx_k}"),
                                format!("{ctx_k}K"),
                                active,
                                cx.listener(move |this, _, _, cx| {
                                    if !this.tune.running {
                                        this.toggle_tune_context_k(ctx_k);
                                        cx.notify();
                                    }
                                }),
                            )
                        })),
                ),
        );

    let targets = app.config.tune_targets.clone();
    let targets_open = app.tune.targets_open;
    let targets_summary = targets.summary();
    let min_prefill = targets.min_prefill_tok_s;
    let min_decode = targets.min_decode_tok_s;
    let prefill_cap_on = targets.prefill_optional_above_min;
    let decode_cap_on = targets.decode_optional_above_min;
    let bias_presets: &[(&str, f64, f64)] = &[
        ("Decode", 1.0, 0.0),
        ("85/15", 0.85, 0.15),
        ("65/35", 0.65, 0.35),
        ("35/65", 0.35, 0.65),
        ("Prefill", 0.0, 1.0),
    ];
    let prefill_presets: &[(&str, Option<f64>)] = &[
        ("Off", None),
        ("300", Some(300.0)),
        ("450", Some(450.0)),
        ("600", Some(600.0)),
        ("800", Some(800.0)),
        ("1K", Some(1000.0)),
    ];
    let decode_presets: &[(&str, Option<f64>)] = &[
        ("Off", None),
        ("30", Some(30.0)),
        ("40", Some(40.0)),
        ("50", Some(50.0)),
        ("60", Some(60.0)),
        ("75", Some(75.0)),
    ];
    let quality_presets: &[(&str, Option<f64>)] = &[
        ("Any", None),
        ("97%", Some(97.0)),
        ("98.5%", Some(98.5)),
        ("99.4%", Some(99.4)),
        ("100%", Some(100.0)),
    ];
    let max_vram_presets: &[(&str, Option<u64>)] = &[
        ("Off", None),
        ("6G", Some(6144)),
        ("8G", Some(8192)),
        ("10G", Some(10240)),
        ("12G", Some(12288)),
    ];
    let pp_presets: &[(&str, Option<u32>)] = &[
        ("Auto", None),
        ("512", Some(512)),
        ("1K", Some(1024)),
        ("2K", Some(2048)),
        ("4K", Some(4096)),
        ("8K", Some(8192)),
    ];
    let tg_presets: &[(&str, Option<u32>)] = &[
        ("Auto", None),
        ("32", Some(32)),
        ("64", Some(64)),
        ("128", Some(128)),
        ("256", Some(256)),
    ];
    let reps_presets: &[(&str, Option<u32>)] = &[
        ("Auto", None),
        ("1×", Some(1)),
        ("2×", Some(2)),
        ("3×", Some(3)),
        ("4×", Some(4)),
        ("5×", Some(5)),
    ];

    let targets_section = div()
        .flex()
        .flex_col()
        .gap_2()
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
                        .gap_2()
                        .child(widgets::chip(
                            "toggle-targets-panel",
                            if targets_open {
                                "Targets & scoring ▾"
                            } else {
                                "Targets & scoring ▸"
                            },
                            !targets.is_default(),
                            cx.listener(|this, _, _, cx| {
                                this.tune.targets_open = !this.tune.targets_open;
                                cx.notify();
                            }),
                        ))
                        .child(widgets::tag(targets_summary.clone())),
                )
                .when(!targets.is_default(), |d| {
                    d.child(
                        Button::new("reset-tune-targets")
                            .ghost()
                            .compact()
                            .disabled(busy)
                            .label("Reset targets")
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.reset_tune_targets();
                                cx.notify();
                            })),
                    )
                }),
        )
        .when(targets_open, |d| {
            d.child(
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
                                    .child("Min prefill"),
                            )
                            .child(
                                Button::new("min-pp-down")
                                    .ghost()
                                    .compact()
                                    .disabled(busy || min_prefill.is_none())
                                    .icon(Icon::new(IconName::Minus))
                                    .accessibility_label("Decrease minimum prefill")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.update_tune_targets(|t| {
                                            let next = t.min_prefill_tok_s.unwrap_or(0.0) - 50.0;
                                            t.min_prefill_tok_s = (next >= 50.0).then_some(next);
                                        });
                                        cx.notify();
                                    })),
                            )
                            .child(
                                div()
                                    .w(px(52.))
                                    .text_center()
                                    .text_size(px(12.))
                                    .font_family(theme::MONO)
                                    .text_color(if min_prefill.is_some() {
                                        theme::prefill()
                                    } else {
                                        theme::text_muted()
                                    })
                                    .child(
                                        min_prefill
                                            .map(|v| format!("{v:.0}"))
                                            .unwrap_or_else(|| "Off".into()),
                                    ),
                            )
                            .child(
                                Button::new("min-pp-up")
                                    .ghost()
                                    .compact()
                                    .disabled(busy)
                                    .icon(Icon::new(IconName::Plus))
                                    .accessibility_label("Increase minimum prefill")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.update_tune_targets(|t| {
                                            let next = t.min_prefill_tok_s.unwrap_or(0.0) + 50.0;
                                            t.min_prefill_tok_s = Some(next.min(10_000.0));
                                        });
                                        cx.notify();
                                    })),
                            )
                            .children(prefill_presets.iter().map(|&(label, val)| {
                                let active = match (min_prefill, val) {
                                    (None, None) => true,
                                    (Some(a), Some(b)) => (a - b).abs() < 1e-3,
                                    _ => false,
                                };
                                widgets::chip(
                                    format!("min-pp-{label}"),
                                    label,
                                    active,
                                    cx.listener(move |this, _, _, cx| {
                                        if !this.tune.running {
                                            this.update_tune_targets(|t| t.min_prefill_tok_s = val);
                                            cx.notify();
                                        }
                                    }),
                                )
                            }))
                            .child(widgets::chip(
                                "cap-pp-at-min",
                                "Cap @ min",
                                prefill_cap_on,
                                cx.listener(|this, _, _, cx| {
                                    if !this.tune.running {
                                        this.update_tune_targets(|t| {
                                            t.prefill_optional_above_min =
                                                !t.prefill_optional_above_min;
                                        });
                                        cx.notify();
                                    }
                                }),
                            )),
                    )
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
                                    .child("Min decode"),
                            )
                            .child(
                                Button::new("min-tg-down")
                                    .ghost()
                                    .compact()
                                    .disabled(busy || min_decode.is_none())
                                    .icon(Icon::new(IconName::Minus))
                                    .accessibility_label("Decrease minimum decode")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.update_tune_targets(|t| {
                                            let next = t.min_decode_tok_s.unwrap_or(0.0) - 2.0;
                                            t.min_decode_tok_s = (next >= 2.0).then_some(next);
                                        });
                                        cx.notify();
                                    })),
                            )
                            .child(
                                div()
                                    .w(px(44.))
                                    .text_center()
                                    .text_size(px(12.))
                                    .font_family(theme::MONO)
                                    .text_color(if min_decode.is_some() {
                                        theme::decode()
                                    } else {
                                        theme::text_muted()
                                    })
                                    .child(
                                        min_decode
                                            .map(|v| format!("{v:.0}"))
                                            .unwrap_or_else(|| "Off".into()),
                                    ),
                            )
                            .child(
                                Button::new("min-tg-up")
                                    .ghost()
                                    .compact()
                                    .disabled(busy)
                                    .icon(Icon::new(IconName::Plus))
                                    .accessibility_label("Increase minimum decode")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.update_tune_targets(|t| {
                                            let next = t.min_decode_tok_s.unwrap_or(0.0) + 2.0;
                                            t.min_decode_tok_s = Some(next.min(1000.0));
                                        });
                                        cx.notify();
                                    })),
                            )
                            .children(decode_presets.iter().map(|&(label, val)| {
                                let active = match (min_decode, val) {
                                    (None, None) => true,
                                    (Some(a), Some(b)) => (a - b).abs() < 1e-3,
                                    _ => false,
                                };
                                widgets::chip(
                                    format!("min-tg-{label}"),
                                    label,
                                    active,
                                    cx.listener(move |this, _, _, cx| {
                                        if !this.tune.running {
                                            this.update_tune_targets(|t| t.min_decode_tok_s = val);
                                            cx.notify();
                                        }
                                    }),
                                )
                            }))
                            .child(widgets::chip(
                                "cap-tg-at-min",
                                "Cap @ min",
                                decode_cap_on,
                                cx.listener(|this, _, _, cx| {
                                    if !this.tune.running {
                                        this.update_tune_targets(|t| {
                                            t.decode_optional_above_min =
                                                !t.decode_optional_above_min;
                                        });
                                        cx.notify();
                                    }
                                }),
                            )),
                    ),
            )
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
                                    .child("Bias"),
                            )
                            .children(bias_presets.iter().map(|&(label, wd, wp)| {
                                let active = (targets.decode_weight - wd).abs() < 1e-3
                                    && (targets.prefill_weight - wp).abs() < 1e-3;
                                widgets::chip(
                                    format!("bias-{label}"),
                                    label,
                                    active,
                                    cx.listener(move |this, _, _, cx| {
                                        if !this.tune.running {
                                            this.update_tune_targets(|t| {
                                                t.decode_weight = wd;
                                                t.prefill_weight = wp;
                                            });
                                            cx.notify();
                                        }
                                    }),
                                )
                            })),
                    )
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
                                    .child("Quality"),
                            )
                            .children(quality_presets.iter().map(|&(label, val)| {
                                let active = match (targets.min_quality_pct, val) {
                                    (None, None) => true,
                                    (Some(a), Some(b)) => (a - b).abs() < 1e-3,
                                    _ => false,
                                };
                                widgets::chip(
                                    format!("min-q-{label}"),
                                    label,
                                    active,
                                    cx.listener(move |this, _, _, cx| {
                                        if !this.tune.running {
                                            this.update_tune_targets(|t| t.min_quality_pct = val);
                                            cx.notify();
                                        }
                                    }),
                                )
                            })),
                    )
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
                                    .child("Max VRAM"),
                            )
                            .children(max_vram_presets.iter().map(|&(label, val)| {
                                widgets::chip(
                                    format!("max-vram-{label}"),
                                    label,
                                    targets.max_vram_mb == val,
                                    cx.listener(move |this, _, _, cx| {
                                        if !this.tune.running {
                                            this.update_tune_targets(|t| t.max_vram_mb = val);
                                            cx.notify();
                                        }
                                    }),
                                )
                            })),
                    ),
            )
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
                                    .child("PP"),
                            )
                            .children(pp_presets.iter().map(|&(label, val)| {
                                widgets::chip(
                                    format!("bench-pp-{label}"),
                                    label,
                                    targets.bench_pp == val,
                                    cx.listener(move |this, _, _, cx| {
                                        if !this.tune.running {
                                            this.update_tune_targets(|t| t.bench_pp = val);
                                            cx.notify();
                                        }
                                    }),
                                )
                            }))
                            .child(
                                div()
                                    .text_size(px(12.))
                                    .text_color(theme::text_dim())
                                    .ml_2()
                                    .mr_1()
                                    .child("TG"),
                            )
                            .children(tg_presets.iter().map(|&(label, val)| {
                                widgets::chip(
                                    format!("bench-tg-{label}"),
                                    label,
                                    targets.bench_tg == val,
                                    cx.listener(move |this, _, _, cx| {
                                        if !this.tune.running {
                                            this.update_tune_targets(|t| t.bench_tg = val);
                                            cx.notify();
                                        }
                                    }),
                                )
                            }))
                            .child(
                                div()
                                    .text_size(px(12.))
                                    .text_color(theme::text_dim())
                                    .ml_2()
                                    .mr_1()
                                    .child("Reps"),
                            )
                            .children(reps_presets.iter().map(|&(label, val)| {
                                widgets::chip(
                                    format!("bench-reps-{label}"),
                                    label,
                                    targets.bench_reps == val,
                                    cx.listener(move |this, _, _, cx| {
                                        if !this.tune.running {
                                            this.update_tune_targets(|t| t.bench_reps = val);
                                            cx.notify();
                                        }
                                    }),
                                )
                            })),
                    )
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
                                    .child("Stages"),
                            )
                            .child(widgets::chip(
                                "stage-host-kv",
                                "HostKV",
                                targets.allow_host_kv,
                                cx.listener(|this, _, _, cx| {
                                    if !this.tune.running {
                                        this.update_tune_targets(|t| {
                                            t.allow_host_kv = !t.allow_host_kv;
                                        });
                                        cx.notify();
                                    }
                                }),
                            ))
                            .child(widgets::chip(
                                "stage-mtp",
                                if hw.is_llama { "DFlash" } else { "MTP" },
                                targets.allow_mtp_sweep,
                                cx.listener(|this, _, _, cx| {
                                    if !this.tune.running {
                                        this.update_tune_targets(|t| {
                                            t.allow_mtp_sweep = !t.allow_mtp_sweep;
                                        });
                                        cx.notify();
                                    }
                                }),
                            ))
                            .child(widgets::chip(
                                "stage-spec",
                                "Spec",
                                targets.allow_spec_sweep,
                                cx.listener(|this, _, _, cx| {
                                    if !this.tune.running {
                                        this.update_tune_targets(|t| {
                                            t.allow_spec_sweep = !t.allow_spec_sweep;
                                        });
                                        cx.notify();
                                    }
                                }),
                            ))
                            .when(!hw.is_llama, |s| {
                                s.child(widgets::chip(
                                    "stage-cpu",
                                    "CPU",
                                    targets.allow_cpu_sweep,
                                    cx.listener(|this, _, _, cx| {
                                        if !this.tune.running {
                                            this.update_tune_targets(|t| {
                                                t.allow_cpu_sweep = !t.allow_cpu_sweep;
                                            });
                                            cx.notify();
                                        }
                                    }),
                                ))
                            })
                            .child(widgets::chip(
                                "stage-refine",
                                "Refine",
                                targets.refine_pass,
                                cx.listener(|this, _, _, cx| {
                                    if !this.tune.running {
                                        this.update_tune_targets(|t| {
                                            t.refine_pass = !t.refine_pass;
                                        });
                                        cx.notify();
                                    }
                                }),
                            )),
                    ),
            )
        });

    let hw_card = hw_card
        .child(div().h(px(1.)).w_full().bg(theme::border_soft()))
        .child(targets_section);

    // ---- Left panel: Auto-Tune modes & bench depth ------------------------
    let depth_bar = div()
        .flex()
        .items_center()
        .justify_between()
        .gap_2()
        .pb_2()
        .border_b_1()
        .border_color(theme::border_soft())
        .child(
            div()
                .text_size(px(12.))
                .text_color(theme::text_dim())
                .child("Benchmark depth"),
        )
        .child(
            div()
                .flex()
                .items_center()
                .gap_1()
                .children(TuneDepth::ALL.into_iter().map(|d| {
                    widgets::chip(
                        format!("depth-{}", d.label()),
                        d.label(),
                        app.tune.depth == d,
                        cx.listener(move |this, _, _, cx| {
                            if !this.tune.running {
                                this.tune.depth = d;
                                cx.notify();
                            }
                        }),
                    )
                })),
        );

    let mode_row = |id: &'static str,
                    title: String,
                    desc: String,
                    badge: &'static str,
                    accent_color: gpui::Hsla,
                    mode: TuneMode,
                    cx: &mut Context<Brain>| {
        div()
            .flex()
            .items_center()
            .justify_between()
            .gap_2()
            .px_2()
            .py(px(7.))
            .bg(theme::surface_raised())
            .border_l(px(3.))
            .border_color(accent_color)
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .flex_col()
                    .gap(px(2.))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_2()
                            .child(
                                div()
                                    .text_size(px(13.))
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(theme::text())
                                    .truncate()
                                    .child(title),
                            )
                            .child(
                                div()
                                    .px_1()
                                    .text_size(px(10.))
                                    .font_family(theme::MONO)
                                    .bg(accent_color.alpha(0.16))
                                    .text_color(accent_color)
                                    .child(badge),
                            ),
                    )
                    .child(
                        div()
                            .text_size(px(11.))
                            .text_color(theme::text_muted())
                            .truncate()
                            .child(desc),
                    ),
            )
            .child(
                Button::new(id)
                    .secondary()
                    .compact()
                    .disabled(busy || !model_ready)
                    .icon(Icon::new(IconName::Play))
                    .label("Run")
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.start_tune(mode.clone());
                        cx.notify();
                    })),
            )
    };

    let modes_body = div()
        .flex()
        .flex_col()
        .gap_2()
        .child(depth_bar)
        .child(mode_row(
            "tune-full-suite",
            "Full Matrix".into(),
            "Sweep chunks, drafts, MTP & max ctx; prune dominated".into(),
            "MATRIX",
            theme::accent(),
            TuneMode::FullSuite,
            cx,
        ))
        .child(mode_row(
            "tune-max-speed",
            "Max Speed".into(),
            "Find fastest decode for each selected KV & context".into(),
            "DECODE",
            theme::decode(),
            TuneMode::MaxSpeed,
            cx,
        ))
        .child(mode_row(
            "tune-max-prefill",
            "Max Prefill".into(),
            "Find fastest prefill for each selected KV & context".into(),
            "PREFILL",
            theme::prefill(),
            TuneMode::MaxPrefill,
            cx,
        ))
        .child(mode_row(
            "tune-max-context",
            "Max Context".into(),
            "Find exact max context per selected KV & MTP mode".into(),
            "CTX",
            theme::ok(),
            TuneMode::MaxContext,
            cx,
        ))
        .child(mode_row(
            "tune-balanced",
            "Balanced".into(),
            "Tune best balanced profile per selected KV & context".into(),
            "DAILY",
            theme::accent(),
            TuneMode::Balanced,
            cx,
        ))
        .child(mode_row(
            "tune-selected",
            format!("Optimize {}", super::display_name(&selected_name)),
            format!("Smart chunk, boundary & draft sweep ({selected_goal})"),
            "ONE",
            theme::text_dim(),
            TuneMode::SingleProfile(selected_name.clone()),
            cx,
        ))
        .child(mode_row(
            "tune-extended-selected",
            format!("Extended {}", super::display_name(&selected_name)),
            if hw.is_llama {
                format!("Keep KV, ctx & reserve; test batch, HostKV, DFlash & spec ({selected_goal})")
            } else {
                format!("Keep KV, ctx & reserve; test chunk, HostKV, MTP, PLE, Spec & CPU ({selected_goal})")
            },
            "EXT",
            theme::info(),
            TuneMode::ExtendedProfile(selected_name.clone()),
            cx,
        ))
        .child(mode_row(
            "tune-all",
            format!("Tune Every Profile ({total_profiles})"),
            "Benchmark all saved profiles on this GPU & save incrementally".into(),
            "ALL",
            theme::warn(),
            TuneMode::AllProfiles,
            cx,
        ))
        .child(mode_row(
            "tune-calibrate",
            "Calibrate Engine".into(),
            "Run rustingstrata calibrate for optimal CUDA kernels".into(),
            "CAL",
            theme::info(),
            TuneMode::Calibrate,
            cx,
        ));

    let (eff_pp, eff_tg, eff_reps) =
        crate::tuner::effective_bench_params(app.tune.depth, &targets, 1024 * 1024);
    let left_panel = div()
        .w(px(364.))
        .flex_shrink_0()
        .h_full()
        .child(widgets::panel(
            "Auto-Tune",
            Some(format!("pp {eff_pp} · tg {eff_tg} · {eff_reps}x")),
            modes_body,
        ));

    // ---- Right panel: Live tuning progress, best-so-far, trial table ------
    let has_monitor = app.tune.running
        || !app.tune.trials.is_empty()
        || !app.tune.logs.is_empty()
        || app.tune.summary.is_some();
    let header_action = if app.tune.running {
        Some(
            Button::new("cancel-tune")
                .danger()
                .compact()
                .icon(Icon::new(IconName::Square))
                .label("Cancel")
                .on_click(cx.listener(|this, _, _, cx| {
                    this.cancel_tune();
                    cx.notify();
                }))
                .into_any_element(),
        )
    } else if has_monitor {
        Some(
            Button::new("clear-tune-history")
                .ghost()
                .compact()
                .label("Clear")
                .tooltip("Clear the displayed tuning results (saved profiles are kept)")
                .on_click(cx.listener(|this, _, _, cx| {
                    this.clear_tune_history();
                    cx.notify();
                }))
                .into_any_element(),
        )
    } else {
        None
    };

    let progress_pct = if app.tune.step_total > 0 {
        (app.tune.step_index as f32 / app.tune.step_total as f32).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let monitor_body: AnyElement = if has_monitor {
        let mut col = div().flex().flex_col().gap_3();

        if app.tune.running {
            let filled = (progress_pct * 100.0).round() as u64;
            col = col.child(
                div()
                    .flex()
                    .flex_col()
                    .gap_2()
                    .p_2()
                    .bg(theme::surface_raised())
                    .border_1()
                    .border_color(theme::border())
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap_2()
                            .child(
                                div()
                                    .text_size(px(13.))
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(theme::accent())
                                    .truncate()
                                    .child(format!(
                                        "{} · {}",
                                        app.tune.mode_label, app.tune.current_label
                                    )),
                            )
                            .child(widgets::tag(if app.tune.step_total > 0 {
                                format!("{}/{}", app.tune.step_index, app.tune.step_total)
                            } else {
                                "Running".into()
                            })),
                    )
                    .when(!app.tune.current_detail.is_empty(), |d| {
                        d.child(widgets::tag(app.tune.current_detail.clone()))
                    })
                    .child(
                        div()
                            .flex()
                            .w_full()
                            .h(px(6.))
                            .bg(theme::border_soft())
                            .child(
                                div()
                                    .h_full()
                                    .flex_grow(filled.max(1) as f32)
                                    .bg(theme::accent()),
                            )
                            .child(
                                div()
                                    .h_full()
                                    .flex_grow(100u64.saturating_sub(filled) as f32),
                            ),
                    ),
            );
        }

        if let Some((ref text, ok)) = app.tune.summary {
            let tone = if ok { theme::ok() } else { theme::warn() };
            col = col.child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .p_2()
                    .bg(theme::wash(tone))
                    .border_l(px(3.))
                    .border_color(tone)
                    .child(widgets::sign(
                        if ok {
                            widgets::Sign::Pass
                        } else {
                            widgets::Sign::Warn
                        },
                        tone,
                    ))
                    .child(
                        div()
                            .text_size(px(12.))
                            .text_color(theme::text())
                            .child(text.clone()),
                    ),
            );
        }

        if let Some(ref best) = app.tune.best {
            let best_heading = if app.tune.picked_trial.is_some() {
                "Selected profile"
            } else {
                "Best profile"
            };
            col = col.child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .flex_wrap()
                    .gap_3()
                    .p_2()
                    .bg(theme::surface_raised())
                    .border_1()
                    .border_color(theme::accent())
                    .child(widgets::figure(
                        best_heading,
                        best.name.clone(),
                        theme::accent(),
                    ))
                    .child(widgets::figure(
                        "Context",
                        ctx_text(best.ctx as u64),
                        theme::text(),
                    ))
                    .child(widgets::figure(
                        "Prefill",
                        widgets::rate(best.prefill_tok_s),
                        theme::prefill(),
                    ))
                    .child(widgets::figure(
                        "Decode",
                        widgets::rate(best.decode_tok_s),
                        theme::decode(),
                    ))
                    .when_some(best.vram_used_mb, |d, mb| {
                        d.child(widgets::figure(
                            "Peak VRAM",
                            crate::sys::mib(mb),
                            theme::ok(),
                        ))
                    }),
            );
        }

        if !app.tune.trials.is_empty() {
            let has_pickable = app.tune.trials.iter().any(|t| t.ok && t.profile.is_some());
            if has_pickable && !app.tune.running {
                col = col.child(widgets::tag(
                    "Click Use on any passing trial to apply it instead of the auto-picked best.",
                ));
            }
            let header = div()
                .flex()
                .items_center()
                .gap_2()
                .px_2()
                .py_1()
                .border_b_1()
                .border_color(theme::border())
                .child(widgets::th(widgets::Col::Fixed(130.), "Trial"))
                .child(widgets::th(widgets::Col::Fixed(62.), "KV"))
                .child(widgets::th(widgets::Col::Right(56.), "Prefill"))
                .child(widgets::th(widgets::Col::Right(52.), "Decode"))
                .child(widgets::th(widgets::Col::RestRight, "Status"))
                .child(widgets::th(widgets::Col::Right(58.), "Pick"));

            let rows = app.tune.trials.iter().enumerate().rev().map(|(idx, t)| {
                let status_text = if t.ok {
                    let mut parts = Vec::new();
                    if t.confirmed {
                        parts.push("★".to_string());
                    }
                    if !t.targets_met {
                        parts.push(t.detail.clone());
                    }
                    if let Some(m) = t.vram_used_mb {
                        parts.push(format!("{m} MiB"));
                    }
                    let jitter_pct = if t.expert_hit_pct.is_some() {
                        t.prefill_spread_pct.or(t.decode_spread_pct)
                    } else {
                        t.decode_spread_pct.or(t.prefill_spread_pct)
                    };
                    if let Some(sp) = jitter_pct.filter(|v| *v >= 0.1) {
                        parts.push(format!("±{sp:.1}%"));
                    }
                    if let Some(hit) = t.expert_hit_pct {
                        parts.push(format!("hit {hit:.0}%"));
                    } else if let Some(acc) = t.draft_accept_pct {
                        parts.push(format!("draft {acc:.0}%"));
                    }
                    if parts.is_empty() {
                        "OK".into()
                    } else {
                        parts.join(" · ")
                    }
                } else {
                    t.detail.clone()
                };
                let is_active = if let Some(picked) = app.tune.picked_trial {
                    picked == idx
                } else {
                    t.ok && t.profile.as_ref().is_some_and(|p| {
                        app.tune
                            .best
                            .as_ref()
                            .is_some_and(|b| crate::tuner::is_same_candidate(p, b))
                    })
                };
                let action_cell: AnyElement = if is_active {
                    div()
                        .w(px(58.))
                        .flex_shrink_0()
                        .flex()
                        .justify_end()
                        .child(
                            div()
                                .px_1()
                                .py(px(2.))
                                .text_size(px(10.))
                                .font_family(theme::MONO)
                                .bg(theme::accent().alpha(0.16))
                                .text_color(theme::accent())
                                .child("Active"),
                        )
                        .into_any_element()
                } else if t.ok && t.profile.is_some() {
                    div()
                        .w(px(58.))
                        .flex_shrink_0()
                        .flex()
                        .justify_end()
                        .child(
                            Button::new(("pick-trial", idx))
                                .secondary()
                                .compact()
                                .disabled(busy)
                                .label("Use")
                                .tooltip(
                                    "Save this tested configuration to the profile and select it",
                                )
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.pick_tune_trial(idx);
                                    cx.notify();
                                })),
                        )
                        .into_any_element()
                } else {
                    div().w(px(58.)).flex_shrink_0().into_any_element()
                };

                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .px_2()
                    .py(px(5.))
                    .border_b_1()
                    .border_l(px(3.))
                    .border_color(theme::border_soft())
                    .when(is_active, |d| {
                        d.border_color(theme::accent()).bg(theme::surface_raised())
                    })
                    .child(widgets::td(
                        widgets::Col::Fixed(130.),
                        t.label.clone(),
                        if is_active {
                            theme::accent()
                        } else {
                            theme::text()
                        },
                    ))
                    .child(widgets::td(
                        widgets::Col::Fixed(62.),
                        format!("{} {}", t.kv, t.mtp_desc),
                        theme::text_dim(),
                    ))
                    .child(widgets::td(
                        widgets::Col::Right(56.),
                        if t.ok {
                            format!("{:.1}", t.prefill_tok_s)
                        } else {
                            "—".into()
                        },
                        if t.ok {
                            theme::prefill()
                        } else {
                            theme::text_muted()
                        },
                    ))
                    .child(widgets::td(
                        widgets::Col::Right(52.),
                        if t.ok {
                            format!("{:.1}", t.decode_tok_s)
                        } else {
                            "—".into()
                        },
                        if t.ok {
                            theme::decode()
                        } else {
                            theme::text_muted()
                        },
                    ))
                    .child(widgets::td(
                        widgets::Col::RestRight,
                        status_text,
                        if !t.ok {
                            theme::danger()
                        } else if t.targets_met {
                            theme::ok()
                        } else {
                            theme::warn()
                        },
                    ))
                    .child(action_cell)
            });

            col = col.child(div().flex().flex_col().child(header).children(rows));
        }

        if !app.tune.logs.is_empty() {
            col = col.child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(2.))
                    .p_2()
                    .bg(theme::bg())
                    .border_1()
                    .border_color(theme::border_soft())
                    .children(app.tune.logs.iter().rev().take(24).rev().map(|line| {
                        div()
                            .text_size(px(11.))
                            .font_family(theme::MONO)
                            .text_color(theme::text_dim())
                            .child(line.clone())
                    })),
            );
        }

        col.into_any_element()
    } else {
        // Clean idle/ready overview
        let model_status = if model_ready {
            (
                widgets::Sign::Pass,
                theme::ok(),
                format!("Model ready: {}", app.config.model_id()),
            )
        } else {
            (
                widgets::Sign::Warn,
                theme::warn(),
                "Waiting for GGUF model file — Generate profiles works now; Auto-Tune unlocks when weights arrive"
                    .into(),
            )
        };

        div()
            .flex()
            .flex_col()
            .gap_3()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .p_2()
                    .bg(theme::wash(model_status.1))
                    .border_l(px(3.))
                    .border_color(model_status.1)
                    .child(widgets::sign(model_status.0, model_status.1))
                    .child(
                        div()
                            .text_size(px(12.))
                            .text_color(theme::text())
                            .child(model_status.2),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .child(widgets::kv("Target GPU", hw.gpu_name.clone()))
                    .child(widgets::kv(
                        "Desktop VRAM reserve",
                        if reserve > 0 {
                            if hw.is_llama {
                                format!(
                                    "{} MiB (enforced during tuning)",
                                    widgets::count(reserve)
                                )
                            } else {
                                format!(
                                    "{} MiB (passed as --vram-margin)",
                                    widgets::count(reserve)
                                )
                            }
                        } else {
                            "Engine default (512 MiB)".into()
                        },
                    ))
                    .child(widgets::kv(
                        "AI VRAM budget",
                        format!("{} MiB", widgets::count(hw.ai_budget_mb)),
                    ))
                    .child(widgets::kv(
                        "Host RAM reserve",
                        if ram_reserve > 0 {
                            format!("{} MiB", widgets::count(ram_reserve))
                        } else {
                            "Engine default (512 MiB)".into()
                        },
                    ))
                    .child(widgets::kv(
                        "Selected KVs",
                        enabled_kvs
                            .iter()
                            .map(|k| k.to_uppercase())
                            .collect::<Vec<_>>()
                            .join(", "),
                    ))
                    .child(widgets::kv(
                        "Selected contexts",
                        enabled_ctxs
                            .iter()
                            .map(|k| format!("{k}K"))
                            .collect::<Vec<_>>()
                            .join(", "),
                    ))
                    .child(widgets::kv("Targets", targets_summary))
                    .child(widgets::kv(
                        "Saved profiles",
                        format!("{total_profiles} total · {measured_profiles} benchmarked"),
                    ))
                    .child(widgets::kv(
                        "Profile hardware",
                        if app.config.gpu_profile.is_empty() {
                            "Default starter profiles (run Generate or Auto-Tune)".into()
                        } else {
                            app.config.gpu_profile.clone()
                        },
                    )),
            )
            .child(widgets::tag(
                "Pick any Auto-Tune goal on the left to benchmark and save winning profiles incrementally to config.toml.",
            ))
            .into_any_element()
    };

    let right_panel = div().flex_1().min_w_0().h_full().child(widgets::panel_with(
        "Tuning monitor",
        Some(if app.tune.running {
            app.tune.mode_label.clone()
        } else if !app.tune.mode_label.is_empty() && !app.tune.trials.is_empty() {
            format!(
                "{} · {}/{} passed",
                app.tune.mode_label,
                app.tune.trials.iter().filter(|t| t.ok).count(),
                app.tune.trials.len()
            )
        } else {
            format!("{measured_profiles}/{total_profiles} measured")
        }),
        header_action,
        monitor_body,
    ));

    div()
        .flex()
        .flex_col()
        .gap_3()
        .p_4()
        .size_full()
        // short windows scroll the page instead of squeezing the panels flat
        .min_h(px(740.))
        .child(hw_card)
        .child(
            div()
                .flex()
                .gap_3()
                .flex_1()
                .min_h_0()
                .child(left_panel)
                .child(right_panel),
        )
        .into_any_element()
}
