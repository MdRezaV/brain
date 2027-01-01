//! Live throughput and launch profiles.

use gpui::prelude::*;
use gpui::{AnyElement, Context, Hsla, IntoElement, Styled, div, px, rgb};
use gpui_component::button::{Button, ButtonVariants};
use gpui_component::input::Input;
use gpui_component::{Disableable, Icon};
use gpui_kit_assets::IconName;

use crate::app::{Brain, ctx_text, widgets};
use crate::config::Profile;
use crate::theme;
use crate::tuner::TuneMode;

/// Keep the full identifier for selection, persistence and server matching.
pub(super) fn display_name(name: &str) -> &str {
    name.strip_suffix("-P")
        .or_else(|| name.strip_suffix("-D"))
        .unwrap_or(name)
}

struct Scale {
    low: f64,
    high: f64,
}

impl Scale {
    fn new(values: impl Iterator<Item = f64>) -> Self {
        values.filter(|v| v.is_finite() && *v > 0.).fold(
            Self {
                low: f64::INFINITY,
                high: 0.,
            },
            |range, v| Self {
                low: range.low.min(v),
                high: range.high.max(v),
            },
        )
    }

    fn color(&self, value: f64) -> Hsla {
        if !value.is_finite() || value <= 0. || self.low >= self.high {
            return theme::text_muted();
        }
        let stops = [
            0xff9892, 0xffb184, 0xffcb83, 0xf1df91, 0xc9e790, 0x94e5a9, 0x64edbf,
        ];
        let t = ((value - self.low) / (self.high - self.low)).clamp(0., 1.);
        rgb(stops[(t * (stops.len() - 1) as f64).round() as usize]).into()
    }

    fn cell(&self, value: f64, label: String) -> impl IntoElement {
        let color = self.color(value);
        div()
            .w(px(52.))
            .text_right()
            .text_size(px(12.))
            .px_1()
            .py_1()
            .bg(color.alpha(0.13))
            .text_color(color)
            .child(if value.is_finite() && value > 0. {
                label
            } else {
                "—".into()
            })
    }
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Order {
    Profile,
    Prefill,
    Decode,
    Context,
}

impl Order {
    // Sort indices only. The saved order also determines how context aliases resolve.
    fn indices(self, profiles: &[crate::config::Profile]) -> Vec<usize> {
        let mut rows: Vec<_> = (0..profiles.len()).collect();
        match self {
            Self::Profile => (),
            Self::Prefill => rows.sort_by(|&a, &b| {
                profiles[b]
                    .prefill_tok_s
                    .total_cmp(&profiles[a].prefill_tok_s)
            }),
            Self::Decode => rows.sort_by(|&a, &b| {
                profiles[b]
                    .decode_tok_s
                    .total_cmp(&profiles[a].decode_tok_s)
            }),
            Self::Context => rows.sort_by_key(|&i| std::cmp::Reverse(profiles[i].ctx)),
        }
        rows
    }
}

pub fn render(app: &mut Brain, cx: &mut Context<Brain>) -> AnyElement {
    let strip = div()
        .flex()
        .items_center()
        .gap_4()
        .px_4()
        .py_3()
        .w_full()
        .flex_shrink_0()
        .bg(theme::surface())
        .border_1()
        .border_color(theme::border())
        .child(widgets::live_rate(
            "Live prefill",
            app.live.rates.prefill,
            app.live.history(|r| r.prefill),
            theme::prefill(),
        ))
        .child(div().w(px(1.)).h(px(56.)).bg(theme::border()))
        .child(widgets::live_rate(
            "Live decode",
            app.live.rates.decode,
            app.live.history(|r| r.decode),
            theme::decode(),
        ));

    let indices = app.profile_order.indices(&app.config.profiles);
    if app.reveal_profile {
        // Leave nearby profiles visible, including the alternate MTP setting.
        app.profile_scroll.scroll_to_top_of_item(
            indices
                .iter()
                .position(|&i| i == app.selected)
                .unwrap_or(0)
                .saturating_sub(3),
        );
        app.reveal_profile = false;
    }
    let profiles = &app.config.profiles;
    let context = Scale::new(profiles.iter().map(|p| p.ctx as f64));
    let prefill = Scale::new(profiles.iter().map(|p| p.prefill_tok_s));
    let decode = Scale::new(profiles.iter().map(|p| p.decode_tok_s));
    let rows = indices.into_iter().map(|i| {
        let p = &app.config.profiles[i];
        let picked = i == app.selected;
        let running = app.running_profile() == Some(p.name.as_str());
        div()
            .id(("profile", i))
            .flex()
            .items_center()
            .gap_2()
            .px_2()
            .h(px(36.))
            .flex_shrink_0()
            .border_l(px(3.))
            .border_color(if picked {
                theme::accent()
            } else {
                gpui::transparent_black()
            })
            .cursor_pointer()
            .when(picked, |d| d.bg(theme::surface_active()))
            .when(!picked, |d| d.hover(|s| s.bg(theme::surface_raised())))
            .on_click(cx.listener(move |this, _, _, cx| {
                this.select_profile(i);
                cx.notify();
            }))
            .child(widgets::lamp(if running {
                theme::ok()
            } else {
                gpui::transparent_black()
            }))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .truncate()
                    .text_size(px(13.))
                    .text_color(if picked {
                        theme::accent()
                    } else {
                        theme::text()
                    })
                    .child(display_name(&p.name).to_owned()),
            )
            .child(context.cell(p.ctx as f64, ctx_text(p.ctx as u64)))
            .child(prefill.cell(p.prefill_tok_s, format!("{:.1}", p.prefill_tok_s)))
            .child(decode.cell(p.decode_tok_s, format!("{:.1}", p.decode_tok_s)))
    });
    let sort_button = |id: &'static str, label: &'static str, order: Order, cx: &Context<Brain>| {
        div()
            .id(id)
            .when(order == Order::Profile, |d| d.flex_1())
            .when(order != Order::Profile, |d| d.w(px(52.)).text_right())
            .cursor_pointer()
            .text_size(px(12.))
            .text_color(if app.profile_order == order {
                theme::accent()
            } else {
                theme::text_muted()
            })
            .hover(|d| d.text_color(theme::text()))
            .on_click(cx.listener(move |this, _, _, cx| {
                this.profile_order = order;
                this.reveal_profile = false;
                this.profile_scroll.scroll_to_top_of_item(0);
                cx.notify();
            }))
            .child(label)
    };
    let list_panel = div()
        .flex()
        .flex_col()
        .w(px(336.))
        .flex_shrink_0()
        .bg(theme::surface())
        .border_1()
        .border_color(theme::border())
        .overflow_hidden()
        .child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .px_3()
                .h(px(40.))
                .flex_shrink_0()
                .border_b_1()
                .border_color(theme::border())
                .child(sort_button("sort-profile", "Profile", Order::Profile, cx))
                .child(sort_button("sort-context", "Context", Order::Context, cx))
                .child(sort_button("sort-prefill", "Prefill", Order::Prefill, cx))
                .child(sort_button("sort-decode", "Decode", Order::Decode, cx))
                .child(
                    Button::new("new-profile")
                        .ghost()
                        .compact()
                        .icon(Icon::new(IconName::Plus))
                        .tooltip("Create a new custom profile")
                        .accessibility_label("New profile")
                        .on_click(cx.listener(|this, _, window, cx| {
                            this.begin_new_profile(window, cx);
                            cx.notify();
                        })),
                ),
        )
        .child(
            div()
                .id("profile-list")
                .flex()
                .flex_col()
                .flex_1()
                .min_h_0()
                .track_scroll(&app.profile_scroll)
                .on_scroll(widgets::isolate_scroll(&app.profile_scroll))
                .overflow_y_scroll()
                .p_1()
                .children(rows),
        );

    let detail: AnyElement = if let Some(draft) = app.editing_profile.clone() {
        render_editor(app, &draft, cx)
    } else {
        render_detail(app, &context, &prefill, &decode, cx)
    };

    div()
        .flex()
        .flex_col()
        .gap_3()
        .p_4()
        .size_full()
        // keep the list and details usable in a short window: below this the
        // page outgrows the viewport and the page scroller takes over
        .min_h(px(560.))
        .child(strip)
        .child(
            div()
                .flex()
                .gap_3()
                .flex_1()
                .min_h_0()
                .child(list_panel)
                .child(div().flex_1().min_w_0().child(detail)),
        )
        .into_any_element()
}

fn render_detail(
    app: &Brain,
    context: &Scale,
    prefill: &Scale,
    decode: &Scale,
    cx: &mut Context<Brain>,
) -> AnyElement {
    let p = app.profile();
    let running = app.running_profile() == Some(p.name.as_str());
    let profile_name = p.name.clone();
    let ext_profile_name = p.name.clone();
    let bench_profile_name = p.name.clone();
    let model_ready = !app.config.profile_model(p).is_empty()
        && std::path::Path::new(&app.config.profile_model(p)).is_file();

    let mut actions = div().flex().items_center().gap_1();
    actions = actions
        .child(
            Button::new("edit-profile")
                .ghost()
                .compact()
                .label("Edit")
                .tooltip("Edit all settings for this profile")
                .on_click(cx.listener(|this, _, window, cx| {
                    this.begin_edit_profile(window, cx);
                    cx.notify();
                })),
        )
        .child(
            Button::new("tune-this-profile")
                .secondary()
                .compact()
                .disabled(app.tune.running || app.stopping || !model_ready)
                .label("Tune")
                .tooltip("Auto-tune chunks and MTP drafts for this profile's goal")
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.start_tune(TuneMode::SingleProfile(profile_name.clone()));
                    cx.notify();
                })),
        )
        .child(
            Button::new("ext-tune-this-profile")
                .secondary()
                .compact()
                .disabled(app.tune.running || app.stopping || !model_ready)
                .label("Ext Tune")
                .tooltip("Keep KV format and context fixed; sweep chunk, KV placement, drafts, PLE, spec lookup, and CPU flags")
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.start_tune(TuneMode::ExtendedProfile(ext_profile_name.clone()));
                    cx.notify();
                })),
        )
        .child(
            Button::new("bench-this-profile")
                .secondary()
                .compact()
                .disabled(app.tune.running || app.stopping || !model_ready)
                .label("Bench")
                .tooltip("Benchmark this profile with its current settings")
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.start_tune(TuneMode::BenchProfile(bench_profile_name.clone()));
                    cx.notify();
                })),
        );

    if let Some(srv) = app.info.server.as_ref()
        && !srv.matches(&app.config, p, app.vision_enabled())
    {
        actions = actions.child(
            Button::new("run-profile")
                .primary()
                .compact()
                .icon(Icon::new(IconName::Play))
                .label(if running { "Restart" } else { "Switch" })
                .disabled(app.stopping || !p.works)
                .on_click(cx.listener(|this, _, _, cx| {
                    this.start_server();
                    cx.notify();
                })),
        );
    }

    let measured = |speed: f64| widgets::optional_rate((speed > 0.).then_some(speed));
    let figures = div()
        .flex()
        .items_center()
        .justify_between()
        .flex_wrap()
        .gap_3()
        .child(widgets::figure(
            "Context",
            ctx_text(p.ctx as u64),
            context.color(p.ctx as f64),
        ))
        .child(widgets::figure(
            "Prefill test",
            measured(p.prefill_tok_s),
            prefill.color(p.prefill_tok_s),
        ))
        .child(widgets::figure(
            "Decode test",
            measured(p.decode_tok_s),
            decode.color(p.decode_tok_s),
        ))
        .child(widgets::figure(
            "Quality",
            if p.quality_pct > 0. {
                format!("{}%", p.quality_pct)
            } else {
                "—".into()
            },
            if p.quality_pct > 0. {
                theme::quality_color(p.quality_pct)
            } else {
                theme::text_dim()
            },
        ));

    let is_llama = app.config.profile_engine(p) == crate::server::Engine::LlamaServer;
    let kv = match (&p.k, &p.v) {
        (Some(k), Some(v)) => format!("K {k} · V {v}"),
        _ => p.kv.to_uppercase(),
    };
    let kv_label = if is_llama && crate::server::map_llama_kv(&p.kv).is_none() {
        format!("{kv} (unsupported by llama-server)")
    } else {
        match p.kv_host.as_deref().filter(|s| !s.is_empty()) {
            Some(_) if is_llama => format!("{kv} · Host RAM (no-kv-offload)"),
            Some(host) => format!("{kv} · Host RAM ({host})"),
            None => format!("{kv} · GPU VRAM"),
        }
    };
    let effective_margin = app.config.effective_vram_margin(p);
    let margin_label = match p.vram_margin_mb {
        Some(0) => "Default (override)".into(),
        Some(mb) => format!("{} MiB (override)", widgets::count(mb)),
        None if effective_margin > 0 => {
            format!("{} MiB (global)", widgets::count(effective_margin))
        }
        None => "Default (512 MiB)".into(),
    };
    let mtp_label = if app.config.mtp_enabled(p) {
        if is_llama {
            format!("On (DFlash ×{})", app.config.effective_mtp_drafts(p))
        } else {
            format!("On (×{} drafts)", app.config.effective_mtp_drafts(p))
        }
    } else {
        "Off".into()
    };
    let mut subtitle_parts = Vec::new();
    if let Some(goal) = p.goal_label() {
        subtitle_parts.push(goal);
    }
    if running {
        subtitle_parts.push("Running");
    }
    subtitle_parts.push("Default");

    let chunk_label = if is_llama {
        let (batch, ubatch) = crate::server::llama_batch_sizes(p);
        format!("batch {batch} / ubatch {ubatch}")
    } else {
        format!("{} tokens", widgets::count(p.chunk as u64))
    };
    let mut rows = div()
        .flex()
        .flex_col()
        .child(widgets::kv("KV cache", kv_label))
        .child(widgets::kv(
            if is_llama {
                "Batch / ubatch"
            } else {
                "Prefill chunk"
            },
            chunk_label,
        ))
        .child(widgets::kv("VRAM reserve", margin_label))
        .child(widgets::kv(
            if is_llama {
                "DFlash drafter"
            } else {
                "MTP draft head"
            },
            mtp_label,
        ))
        .child(widgets::kv(
            "Reasoning",
            if p.effort.is_empty() || p.effort == "none" {
                "Default".into()
            } else {
                p.effort.clone()
            },
        ))
        .child(widgets::kv(
            "Output limit",
            format!(
                "{} tokens",
                widgets::count(app.config.opencode_output(p) as u64)
            ),
        ))
        .child(widgets::kv(
            "OpenCode",
            if app.opencode_active {
                "Configured · reverts on stop"
            } else if app.config.opencode_auto && app.pending_opencode.is_some() {
                "Waiting for ready"
            } else if app.config.opencode_auto {
                "Auto on ready"
            } else {
                "Manual"
            },
        ));

    if !is_llama && let Some(ple) = p.ple_rows.as_deref().filter(|s| !s.is_empty()) {
        rows = rows.child(widgets::kv("PLE n-gram rows", ple.to_string()));
    }
    if let Some(par) = p.parallel.filter(|&n| n > 1) {
        rows = rows.child(widgets::kv("Parallel slots", format!("{par} concurrent")));
    }
    if let Some(spec) = p
        .spec_type
        .as_deref()
        .filter(|s| !s.is_empty() && *s != "none")
        .filter(|s| !is_llama || crate::server::is_llama_spec_type(s))
    {
        rows = rows.child(widgets::kv("Speculative lookup", spec.to_string()));
    }
    if !is_llama && (p.pin || p.prefill_cpu || p.fast_cpu) {
        let mut flags = Vec::new();
        if p.pin {
            flags.push("CPU pin");
        }
        if p.prefill_cpu {
            flags.push("Prefill CPU");
        }
        if p.fast_cpu {
            flags.push("Fast CPU");
        }
        rows = rows.child(widgets::kv("CPU tuning", flags.join(" · ")));
    }
    if let Some(vram) = p.vram_used_mb {
        rows = rows.child(widgets::kv("Peak VRAM", crate::sys::mib(vram)));
    }
    if let Some(gpu) = p.tuned_gpu.as_deref().filter(|s| !s.is_empty()) {
        rows = rows.child(widgets::kv(
            if p.is_measured() {
                "Benchmarked on"
            } else {
                "Generated for"
            },
            gpu.to_string(),
        ));
    }
    rows = rows.child(widgets::kv("Model", app.config.profile_model_id(p)));

    widgets::panel_with(
        display_name(&p.name).to_owned(),
        Some(subtitle_parts.join(" · ")),
        Some(actions.into_any_element()),
        div()
            .flex()
            .flex_col()
            .gap_3()
            .flex_shrink_0()
            .child(figures)
            .child(rows)
            .when(!p.display_note().is_empty(), |d| {
                d.child(widgets::tag(p.display_note().to_owned()))
            })
            .when(!p.works, |d| {
                d.child(
                    div()
                        .flex()
                        .items_center()
                        .gap_2()
                        .p_2()
                        .bg(theme::wash(theme::danger()))
                        .child(widgets::sign(widgets::Sign::Warn, theme::danger()))
                        .child(
                            div()
                                .text_size(px(13.))
                                .text_color(theme::text())
                                .child("Failed on this GPU"),
                        ),
                )
            }),
    )
    .into_any_element()
}

fn render_editor(app: &Brain, draft: &Profile, cx: &mut Context<Brain>) -> AnyElement {
    let row = |label: AnyElement, controls: AnyElement| {
        div()
            .flex()
            .items_center()
            .justify_between()
            .gap_3()
            .py(px(6.))
            .border_b_1()
            .border_color(theme::border_soft())
            .child(label)
            .child(controls)
    };
    let plain = |text: &'static str| -> AnyElement {
        div()
            .text_size(px(12.))
            .text_color(theme::text_dim())
            .flex_shrink_0()
            .child(text)
            .into_any_element()
    };
    let tip_lbl = |id: &'static str, text: &'static str, tip: &'static str| -> AnyElement {
        widgets::hint_label(id, text, tip).into_any_element()
    };

    let is_llama = app.config.profile_engine(draft) == crate::server::Engine::LlamaServer;
    let goals: &[(&str, &str)] = &[
        ("balanced", "Balanced"),
        ("max-speed", "Speed"),
        ("max-prefill", "Prefill"),
        ("max-context", "Context"),
        ("max-quality", "Quality"),
        ("custom", "Custom"),
    ];
    let contexts_k: &[u32] = &[
        16, 32, 48, 64, 96, 128, 160, 192, 224, 256, 384, 512, 768, 1024,
    ];
    let kvs: &[&str] = if is_llama {
        crate::config::ALL_LLAMA_KV_FORMATS
    } else {
        &["f16", "q8", "q4", "q2", "turbo4", "turbo3"]
    };
    let chunks: &[u32] = &[128, 256, 512, 1024, 2048, 4096];
    let efforts: &[&str] = &["off", "low", "medium", "high", "xhigh"];
    let draft_counts: &[u32] = if is_llama {
        &[1, 2, 4, 8, 12, 15]
    } else {
        &[1, 2, 3, 4]
    };
    let margins: &[(&str, Option<u64>)] = &[
        ("Global", None),
        ("Off", Some(0)),
        ("512M", Some(512)),
        ("1G", Some(1024)),
        ("2G", Some(2048)),
        ("3G", Some(3072)),
        ("4G", Some(4096)),
    ];
    let ple_opts: &[(&str, Option<&str>)] = &[
        ("Auto", Some("auto")),
        ("RAM", Some("ram")),
        ("Disk", Some("disk")),
    ];
    let spec_opts: &[(&str, Option<&str>)] = if is_llama {
        &[
            ("Off", None),
            ("Ngram-mod", Some("ngram-mod")),
            ("Ngram-cache", Some("ngram-cache")),
        ]
    } else {
        &[
            ("Off", None),
            ("Suffix", Some("suffix")),
            ("Ngram", Some("ngram-cache")),
        ]
    };

    let can_delete = app.editing_original_name.is_some() && app.config.profiles.len() > 1;
    let is_new = app.editing_original_name.is_none();

    let header_actions = div()
        .flex()
        .items_center()
        .gap_1()
        .when(!is_new, |d| {
            d.child(
                Button::new("dup-profile")
                    .ghost()
                    .compact()
                    .label("Duplicate")
                    .on_click(cx.listener(|this, _, window, cx| {
                        this.duplicate_profile(window, cx);
                        cx.notify();
                    })),
            )
        })
        .when(can_delete, |d| {
            d.child(
                Button::new("del-profile")
                    .danger()
                    .compact()
                    .label("Delete")
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.delete_selected_profile();
                        cx.notify();
                    })),
            )
        })
        .child(
            Button::new("cancel-edit")
                .ghost()
                .compact()
                .label("Cancel")
                .on_click(cx.listener(|this, _, _, cx| {
                    this.cancel_edit_profile();
                    cx.notify();
                })),
        )
        .child(
            Button::new("save-edit")
                .primary()
                .compact()
                .label("Save")
                .on_click(cx.listener(|this, _, _, cx| {
                    this.save_edited_profile(cx);
                    cx.notify();
                })),
        );

    let body = div()
        .flex()
        .flex_col()
        .gap_1()
        .child(row(
            plain("Name"),
            div()
                .flex()
                .items_center()
                .justify_end()
                .gap_2()
                .child(
                    Input::new(&app.profile_name_input)
                        .w(px(220.))
                        .h(px(28.))
                        .bordered(true),
                )
                .child(widgets::chip_tip(
                    "ed-auto-name",
                    "Auto",
                    app.editing_auto_name,
                    "Generate profile name automatically from settings",
                    cx.listener(|this, _, window, cx| {
                        this.toggle_editing_auto_name(window, cx);
                        cx.notify();
                    }),
                ))
                .into_any_element(),
        ))
        .child(row(
            tip_lbl(
                "ed-tip-goal",
                "Goal",
                "Target metric Auto-Tune optimizes for this profile",
            ),
            div()
                .flex()
                .items_center()
                .justify_end()
                .gap_1()
                .flex_wrap()
                .children(goals.iter().map(|&(key, label)| {
                    widgets::chip(
                        format!("ed-goal-{key}"),
                        label,
                        draft.goal == key,
                        cx.listener(move |this, _, window, cx| {
                            if let Some(ref mut d) = this.editing_profile {
                                d.goal = key.into();
                                this.apply_auto_profile_name(window, cx);
                                cx.notify();
                            }
                        }),
                    )
                }))
                .into_any_element(),
        ))
        .child(row(
            plain("Context"),
            div()
                .flex()
                .items_center()
                .justify_end()
                .gap_1()
                .flex_wrap()
                .children(contexts_k.iter().map(|&k| {
                    widgets::chip(
                        format!("ed-ctx-{k}"),
                        format!("{k}K"),
                        draft.ctx == k * 1024,
                        cx.listener(move |this, _, window, cx| {
                            if let Some(ref mut d) = this.editing_profile {
                                d.ctx = k * 1024;
                                this.apply_auto_profile_name(window, cx);
                                cx.notify();
                            }
                        }),
                    )
                }))
                .into_any_element(),
        ))
        .child(row(
            tip_lbl(
                "ed-tip-kv",
                "KV format",
                "KV cache quantization (lower bits fit longer context; higher bits keep full precision)",
            ),
            div()
                .flex()
                .items_center()
                .justify_end()
                .gap_1()
                .flex_wrap()
                .children(kvs.iter().map(|&kv| {
                    widgets::chip(
                        format!("ed-kv-{kv}"),
                        kv.to_uppercase(),
                        draft.kv.eq_ignore_ascii_case(kv),
                        cx.listener(move |this, _, window, cx| {
                            if let Some(ref mut d) = this.editing_profile {
                                d.kv = kv.into();
                                d.k = None;
                                d.v = None;
                                d.quality_pct = Profile::quality_for_kv(kv);
                                this.apply_auto_profile_name(window, cx);
                                cx.notify();
                            }
                        }),
                    )
                }))
                .into_any_element(),
        ))
        .child(row(
            tip_lbl(
                "ed-tip-kvhost",
                "KV placement",
                "Keep KV cache in GPU VRAM (faster) or Host RAM (frees VRAM for experts / longer context)",
            ),
            div()
                .flex()
                .items_center()
                .justify_end()
                .gap_1()
                .child(widgets::chip(
                    "ed-kvhost-gpu",
                    "GPU VRAM",
                    draft.kv_host.is_none(),
                    cx.listener(|this, _, window, cx| {
                        if let Some(ref mut d) = this.editing_profile {
                            d.kv_host = None;
                            this.apply_auto_profile_name(window, cx);
                            cx.notify();
                        }
                    }),
                ))
                .child(widgets::chip(
                    "ed-kvhost-all",
                    "Host RAM (all)",
                    draft.kv_host.as_deref() == Some("all"),
                    cx.listener(|this, _, window, cx| {
                        if let Some(ref mut d) = this.editing_profile {
                            d.kv_host = Some("all".into());
                            this.apply_auto_profile_name(window, cx);
                            cx.notify();
                        }
                    }),
                ))
                .into_any_element(),
        ))
        .child(row(
            tip_lbl(
                "ed-tip-chunk",
                "Prefill chunk",
                "Prompt tokens processed per batch step (larger = faster prefill, more VRAM)",
            ),
            div()
                .flex()
                .items_center()
                .justify_end()
                .gap_1()
                .flex_wrap()
                .children(chunks.iter().map(|&c| {
                    widgets::chip(
                        format!("ed-chunk-{c}"),
                        c.to_string(),
                        draft.chunk == c,
                        cx.listener(move |this, _, window, cx| {
                            if let Some(ref mut d) = this.editing_profile {
                                d.chunk = c;
                                this.apply_auto_profile_name(window, cx);
                                cx.notify();
                            }
                        }),
                    )
                }))
                .into_any_element(),
        ))
        .child(row(
            tip_lbl(
                "ed-tip-mtp",
                if is_llama {
                    "DFlash & n_max"
                } else {
                    "MTP & drafts"
                },
                "Speculative draft tokens verified per decode step",
            ),
            div()
                .flex()
                .items_center()
                .justify_end()
                .gap_2()
                .child(widgets::pixel_switch(
                    "ed-mtp-toggle",
                    draft.mtp,
                    cx.listener(move |this, _, window, cx| {
                        if let Some(ref mut d) = this.editing_profile {
                            d.mtp = !d.mtp;
                            if d.mtp && d.mtp_drafts.is_none() {
                                d.mtp_drafts = Some(if is_llama { 4 } else { 1 });
                            }
                            this.apply_auto_profile_name(window, cx);
                            cx.notify();
                        }
                    }),
                ))
                .children(draft_counts.iter().map(|&n| {
                    let active =
                        draft.mtp && draft.mtp_drafts.unwrap_or(if is_llama { 4 } else { 1 }) == n;
                    widgets::chip(
                        format!("ed-drafts-{n}"),
                        format!("×{n}"),
                        active,
                        cx.listener(move |this, _, window, cx| {
                            if let Some(ref mut d) = this.editing_profile {
                                d.mtp = true;
                                d.mtp_drafts = Some(n);
                                this.apply_auto_profile_name(window, cx);
                                cx.notify();
                            }
                        }),
                    )
                }))
                .into_any_element(),
        ))
        .child(row(
            tip_lbl(
                "ed-tip-margin",
                "VRAM reserve",
                "VRAM kept free for desktop apps (Global inherits Settings)",
            ),
            div()
                .flex()
                .items_center()
                .justify_end()
                .gap_1()
                .flex_wrap()
                .children(margins.iter().map(|&(label, val)| {
                    widgets::chip(
                        format!("ed-margin-{label}"),
                        label,
                        draft.vram_margin_mb == val,
                        cx.listener(move |this, _, _, cx| {
                            if let Some(ref mut d) = this.editing_profile {
                                d.vram_margin_mb = val;
                                cx.notify();
                            }
                        }),
                    )
                }))
                .into_any_element(),
        ))
        .child(row(
            tip_lbl(
                "ed-tip-effort",
                "Reasoning",
                "Default reasoning effort level sent when a request does not specify one",
            ),
            div()
                .flex()
                .items_center()
                .justify_end()
                .gap_1()
                .children(efforts.iter().map(|&e| {
                    widgets::chip(
                        format!("ed-effort-{e}"),
                        e,
                        draft.effort.eq_ignore_ascii_case(e),
                        cx.listener(move |this, _, _, cx| {
                            if let Some(ref mut d) = this.editing_profile {
                                d.effort = e.into();
                                cx.notify();
                            }
                        }),
                    )
                }))
                .into_any_element(),
        ))
        .child(row(
            tip_lbl(
                "ed-tip-advanced",
                if is_llama {
                    "Spec / Parallel"
                } else {
                    "PLE / Spec / Parallel"
                },
                "PLE n-gram table placement, speculative context lookup, and concurrent request slots",
            ),
            div()
                .flex()
                .items_center()
                .justify_end()
                .gap_2()
                .flex_wrap()
                .when(!is_llama, |d| {
                    d.children(ple_opts.iter().map(|&(label, val)| {
                        let active = draft.ple_rows.as_deref() == val
                            || (val == Some("auto") && draft.ple_rows.is_none());
                        widgets::chip_tip(
                            format!("ed-ple-{label}"),
                            format!("PLE:{label}"),
                            active,
                            "Per-layer embedding table placement (RAM = faster, Disk = lower RAM use)",
                            cx.listener(move |this, _, _, cx| {
                                if let Some(ref mut d) = this.editing_profile {
                                    d.ple_rows = val.map(String::from);
                                    cx.notify();
                                }
                            }),
                        )
                    }))
                })
                .children(spec_opts.iter().map(|&(label, val)| {
                    widgets::chip_tip(
                        format!("ed-spec-{label}"),
                        format!("Spec:{label}"),
                        draft.spec_type.as_deref() == val,
                        "Context-lookup speculative drafter matching repeated prompt n-grams",
                        cx.listener(move |this, _, _, cx| {
                            if let Some(ref mut d) = this.editing_profile {
                                d.spec_type = val.map(String::from);
                                cx.notify();
                            }
                        }),
                    )
                }))
                .children([1u32, 2, 4].into_iter().map(|n| {
                    widgets::chip_tip(
                        format!("ed-par-{n}"),
                        format!("×{n} slot"),
                        draft.parallel.unwrap_or(1) == n,
                        "Concurrent parallel request slots",
                        cx.listener(move |this, _, _, cx| {
                            if let Some(ref mut d) = this.editing_profile {
                                d.parallel = if n == 1 { None } else { Some(n) };
                                cx.notify();
                            }
                        }),
                    )
                }))
                .into_any_element(),
        ))
        .when(!is_llama, |d| {
            d.child(row(
                plain("CPU tuning"),
                div()
                    .flex()
                    .items_center()
                    .justify_end()
                    .gap_4()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_2()
                            .child(widgets::hint_label(
                                "ed-tip-pin",
                                "Pin cores",
                                "Pin CPU expert workers to physical cores and reserve core 0 for the GPU driver",
                            ))
                            .child(widgets::pixel_switch(
                                "ed-pin-toggle",
                                draft.pin,
                                cx.listener(|this, _, _, cx| {
                                    if let Some(ref mut d) = this.editing_profile {
                                        d.pin = !d.pin;
                                        cx.notify();
                                    }
                                }),
                            )),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_2()
                            .child(widgets::hint_label(
                                "ed-tip-pcpu",
                                "Prefill CPU",
                                "Compute uncached experts on CPU during prompt prefill",
                            ))
                            .child(widgets::pixel_switch(
                                "ed-pcpu-toggle",
                                draft.prefill_cpu,
                                cx.listener(|this, _, _, cx| {
                                    if let Some(ref mut d) = this.editing_profile {
                                        d.prefill_cpu = !d.prefill_cpu;
                                        cx.notify();
                                    }
                                }),
                            )),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_2()
                            .child(widgets::hint_label(
                                "ed-tip-fcpu",
                                "Fast CPU",
                                "Accelerate CPU expert compute with Q8_K activations (slightly alters logits)",
                            ))
                            .child(widgets::pixel_switch(
                                "ed-fcpu-toggle",
                                draft.fast_cpu,
                                cx.listener(|this, _, _, cx| {
                                    if let Some(ref mut d) = this.editing_profile {
                                        d.fast_cpu = !d.fast_cpu;
                                        cx.notify();
                                    }
                                }),
                            )),
                    )
                    .into_any_element(),
            ))
        });

    let shown_name = {
        let trimmed = draft.name.trim();
        if trimmed.is_empty() {
            "Untitled"
        } else {
            trimmed
        }
    };
    widgets::panel_with(
        if is_new {
            format!("New · {shown_name}")
        } else {
            format!("Edit · {shown_name}")
        },
        None,
        Some(header_actions.into_any_element()),
        body,
    )
    .into_any_element()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Profile;

    #[test]
    fn only_hide_trailing_speed_variants() {
        assert_eq!(display_name("Q4-128K-0-P"), "Q4-128K-0");
        assert_eq!(display_name("Q2-16K-D"), "Q2-16K");
        assert_eq!(display_name("Q4-16K-Dev"), "Q4-16K-Dev");
    }

    #[test]
    fn heat_uses_each_columns_measured_range() {
        let scale = Scale::new([0., 30., 40., 50.].into_iter());
        let other = Scale::new([100., 500., 900.].into_iter());
        assert_eq!(scale.color(40.), other.color(500.));
        assert_ne!(scale.color(30.), scale.color(50.));
        assert_eq!(scale.color(0.), theme::text_muted());
        assert_eq!(
            Scale::new([30.].into_iter()).color(30.),
            theme::text_muted()
        );
    }

    #[test]
    fn sorting_keeps_each_row_linked_to_its_saved_profile() {
        let profiles = [
            Profile {
                ctx: 32768,
                prefill_tok_s: 500.,
                decode_tok_s: 44.,
                ..Profile::default()
            },
            Profile {
                ctx: 16384,
                prefill_tok_s: 800.,
                decode_tok_s: 39.,
                ..Profile::default()
            },
            Profile {
                ctx: 131072,
                prefill_tok_s: 180.,
                decode_tok_s: 32.,
                ..Profile::default()
            },
        ];
        assert_eq!(Order::Profile.indices(&profiles), [0, 1, 2]);
        assert_eq!(Order::Prefill.indices(&profiles), [1, 0, 2]);
        assert_eq!(Order::Decode.indices(&profiles), [0, 1, 2]);
        assert_eq!(Order::Context.indices(&profiles), [2, 0, 1]);
    }
}
