//! The models: what is on disk, what is loaded, and what the card can hold.

use gpui::prelude::*;
use gpui::{AnyElement, Context, FontWeight, IntoElement, Styled, div, px};
use gpui_component::Icon;
use gpui_component::button::{Button, ButtonVariants};
use gpui_kit_assets::IconName;

use crate::app::Brain;
use crate::app::widgets;
use crate::theme;

pub fn render(app: &mut Brain, cx: &mut Context<Brain>) -> AnyElement {
    let current = app.config.model_path();
    let active_loras = app.config.active_loras();
    let running_model = app
        .stats
        .as_ref()
        .filter(|s| !s.unloaded)
        .map(|s| s.model.as_str());

    let total = app.info.vram_total;
    let driver = app.info.vram_reserved.min(total);
    let used = app.info.vram_used.min(total - driver);
    let server = app.info.server_vram().min(used);
    let adapters = if app.info.server.as_ref().is_some_and(|s| !s.lora.is_empty()) {
        app.info.lora_vram_mb.unwrap_or(0).min(server)
    } else {
        0
    };
    let model = server - adapters;
    let free = app.info.vram_free();
    let reserve = app.config.vram_margin_mb;
    let warn_floor = reserve.max(512);
    let free_color = if free < warn_floor {
        theme::warn()
    } else {
        theme::ok()
    };

    let card = div()
        .flex()
        .items_center()
        .gap_4()
        .px_4()
        .py_3()
        .flex_shrink_0()
        .w_full()
        .rounded(px(theme::RADIUS_PANEL))
        .bg(theme::surface())
        .border_1()
        .border_color(theme::border())
        .child(
            div()
                .flex()
                .flex_col()
                .gap(px(4.))
                .w(px(144.))
                .flex_shrink_0()
                .child(
                    div()
                        .text_size(px(12.))
                        .text_color(theme::text_muted())
                        .child("GPU memory"),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap_2()
                        .child(
                            div()
                                .text_size(px(24.))
                                .font_family(theme::MONO)
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(if total > 0 {
                                    theme::text()
                                } else {
                                    theme::text_muted()
                                })
                                .child(if total > 0 {
                                    widgets::count(free)
                                } else {
                                    "—".to_string()
                                }),
                        )
                        .child(
                            div()
                                .text_size(px(12.))
                                .font_family(theme::MONO)
                                .text_color(theme::text_muted())
                                .mt(px(8.))
                                .child("MiB free"),
                        ),
                )
                .when(reserve > 0, |d| {
                    d.child(widgets::tag(format!(
                        "Reserve {} MiB",
                        widgets::count(reserve)
                    )))
                }),
        )
        .child(div().flex_1().min_w_0().child(widgets::meter(
            total,
            vec![
                widgets::Part {
                    name: "Model",
                    mib: model,
                    color: theme::accent(),
                },
                widgets::Part {
                    name: "LoRA",
                    mib: adapters,
                    color: theme::text_dim(),
                },
                widgets::Part {
                    name: "Driver",
                    mib: driver,
                    color: theme::text_muted(),
                },
                widgets::Part {
                    name: "Other",
                    mib: used - server,
                    color: theme::info(),
                },
                widgets::Part {
                    name: "Free",
                    mib: free,
                    color: free_color,
                },
            ],
        )));

    // ---- the base models --------------------------------------------------

    let models: Vec<AnyElement> = app
        .models
        .iter()
        .enumerate()
        .filter(|(_, m)| m.kind == crate::models::Kind::Base)
        .map(|(i, m)| {
            let idx = i;
            let path = m.path.to_string_lossy().to_string();
            let picked = path == current;
            let live = running_model == Some(m.name.as_str());
            div()
                .id(format!("model-{}", m.name))
                .flex()
                .items_center()
                .gap_3()
                .px_2()
                .py(px(8.))
                .rounded(px(theme::RADIUS_TAG))
                .cursor_pointer()
                .bg(if picked {
                    theme::surface_active()
                } else {
                    gpui::transparent_black()
                })
                .when(!picked, |d| {
                    d.hover(|style| style.bg(theme::surface_raised()))
                })
                .on_click(cx.listener(move |this, _, _window, cx| {
                    this.choose_model(idx);
                    cx.notify();
                }))
                .child(widgets::lamp(if live {
                    theme::ok()
                } else {
                    gpui::transparent_black()
                }))
                .child(widgets::badge(IconName::Box, theme::text_dim()))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .flex()
                        .flex_col()
                        .gap_1()
                        .child(
                            div()
                                .text_size(px(13.))
                                .font_weight(if picked {
                                    FontWeight::MEDIUM
                                } else {
                                    FontWeight::NORMAL
                                })
                                .text_color(if picked {
                                    theme::text()
                                } else {
                                    theme::text_dim()
                                })
                                .truncate()
                                .child(m.family()),
                        )
                        .child(
                            div()
                                .text_size(px(12.))
                                .font_family(theme::MONO)
                                .text_color(theme::text_muted())
                                .child(format!(
                                    "{} · {}",
                                    crate::sys::size_text(crate::sys::gib(m.size)),
                                    m.shards_label(),
                                )),
                        ),
                )
                .when(
                    crate::server::Engine::for_model(&m.path) == crate::server::Engine::LlamaServer,
                    |d| d.child(widgets::tag(crate::server::llama_bin_for_model(&m.path))),
                )
                .when(!m.quant().is_empty(), |d| d.child(widgets::tag(m.quant())))
                .when(picked || live, |d| {
                    d.child(
                        div()
                            .text_size(px(12.))
                            .text_color(if live { theme::ok() } else { theme::accent() })
                            .child(if live { "Running" } else { "Selected" }),
                    )
                })
                .into_any_element()
        })
        .collect();

    let models_body: AnyElement = if models.is_empty() {
        widgets::empty(
            IconName::Box,
            format!("No GGUF files in {}", app.config.models_dir),
        )
    } else {
        div()
            .flex()
            .flex_col()
            .gap_1()
            .children(models)
            .into_any_element()
    };

    let models_panel = widgets::panel(
        "Base models",
        Some(app.config.models_dir.clone()),
        models_body,
    );

    // ---- the adapters ------------------------------------------------------

    let adapters: Vec<AnyElement> = app
        .adapters
        .iter()
        .enumerate()
        .map(|(i, a)| {
            let path = a.path.to_string_lossy().to_string();
            let loaded = active_loras.contains(&path);
            div()
                .flex()
                .items_center()
                .gap_3()
                .px_2()
                .py(px(8.))
                .rounded(px(theme::RADIUS_TAG))
                .bg(theme::surface_raised())
                .child(widgets::badge(IconName::Layers, theme::text_dim()))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .flex()
                        .flex_col()
                        .gap_1()
                        .child(
                            div()
                                .text_size(px(13.))
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(theme::text())
                                .truncate()
                                .child(a.name.clone()),
                        )
                        .child(
                            div()
                                .text_size(px(12.))
                                .font_family(theme::MONO)
                                .text_color(theme::text_muted())
                                .child(format!("{:.0} MiB", a.size as f64 / 1048576.0)),
                        ),
                )
                .child(widgets::pixel_switch(
                    format!("adapter-{}", i),
                    loaded,
                    cx.listener(move |this, _event, _window, cx| {
                        this.toggle_lora(i);
                        cx.notify();
                    }),
                ))
                .into_any_element()
        })
        .collect();

    let strength = app.config.lora_scale;
    let adapters_body: AnyElement = if adapters.is_empty() {
        widgets::empty(IconName::Layers, "No adapters found")
    } else {
        div()
            .flex()
            .flex_col()
            .gap_1()
            .children(adapters)
            .into_any_element()
    };

    let adapters_panel = widgets::panel(
        "LoRA adapters",
        Some(app.config.lora_dir.clone()),
        div().flex().flex_col().gap_3().child(adapters_body).child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap_3()
                .px_2()
                .py(px(8.))
                .rounded(px(theme::RADIUS_TAG))
                .bg(theme::surface_raised())
                .child(
                    div()
                        .text_size(px(13.))
                        .text_color(theme::text_dim())
                        .child("Strength"),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap_2()
                        .child(
                            Button::new("lora-down")
                                .ghost()
                                .compact()
                                .icon(Icon::new(IconName::Minus))
                                .accessibility_label("Decrease strength")
                                .on_click(cx.listener(|this, _, _window, cx| {
                                    this.scale_lora(-0.05);
                                    cx.notify();
                                })),
                        )
                        .child(
                            div()
                                .w(px(48.))
                                .text_center()
                                .text_size(px(12.))
                                .font_family(theme::MONO)
                                .text_color(theme::text())
                                .child(crate::config::scale_text(strength)),
                        )
                        .child(
                            Button::new("lora-up")
                                .ghost()
                                .compact()
                                .icon(Icon::new(IconName::Plus))
                                .accessibility_label("Increase strength")
                                .on_click(cx.listener(|this, _, _window, cx| {
                                    this.scale_lora(0.05);
                                    cx.notify();
                                })),
                        ),
                ),
        ),
    );

    // ---- the draft head and the projector ----------------------------------

    let profile = app.profile();
    let model_path = app.config.profile_model(profile);
    let family = app.config.profile_family(profile);
    let mtp_file = crate::models::mtp_for(&app.models, &family);
    let draft_file = crate::models::draft_for_model(&app.models, std::path::Path::new(&model_path));
    let mmproj_file = crate::models::mmproj_for(&app.models, &family);
    let effective_drafts = app.config.effective_mtp_drafts(profile);
    let mtp_note = match (mtp_file, draft_file) {
        (Some(_), _) if !app.config.mtp_enabled(profile) => {
            format!("Disabled for {}", super::display_name(&profile.name))
        }
        (Some(m), _) => match effective_drafts {
            1 => format!("1 draft · {}", m.name),
            n => format!("{n} drafts · {}", m.name),
        },
        (None, Some(_)) if !app.config.mtp_enabled(profile) => {
            format!("Disabled for {}", super::display_name(&profile.name))
        }
        (None, Some(d)) => format!("DFlash ×{effective_drafts} · {}", d.name),
        (None, None) => "No MTP or DFlash draft file found".into(),
    };
    let vision_note = match mmproj_file {
        Some(m) => format!("CPU · {}", m.name),
        None => "No mmproj file found".into(),
    };
    let opencode_note = if app.opencode_active {
        "Active · reverts on stop"
    } else if app.config.opencode_auto && app.pending_opencode.is_some() {
        "Waiting for server ready…"
    } else if app.config.opencode_auto {
        "Configure on ready · revert on stop"
    } else {
        "Off · manual brain sync"
    };

    let switches = widgets::panel(
        "Model options",
        Some("Apply on start".into()),
        div()
            .flex()
            .flex_col()
            .gap_1()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_3()
                    .px_2()
                    .py(px(8.))
                    .rounded(px(theme::RADIUS_TAG))
                    .bg(theme::surface_raised())
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .flex()
                            .flex_col()
                            .gap_1()
                            .child(
                                div()
                                    .text_size(px(13.))
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(theme::text())
                                    .child("Draft head (MTP / DFlash)"),
                            )
                            .child(
                                div()
                                    .text_size(px(12.))
                                    .font_family(theme::MONO)
                                    .truncate()
                                    .text_color(theme::text_muted())
                                    .child(mtp_note),
                            ),
                    )
                    .child(widgets::pixel_switch(
                        "mtp",
                        app.config.mtp_enabled(app.profile()),
                        cx.listener(|this, _event, _window, cx| {
                            this.toggle_mtp();
                            cx.notify();
                        }),
                    )),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_3()
                    .px_2()
                    .py(px(8.))
                    .rounded(px(theme::RADIUS_TAG))
                    .bg(theme::surface_raised())
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .flex()
                            .flex_col()
                            .gap_1()
                            .child(
                                div()
                                    .text_size(px(13.))
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(theme::text())
                                    .child("Vision projector"),
                            )
                            .child(
                                div()
                                    .text_size(px(12.))
                                    .font_family(theme::MONO)
                                    .truncate()
                                    .text_color(theme::text_muted())
                                    .child(vision_note),
                            ),
                    )
                    .child(widgets::pixel_switch(
                        "vision",
                        app.config.vision,
                        cx.listener(|this, _event, _window, cx| {
                            this.toggle_vision();
                            cx.notify();
                        }),
                    )),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_3()
                    .px_2()
                    .py(px(8.))
                    .rounded(px(theme::RADIUS_TAG))
                    .bg(theme::surface_raised())
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .flex()
                            .flex_col()
                            .gap_1()
                            .child(
                                div()
                                    .text_size(px(13.))
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(theme::text())
                                    .child("OpenCode auto-config"),
                            )
                            .child(
                                div()
                                    .text_size(px(12.))
                                    .font_family(theme::MONO)
                                    .truncate()
                                    .text_color(theme::text_muted())
                                    .child(opencode_note),
                            ),
                    )
                    .child(widgets::pixel_switch(
                        "opencode-auto",
                        app.config.opencode_auto,
                        cx.listener(|this, _event, _window, cx| {
                            this.toggle_opencode_auto();
                            cx.notify();
                        }),
                    )),
            ),
    );

    let sampling = app.config.sampling.clone();
    let step_opt_f64 = |id: &'static str,
                        label: &'static str,
                        value: Option<f64>,
                        default_val: f64,
                        step: f64,
                        min: f64,
                        max: f64,
                        getter: fn(&crate::config::SamplingConfig) -> Option<f64>,
                        setter: fn(&mut crate::config::SamplingConfig, Option<f64>),
                        cx: &mut Context<Brain>| {
        let text = value
            .map(crate::config::SamplingConfig::format_f64)
            .unwrap_or_else(|| "Auto".into());
        div()
            .flex()
            .items_center()
            .justify_between()
            .gap_2()
            .px_2()
            .py(px(6.))
            .rounded(px(theme::RADIUS_TAG))
            .bg(theme::surface_raised())
            .child(
                div()
                    .text_size(px(12.))
                    .text_color(theme::text_dim())
                    .truncate()
                    .child(label),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_1()
                    .flex_shrink_0()
                    .child(widgets::chip(
                        format!("samp-{id}-auto"),
                        "Auto",
                        value.is_none(),
                        cx.listener(move |this, _, _, cx| {
                            this.update_sampling(format!("{label}: Auto (GGUF default)"), |s| {
                                setter(s, None);
                            });
                            cx.notify();
                        }),
                    ))
                    .child(
                        Button::new(format!("samp-{id}-down"))
                            .ghost()
                            .compact()
                            .icon(Icon::new(IconName::Minus))
                            .accessibility_label(format!("Decrease {label}"))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                let base = getter(&this.config.sampling).unwrap_or(default_val);
                                let next = ((base - step) * 100.0).round() / 100.0;
                                let clamped = next.clamp(min, max);
                                let shown = crate::config::SamplingConfig::format_f64(clamped);
                                this.update_sampling(format!("{label}: {shown}"), |s| {
                                    setter(s, Some(clamped));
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
                            .text_color(if value.is_some() {
                                theme::accent()
                            } else {
                                theme::text_muted()
                            })
                            .child(text),
                    )
                    .child(
                        Button::new(format!("samp-{id}-up"))
                            .ghost()
                            .compact()
                            .icon(Icon::new(IconName::Plus))
                            .accessibility_label(format!("Increase {label}"))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                let base = getter(&this.config.sampling).unwrap_or(default_val);
                                let next = ((base + step) * 100.0).round() / 100.0;
                                let clamped = next.clamp(min, max);
                                let shown = crate::config::SamplingConfig::format_f64(clamped);
                                this.update_sampling(format!("{label}: {shown}"), |s| {
                                    setter(s, Some(clamped));
                                });
                                cx.notify();
                            })),
                    ),
            )
            .into_any_element()
    };

    let top_k_row = {
        let value = sampling.top_k;
        let text = value
            .map(|v| v.to_string())
            .unwrap_or_else(|| "Auto".into());
        div()
            .flex()
            .items_center()
            .justify_between()
            .gap_2()
            .px_2()
            .py(px(6.))
            .rounded(px(theme::RADIUS_TAG))
            .bg(theme::surface_raised())
            .child(
                div()
                    .text_size(px(12.))
                    .text_color(theme::text_dim())
                    .child("Top-K"),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_1()
                    .flex_shrink_0()
                    .child(widgets::chip(
                        "samp-topk-auto",
                        "Auto",
                        value.is_none(),
                        cx.listener(|this, _, _, cx| {
                            this.update_sampling("Top-K: Auto (GGUF default)", |s| {
                                s.top_k = None;
                            });
                            cx.notify();
                        }),
                    ))
                    .child(
                        Button::new("samp-topk-down")
                            .ghost()
                            .compact()
                            .icon(Icon::new(IconName::Minus))
                            .accessibility_label("Decrease Top-K")
                            .on_click(cx.listener(|this, _, _, cx| {
                                let base = this.config.sampling.top_k.unwrap_or(20);
                                let next = base.saturating_sub(5);
                                this.update_sampling(format!("Top-K: {next}"), |s| {
                                    s.top_k = Some(next);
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
                            .text_color(if value.is_some() {
                                theme::accent()
                            } else {
                                theme::text_muted()
                            })
                            .child(text),
                    )
                    .child(
                        Button::new("samp-topk-up")
                            .ghost()
                            .compact()
                            .icon(Icon::new(IconName::Plus))
                            .accessibility_label("Increase Top-K")
                            .on_click(cx.listener(|this, _, _, cx| {
                                let base = this.config.sampling.top_k.unwrap_or(20);
                                let next = (base + 5).min(200);
                                this.update_sampling(format!("Top-K: {next}"), |s| {
                                    s.top_k = Some(next);
                                });
                                cx.notify();
                            })),
                    ),
            )
            .into_any_element()
    };

    let penalty_last_n_row = {
        let presets: &[(&str, Option<i32>)] = &[
            ("Auto", None),
            ("0", Some(0)),
            ("64", Some(64)),
            ("128", Some(128)),
            ("256", Some(256)),
            ("All", Some(-1)),
        ];
        div()
            .flex()
            .items_center()
            .justify_between()
            .gap_2()
            .px_2()
            .py(px(6.))
            .rounded(px(theme::RADIUS_TAG))
            .bg(theme::surface_raised())
            .child(
                div()
                    .text_size(px(12.))
                    .text_color(theme::text_dim())
                    .truncate()
                    .child("Penalty last-N"),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_1()
                    .flex_shrink_0()
                    .children(presets.iter().map(|&(label, val)| {
                        widgets::chip(
                            format!("samp-lastn-{label}"),
                            label,
                            sampling.penalty_last_n == val,
                            cx.listener(move |this, _, _, cx| {
                                this.update_sampling(format!("Penalty last-N: {label}"), |s| {
                                    s.penalty_last_n = val;
                                });
                                cx.notify();
                            }),
                        )
                    })),
            )
            .into_any_element()
    };

    let force_sampling_row = div()
        .flex()
        .items_center()
        .justify_between()
        .gap_3()
        .px_2()
        .py(px(6.))
        .rounded(px(theme::RADIUS_TAG))
        .bg(theme::surface_raised())
        .child(
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .flex_col()
                .gap(px(2.))
                .child(
                    div()
                        .text_size(px(12.))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(theme::text())
                        .child("Force sampling"),
                )
                .child(
                    div()
                        .text_size(px(11.))
                        .font_family(theme::MONO)
                        .truncate()
                        .text_color(theme::text_muted())
                        .child("Ignore client request overrides"),
                ),
        )
        .child(widgets::pixel_switch(
            "samp-force",
            sampling.force_sampling,
            cx.listener(|this, _, _, cx| {
                let next = !this.config.sampling.force_sampling;
                this.update_sampling(
                    if next {
                        "Force sampling enabled"
                    } else {
                        "Force sampling disabled"
                    },
                    |s| s.force_sampling = next,
                );
                cx.notify();
            }),
        ))
        .into_any_element();

    let preset_qwen = crate::config::SamplingConfig {
        temp: Some(0.6),
        top_k: Some(20),
        top_p: Some(0.95),
        min_p: Some(0.0),
        presence_penalty: Some(1.5),
        ..crate::config::SamplingConfig::default()
    };
    let preset_greedy = crate::config::SamplingConfig {
        temp: Some(0.0),
        ..crate::config::SamplingConfig::default()
    };
    let preset_creative = crate::config::SamplingConfig {
        temp: Some(1.0),
        top_k: Some(40),
        top_p: Some(0.95),
        min_p: Some(0.05),
        ..crate::config::SamplingConfig::default()
    };

    let sampling_actions = div()
        .flex()
        .items_center()
        .gap_1()
        .child(widgets::chip(
            "samp-preset-auto",
            "Auto",
            sampling.is_auto(),
            cx.listener(|this, _, _, cx| {
                this.update_sampling("Sampling reset to Auto (GGUF defaults)", |s| {
                    *s = crate::config::SamplingConfig::default();
                });
                cx.notify();
            }),
        ))
        .child(widgets::chip(
            "samp-preset-qwen",
            "Qwen",
            sampling.approx_eq(&preset_qwen),
            cx.listener(move |this, _, _, cx| {
                let p = preset_qwen.clone();
                this.update_sampling("Applied Qwen sampling preset", |s| *s = p);
                cx.notify();
            }),
        ))
        .child(widgets::chip(
            "samp-preset-greedy",
            "Greedy",
            sampling.approx_eq(&preset_greedy),
            cx.listener(move |this, _, _, cx| {
                let p = preset_greedy.clone();
                this.update_sampling("Applied Greedy sampling preset", |s| *s = p);
                cx.notify();
            }),
        ))
        .child(widgets::chip(
            "samp-preset-creative",
            "Creative",
            sampling.approx_eq(&preset_creative),
            cx.listener(move |this, _, _, cx| {
                let p = preset_creative.clone();
                this.update_sampling("Applied Creative sampling preset", |s| *s = p);
                cx.notify();
            }),
        ));

    let sampling_left = div()
        .flex_1()
        .min_w_0()
        .flex()
        .flex_col()
        .gap_1()
        .child(step_opt_f64(
            "temp",
            "Temperature",
            sampling.temp,
            0.7,
            0.05,
            0.0,
            2.0,
            |s| s.temp,
            |s, v| s.temp = v,
            cx,
        ))
        .child(step_opt_f64(
            "think-temp",
            "Think temp",
            sampling.think_temp,
            0.6,
            0.05,
            0.0,
            2.0,
            |s| s.think_temp,
            |s, v| s.think_temp = v,
            cx,
        ))
        .child(step_opt_f64(
            "answer-temp",
            "Answer temp",
            sampling.answer_temp,
            0.7,
            0.05,
            0.0,
            2.0,
            |s| s.answer_temp,
            |s, v| s.answer_temp = v,
            cx,
        ))
        .child(top_k_row)
        .child(step_opt_f64(
            "top-p",
            "Top-P",
            sampling.top_p,
            0.95,
            0.05,
            0.0,
            1.0,
            |s| s.top_p,
            |s, v| s.top_p = v,
            cx,
        ))
        .child(step_opt_f64(
            "min-p",
            "Min-P",
            sampling.min_p,
            0.05,
            0.01,
            0.0,
            1.0,
            |s| s.min_p,
            |s, v| s.min_p = v,
            cx,
        ));

    let sampling_right = div()
        .flex_1()
        .min_w_0()
        .flex()
        .flex_col()
        .gap_1()
        .child(step_opt_f64(
            "pres",
            "Presence penalty",
            sampling.presence_penalty,
            1.5,
            0.1,
            0.0,
            2.0,
            |s| s.presence_penalty,
            |s, v| s.presence_penalty = v,
            cx,
        ))
        .child(step_opt_f64(
            "freq",
            "Frequency penalty",
            sampling.frequency_penalty,
            0.1,
            0.1,
            0.0,
            2.0,
            |s| s.frequency_penalty,
            |s, v| s.frequency_penalty = v,
            cx,
        ))
        .child(step_opt_f64(
            "repeat",
            "Repeat penalty",
            sampling.repeat_penalty,
            1.1,
            0.05,
            1.0,
            2.0,
            |s| s.repeat_penalty,
            |s, v| s.repeat_penalty = v,
            cx,
        ))
        .child(penalty_last_n_row)
        .child(step_opt_f64(
            "dry",
            "DRY multiplier",
            sampling.dry_multiplier,
            0.8,
            0.1,
            0.0,
            2.0,
            |s| s.dry_multiplier,
            |s, v| s.dry_multiplier = v,
            cx,
        ))
        .child(force_sampling_row);

    let sampling_panel = widgets::panel_with(
        "Sampling parameters",
        Some(format!(
            "{} · Per-model · Auto = GGUF default",
            app.config.model_id()
        )),
        Some(sampling_actions.into_any_element()),
        div()
            .flex()
            .gap_3()
            .w_full()
            .child(sampling_left)
            .child(sampling_right),
    );

    div()
        .flex()
        .flex_col()
        .gap_3()
        .p_4()
        .w_full()
        .child(card)
        .child(
            div()
                .h(px(184.))
                .w_full()
                .flex_shrink_0()
                .child(models_panel),
        )
        .child(
            div()
                .flex()
                .gap_3()
                .h(px(256.))
                .w_full()
                .flex_shrink_0()
                .child(div().flex_1().min_w_0().child(adapters_panel))
                .child(div().flex_1().min_w_0().child(switches)),
        )
        .child(
            div()
                .h(px(336.))
                .w_full()
                .flex_shrink_0()
                .child(sampling_panel),
        )
        .into_any_element()
}
