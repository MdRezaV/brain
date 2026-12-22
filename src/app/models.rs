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
    let free_color = if free < 512 {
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
                ),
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

    let family = app.config.profile_family(app.profile());
    let mtp_file = crate::models::mtp_for(&app.models, &family);
    let mmproj_file = crate::models::mmproj_for(&app.models, &family);
    let mtp_note = match mtp_file {
        Some(_) if !app.profile().mtp => {
            format!("Disabled for {}", super::display_name(&app.profile().name))
        }
        Some(m) => match app.config.mtp_drafts {
            1 => format!("1 draft · {}", m.name),
            n => format!("{n} drafts · {}", m.name),
        },
        None => "No MTP file found".into(),
    };
    let vision_note = match mmproj_file {
        Some(m) => format!("CPU · {}", m.name),
        None => "No mmproj file found".into(),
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
                                    .child("MTP draft head"),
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
            ),
    );

    div()
        .flex()
        .flex_col()
        .gap_3()
        .p_4()
        .size_full()
        // Let the page scroll when the memory legend wraps on small windows.
        .min_h(px(496.))
        .child(card)
        .child(div().min_h(px(128.)).flex_1().child(models_panel))
        .child(
            div()
                .flex()
                .gap_3()
                .h(px(208.))
                .flex_shrink_0()
                .child(div().flex_1().min_w_0().child(adapters_panel))
                .child(div().flex_1().min_w_0().child(switches)),
        )
        .into_any_element()
}
