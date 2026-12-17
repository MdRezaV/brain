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
        .map(|s| s.model.clone())
        .unwrap_or_default();

    // ---- the card --------------------------------------------------------

    // what the card holds, and what is left of it: the driver keeps a piece
    // for the display, the server takes the rest, and the room that is left
    // is what the next context has to fit into
    let total = app.info.vram_total;
    let driver = app.info.vram_reserved;
    let server = app.info.server_vram();
    let adapters = app.info.lora_vram_mb.unwrap_or(0);
    // the adapters are inside what the server holds, so they are only a
    // piece of it when the server says how big they are
    let model = server.saturating_sub(adapters);
    let usable = app.info.vram_usable();
    let free = usable.saturating_sub(server);
    let free_color = if free == 0 {
        theme::danger()
    } else if free < 512 {
        theme::warn()
    } else {
        theme::surface_active()
    };

    let card = div()
        .flex()
        .items_center()
        .gap_6()
        .p_4()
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
                .w(px(176.))
                .flex_shrink_0()
                .child(
                    div()
                        .text_size(px(12.))
                        .text_color(theme::text_muted())
                        .child("The card"),
                )
                .child(
                    div()
                        .flex()
                        .items_baseline()
                        .gap_2()
                        .child(
                            div()
                                .text_size(px(26.))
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
                                .child("MiB free"),
                        ),
                ),
        )
        .child(div().flex_1().min_w_0().child(widgets::meter(
            total,
            vec![
                widgets::Part {
                    name: "model",
                    mib: model,
                    color: theme::accent(),
                },
                widgets::Part {
                    name: "adapters",
                    mib: adapters,
                    color: theme::text_dim(),
                },
                widgets::Part {
                    name: "driver",
                    mib: driver,
                    color: theme::text_muted(),
                },
                widgets::Part {
                    name: "free",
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
            let live = !running_model.is_empty() && m.name.starts_with(&running_model)
                || running_model.contains(&m.name);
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
                .hover(|style| style.bg(theme::surface_raised()))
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
                        .gap(px(2.))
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
                .when(picked, |d| {
                    d.child(
                        div()
                            .text_size(px(12.))
                            .text_color(theme::text())
                            .child("in use"),
                    )
                })
                .into_any_element()
        })
        .collect();

    let models_body: AnyElement = if models.is_empty() {
        widgets::empty(
            IconName::Box,
            format!("no models in {}", app.config.models_dir),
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
        Some("the base models that are on disk".to_string()),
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
                        .gap(px(2.))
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
        widgets::empty(
            IconName::Layers,
            format!("no adapters in {}", app.config.lora_dir),
        )
    } else {
        div()
            .flex()
            .flex_col()
            .gap_1()
            .children(adapters)
            .into_any_element()
    };

    let adapters_panel = widgets::panel(
        "Adapters",
        Some("they take the room the context needs".to_string()),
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
                                .on_click(cx.listener(|this, _, _window, cx| {
                                    this.scale_lora(0.05);
                                    cx.notify();
                                })),
                        ),
                ),
        ),
    );

    // ---- the draft head and the projector ----------------------------------

    let mtp_file = app.config.mtp_model();
    let mmproj_file = app.config.mmproj_model();

    let mtp_note = match &mtp_file {
        Some(f) => format!(
            "{} · {} draft",
            std::path::Path::new(f)
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default(),
            app.config.mtp_drafts
        ),
        None => "there is no head file".to_string(),
    };
    let vision_note = match &mmproj_file {
        Some(f) => format!(
            "{} · the encoder stays in the memory",
            std::path::Path::new(f)
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default()
        ),
        None => "there is no projector file".to_string(),
    };

    let switches = widgets::panel(
        "Draft head and projector",
        Some("both are asked for when the server starts".to_string()),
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
                            .gap(px(2.))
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
                        app.config.mtp,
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
                            .gap(px(2.))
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
        .w_full()
        .child(card)
        .child(models_panel)
        .child(adapters_panel)
        .child(switches)
        .into_any_element()
}
