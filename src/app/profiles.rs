//! Live throughput and launch profiles.

use gpui::prelude::*;
use gpui::{AnyElement, Context, IntoElement, Styled, div, px};
use gpui_component::button::{Button, ButtonVariants};
use gpui_component::{Disableable, Icon};
use gpui_kit_assets::IconName;

use crate::app::{Brain, ctx_text, widgets};
use crate::theme;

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

    if app.reveal_profile {
        // Leave nearby profiles visible, including the alternate MTP setting.
        app.profile_scroll
            .scroll_to_top_of_item(app.selected.saturating_sub(3));
        app.reveal_profile = false;
    }
    let rows = app.config.profiles.iter().enumerate().map(|(i, p)| {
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
                    .child(p.name.clone()),
            )
            .child(widgets::tag(if p.decode_tok_s > 0. {
                widgets::rate(p.decode_tok_s)
            } else {
                "—".into()
            }))
    });
    let list_panel = div()
        .flex()
        .flex_col()
        .w(px(216.))
        .flex_shrink_0()
        .bg(theme::surface())
        .border_1()
        .border_color(theme::border())
        .overflow_hidden()
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .px_3()
                .h(px(40.))
                .flex_shrink_0()
                .border_b_1()
                .border_color(theme::border())
                .child(
                    div()
                        .text_size(px(14.))
                        .text_color(theme::text())
                        .child(format!("Profiles ({})", app.config.profiles.len())),
                )
                .child(widgets::tag("Decode")),
        )
        .child(
            div()
                .id("profile-list")
                .flex()
                .flex_col()
                .flex_1()
                .min_h_0()
                .track_scroll(&app.profile_scroll)
                .overflow_y_scroll()
                .p_1()
                .children(rows),
        );

    let p = app.profile();
    let running = app.running_profile() == Some(p.name.as_str());
    let action = app.info.server.as_ref().and_then(|srv| {
        if srv.matches(&app.config, p, app.vision_enabled()) {
            return None;
        }
        Some(
            Button::new("run-profile")
                .primary()
                .compact()
                .icon(Icon::new(IconName::Play))
                .label(if running { "Restart" } else { "Switch profile" })
                .disabled(app.stopping || !p.works)
                .on_click(cx.listener(|this, _, _, cx| {
                    this.start_server();
                    cx.notify();
                }))
                .into_any_element(),
        )
    });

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
            theme::text(),
        ))
        .child(widgets::figure(
            "Prefill test",
            measured(p.prefill_tok_s),
            theme::prefill(),
        ))
        .child(widgets::figure(
            "Decode test",
            measured(p.decode_tok_s),
            theme::decode(),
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

    let kv = match (&p.k, &p.v) {
        (Some(k), Some(v)) => format!("K {k} · V {v}"),
        _ => p.kv.to_uppercase(),
    };
    let detail = widgets::panel_with(
        p.name.clone(),
        Some(
            if running {
                "Running · Default"
            } else {
                "Default"
            }
            .into(),
        ),
        action,
        div()
            .flex()
            .flex_col()
            .gap_3()
            .flex_shrink_0()
            .child(figures)
            .child(
                div()
                    .flex()
                    .flex_col()
                    .child(widgets::kv("KV cache", kv))
                    .child(widgets::kv(
                        "Prefill chunk",
                        format!("{} tokens", widgets::count(p.chunk as u64)),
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
                        "MTP draft head",
                        if app.config.mtp_enabled(p) {
                            "On"
                        } else {
                            "Off"
                        },
                    ))
                    .child(widgets::kv(
                        "Output limit",
                        format!(
                            "{} tokens",
                            widgets::count(app.config.opencode_output(p) as u64)
                        ),
                    ))
                    .child(widgets::kv("Model", app.config.profile_model_id(p))),
            )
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
                                .child("Unsupported GPU kernels for this profile"),
                        ),
                )
            }),
    );

    div()
        .flex()
        .flex_col()
        .gap_3()
        .p_4()
        .size_full()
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
