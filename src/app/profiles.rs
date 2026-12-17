//! The profiles: the context sizes, and how fast each one runs.

use gpui::prelude::*;
use gpui::{AnyElement, Context, FontWeight, IntoElement, Styled, div, px};
use gpui_component::Icon;
use gpui_component::button::{Button, ButtonVariants};
use gpui_kit_assets::IconName;

use crate::app::widgets;
use crate::app::{Brain, ctx_text, quality_color};
use crate::theme;

pub fn render(app: &mut Brain, cx: &mut Context<Brain>) -> AnyElement {
    let selected = app
        .selected
        .min(app.config.profiles.len().saturating_sub(1));
    let profile = app.config.profiles[selected].clone();
    let running_profile = app.running_profile().name.clone();

    // ---- the live rate ---------------------------------------------------

    let history: Vec<f32> = app.history.iter().copied().collect();
    let peak = history.iter().copied().fold(0.0f32, f32::max);
    let live_rate = app.live_tok_s;
    let working = live_rate > 0.0;

    let strip = div()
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
                        .child("Live rate"),
                )
                .child(
                    div()
                        .text_size(px(26.))
                        .font_family(theme::MONO)
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(if working {
                            theme::accent()
                        } else {
                            theme::text_muted()
                        })
                        .child(widgets::rate(live_rate)),
                ),
        )
        .child(
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .flex_col()
                .gap_2()
                .child(widgets::trace(history, theme::accent(), 48.))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child(
                            div()
                                .text_size(px(12.))
                                .font_family(theme::MONO)
                                .text_color(theme::text_muted())
                                .child(format!("peak {}", widgets::rate(peak as f64))),
                        )
                        .child(
                            div()
                                .text_size(px(12.))
                                .font_family(theme::MONO)
                                .text_color(theme::text_muted())
                                .child("the last minute"),
                        ),
                ),
        );

    // ---- the list --------------------------------------------------------

    let rows: Vec<AnyElement> = app
        .config
        .profiles
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let picked = i == selected;
            let live = p.name == running_profile;
            div()
                .id(format!("profile-{}", p.name))
                .flex()
                .items_center()
                .gap_2()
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
                    this.select_profile(i);
                    cx.notify();
                }))
                .child(widgets::lamp(if live {
                    theme::ok()
                } else {
                    gpui::transparent_black()
                }))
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
                                .child(p.name.clone()),
                        )
                        .child(
                            div()
                                .text_size(px(12.))
                                .font_family(theme::MONO)
                                .text_color(theme::text_muted())
                                .child(format!("{} · kv {}", ctx_text(p.ctx as u64), p.kv)),
                        ),
                )
                .child(
                    div()
                        .text_size(px(12.))
                        .font_family(theme::MONO)
                        .text_color(if live {
                            theme::text_dim()
                        } else {
                            theme::text_muted()
                        })
                        .child(widgets::rate(p.decode_tok_s)),
                )
                .into_any_element()
        })
        .collect();

    let list_panel = div()
        .flex()
        .flex_col()
        .w(px(224.))
        .flex_shrink_0()
        .rounded(px(theme::RADIUS_PANEL))
        .bg(theme::surface())
        .border_1()
        .border_color(theme::border())
        .shadow(theme::hard_shadow())
        .overflow_hidden()
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .px_3()
                .h(px(32.))
                .flex_shrink_0()
                .border_b_1()
                .border_color(theme::border_soft())
                .child(
                    div()
                        .text_size(px(13.))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(theme::text())
                        .child("All profiles"),
                )
                .child(
                    div()
                        .text_size(px(12.))
                        .font_family(theme::MONO)
                        .text_color(theme::text_muted())
                        .child(format!("{}", app.config.profiles.len())),
                ),
        )
        .child(
            div()
                .id("profile-list")
                .flex_1()
                .min_h_0()
                .overflow_y_scroll()
                .p_1()
                .child(div().flex().flex_col().gap(px(2.)).children(rows)),
        );

    // ---- the picked one ---------------------------------------------------

    let figures = div()
        .flex()
        .items_center()
        .flex_wrap()
        .gap_6()
        .child(widgets::figure(
            "Context",
            ctx_text(profile.ctx as u64),
            theme::text(),
        ))
        .child(widgets::figure(
            "Decode",
            widgets::rate(profile.decode_tok_s),
            theme::text(),
        ))
        .child(widgets::figure(
            "Prefill",
            widgets::rate(profile.prefill_tok_s),
            theme::text_dim(),
        ))
        .child(widgets::figure(
            "Quality",
            format!("{:.0}%", profile.quality_pct),
            quality_color(profile.quality_pct),
        ));

    let detail = widgets::panel(
        profile.name.clone(),
        Some(profile.family()),
        div()
            .flex()
            .flex_col()
            .gap_3()
            .child(figures)
            .child(
                div()
                    .flex()
                    .flex_col()
                    .child(widgets::kv("kv cache", profile.kv.clone()))
                    .child(widgets::kv(
                        "prefill chunk",
                        format!("{} tokens", widgets::count(profile.chunk as u64)),
                    ))
                    .child(widgets::kv("reasoning effort", profile.effort.clone()))
                    .child(widgets::kv(
                        "draft head",
                        if profile.mtp { "on" } else { "off" },
                    ))
                    .child(widgets::kv(
                        "reply limit",
                        format!(
                            "{} tokens",
                            widgets::count(app.config.opencode_output(&profile) as u64)
                        ),
                    ))
                    .child(widgets::kv("model", app.config.profile_model_id(&profile))),
            )
            .when(!profile.note.is_empty(), |d| {
                d.child(
                    div()
                        .text_size(px(12.))
                        .text_color(theme::text_muted())
                        .child(profile.note.clone()),
                )
            })
            .when(!profile.works, |d| {
                d.child(
                    div()
                        .flex()
                        .items_center()
                        .gap_2()
                        .p_3()
                        .rounded(px(theme::RADIUS_CONTROL))
                        .bg(theme::wash(theme::danger()))
                        .child(widgets::sign(widgets::Sign::Warn, theme::danger()))
                        .child(
                            div()
                                .text_size(px(13.))
                                .text_color(theme::text())
                                .child("these kernels do not run on this card"),
                        ),
                )
            })
            .child(
                div()
                    .flex()
                    .gap_2()
                    .child(
                        Button::new("run-profile")
                            .primary()
                            .compact()
                            .shadow(theme::hard_shadow())
                            .icon(Icon::new(IconName::Play))
                            .label("Run this profile")
                            .on_click(cx.listener(|this, _, _window, cx| {
                                this.start_server();
                                cx.notify();
                            })),
                    )
                    .child(
                        Button::new("make-default")
                            .secondary()
                            .compact()
                            .shadow(theme::hard_shadow())
                            .label("Make the default")
                            .on_click(cx.listener(|this, _, _window, cx| {
                                let name = this.profile().name.clone();
                                this.remember_profile(&name);
                                this.say(format!("{name} is now the serve profile"), true);
                                cx.notify();
                            })),
                    ),
            ),
    );

    div()
        .flex()
        .flex_col()
        .gap_3()
        .p_4()
        .w_full()
        // the page fills the window: the strip stays where it is, and the
        // list of profiles scrolls inside its own panel
        .h_full()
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
