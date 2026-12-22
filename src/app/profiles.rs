//! Live throughput and launch profiles.

use gpui::prelude::*;
use gpui::{AnyElement, Context, IntoElement, Styled, div, px};
use gpui_component::button::{Button, ButtonVariants};
use gpui_component::{Disableable, Icon};
use gpui_kit_assets::IconName;

use crate::app::{Brain, ctx_text, widgets};
use crate::theme;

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
    let speed = |v: f64, color| {
        div()
            .w(px(52.))
            .text_right()
            .text_size(px(12.))
            .text_color(color)
            .child(if v > 0. {
                format!("{v:.1}")
            } else {
                "—".into()
            })
    };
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
                    .child(p.name.clone()),
            )
            .child(
                div()
                    .w(px(52.))
                    .text_right()
                    .text_size(px(12.))
                    .text_color(theme::text_muted())
                    .child(ctx_text(p.ctx as u64)),
            )
            .child(speed(p.prefill_tok_s, theme::prefill()))
            .child(speed(p.decode_tok_s, theme::decode()))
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
        .w(px(324.))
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
                .child(sort_button("sort-decode", "Decode", Order::Decode, cx)),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Profile;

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
