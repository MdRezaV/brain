//! Hardware, server and OpenCode diagnostics.

use gpui::prelude::*;
use gpui::{AnyElement, Context, FontWeight, IntoElement, Styled, div, px};
use gpui_component::button::{Button, ButtonVariants};
use gpui_component::{Disableable, Icon};
use gpui_kit_assets::IconName;

use crate::app::Brain;
use crate::app::widgets;
use crate::theme;

pub fn render(app: &mut Brain, cx: &mut Context<Brain>) -> AnyElement {
    app.update_doctor();

    let checks = &app.doctor;
    let (passed, warned, failed) = counts(checks);

    let summary = div()
        .flex()
        .items_center()
        .flex_wrap()
        .gap_6()
        .child(widgets::figure("Passed", passed.to_string(), theme::ok()))
        .child(widgets::figure(
            "Warnings",
            warned.to_string(),
            if warned > 0 {
                theme::warn()
            } else {
                theme::text_dim()
            },
        ))
        .child(widgets::figure(
            "Failed",
            failed.to_string(),
            if failed > 0 {
                theme::danger()
            } else {
                theme::text_dim()
            },
        ));

    let body: AnyElement = if checks.is_empty() {
        widgets::empty(IconName::Stethoscope, "Checking system…")
    } else {
        div()
            .flex()
            .flex_col()
            .gap_1()
            .children(checks.iter().map(|check| {
                let (color, sign) = match check.state {
                    crate::sys::CheckState::Pass => (theme::ok(), widgets::Sign::Pass),
                    crate::sys::CheckState::Warn => (theme::warn(), widgets::Sign::Warn),
                    crate::sys::CheckState::Fail => (theme::danger(), widgets::Sign::Fail),
                };

                div()
                    .flex()
                    .items_start()
                    .gap_3()
                    .px_2()
                    .py(px(8.))
                    .rounded(px(theme::RADIUS_TAG))
                    .border_b_1()
                    .border_color(theme::border_soft())
                    .child(widgets::sign_badge(sign, color))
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
                                    .child(check.name.clone()),
                            )
                            .child(
                                div()
                                    .text_size(px(13.))
                                    .text_color(theme::text_dim())
                                    .child(check.detail.clone()),
                            )
                            .when(check.extra.is_some(), |d| {
                                d.child(
                                    div()
                                        .text_size(px(12.))
                                        .font_family(theme::MONO)
                                        .text_color(theme::text_muted())
                                        .child(check.extra.clone().unwrap_or_default()),
                                )
                            }),
                    )
                    .into_any_element()
            }))
            .into_any_element()
    };

    let panel = widgets::panel_with(
        "System checks",
        None,
        Some(
            Button::new("run-doctor")
                .secondary()
                .compact()
                .disabled(app.doctor_pending)
                .icon(Icon::new(IconName::RefreshCw))
                .label(if app.doctor_pending {
                    "Checking…"
                } else {
                    "Run again"
                })
                .on_click(cx.listener(|this, _, _window, cx| {
                    this.doctor_at = None;
                    this.update_doctor();
                    cx.notify();
                }))
                .into_any_element(),
        ),
        body,
    );

    div()
        .flex()
        .flex_col()
        .gap_3()
        .p_4()
        .w_full()
        // the page fills the window: the counts stay where they are, and the
        // checks scroll inside the panel; a short window scrolls the page
        .h_full()
        .min_h(px(520.))
        .child(summary)
        .child(div().flex_1().min_h_0().child(panel))
        .into_any_element()
}

/// How many checks went which way.
fn counts(checks: &[crate::sys::Check]) -> (usize, usize, usize) {
    let mut passed = 0;
    let mut warned = 0;
    let mut failed = 0;
    for check in checks {
        match check.state {
            crate::sys::CheckState::Pass => passed += 1,
            crate::sys::CheckState::Warn => warned += 1,
            crate::sys::CheckState::Fail => failed += 1,
        }
    }
    (passed, warned, failed)
}
