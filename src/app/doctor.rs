//! Hardware, driver, engine, server, and OpenCode diagnostics plus the built-in
//! Setup & Help guide.

use gpui::prelude::*;
use gpui::{AnyElement, Context, FontWeight, IntoElement, Styled, div, px};
use gpui_component::button::{Button, ButtonVariants};
use gpui_component::{Disableable, Icon};
use gpui_kit_assets::IconName;

use crate::app::Brain;
use crate::app::widgets;
use crate::help::{HelpCard, HelpTopic};
use crate::sys::{Check, CheckCategory, CheckState};
use crate::theme;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum View {
    #[default]
    Checks,
    Guide,
}

pub fn render(app: &mut Brain, cx: &mut Context<Brain>) -> AnyElement {
    app.update_doctor();

    let (passed, warned, failed) = counts(&app.doctor);
    let issues = warned + failed;
    let view = app.doctor_view;

    let mode_switch = div()
        .flex()
        .items_center()
        .gap_1()
        .child(widgets::chip(
            "doctor-mode-checks",
            "Checks",
            view == View::Checks,
            cx.listener(|this, _, _window, cx| {
                this.doctor_view = View::Checks;
                cx.notify();
            }),
        ))
        .child(widgets::chip(
            "doctor-mode-guide",
            "Setup & Help",
            view == View::Guide,
            cx.listener(|this, _, _window, cx| {
                this.doctor_view = View::Guide;
                cx.notify();
            }),
        ));

    let summary = div()
        .flex()
        .items_center()
        .justify_between()
        .flex_wrap()
        .gap_4()
        .child(
            div()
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
                )),
        )
        .child(mode_switch);

    let main_content: AnyElement = match view {
        View::Checks => render_checks(app, issues, cx),
        View::Guide => render_guide(app, cx),
    };

    div()
        .flex()
        .flex_col()
        .gap_3()
        .p_4()
        .w_full()
        .h_full()
        .min_h(px(520.))
        .child(summary)
        .child(div().flex_1().min_h_0().child(main_content))
        .into_any_element()
}

fn render_checks(app: &Brain, issues: usize, cx: &mut Context<Brain>) -> AnyElement {
    let checks = &app.doctor;
    let issues_only = app.doctor_issues_only;

    let body: AnyElement = if checks.is_empty() {
        widgets::empty(IconName::Stethoscope, "Checking system…")
    } else if issues_only && issues == 0 {
        widgets::empty(IconName::Check, "All checks passed")
    } else {
        let mut sections = Vec::new();
        let mut row_idx: usize = 0;

        for category in CheckCategory::ALL {
            let cat_checks: Vec<&Check> = checks
                .iter()
                .filter(|c| c.category == category)
                .filter(|c| !issues_only || c.state != CheckState::Pass)
                .collect();
            if cat_checks.is_empty() {
                continue;
            }
            let cat_total = checks.iter().filter(|c| c.category == category).count();
            let cat_ok = checks
                .iter()
                .filter(|c| c.category == category && c.state == CheckState::Pass)
                .count();

            let header = div()
                .flex()
                .items_center()
                .justify_between()
                .px_2()
                .pt_2()
                .pb_1()
                .border_b_1()
                .border_color(theme::border())
                .child(
                    div()
                        .text_size(px(11.))
                        .font_family(theme::MONO)
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(theme::text_muted())
                        .child(category.title()),
                )
                .child(
                    div()
                        .text_size(px(11.))
                        .font_family(theme::MONO)
                        .text_color(if cat_ok == cat_total {
                            theme::ok()
                        } else {
                            theme::text_muted()
                        })
                        .child(format!("{cat_ok}/{cat_total}")),
                );

            let mut rows = Vec::with_capacity(cat_checks.len());
            for check in cat_checks {
                let id_num = row_idx;
                row_idx += 1;
                rows.push(render_check_row(check, id_num, cx));
            }

            sections.push(
                div()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .child(header)
                    .children(rows)
                    .into_any_element(),
            );
        }

        div()
            .flex()
            .flex_col()
            .gap_3()
            .children(sections)
            .into_any_element()
    };

    let issues_label = if issues > 0 {
        format!("Issues ({issues})")
    } else {
        "Issues".to_string()
    };

    let actions = div()
        .flex()
        .items_center()
        .gap_2()
        .child(widgets::chip(
            "doctor-filter-all",
            "All",
            !issues_only,
            cx.listener(|this, _, _window, cx| {
                this.doctor_issues_only = false;
                cx.notify();
            }),
        ))
        .child(widgets::chip(
            "doctor-filter-issues",
            issues_label,
            issues_only,
            cx.listener(|this, _, _window, cx| {
                this.doctor_issues_only = true;
                cx.notify();
            }),
        ))
        .child(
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
                })),
        )
        .into_any_element();

    widgets::panel_with("System checks", None, Some(actions), body).into_any_element()
}

fn render_check_row(check: &Check, idx: usize, cx: &mut Context<Brain>) -> AnyElement {
    let (color, sign) = match check.state {
        CheckState::Pass => (theme::ok(), widgets::Sign::Pass),
        CheckState::Warn => (theme::warn(), widgets::Sign::Warn),
        CheckState::Fail => (theme::danger(), widgets::Sign::Fail),
    };

    let mut content = div()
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
        );

    if let Some(extra) = &check.extra {
        content = content.child(
            div()
                .text_size(px(12.))
                .font_family(theme::MONO)
                .text_color(theme::text_muted())
                .child(extra.clone()),
        );
    }

    if let Some(fix) = &check.fix {
        content = content.child(
            div()
                .mt(px(2.))
                .px_2()
                .py(px(4.))
                .border_l_2()
                .border_color(color)
                .bg(theme::bg())
                .text_size(px(12.))
                .text_color(theme::text())
                .child(format!("Fix: {fix}")),
        );
    }

    let mut row = div()
        .flex()
        .items_start()
        .gap_3()
        .px_2()
        .py(px(8.))
        .rounded(px(theme::RADIUS_TAG))
        .border_b_1()
        .border_color(theme::border_soft())
        .child(widgets::sign_badge(sign, color))
        .child(content);

    if let Some(topic) = check.help_topic {
        row = row.child(widgets::chip_tip(
            ("doctor-guide-link", idx),
            "Guide",
            false,
            format!("Open {} setup guide", topic.title()),
            cx.listener(move |this, _, _window, cx| {
                this.doctor_topic = topic;
                this.doctor_view = View::Guide;
                cx.notify();
            }),
        ));
    }

    row.into_any_element()
}

fn render_guide(app: &Brain, cx: &mut Context<Brain>) -> AnyElement {
    let topic = app.doctor_topic;
    let cards = crate::help::cards_for(topic);

    let topic_bar =
        div()
            .flex()
            .items_center()
            .flex_wrap()
            .gap_1()
            .children(HelpTopic::ALL.into_iter().map(|t| {
                widgets::chip(
                    ("help-topic", t as usize),
                    t.title(),
                    t == topic,
                    cx.listener(move |this, _, _window, cx| {
                        this.doctor_topic = t;
                        cx.notify();
                    }),
                )
            }));

    let body = div().flex().flex_col().gap_3().children(
        cards
            .iter()
            .enumerate()
            .map(|(i, card)| render_help_card(card, topic as usize * 32 + i, cx)),
    );

    let panel = widgets::panel_with(
        topic.title(),
        Some(format!("CLI: brain help {}", topic.slug())),
        None,
        body,
    );

    div()
        .flex()
        .flex_col()
        .gap_3()
        .h_full()
        .min_h_0()
        .child(topic_bar)
        .child(div().flex_1().min_h_0().child(panel))
        .into_any_element()
}

fn render_help_card(card: &HelpCard, id: usize, cx: &mut Context<Brain>) -> AnyElement {
    let mut box_el = div()
        .flex()
        .flex_col()
        .gap_2()
        .p_3()
        .bg(theme::surface_raised())
        .border_1()
        .border_color(theme::border())
        .child(
            div()
                .text_size(px(13.))
                .font_weight(FontWeight::MEDIUM)
                .text_color(theme::text())
                .child(card.title),
        )
        .child(
            div()
                .text_size(px(12.))
                .text_color(theme::text_dim())
                .child(card.body),
        );

    if let Some(code) = card.code {
        let snippet = code.to_string();
        let title = card.title;
        let code_lines = div()
            .flex_1()
            .min_w_0()
            .flex()
            .flex_col()
            .gap(px(2.))
            .children(code.lines().map(|line| {
                let is_comment = line.trim_start().starts_with('#');
                div()
                    .text_size(px(12.))
                    .font_family(theme::MONO)
                    .text_color(if is_comment {
                        theme::text_muted()
                    } else {
                        theme::text()
                    })
                    .child(if line.is_empty() { " " } else { line })
            }));

        box_el = box_el.child(
            div()
                .flex()
                .items_start()
                .justify_between()
                .gap_2()
                .p_2()
                .bg(theme::bg())
                .border_1()
                .border_color(theme::border_soft())
                .child(code_lines)
                .child(widgets::chip_tip(
                    ("help-copy", id),
                    "Copy",
                    false,
                    "Copy commands to clipboard",
                    cx.listener(move |this, _, _window, cx| {
                        cx.write_to_clipboard(gpui::ClipboardItem::new_string(snippet.clone()));
                        this.say(format!("Copied: {title}"), true);
                        cx.notify();
                    }),
                )),
        );
    }

    box_el.into_any_element()
}

/// How many checks went which way.
fn counts(checks: &[Check]) -> (usize, usize, usize) {
    let mut passed = 0;
    let mut warned = 0;
    let mut failed = 0;
    for check in checks {
        match check.state {
            CheckState::Pass => passed += 1,
            CheckState::Warn => warned += 1,
            CheckState::Fail => failed += 1,
        }
    }
    (passed, warned, failed)
}
