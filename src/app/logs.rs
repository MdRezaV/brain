//! Search and follow the server log.

use gpui::prelude::*;
use gpui::{AnyElement, Context, FontWeight, Hsla, IntoElement, Styled, div, px};
use gpui_component::Icon;
use gpui_component::button::{Button, ButtonVariants};
use gpui_component::input::Input;
use gpui_kit_assets::IconName;

use crate::app::Brain;
use crate::app::widgets;
use crate::theme;

/// Which lines the page shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Level {
    All,
    Warnings,
    Errors,
}

impl Level {
    pub fn title(&self) -> &'static str {
        match self {
            Level::All => "All",
            Level::Warnings => "Warnings",
            Level::Errors => "Errors",
        }
    }
}

/// What a line says about itself.
fn is_llama_level(line: &str, level: &str) -> bool {
    let mut parts = line.split_whitespace();
    let Some(first) = parts.next() else {
        return false;
    };
    first.bytes().any(|b| b.is_ascii_digit()) && parts.next() == Some(level)
}

fn tone_of(line: &str) -> Hsla {
    let lower = line.to_lowercase();
    if lower.contains("error")
        || lower.contains("fatal")
        || lower.contains("panic")
        || is_llama_level(line, "E")
    {
        theme::danger()
    } else if lower.contains("warn") || is_llama_level(line, "W") {
        theme::warn()
    } else if lower.contains("prefill: ") || lower.contains("prompt processing,") {
        theme::prefill()
    } else if lower.contains("decode: ") || lower.contains("n_gen =") {
        theme::decode()
    } else if lower.contains("draft acceptance") {
        theme::ok()
    } else if lower.contains("debug") || lower.contains("trace") || is_llama_level(line, "D") {
        theme::text_muted()
    } else {
        theme::text_dim()
    }
}

pub fn render(app: &mut Brain, cx: &mut Context<Brain>) -> AnyElement {
    let filter_text = app.filter_input.read(cx).value().to_string();
    let needle = filter_text.to_lowercase();

    let lines: Vec<&String> = app
        .log_lines
        .iter()
        .filter(|line| {
            let lower = line.to_lowercase();
            let text_ok = needle.is_empty() || lower.contains(&needle);
            let level_ok = match app.log_level {
                Level::All => true,
                Level::Warnings => {
                    lower.contains("warn")
                        || lower.contains("error")
                        || lower.contains("fatal")
                        || lower.contains("panic")
                        || is_llama_level(line, "W")
                        || is_llama_level(line, "E")
                }
                Level::Errors => {
                    lower.contains("error")
                        || lower.contains("fatal")
                        || lower.contains("panic")
                        || is_llama_level(line, "E")
                }
            };
            text_ok && level_ok
        })
        .collect();

    // ---- the bar over the log --------------------------------------------

    let search = Input::new(&app.filter_input)
        .w_full()
        .h(px(32.))
        .bordered(true)
        .prefix(
            Icon::new(IconName::Search)
                .size(px(widgets::ICON))
                .text_color(theme::text_muted()),
        );

    let level_buttons = div().flex().items_center().gap_1().children(
        [Level::All, Level::Warnings, Level::Errors]
            .into_iter()
            .map(|level| {
                let picked = app.log_level == level;
                div()
                    .id(format!("log-level-{}", level.title()))
                    .px_2()
                    .h(px(28.))
                    .rounded(px(theme::RADIUS_CONTROL))
                    .flex()
                    .items_center()
                    .cursor_pointer()
                    .bg(if picked {
                        theme::surface_active()
                    } else {
                        gpui::transparent_black()
                    })
                    .hover(|style| style.bg(theme::surface_raised()))
                    .on_click(cx.listener(move |this, _, _window, cx| {
                        this.log_level = level;
                        cx.notify();
                    }))
                    .child(
                        div()
                            .text_size(px(12.))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(if picked {
                                theme::accent()
                            } else {
                                theme::text_dim()
                            })
                            .child(level.title()),
                    )
            }),
    );

    let bar = div()
        .flex()
        .items_center()
        .gap_2()
        .px_2()
        .py(px(8.))
        .flex_shrink_0()
        .border_b_1()
        .border_color(theme::border_soft())
        .child(div().flex_1().min_w_0().max_w(px(280.)).child(search))
        .child(level_buttons)
        .child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .ml_auto()
                .child(
                    div()
                        .text_size(px(12.))
                        .text_color(theme::text_muted())
                        .child("Follow"),
                )
                .child(widgets::pixel_switch(
                    "follow",
                    app.log_follow,
                    cx.listener(|this, _event, _window, cx| {
                        this.log_follow = !this.log_follow;
                        cx.notify();
                    }),
                ))
                .child(
                    div()
                        .text_size(px(12.))
                        .font_family(theme::MONO)
                        .text_color(theme::text_muted())
                        .child(format!("{} lines", widgets::count(lines.len() as u64))),
                )
                .child(
                    Button::new("clear-log")
                        .ghost()
                        .compact()
                        .label("Clear view")
                        .tooltip("Hide current lines without changing the log file")
                        .on_click(cx.listener(|this, _, _window, cx| {
                            this.log_lines.clear();
                            cx.notify();
                        })),
                ),
        );

    // ---- the lines --------------------------------------------------------

    if app.log_follow && !lines.is_empty() {
        app.log_scroll.scroll_to_bottom();
    }
    let body = if lines.is_empty() {
        vec![widgets::empty(
            IconName::ScrollText,
            if app.log_lines.is_empty() {
                "No log entries"
            } else {
                "No matching lines"
            },
        )]
    } else {
        lines
            .into_iter()
            .map(|line| {
                let tone = tone_of(line);
                div()
                    .flex()
                    .items_start()
                    .flex_shrink_0()
                    .gap_2()
                    .px_2()
                    .py(px(2.))
                    .rounded(px(theme::RADIUS_TAG))
                    .hover(|style| style.bg(theme::surface_raised()))
                    .child(div().size(px(4.)).mt(px(6.)).flex_shrink_0().bg(tone))
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .text_size(px(12.))
                            .font_family(theme::MONO)
                            .text_color(tone)
                            .child(line.clone()),
                    )
                    .into_any_element()
            })
            .collect()
    };

    let log_path = std::path::Path::new(&app.config.log_file);
    let log_name = log_path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| app.config.log_file.clone());
    let log_folder = log_path
        .parent()
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_default();

    let panel = widgets::panel(
        log_name,
        Some(log_folder),
        div()
            .flex()
            .flex_col()
            .flex_1()
            .min_h_0()
            .rounded(px(theme::RADIUS_TAG))
            .overflow_hidden()
            .bg(theme::bg())
            .child(bar)
            .child(
                div()
                    .id("log-body")
                    .flex_1()
                    .min_h_0()
                    .flex()
                    .flex_col()
                    .p_1()
                    .track_scroll(&app.log_scroll)
                    .on_scroll(widgets::isolate_scroll(&app.log_scroll))
                    .overflow_y_scroll()
                    .children(body),
            ),
    );

    div()
        .flex()
        .flex_col()
        .gap_3()
        .p_4()
        .w_full()
        // the page fills the window: the toolbar stays where it is, and the
        // lines scroll inside the panel; a short window scrolls the page
        .h_full()
        .min_h(px(480.))
        .child(div().flex_1().min_h_0().child(panel))
        .into_any_element()
}
