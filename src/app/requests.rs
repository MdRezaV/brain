//! Session totals and measured rates for completed requests.

use gpui::prelude::*;
use gpui::{AnyElement, Context, IntoElement, Styled, div, px};

use crate::app::Brain;
use crate::app::widgets;
use crate::app::widgets::Col;
use crate::theme;

pub fn render(app: &mut Brain, _cx: &mut Context<Brain>) -> AnyElement {
    let stats = app.stats.as_ref();
    let count = |n| stats.map_or_else(|| "—".into(), |_| widgets::count(n));
    let rate = |value: f64| widgets::optional_rate((value > 0.).then_some(value));
    let empty = crate::stats::Stats::default();
    let totals = stats.unwrap_or(&empty);
    let summary = div()
        .flex()
        .items_center()
        .justify_between()
        .flex_wrap()
        .gap_3()
        .child(widgets::figure(
            "Requests",
            count(totals.requests),
            theme::text(),
        ))
        .child(widgets::figure(
            "Input tokens",
            count(totals.prompt_tokens),
            theme::text(),
        ))
        .child(widgets::figure(
            "Output tokens",
            count(totals.completion_tokens),
            theme::text(),
        ))
        .child(widgets::figure(
            "Recent prefill",
            rate(totals.prefill_rate()),
            theme::prefill(),
        ))
        .child(widgets::figure(
            "Recent decode",
            rate(totals.decode_rate()),
            theme::decode(),
        ));

    // ---- the table --------------------------------------------------------

    let head =
        div()
            .flex()
            .items_center()
            .gap_2()
            .px_3()
            .py(px(8.))
            .flex_shrink_0()
            .bg(theme::surface_raised())
            .child(widgets::th(Col::Fixed(68.), "Time"))
            .child(widgets::th(Col::Right(64.), "Prompt"))
            .child(div().w(px(64.)).flex_shrink_0().flex().justify_end().child(
                widgets::hint_label(
                    "req-tip-cached",
                    "Cached",
                    "Prompt tokens served from KV / prefix cache",
                ),
            ))
            .child(widgets::th(Col::Right(64.), "Output"))
            .child(widgets::th(Col::RestRight, "Prefill"))
            .child(widgets::th(Col::RestRight, "Decode"))
            .child(div().w(px(72.)).flex_shrink_0().flex().justify_end().child(
                widgets::hint_label(
                    "req-tip-finish",
                    "Finish",
                    "Stop reason: stop/eos = complete, length = hit token limit",
                ),
            ));

    let rows: Vec<AnyElement> = match stats {
        Some(s) if !s.recent.is_empty() => s
            .recent
            .iter()
            .rev()
            .map(|r| {
                let finish = if r.finish.is_empty() {
                    "—".to_string()
                } else {
                    r.finish.clone()
                };
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .px_3()
                    .py(px(8.))
                    .border_b_1()
                    .border_color(theme::border_soft())
                    .hover(|style| style.bg(theme::surface_raised()))
                    .child(widgets::td(
                        Col::Fixed(68.),
                        crate::stats::clock(r.at),
                        theme::text_muted(),
                    ))
                    .child(widgets::td(
                        Col::Right(64.),
                        widgets::count(r.prompt_tokens),
                        theme::text_dim(),
                    ))
                    .child(widgets::td(
                        Col::Right(64.),
                        widgets::count(r.cached_tokens),
                        theme::text_muted(),
                    ))
                    .child(widgets::td(
                        Col::Right(64.),
                        widgets::count(r.completion_tokens),
                        theme::text_dim(),
                    ))
                    .child(widgets::td(
                        Col::RestRight,
                        rate(r.prefill_tok_s()),
                        theme::prefill(),
                    ))
                    .child(widgets::td(
                        Col::RestRight,
                        rate(r.decode_tok_s()),
                        theme::decode(),
                    ))
                    .child(widgets::td(
                        Col::Right(72.),
                        finish,
                        match r.finish.as_str() {
                            "stop" | "eos" | "end" => theme::ok(),
                            "length" => theme::warn(),
                            "" => theme::text_muted(),
                            _ => theme::text_dim(),
                        },
                    ))
                    .into_any_element()
            })
            .collect(),
        _ => vec![widgets::empty(
            gpui_kit_assets::IconName::Activity,
            if stats.is_none() {
                "Waiting for server stats"
            } else {
                "No completed requests"
            },
        )],
    };

    let rows_scroll = widgets::scroll_handle("request-rows");
    let table = widgets::panel(
        "Recent requests",
        None,
        div()
            .flex()
            .flex_col()
            .flex_1()
            .min_h_0()
            .rounded(px(theme::RADIUS_TAG))
            .overflow_hidden()
            .child(head)
            .child(
                div()
                    .id("request-rows")
                    .flex_1()
                    .min_h_0()
                    .track_scroll(&rows_scroll)
                    .on_scroll(widgets::isolate_scroll(&rows_scroll))
                    .overflow_y_scroll()
                    .child(div().flex().flex_col().children(rows)),
            ),
    );

    div()
        .flex()
        .flex_col()
        .gap_3()
        .p_4()
        .w_full()
        // the page fills the window: the numbers stay where they are, and the
        // table scrolls inside its own panel; a short window scrolls the page
        .h_full()
        .min_h(px(520.))
        .child(summary)
        .child(div().flex_1().min_h_0().child(table))
        .into_any_element()
}
