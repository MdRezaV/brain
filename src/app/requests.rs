//! The requests: the answers the server gave, and how fast it gave them.

use gpui::prelude::*;
use gpui::{AnyElement, Context, IntoElement, Styled, div, px};

use crate::app::Brain;
use crate::app::widgets;
use crate::app::widgets::Col;
use crate::theme;

pub fn render(app: &mut Brain, _cx: &mut Context<Brain>) -> AnyElement {
    let stats = app.stats.clone();

    let (requests, tok_in, tok_out, avg_decode, avg_prefill) = match &stats {
        Some(s) if !s.recent.is_empty() => (
            s.requests,
            s.prompt_tokens,
            s.completion_tokens,
            // the speed of the server, not the average of the answers: a
            // short answer carries the fixed cost of a request in it, so
            // the plain average of the rates says half of what the server
            // is really doing
            s.decode_rate(),
            s.prefill_rate(),
        ),
        _ => (0, 0, 0, 0.0, 0.0),
    };

    let summary = div()
        .flex()
        .items_center()
        .flex_wrap()
        .gap_6()
        .child(widgets::figure(
            "Requests",
            widgets::count(requests),
            theme::text(),
        ))
        .child(widgets::figure(
            "Tokens in",
            widgets::count(tok_in),
            theme::text(),
        ))
        .child(widgets::figure(
            "Tokens out",
            widgets::count(tok_out),
            theme::text(),
        ))
        .child(widgets::figure(
            "Decode",
            widgets::rate(avg_decode),
            theme::accent(),
        ))
        .child(widgets::figure(
            "Prefill",
            widgets::rate(avg_prefill),
            theme::text_dim(),
        ));

    let caption = div()
        .text_size(px(12.))
        .text_color(theme::text_muted())
        .child("the speed of the server over all the requests, not the speed of one answer");

    // ---- the table --------------------------------------------------------

    let head = div()
        .flex()
        .items_center()
        .gap_2()
        .px_3()
        .py(px(8.))
        .flex_shrink_0()
        .border_b_1()
        .border_color(theme::border())
        .child(widgets::th(Col::Fixed(72.), "Time"))
        .child(widgets::th(Col::Right(76.), "Prompt"))
        .child(widgets::th(Col::Right(76.), "Cached"))
        .child(widgets::th(Col::Right(76.), "Answer"))
        .child(widgets::th(Col::RestRight, "Prefill"))
        .child(widgets::th(Col::RestRight, "Decode"))
        .child(widgets::th(Col::Right(96.), "Finished"));

    let rows: Vec<AnyElement> = match &stats {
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
                        Col::Fixed(72.),
                        crate::stats::clock(r.at),
                        theme::text_muted(),
                    ))
                    .child(widgets::td(
                        Col::Right(76.),
                        widgets::count(r.prompt_tokens),
                        theme::text_dim(),
                    ))
                    .child(widgets::td(
                        Col::Right(76.),
                        widgets::count(r.cached_tokens),
                        theme::text_muted(),
                    ))
                    .child(widgets::td(
                        Col::Right(76.),
                        widgets::count(r.completion_tokens),
                        theme::text_dim(),
                    ))
                    .child(widgets::td(
                        Col::RestRight,
                        widgets::rate(r.prefill_tok_s()),
                        theme::text_muted(),
                    ))
                    .child(widgets::td(
                        Col::RestRight,
                        widgets::rate(r.decode_tok_s()),
                        // a very short answer carries the setup of the
                        // request in it, so its rate says more about the
                        // request than about the server
                        if r.completion_tokens < 32 {
                            theme::text_muted()
                        } else {
                            theme::text_dim()
                        },
                    ))
                    .child(widgets::td(
                        Col::Right(96.),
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
            "the server has not answered anything yet",
        )],
    };

    let table = widgets::panel(
        "The answers",
        Some("newest first".to_string()),
        div()
            .flex()
            .flex_col()
            .flex_1()
            .min_h_0()
            .rounded(px(theme::RADIUS_TAG))
            .overflow_hidden()
            .border_1()
            .border_color(theme::border_soft())
            .child(head)
            .child(
                div()
                    .id("request-rows")
                    .flex_1()
                    .min_h_0()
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
        // table scrolls inside its own panel
        .h_full()
        .child(
            div()
                .flex()
                .flex_col()
                .gap_2()
                .child(summary)
                .child(caption),
        )
        .child(div().flex_1().min_h_0().child(table))
        .into_any_element()
}
