//! Shared controls, pixel art and charts.

use gpui::prelude::*;
use gpui::{
    AnyElement, App, Bounds, ClickEvent, ElementId, FontWeight, Hsla, IntoElement, Point,
    ScrollEvent, ScrollHandle, SharedString, Styled, Window, canvas, div, fill, point, px, size,
};
use gpui_component::Icon;
use gpui_component::tooltip::Tooltip;
use gpui_kit_assets::IconName;
use std::cell::RefCell;
use std::collections::HashMap;

use crate::theme;

thread_local! {
    /// One scroll handle per named scroll area, kept across renders so the
    /// position survives redraws and nested panels can be isolated.
    static SCROLL_HANDLES: RefCell<HashMap<String, ScrollHandle>> =
        RefCell::new(HashMap::new());
}

/// The persistent scroll handle for a named scroll area.
pub fn scroll_handle(key: &str) -> ScrollHandle {
    SCROLL_HANDLES.with(|handles| {
        handles
            .borrow_mut()
            .entry(key.to_string())
            .or_insert_with(ScrollHandle::new)
            .clone()
    })
}

/// True when a scroll container with `max` scroll extent scrolls along the
/// axis a wheel delta moves.
///
/// A container that has a scrollbar in that direction owns the wheel event
/// outright: the page or panel behind it must not move, even when the inner
/// container is already at its top or bottom edge. A container whose content
/// fits (max 0) has no scrollbar and lets the event through to the outer one.
pub fn scroll_consumes(max: Point<gpui::Pixels>, delta: Point<gpui::Pixels>) -> bool {
    let eps = px(0.5);
    (delta.y != px(0.) && max.y > eps) || (delta.x != px(0.) && max.x > eps)
}

/// A scroll listener for an inner scroll area: it stops the wheel event from
/// bubbling to the page or panel behind it whenever the inner area has a
/// scrollbar in that direction, so nested scroll areas never move together.
pub fn isolate_scroll(
    handle: &ScrollHandle,
) -> impl Fn(&ScrollEvent, &mut Window, &mut App) + 'static {
    let handle = handle.clone();
    move |event, window, cx| {
        let delta = event.delta.pixel_delta(window.line_height());
        if scroll_consumes(handle.max_offset(), delta) {
            cx.stop_propagation();
        }
    }
}

/// The size every interface icon is drawn at.
pub const ICON: f32 = 16.;

/// A panel with a title bar and a body.
pub fn panel(
    title: impl Into<SharedString>,
    subtitle: Option<String>,
    body: impl IntoElement,
) -> impl IntoElement {
    panel_with(title, subtitle, None, body)
}

/// A panel with a title bar, a body, and something to do in the title bar.
pub fn panel_with(
    title: impl Into<SharedString>,
    subtitle: Option<String>,
    action: Option<AnyElement>,
    body: impl IntoElement,
) -> impl IntoElement {
    let title = title.into();
    // the name of the body, so that the scroll of it survives a redraw
    let body_id = format!("panel-body-{}", title);
    let body_scroll = scroll_handle(&body_id);
    div()
        .flex()
        .flex_col()
        .w_full()
        .h_full()
        .overflow_hidden()
        .rounded(px(theme::RADIUS_PANEL))
        .bg(theme::surface())
        .border_1()
        .border_color(theme::border())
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
                .child(
                    div()
                        .text_size(px(14.))
                        .truncate()
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(theme::text())
                        .child(title),
                )
                .when(subtitle.is_some(), |d| {
                    d.child(
                        div()
                            .text_size(px(12.))
                            .truncate()
                            .text_color(theme::text_muted())
                            .child(subtitle.clone().unwrap_or_default()),
                    )
                })
                .when(action.is_some(), |d| {
                    d.child(div().flex_1().min_w_0()).child(action.unwrap())
                }),
        )
        .child(
            div()
                // the body scrolls on its own: the title bar of the panel
                // stays where it is, and only the writing below it moves;
                // its wheel events do not chain to the page while it scrolls
                .id(body_id)
                .p_3()
                .flex()
                .flex_col()
                .flex_1()
                .min_h_0()
                .track_scroll(&body_scroll)
                .on_scroll(isolate_scroll(&body_scroll))
                .overflow_y_scroll()
                .child(body),
        )
}

/// Metric label and value.
pub fn figure(
    label: impl Into<SharedString>,
    value: impl Into<SharedString>,
    color: Hsla,
) -> impl IntoElement {
    div()
        .flex()
        .flex_col()
        .gap(px(4.))
        .flex_shrink_0()
        .child(
            div()
                .text_size(px(12.))
                .text_color(theme::text_muted())
                .child(label.into()),
        )
        .child(
            div()
                .text_size(px(16.))
                .font_family(theme::MONO)
                .font_weight(FontWeight::MEDIUM)
                .text_color(color)
                .child(value.into()),
        )
}

/// A label on the left and a value on the right.
pub fn kv(label: impl Into<SharedString>, value: impl Into<SharedString>) -> impl IntoElement {
    div()
        .flex()
        .items_center()
        .justify_between()
        .gap_4()
        .py(px(4.))
        .border_b_1()
        .border_color(theme::border_soft())
        .child(
            div()
                .text_size(px(12.))
                .text_color(theme::text_dim())
                .child(label.into()),
        )
        .child(
            div()
                .text_size(px(13.))
                .font_family(theme::MONO)
                .text_color(theme::text())
                .text_right()
                .truncate()
                .child(value.into()),
        )
}

/// Square selectable chip control matching the pixel visual language.
pub fn chip(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    active: bool,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> impl IntoElement {
    div()
        .id(id)
        .px_2()
        .py(px(3.))
        .border_1()
        .border_color(if active {
            theme::accent()
        } else {
            theme::border()
        })
        .bg(if active {
            theme::accent().alpha(0.18)
        } else {
            theme::surface_raised()
        })
        .text_size(px(11.))
        .font_family(theme::MONO)
        .text_color(if active {
            theme::accent()
        } else {
            theme::text_dim()
        })
        .cursor_pointer()
        .hover(|d| d.border_color(theme::text_dim()).text_color(theme::text()))
        .on_click(on_click)
        .child(label.into())
}

/// Selectable chip with a hover tooltip for non-obvious technical options.
pub fn chip_tip(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    active: bool,
    tip: impl Into<SharedString>,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> impl IntoElement {
    let tip = tip.into();
    div()
        .id(id)
        .px_2()
        .py(px(3.))
        .border_1()
        .border_color(if active {
            theme::accent()
        } else {
            theme::border()
        })
        .bg(if active {
            theme::accent().alpha(0.18)
        } else {
            theme::surface_raised()
        })
        .text_size(px(11.))
        .font_family(theme::MONO)
        .text_color(if active {
            theme::accent()
        } else {
            theme::text_dim()
        })
        .cursor_pointer()
        .hover(|d| d.border_color(theme::text_dim()).text_color(theme::text()))
        .tooltip(move |window, cx| Tooltip::new(tip.clone()).build(window, cx))
        .on_click(on_click)
        .child(label.into())
}

/// Subtle interactive label that explains a technical term on hover.
pub fn hint_label(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    tip: impl Into<SharedString>,
) -> impl IntoElement {
    let tip = tip.into();
    div()
        .id(id)
        .flex_shrink_0()
        .border_b_1()
        .border_color(theme::border())
        .text_size(px(12.))
        .text_color(theme::text_dim())
        .hover(|d| d.text_color(theme::text()).border_color(theme::text_dim()))
        .tooltip(move |window, cx| Tooltip::new(tip.clone()).build(window, cx))
        .child(label.into())
}

/// Secondary text.
pub fn tag(text: impl Into<SharedString>) -> impl IntoElement {
    div()
        .text_size(px(12.))
        .font_family(theme::MONO)
        .text_color(theme::text_muted())
        .child(text.into())
}

/// Square status indicator.
pub fn lamp(color: Hsla) -> impl IntoElement {
    div().size(px(6.)).bg(color).flex_shrink_0()
}

/// A little picture of a model, a profile or an adapter.
pub fn badge(icon: IconName, color: Hsla) -> impl IntoElement {
    div()
        .flex()
        .items_center()
        .justify_center()
        .size(px(24.))
        .rounded(px(theme::RADIUS_CONTROL))
        .bg(theme::surface_raised())
        .child(Icon::new(icon).size(px(ICON)).text_color(color))
}

// ---- the pixel pictures ---------------------------------------------------

/// The mark of the app: the brain-circuit glyph, on a grid of sixteen squares.
///
/// It is the same drawing as the icon on the desktop, so the window and the
/// menu carry the same mark.
pub const MARK: &[(u8, u8)] = &[
    (4, 1),
    (5, 1),
    (6, 1),
    (7, 1),
    (8, 1),
    (12, 1),
    (3, 2),
    (8, 2),
    (9, 2),
    (10, 2),
    (11, 2),
    (12, 2),
    (2, 3),
    (8, 3),
    (1, 4),
    (5, 4),
    (6, 4),
    (8, 4),
    (1, 5),
    (4, 5),
    (8, 5),
    (1, 6),
    (4, 6),
    (8, 6),
    (9, 6),
    (10, 6),
    (11, 6),
    (12, 6),
    (13, 6),
    (1, 7),
    (4, 7),
    (8, 7),
    (1, 8),
    (5, 8),
    (6, 8),
    (8, 8),
    (2, 9),
    (5, 9),
    (6, 9),
    (8, 9),
    (3, 10),
    (5, 10),
    (9, 10),
    (10, 10),
    (11, 10),
    (12, 10),
    (4, 11),
    (5, 11),
    (6, 11),
    (7, 11),
    (8, 11),
    (12, 11),
    (8, 12),
];

/// The tick of a passing check.
const TICK: &[(u8, u8)] = &[(1, 5), (2, 6), (3, 6), (4, 5), (5, 4), (6, 3), (7, 2)];

/// The bar and the dot of a warning.
const BANG: &[(u8, u8)] = &[(3, 1), (3, 2), (3, 3), (3, 4), (3, 6)];

/// The cross of a failure.
const CROSS: &[(u8, u8)] = &[
    (1, 1),
    (2, 2),
    (3, 3),
    (4, 4),
    (5, 5),
    (6, 6),
    (6, 1),
    (5, 2),
    (4, 3),
    (3, 4),
    (2, 5),
    (1, 6),
];

/// The sign a check wears.
#[derive(Clone, Copy)]
pub enum Sign {
    /// It passed.
    Pass,
    /// It works, but look at it.
    Warn,
    /// It does not work.
    Fail,
}

/// Ten logical pixels per side, drawn at 2x in the navigation rail.
pub fn nav_icon(tab: super::Tab, color: Hsla) -> impl IntoElement {
    use super::Tab;
    let rows: [u16; 10] = match tab {
        Tab::Profiles => [
            0b0011000000,
            0b1111111111,
            0b0011000000,
            0b0000001100,
            0b1111111111,
            0b0000001100,
            0b0001100000,
            0b1111111111,
            0b0001100000,
            0,
        ],
        Tab::Tune => [
            0b0000110000,
            0b0000110000,
            0b0001111000,
            0b0011111100,
            0b1111001111,
            0b1111001111,
            0b0011111100,
            0b0001111000,
            0b0000110000,
            0b0000110000,
        ],
        Tab::Models => [
            0b0010110100,
            0b0111111110,
            0b1100000011,
            0b0101111010,
            0b1101001011,
            0b1101001011,
            0b0101111010,
            0b1100000011,
            0b0111111110,
            0b0010110100,
        ],
        Tab::Power => [
            0b0000111100,
            0b0001111000,
            0b0011110000,
            0b0111111110,
            0b0111111100,
            0b0000111000,
            0b0001110000,
            0b0011100000,
            0b0110000000,
            0b0100000000,
        ],
        Tab::Requests => [
            0,
            0b0001000000,
            0b0001100000,
            0b0010100100,
            0b0010100110,
            0b1110111011,
            0b0000011000,
            0b0000010000,
            0b0000010000,
            0,
        ],
        Tab::Logs => [
            0b1111111111,
            0b1000000001,
            0b1010000001,
            0b1001000001,
            0b1000100001,
            0b1001000001,
            0b1010011101,
            0b1000000001,
            0b1111111111,
            0,
        ],
        Tab::Doctor => [
            0b0001111000,
            0b0110000110,
            0b0100000010,
            0b1000110001,
            0b1001111001,
            0b1001111001,
            0b1000110001,
            0b0100000010,
            0b0110000110,
            0b0001111000,
        ],
        Tab::Settings => [
            0b0000110000,
            0b0110110110,
            0b0111111110,
            0b0011001100,
            0b1110000111,
            0b1110000111,
            0b0011001100,
            0b0111111110,
            0b0110110110,
            0b0000110000,
        ],
    };
    canvas(
        |_, _, _| (),
        move |bounds, _, window, _| {
            for (y, row) in rows.iter().enumerate() {
                for x in 0..10 {
                    if row & (1 << (9 - x)) != 0 {
                        let origin = bounds.origin + point(px(x as f32 * 2.), px(y as f32 * 2.));
                        window.paint_quad(fill(Bounds::new(origin, size(px(2.), px(2.))), color));
                    }
                }
            }
        },
    )
    .size(px(20.))
}

/// Render a grid of whole pixel cells without path antialiasing.
fn pixels(cells: &'static [(u8, u8)], n: u8, width: f32, color: Hsla) -> impl IntoElement {
    let unit = px(width / n as f32);
    canvas(
        |_, _, _| (),
        move |bounds, _, window, _| {
            for &(x, y) in cells {
                let origin = bounds.origin + point(unit * x as f32, unit * y as f32);
                window.paint_quad(fill(Bounds::new(origin, size(unit, unit)), color));
            }
        },
    )
    .size(px(width))
}

/// The mark of the app, drawn at the size it is wanted.
pub fn mark(size: f32, color: Hsla) -> impl IntoElement {
    pixels(MARK, 16, size, color)
}

/// The sign of a check, drawn in pixels.
pub fn sign(sign: Sign, color: Hsla) -> impl IntoElement {
    let cells = match sign {
        Sign::Pass => TICK,
        Sign::Warn => BANG,
        Sign::Fail => CROSS,
    };
    pixels(cells, 8, 16., color)
}

/// A badge that holds a sign instead of a rounded icon.
pub fn sign_badge(which: Sign, color: Hsla) -> impl IntoElement {
    div()
        .flex()
        .items_center()
        .justify_center()
        .size(px(24.))
        .rounded(px(theme::RADIUS_CONTROL))
        .bg(theme::surface_raised())
        .child(sign(which, color))
}

/// Square switch with a fixed two-pixel inset.
pub fn pixel_switch(
    id: impl Into<ElementId>,
    checked: bool,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> impl IntoElement {
    // the track, the knob, and the two places the knob rests
    const TRACK_W: f32 = 32.;
    const TRACK_H: f32 = 16.;
    const KNOB: f32 = 12.;
    const LEFT: f32 = 2.;
    const RIGHT: f32 = 18.;

    let knob = div().absolute().top(px(2.)).size(px(KNOB)).bg(if checked {
        theme::ink()
    } else {
        theme::text_dim()
    });

    let knob = knob.left(px(if checked { RIGHT } else { LEFT }));

    div()
        .id(id)
        .relative()
        .w(px(TRACK_W))
        .h(px(TRACK_H))
        .flex_shrink_0()
        .border_1()
        .border_color(if checked {
            theme::accent()
        } else {
            theme::border()
        })
        .bg(if checked {
            theme::accent()
        } else {
            theme::surface_raised()
        })
        .cursor_pointer()
        .hover(|d| d.border_color(theme::text_dim()))
        .on_click(on_click)
        .child(knob)
}

/// Empty state.
pub fn empty(icon: IconName, text: impl Into<SharedString>) -> AnyElement {
    div()
        .flex()
        .flex_col()
        .items_center()
        .justify_center()
        .gap_3()
        .py(px(12.))
        .w_full()
        .child(
            Icon::new(icon)
                .size(px(ICON))
                .text_color(theme::text_muted()),
        )
        .child(
            div()
                .text_size(px(12.))
                .text_color(theme::text_muted())
                .child(text.into()),
        )
        .into_any_element()
}

/// The width of a column, or the space it takes when it is left over.
#[derive(Clone, Copy)]
pub enum Col {
    /// A column of a fixed width; the writing sits at its left edge.
    Fixed(f32),
    /// A column of a fixed width; the writing sits at its right edge.
    Right(f32),
    /// A column that takes what is left; the writing sits at its right edge.
    RestRight,
}

/// A cell of a table head.
pub fn th(width: Col, text: impl Into<SharedString>) -> AnyElement {
    let cell = div()
        .truncate()
        .text_size(px(12.))
        .font_weight(FontWeight::MEDIUM)
        .text_color(theme::text_muted())
        .child(text.into());
    match width {
        Col::Fixed(w) => cell.w(px(w)).flex_shrink_0().into_any_element(),
        Col::Right(w) => cell
            .w(px(w))
            .flex_shrink_0()
            .text_right()
            .into_any_element(),
        Col::RestRight => cell.flex_1().min_w_0().text_right().into_any_element(),
    }
}

/// A cell of a table, in the machine font so the columns line up.
pub fn td(width: Col, text: impl Into<SharedString>, color: Hsla) -> AnyElement {
    let cell = div()
        .truncate()
        .font_family(theme::MONO)
        .text_size(px(12.))
        .text_color(color)
        .child(text.into());
    match width {
        Col::Fixed(w) => cell.w(px(w)).flex_shrink_0().into_any_element(),
        Col::Right(w) => cell
            .w(px(w))
            .flex_shrink_0()
            .text_right()
            .into_any_element(),
        Col::RestRight => cell.flex_1().min_w_0().text_right().into_any_element(),
    }
}

// ---- the numbers ---------------------------------------------------------

/// A count of tokens, with the thousands marked out.
pub fn count(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// A speed, in the same shape everywhere it is written.
pub fn rate(tok_s: f64) -> String {
    format!("{tok_s:.1} tok/s")
}

pub fn optional_rate(value: Option<f64>) -> String {
    value.map_or_else(|| "—".into(), rate)
}

/// A fixed 60-second grid. Each column represents one second. The two
/// phases have separate scales because prefill can be much faster.
pub fn live_rate(
    label: &'static str,
    current: Option<f64>,
    values: [f32; super::live::SECONDS],
    color: Hsla,
) -> impl IntoElement {
    let peak = values.iter().copied().fold(0.0f32, f32::max);
    let value = current.map_or_else(|| "—".into(), |n| format!("{n:.1}"));
    let chart = canvas(
        |_, _, _| (),
        move |bounds, _, window, _| {
            let width = f32::from(bounds.size.width);
            let height = f32::from(bounds.size.height);
            let mut rect = |x: f32, y: f32, w: f32, h: f32, tint| {
                let origin = bounds.origin + point(px(x), px(y));
                window.paint_quad(fill(Bounds::new(origin, size(px(w), px(h))), tint));
            };
            for i in 0..=4 {
                rect(
                    ((width - 1.) * i as f32 / 4.).round(),
                    0.,
                    1.,
                    height,
                    theme::border_soft(),
                );
            }
            for i in 0..=2 {
                rect(
                    0.,
                    ((height - 1.) * i as f32 / 2.).round(),
                    width,
                    1.,
                    theme::border(),
                );
            }
            let step = width / values.len() as f32;
            for (i, &v) in values.iter().enumerate() {
                if v <= 0. {
                    continue;
                }
                let x = (step * i as f32).round();
                let w = ((step * (i + 1) as f32).round() - x - 1.).max(1.);
                let h = ((height - 4.) * v / peak / 2.).round().max(1.) * 2.;
                rect(x, height - h, w, h, color.alpha(0.4));
                rect(x, height - h, w, 2., color);
            }
        },
    )
    .w_full()
    .h(px(36.));

    div()
        .flex()
        .flex_1()
        .min_w_0()
        .items_center()
        .gap_3()
        .child(
            div()
                .flex()
                .flex_col()
                .gap_1()
                .w(px(108.))
                .flex_shrink_0()
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap_2()
                        .child(lamp(color))
                        .child(
                            div()
                                .text_size(px(13.))
                                .text_color(theme::text_dim())
                                .child(label),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap_1()
                        .child(
                            div()
                                .text_size(px(24.))
                                .text_color(if current.is_some() {
                                    color
                                } else {
                                    theme::text_muted()
                                })
                                .child(value),
                        )
                        .child(div().mt(px(8.)).child(tag("tok/s"))),
                ),
        )
        .child(
            div()
                .flex()
                .flex_col()
                .flex_1()
                .min_w_0()
                .gap_1()
                .child(chart)
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child(tag(if peak > 0. {
                            format!("Peak {peak:.1}")
                        } else {
                            "Peak —".into()
                        }))
                        .child(tag("60 s")),
                ),
        )
}

/// One piece of the card's memory.
#[derive(Clone)]
pub struct Part {
    pub name: &'static str,
    pub mib: u64,
    pub color: Hsla,
}

/// The card's memory, as a bar of what is in it.
///
/// The model is the piece that matters, so it is the accent. The rest are
/// steps of the ramp, and the room that is left is the bar showing through.
pub fn meter(total: u64, parts: Vec<Part>) -> impl IntoElement {
    let bar = div()
        .flex()
        .w_full()
        .h(px(12.))
        .rounded(px(theme::RADIUS_TAG))
        .overflow_hidden()
        .bg(theme::border_soft())
        .children(parts.clone().into_iter().map(|part| {
            div()
                .h_full()
                .flex_grow(part.mib as f32)
                .flex_shrink_0()
                .bg(part.color)
        }));

    let legend = div()
        .flex()
        .items_center()
        .gap_4()
        .flex_wrap()
        .child(
            div()
                .text_size(px(12.))
                .font_family(theme::MONO)
                .text_color(theme::text_muted())
                .child(format!("{} MiB total", count(total))),
        )
        .children(
            parts
                .into_iter()
                // a piece that is not there is not worth a line of legend
                .filter(|part| part.mib > 0)
                .map(|part| {
                    div()
                        .flex()
                        .items_center()
                        .gap_2()
                        .child(div().size(px(8.)).flex_shrink_0().bg(part.color))
                        .child(
                            div()
                                .text_size(px(12.))
                                .font_family(theme::MONO)
                                .text_color(theme::text_muted())
                                .child(part.name.to_string()),
                        )
                        .child(
                            div()
                                .text_size(px(12.))
                                .font_family(theme::MONO)
                                .text_color(theme::text_dim())
                                .child(format!("{} MiB", count(part.mib))),
                        )
                }),
        );

    div().flex().flex_col().gap_3().child(bar).child(legend)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::point;

    #[test]
    fn scroll_consumes_whenever_the_container_has_a_scrollbar_on_that_axis() {
        let max = point(px(0.), px(400.));
        let down = point(px(0.), px(-30.));
        let up = point(px(0.), px(30.));

        // a vertical scrollbar owns the wheel in both directions, also at edges
        assert!(scroll_consumes(max, down));
        assert!(scroll_consumes(max, up));
        // a horizontal-only delta is not this container's business
        assert!(!scroll_consumes(max, point(px(30.), px(0.))));
        // no overflow: never consumes the wheel, so the page scrolls
        let none = point(px(0.), px(0.));
        assert!(!scroll_consumes(none, down));
        assert!(!scroll_consumes(none, up));
        // no delta leaves the container alone
        assert!(!scroll_consumes(max, point(px(0.), px(0.))));
    }
}
