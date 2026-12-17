//! The pieces the pages are built from.
//!
//! Every page is put together from these, so the panels, the numbers and the
//! little marks look the same wherever they show up. Everything here is small:
//! the window is a toolkit, not a wall of cards.

use gpui::AnimationExt;
use gpui::prelude::*;
use gpui::{
    AnyElement, App, ClickEvent, ElementId, FontWeight, Hsla, IntoElement, PathBuilder, Pixels,
    Point, SharedString, SpringAnimation, SpringConfig, Styled, Window, canvas, div, px,
};
use gpui_component::Icon;
use gpui_kit_assets::IconName;

use crate::theme;

/// The size every interface icon is drawn at.
pub const ICON: f32 = 14.;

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
        .shadow(theme::hard_shadow())
        .child(
            div()
                .flex()
                .items_center()
                .gap_2()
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
                // stays where it is, and only the writing below it moves
                .id(body_id)
                .p_4()
                .flex()
                .flex_col()
                .flex_1()
                .min_h_0()
                .overflow_y_scroll()
                .child(body),
        )
}

/// A number with the label under it. Small enough to sit in a row.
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
                .text_size(px(15.))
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
        .py(px(3.))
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

/// A quiet piece of meta text. It is not a pill: it is a line of small
/// writing that says what the thing is.
pub fn tag(text: impl Into<SharedString>) -> impl IntoElement {
    div()
        .text_size(px(12.))
        .font_family(theme::MONO)
        .text_color(theme::text_muted())
        .child(text.into())
}

/// The lamp: the one mark that says something is running.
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

/// A picture made of squares.
///
/// The cells are the filled squares of the grid and the grid is `n` squares
/// wide. The picture is `size` pixels across, so every square is a whole
/// number of pixels and the edges stay sharp.
pub fn pixels(cells: &[(u8, u8)], n: u8, size: f32, color: Hsla) -> impl IntoElement {
    let cells = cells.to_vec();
    let unit = size / n as f32;
    canvas(
        move |_bounds, _window, _cx| (cells.clone(), unit),
        move |bounds, (cells, unit), window, _cx| {
            let unit = px(unit);
            for (x, y) in cells {
                let x0 = bounds.origin.x + x as f32 * unit;
                let y0 = bounds.origin.y + y as f32 * unit;
                let mut square = PathBuilder::fill();
                square.add_polygon(
                    &[
                        Point::new(x0, y0),
                        Point::new(x0 + unit, y0),
                        Point::new(x0 + unit, y0 + unit),
                        Point::new(x0, y0 + unit),
                    ],
                    true,
                );
                if let Ok(p) = square.build() {
                    window.paint_path(p, color);
                }
            }
        },
    )
    .size(px(size))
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

/// A switch that sweeps: a track with a square knob that slides across it.
///
/// The kit's switch is a rounded track with a round thumb, and with square
/// corners that is a smudge. This one is drawn in pixels, and the knob
/// travels from one end of the track to the other when it is turned on.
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

    // the knob sweeps: the spring keeps its speed when the switch is turned
    // back before it has finished travelling. A switch that has just been
    // drawn starts where it belongs, so only a turn is a sweep.
    let knob = knob.with_spring(
        "knob",
        SpringAnimation::new(SpringConfig::new(300., 30., 1.)).to(px(if checked {
            RIGHT
        } else {
            LEFT
        })),
        |el, x| el.left(x),
    );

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

/// An empty state: a line that says there is nothing here yet.
pub fn empty(icon: IconName, text: impl Into<SharedString>) -> AnyElement {
    div()
        .flex()
        .flex_col()
        .items_center()
        .justify_center()
        .gap_3()
        .py(px(24.))
        .w_full()
        .child(
            Icon::new(icon)
                .size(px(18.))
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

// ---- the two drawn things -----------------------------------------------

/// The trace of the live speed: the one chart of the window.
///
/// It sits on a muted grid, the area under it is a quiet wash of the accent
/// and the line itself is the accent. Nothing else in the window is drawn.
pub fn trace(values: Vec<f32>, color: Hsla, height: f32) -> impl IntoElement {
    let draw = values.clone();
    canvas(
        move |bounds, _window, _cx| {
            let max = draw.iter().copied().fold(0.0f32, f32::max);
            let span = if max > 0.0 { max * 1.2 } else { 1.0 };
            let step = bounds.size.width / (draw.len().saturating_sub(1) as f32).max(1.0);
            let points: Vec<Point<Pixels>> = draw
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    let x = bounds.origin.x + step * i as f32;
                    let t = (v / span).clamp(0.0, 1.0);
                    let y = bounds.origin.y + bounds.size.height - t * bounds.size.height;
                    Point::new(x, y)
                })
                .collect();
            (points, bounds)
        },
        move |_bounds, (points, bounds), window, _cx| {
            let bottom = bounds.origin.y + bounds.size.height;
            let top = bounds.origin.y;

            // the grid: three quiet lines that say what the height means
            for step in 0..3 {
                let y = top + bounds.size.height * (step as f32 / 2.0);
                let mut line = PathBuilder::stroke(px(1.));
                line.move_to(Point::new(bounds.origin.x, y));
                line.line_to(Point::new(bounds.origin.x + bounds.size.width, y));
                if let Ok(p) = line.build() {
                    window.paint_path(p, theme::border());
                }
            }

            if points.len() < 2 {
                return;
            }

            // the line steps down the way a screen of pixels draws a line:
            // across, then down, never across and down at the same time
            let mut steps: Vec<Point<Pixels>> = Vec::with_capacity(points.len() * 2);
            steps.push(points[0]);
            for point in &points[1..] {
                let last = *steps.last().unwrap();
                steps.push(Point::new(point.x, last.y));
                steps.push(*point);
            }

            // the area under the line: the quiet parts stay quiet, so the
            // shape reads as the bursts of work and not as a rule
            let mut fill = PathBuilder::fill();
            fill.move_to(steps[0]);
            for point in &steps[1..] {
                fill.line_to(*point);
            }
            fill.line_to(Point::new(bounds.origin.x + bounds.size.width, bottom));
            fill.line_to(Point::new(bounds.origin.x, bottom));
            fill.close();
            if let Ok(p) = fill.build() {
                window.paint_path(p, color.alpha(0.14));
            }

            // the line itself
            let mut stroke = PathBuilder::stroke(px(1.5));
            stroke.move_to(steps[0]);
            for point in &steps[1..] {
                stroke.line_to(*point);
            }
            if let Ok(p) = stroke.build() {
                window.paint_path(p, color);
            }

            // the last point, so the eye knows where it is now: a square of
            // pixels, like everything else in here
            let last = points[points.len() - 1];
            let mut dot = PathBuilder::fill();
            dot.add_polygon(
                &[
                    Point::new(last.x - px(3.), last.y - px(3.)),
                    Point::new(last.x + px(3.), last.y - px(3.)),
                    Point::new(last.x + px(3.), last.y + px(3.)),
                    Point::new(last.x - px(3.), last.y + px(3.)),
                ],
                true,
            );
            if let Ok(p) = dot.build() {
                window.paint_path(p, color);
            }
        },
    )
    .h(px(height))
    .w_full()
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
        .h(px(8.))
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
                .child(format!("{} MiB in all", count(total))),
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
