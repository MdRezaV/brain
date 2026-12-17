//! The look of the app: one palette, one set of radii, one set of gaps.
//!
//! Every colour in the window comes from here. The page, the panels and the
//! lines all read the same names, so the window reads as one thing rather
//! than as a pile of widgets.
//!
//! The palette is the palette of an amber terminal: a warm black that is
//! almost dark enough to be off, cream words, one amber for the things that
//! matter, and three colours that only ever carry a meaning.

use gpui::{Hsla, rgb};

/// Turn a packed rgb into a colour of the palette.
fn c(hex: u32) -> Hsla {
    Hsla::from(rgb(hex))
}

// ---- the ramp: a warm black, the colour of a screen in a dark room --------

/// The page behind everything.
pub fn bg() -> Hsla {
    c(0x080706)
}

/// A panel that sits on the page.
pub fn surface() -> Hsla {
    c(0x0F0D0B)
}

/// A panel on top of a panel: a row in a table, a card in a grid.
pub fn surface_raised() -> Hsla {
    c(0x16130F)
}

/// A panel that is picked, or hovered.
pub fn surface_active() -> Hsla {
    c(0x1F1A13)
}

/// The line between things.
pub fn border() -> Hsla {
    c(0x2B241B)
}

/// A line so quiet it is only there when you look for it.
pub fn border_soft() -> Hsla {
    c(0x1B1712)
}

// ---- the words: three roles ---------------------------------------------

/// The words that carry the page.
pub fn text() -> Hsla {
    c(0xE9DFC6)
}

/// The words that explain the words.
pub fn text_dim() -> Hsla {
    c(0xA3967A)
}

/// The words that are barely there.
pub fn text_muted() -> Hsla {
    c(0x71664F)
}

/// The colour of the words on a bright background.
pub fn ink() -> Hsla {
    c(0x150E06)
}

// ---- the one accent ------------------------------------------------------

/// The colour of the app: the amber of a terminal.
///
/// It marks the primary action and the one number that matters, and
/// nothing else. Everything that is merely picked is a step of the ramp.
pub fn accent() -> Hsla {
    c(0xFFB000)
}

// ---- the colours that carry a meaning ------------------------------------

/// All is well.
pub fn ok() -> Hsla {
    c(0x74C043)
}

/// It works, but look at it.
///
/// A pale yellow, so it never looks like the amber of the accent.
pub fn warn() -> Hsla {
    c(0xFFE066)
}

/// It does not work.
pub fn danger() -> Hsla {
    c(0xE0523C)
}

/// The colour a quality should have: high is good.
pub fn quality_color(pct: f64) -> Hsla {
    if pct >= 90.0 {
        ok()
    } else if pct >= 70.0 {
        warn()
    } else {
        danger()
    }
}

/// A colour with the given alpha, for the quiet fills behind a warning.
pub fn wash(color: Hsla) -> Hsla {
    color.alpha(0.14)
}

// ---- the measures --------------------------------------------------------

/// The width of the navigation rail.
pub const RAIL: f32 = 48.;

/// The height of the title bar.
pub const TITLEBAR: f32 = 40.;

/// The height of the top bar.
pub const TOPBAR: f32 = 48.;

/// The height of the status line at the bottom.
pub const STATUSBAR: f32 = 28.;

/// The radius of a panel: a card with a border of its own.
///
/// Nothing in this window is rounded: the corners are square, the way a
/// screen of pixels has them.
pub const RADIUS_PANEL: f32 = 0.;

/// The radius of a control: a button, a field, a row.
pub const RADIUS_CONTROL: f32 = 0.;

/// The radius of a piece of meta text.
pub const RADIUS_TAG: f32 = 0.;

/// The font the numbers are set in.
///
/// The pixel face is proportional, so the columns of numbers are lined up by
/// the tables themselves: every column of figures ends on the right.
pub const MONO: &str = "Geist Pixel Square";

/// The font the words are set in: the pixel face of the Geist family.
pub const SANS: &str = "Geist Pixel Square";

/// Push this palette into the GPUI Kit theme, so the parts of the window
/// that the kit draws (buttons, inputs, scrollbars) match the rest.
pub fn apply(cx: &mut gpui::App) {
    use gpui_component::Theme;

    Theme::change(gpui_component::ThemeMode::Dark, None, cx);
    Theme::update(cx, |theme| {
        let mut tokens = theme.semantic_tokens();
        let c = &mut tokens.colors;
        c.background = bg();
        c.foreground = text();
        c.surface = surface();
        c.surface_foreground = text();
        c.primary = accent();
        c.primary_foreground = ink();
        c.secondary = surface_raised();
        c.secondary_foreground = text();
        c.muted = surface_raised();
        c.muted_foreground = text_dim();
        c.accent = accent();
        c.accent_foreground = ink();
        c.destructive = danger();
        c.destructive_foreground = ink();
        c.border = border();
        c.input = border();
        c.ring = accent();

        // the fonts this machine has
        tokens.typography.sans = SANS.into();
        tokens.typography.mono = MONO.into();

        theme.apply_semantic_tokens(&tokens);

        // the corners of the kit are the corners of the app: one radius for
        // the controls, one for the panels
        theme.radius = gpui::px(RADIUS_CONTROL);

        // the kit keeps the colours of the buttons to itself, so they are set
        // by hand here: the primary button is the accent of this app, not the
        // white the kit uses in the dark theme.
        theme.tokens.button_primary = accent().into();
        theme.tokens.button_primary_hover = accent().alpha(0.88).into();
        theme.tokens.button_primary_active = accent().alpha(0.74).into();
        theme.button_primary_foreground = ink();

        theme.tokens.button_secondary = surface_raised().into();
        theme.tokens.button_secondary_hover = surface_active().into();
        theme.tokens.button_secondary_active = surface_active().into();
        theme.button_secondary_foreground = text();

        theme.tokens.button_danger = danger().alpha(0.16).into();
        theme.tokens.button_danger_hover = danger().alpha(0.26).into();
        theme.tokens.button_danger_active = danger().alpha(0.34).into();
        theme.button_danger_foreground = danger();

        theme.tokens.button_hover = surface_raised().into();
        theme.tokens.button_active = surface_active().into();
    });
}
