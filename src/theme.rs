//! The look of the app: one palette, one set of radii, one set of gaps.
//!
//! Every colour in the window comes from here. The page, the panels and the
//! lines all read the same names, so the window reads as one thing rather
//! than as a pile of widgets.
//!
//! The palette is Dark Mocha: a warm, sophisticated dark theme with earthy
//! brown surfaces, peach accents and creamy typography. Six colours carry the
//! app, and the rest only ever carry a meaning.

use gpui::{BoxShadow, Hsla, px, rgb};

/// Turn a packed rgb into a colour of the palette.
fn c(hex: u32) -> Hsla {
    Hsla::from(rgb(hex))
}

// ---- the ramp: the brown of a dark room -----------------------------------

/// The page behind everything.
pub fn bg() -> Hsla {
    c(0x20191B)
}

/// A panel that sits on the page.
pub fn surface() -> Hsla {
    c(0x35292C)
}

/// A panel on top of a panel: a row in a table, a card in a grid.
pub fn surface_raised() -> Hsla {
    c(0x3E3134)
}

/// A panel that is picked, or hovered.
pub fn surface_active() -> Hsla {
    c(0x4A3B3E)
}

/// The line between things.
pub fn border() -> Hsla {
    c(0x594448)
}

/// A line so quiet it is only there when you look for it.
pub fn border_soft() -> Hsla {
    c(0x423135)
}

// ---- the words: three roles -----------------------------------------------

/// The words that carry the page.
pub fn text() -> Hsla {
    c(0xF5E6D8)
}

/// The words that explain the words.
pub fn text_dim() -> Hsla {
    c(0xCBB4A6)
}

/// The words that are barely there.
pub fn text_muted() -> Hsla {
    c(0xAD9590)
}

/// The colour of the words on a bright background.
pub fn ink() -> Hsla {
    c(0x20191B)
}

// ---- the accents ----------------------------------------------------------

/// The colour of the app: the peach of the palette.
///
/// It marks the primary action and the one number that matters, and
/// nothing else. Everything that is merely picked is a step of the ramp.
pub fn accent() -> Hsla {
    c(0xE5A580)
}

/// The peach one step lighter: the hover of the accent.
pub fn accent_hover() -> Hsla {
    c(0xF0BA99)
}

/// The peach one step darker: the press of the accent.
pub fn accent_active() -> Hsla {
    c(0xCE9068)
}

/// The second colour that matters: the gold of rewards and badges.
pub fn secondary() -> Hsla {
    c(0xD9C18F)
}

/// The gold one step lighter: the hover of the secondary.
pub fn secondary_hover() -> Hsla {
    c(0xE8D3A6)
}

/// The gold one step darker: the press of the secondary.
pub fn secondary_active() -> Hsla {
    c(0xC3A96F)
}

// ---- the colours that carry a meaning ------------------------------------

/// All is well.
pub fn ok() -> Hsla {
    c(0xA8BF8A)
}

/// It works, but look at it.
pub fn warn() -> Hsla {
    c(0xE5BD75)
}

/// It does not work.
pub fn danger() -> Hsla {
    c(0xD98080)
}

/// It is telling you something you did not ask for.
pub fn info() -> Hsla {
    c(0x91B4C7)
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

// ---- the shadow -----------------------------------------------------------

/// The dark under everything: the shadow of a thing that is raised.
pub fn shadow() -> Hsla {
    c(0x100C0D)
}

/// The size of the hard shadow: four pixels, down and to the right.
pub const SHADOW_OFFSET: f32 = 4.;

/// The hard shadow of a pixel.
///
/// A block of espresso, four pixels down and to the right, with no blur at
/// all: the shadow of a thing that was drawn by hand and not by a lamp.
pub fn hard_shadow() -> Vec<BoxShadow> {
    vec![BoxShadow::new(
        px(SHADOW_OFFSET),
        px(SHADOW_OFFSET),
        shadow(),
    )]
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
        // the secondary of the kit is a surface, not a colour of its own:
        // the gold of this palette is for the actions, and those are set
        // by hand below
        c.secondary = surface_raised();
        c.secondary_foreground = text();
        c.muted = surface_raised();
        c.muted_foreground = text_muted();
        c.accent = accent();
        c.accent_foreground = ink();
        c.destructive = danger();
        c.destructive_foreground = ink();
        c.border = border();
        c.input = border();
        c.ring = accent();
        c.selection = accent().alpha(0.30);

        // the fonts this machine has
        tokens.typography.sans = SANS.into();
        tokens.typography.mono = MONO.into();

        // the shadows of the kit are hard too: nothing in this window is
        // blurred, so the things that the kit lifts sit on a block of
        // espresso rather than a smudge of it
        tokens.shadow.sm = hard_shadow();
        tokens.shadow.md = hard_shadow();
        tokens.shadow.lg = hard_shadow();

        theme.apply_semantic_tokens(&tokens);

        // the corners of the kit are the corners of the app: one radius for
        // the controls, one for the panels
        theme.radius = gpui::px(RADIUS_CONTROL);

        // the kit keeps the colours of the buttons to itself, so they are set
        // by hand here: the primary button is the peach of this app, not the
        // white the kit uses in the dark theme
        theme.tokens.button_primary = accent().into();
        theme.tokens.button_primary_hover = accent_hover().into();
        theme.tokens.button_primary_active = accent_active().into();
        theme.button_primary_foreground = ink();

        // the second action of a panel wears the gold of the palette: it is
        // quieter than the peach of the first one, but it is still a button
        theme.tokens.button_secondary = secondary().into();
        theme.tokens.button_secondary_hover = secondary_hover().into();
        theme.tokens.button_secondary_active = secondary_active().into();
        theme.button_secondary_foreground = ink();
        theme.tokens.secondary_foreground = text().into();

        theme.tokens.button_danger = danger().alpha(0.16).into();
        theme.tokens.button_danger_hover = danger().alpha(0.26).into();
        theme.tokens.button_danger_active = danger().alpha(0.34).into();
        theme.button_danger_foreground = danger();

        // the same wash for the buttons that only carry a meaning
        theme.tokens.button_success = ok().alpha(0.16).into();
        theme.tokens.button_success_hover = ok().alpha(0.26).into();
        theme.tokens.button_success_active = ok().alpha(0.34).into();
        theme.button_success_foreground = ok();

        theme.tokens.button_warning = warn().alpha(0.16).into();
        theme.tokens.button_warning_hover = warn().alpha(0.26).into();
        theme.tokens.button_warning_active = warn().alpha(0.34).into();
        theme.button_warning_foreground = warn();

        theme.tokens.button_info = info().alpha(0.16).into();
        theme.tokens.button_info_hover = info().alpha(0.26).into();
        theme.tokens.button_info_active = info().alpha(0.34).into();
        theme.button_info_foreground = info();

        theme.tokens.button_hover = surface_raised().into();
        theme.tokens.button_active = surface_active().into();

        // and the colours the kit names after what they mean, so that the
        // parts of the kit that speak in badges and banners speak in mocha
        theme.tokens.success = ok().into();
        theme.tokens.success_foreground = ink().into();
        theme.tokens.warning = warn().into();
        theme.tokens.warning_foreground = ink().into();
        theme.tokens.info = info().into();
        theme.tokens.info_foreground = ink().into();
        theme.tokens.danger = danger().into();
        theme.tokens.danger_foreground = ink().into();

        theme.tokens.link = accent().into();
        theme.tokens.link_hover = accent_hover().into();
        theme.tokens.link_active = accent_active().into();
    });
}
