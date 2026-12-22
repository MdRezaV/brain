//! Palette, dimensions and GPUI Kit overrides.
use gpui::{BoxShadow, Hsla, px, rgb};

fn c(hex: u32) -> Hsla {
    Hsla::from(rgb(hex))
}

// Charcoal surfaces with a slight violet tint.
pub fn bg() -> Hsla {
    c(0x14151C)
}
pub fn surface() -> Hsla {
    c(0x1E202A)
}
pub fn surface_raised() -> Hsla {
    c(0x282B38)
}
pub fn surface_active() -> Hsla {
    c(0x39303A)
}
pub fn border() -> Hsla {
    c(0x3B3E4F)
}
pub fn border_soft() -> Hsla {
    c(0x303341)
}

pub fn text() -> Hsla {
    c(0xF5F0E9)
}
pub fn text_dim() -> Hsla {
    c(0xCCD0DF)
}
pub fn text_muted() -> Hsla {
    c(0xA4A9BD)
}
pub fn ink() -> Hsla {
    bg()
}

pub fn accent() -> Hsla {
    c(0xFFB17D)
}
pub fn accent_hover() -> Hsla {
    c(0xFFC59D)
}
pub fn accent_active() -> Hsla {
    c(0xEB9660)
}
pub fn ok() -> Hsla {
    c(0x82DFB0)
}
pub fn warn() -> Hsla {
    c(0xFFD284)
}
pub fn danger() -> Hsla {
    c(0xFF9097)
}
pub fn info() -> Hsla {
    c(0x80D4FF)
}

// Keep the same series colours on Profiles, Requests, Logs and the status bar.
pub fn prefill() -> Hsla {
    info()
}
pub fn decode() -> Hsla {
    accent()
}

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

pub fn hard_shadow() -> Vec<BoxShadow> {
    vec![BoxShadow::new(px(2.), px(2.), c(0x0C0D13))]
}

pub const RAIL: f32 = 76.;
pub const TITLEBAR: f32 = 36.;
pub const TOPBAR: f32 = 48.;
pub const STATUSBAR: f32 = 32.;
pub const RADIUS_PANEL: f32 = 0.;
pub const RADIUS_CONTROL: f32 = 0.;
pub const RADIUS_TAG: f32 = 0.;
pub const SANS: &str = "Geist Pixel Square";
pub const MONO: &str = SANS;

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
        c.muted_foreground = text_muted();
        c.accent = border();
        c.accent_foreground = text();
        c.destructive = danger();
        c.destructive_foreground = ink();
        c.border = border();
        c.input = border();
        c.ring = accent();
        c.selection = accent().alpha(0.30);

        tokens.typography.sans = SANS.into();
        tokens.typography.mono = MONO.into();

        tokens.shadow.sm = hard_shadow();
        tokens.shadow.md = hard_shadow();
        tokens.shadow.lg = hard_shadow();

        theme.apply_semantic_tokens(&tokens);

        theme.radius = gpui::px(RADIUS_CONTROL);

        theme.tokens.button_primary = accent().into();
        theme.tokens.button_primary_hover = accent_hover().into();
        theme.tokens.button_primary_active = accent_active().into();
        theme.button_primary_foreground = ink();

        theme.tokens.button_secondary = surface_raised().into();
        theme.tokens.button_secondary_hover = border().into();
        theme.tokens.button_secondary_active = border_soft().into();
        theme.button_secondary_foreground = text();
        theme.tokens.secondary_foreground = text().into();

        theme.tokens.button_danger = danger().alpha(0.16).into();
        theme.tokens.button_danger_hover = danger().alpha(0.26).into();
        theme.tokens.button_danger_active = danger().alpha(0.34).into();
        theme.button_danger_foreground = danger();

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
