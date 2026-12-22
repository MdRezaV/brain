//! The window: the state of the tool, the shell around the pages, and the pages.

pub mod doctor;
mod live;
pub mod logs;
pub mod models;
pub mod poller;
pub mod profiles;
pub mod requests;
pub mod widgets;

use std::time::Instant;

use gpui::prelude::*;
use gpui::{
    AnyElement, Context, Entity, FontWeight, Hsla, IntoElement, Render, Styled, Subscription,
    Window, div, px,
};
use gpui_component::button::{Button, ButtonVariants};
use gpui_component::{Disableable, Icon, TitleBar};
use gpui_kit_assets::IconName;

use crate::config::{Config, Profile};
use crate::models::{Adapter, Model};
use crate::stats::Stats;
use crate::sys::{Check, SysInfo};
use crate::theme;
use profiles::display_name;

/// The pages of the window, in the order they sit in the rail.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tab {
    Profiles,
    Models,
    Requests,
    Logs,
    Doctor,
}

impl Tab {
    pub const ALL: [Tab; 5] = [
        Tab::Profiles,
        Tab::Models,
        Tab::Requests,
        Tab::Logs,
        Tab::Doctor,
    ];

    /// The page of that name, if there is one.
    pub fn from_name(name: &str) -> Option<Tab> {
        Tab::ALL
            .into_iter()
            .find(|tab| tab.title().eq_ignore_ascii_case(name))
    }

    pub fn title(&self) -> &'static str {
        match self {
            Tab::Profiles => "Profiles",
            Tab::Models => "Models",
            Tab::Requests => "Requests",
            Tab::Logs => "Logs",
            Tab::Doctor => "Doctor",
        }
    }
}

/// Shared state for the five pages.
pub struct Brain {
    config: Config,
    tab: Tab,
    info: SysInfo,
    probed: bool,
    stats: Option<Stats>,
    live: live::Live,
    models: Vec<Model>,
    adapters: Vec<Adapter>,
    selected: usize,
    profile_order: profiles::Order,
    profile_scroll: gpui::ScrollHandle,
    reveal_profile: bool,
    last_height: gpui::Pixels,
    status: Option<(String, bool, Instant)>,
    stopping: bool,
    switching: Option<Profile>,
    log_lines: Vec<String>,
    log_level: logs::Level,
    filter_input: Entity<gpui_component::input::InputState>,
    _filter_subscription: Subscription,
    log_follow: bool,
    log_scroll: gpui::ScrollHandle,
    doctor: Vec<Check>,
    doctor_at: Option<Instant>,
    doctor_pending: bool,
    work: std::sync::mpsc::Sender<poller::Work>,
}

impl Brain {
    pub fn new(
        config: Config,
        filter_input: Entity<gpui_component::input::InputState>,
        tab: Tab,
        cx: &mut Context<Self>,
    ) -> anyhow::Result<Self> {
        let selected = config
            .profiles
            .iter()
            .position(|p| p.name == config.serve_profile)
            .unwrap_or(0);
        let models = config.found();
        let adapters = config.found_adapters();
        let filter_subscription = cx.subscribe(&filter_input, |_, _, event, cx| {
            if matches!(event, gpui_component::input::InputEvent::Change) {
                cx.notify();
            }
        });

        let (tx, rx) = async_channel::bounded(16);
        let work = poller::start(config.clone(), tx)?;
        cx.spawn(async move |this, cx| {
            while let Ok(found) = rx.recv().await {
                if this
                    .update(cx, |this, cx| {
                        this.take(found);
                        cx.notify();
                    })
                    .is_err()
                {
                    break;
                }
            }
        })
        .detach();

        Ok(Self {
            config,
            tab,
            info: SysInfo::default(),
            probed: false,
            stats: None,
            live: live::Live::default(),
            models,
            adapters,
            selected,
            profile_order: profiles::Order::Profile,
            profile_scroll: gpui::ScrollHandle::new(),
            reveal_profile: true,
            last_height: px(0.),
            status: None,
            stopping: false,
            switching: None,
            log_lines: Vec::new(),
            log_level: logs::Level::All,
            filter_input,
            _filter_subscription: filter_subscription,
            log_follow: true,
            log_scroll: gpui::ScrollHandle::new(),
            doctor: Vec::new(),
            doctor_at: None,
            doctor_pending: false,
            work,
        })
    }

    fn take(&mut self, found: poller::Found) {
        use poller::Found;
        match found {
            Found::Sample(at, stats, progress) => {
                if let Some(stats) = stats {
                    self.live.update(at, self.stats.as_ref(), &stats, progress);
                    self.stats = Some(*stats);
                } else {
                    self.clear_stats();
                }
            }
            Found::Machine(info) => {
                let was_up = self.info.server.is_some();
                self.info = *info;
                self.probed = true;
                if was_up && self.info.server.is_none() && !self.stopping {
                    self.clear_stats();
                    self.say("Server exited. Check Logs for details.", false);
                }
            }
            Found::Log(update) => {
                if update.reset {
                    self.log_lines.clear();
                }
                self.log_lines.extend(update.lines);
                let extra = self
                    .log_lines
                    .len()
                    .saturating_sub(crate::server::log::MAX_LINES);
                self.log_lines.drain(..extra);
            }
            Found::Doctor(checks) => {
                self.doctor = checks;
                self.doctor_at = Some(Instant::now());
                self.doctor_pending = false;
            }
            Found::Stopped(result) => {
                self.stopping = false;
                let next = self.switching.take();
                if let Err(e) = result {
                    self.say(format!("Could not stop server. {e}"), false);
                    return;
                }
                self.clear_stats();
                self.info.server = None;
                if let Some(profile) = next {
                    self.start_the_server(profile);
                } else {
                    self.say("Server stopped", true);
                }
            }
        }
    }

    fn clear_stats(&mut self) {
        self.stats = None;
        self.live = live::Live::default();
    }

    fn server_up(&self) -> bool {
        self.info.server.is_some() || self.stats.is_some()
    }

    fn profile(&self) -> &Profile {
        &self.config.profiles[self.selected]
    }

    fn running_profile(&self) -> Option<&str> {
        self.info.server.as_ref()?.profile.as_deref()
    }

    fn reload_profiles(&mut self) -> bool {
        let name = self.profile().name.clone();
        match self.config.reload_profiles(&name) {
            Ok(index) => {
                self.selected = index;
                self.reveal_profile = true;
                true
            }
            Err(e) => {
                self.say(format!("Could not reload profiles. {e}"), false);
                false
            }
        }
    }

    fn refresh(&mut self) {
        self.reload_profiles();
        self.models = self.config.found();
        self.adapters = self.config.found_adapters();
        self.doctor_at = None;
        let _ = self
            .work
            .send(poller::Work::Refresh(Box::new(self.config.clone())));
    }

    fn update_doctor(&mut self) {
        if self.tab != Tab::Doctor
            || self.doctor_pending
            || self
                .doctor_at
                .is_some_and(|t| t.elapsed() < std::time::Duration::from_secs(5))
        {
            return;
        }
        self.doctor_pending = self
            .work
            .send(poller::Work::Doctor(Box::new(self.config.clone())))
            .is_ok();
    }

    fn say(&mut self, message: impl Into<String>, ok: bool) {
        self.status = Some((message.into(), ok, Instant::now()));
    }

    fn start_server(&mut self) {
        if self.stopping || !self.reload_profiles() {
            return;
        }
        let profile = self.profile().clone();
        if !profile.works {
            self.say("This profile is marked unsupported", false);
            return;
        }
        if !std::path::Path::new(&self.config.profile_model(&profile)).is_file() {
            self.say("Model file missing. Choose a model in Models.", false);
            return;
        }
        if let Some(srv) = &self.info.server {
            if srv.matches(&self.config, &profile, self.vision_enabled()) {
                self.say(
                    format!("{} is already running", display_name(&profile.name)),
                    true,
                );
            } else {
                self.stop_server(Some(profile));
            }
        } else if self.stats.is_some() || crate::sys::server_pid().is_some() {
            self.say("Server detected. Refresh to check its settings.", false);
        } else {
            self.start_the_server(profile);
        }
    }

    fn vision_enabled(&self) -> bool {
        self.config.vision && self.config.profile_mmproj_model(self.profile()).is_some()
    }

    fn start_the_server(&mut self, profile: Profile) {
        let vision = self.config.vision && self.config.profile_mmproj_model(&profile).is_some();
        match crate::server::start(&self.config, &profile, vision) {
            Ok(pid) => {
                let output = self.config.opencode_output(&profile);
                match crate::opencode::sync(
                    profile.ctx,
                    output,
                    vision,
                    &self.config.profile_model_id(&profile),
                ) {
                    Ok(()) => self.say(
                        format!("Loading {} · PID {pid}", display_name(&profile.name)),
                        true,
                    ),
                    Err(e) => self.say(
                        format!(
                            "Started {} · OpenCode sync failed. {e}",
                            display_name(&profile.name)
                        ),
                        false,
                    ),
                }
                self.refresh();
            }
            Err(e) => self.say(format!("Could not start server. {e}"), false),
        }
    }

    fn stop_server(&mut self, next: Option<Profile>) {
        if self.stopping {
            return;
        }
        let Some(srv) = self.info.server.as_ref() else {
            self.say("No local server process found", false);
            return;
        };
        if self.work.send(poller::Work::Stop(srv.pid)).is_err() {
            self.say("Server controls unavailable", false);
            return;
        }
        self.stopping = true;
        self.switching = next;
        self.say(
            match &self.switching {
                Some(p) => format!("Switching to {}", display_name(&p.name)),
                None => "Stopping server".into(),
            },
            true,
        );
    }

    fn select_profile(&mut self, index: usize) {
        let Some(profile) = self.config.profiles.get(index) else {
            return;
        };
        let name = profile.name.clone();
        if !self.reload_profiles() {
            return;
        }
        let Some(index) = self.config.profiles.iter().position(|p| p.name == name) else {
            self.say(
                format!("Profile {} was removed", display_name(&name)),
                false,
            );
            return;
        };
        if let Err(e) = self.config.set_serve_profile(&name) {
            self.say(format!("Could not save profile. {e}"), false);
            return;
        }
        self.selected = index;
        self.say(format!("{} saved as default", display_name(&name)), true);
    }

    fn toggle_vision(&mut self) {
        let on = !self.config.vision;
        if on && self.config.profile_mmproj_model(self.profile()).is_none() {
            self.say("Vision requires an mmproj file", false);
            return;
        }
        let mut config = self.config.clone();
        if let Err(e) = config.set_vision(on) {
            self.say(format!("Could not save settings. {e}"), false);
            return;
        }
        self.config = config;
        self.say(
            if on {
                "Vision enabled"
            } else {
                "Vision disabled"
            },
            true,
        );
    }

    /// Run another model.
    pub fn choose_model(&mut self, index: usize) {
        let Some(m) = self.models.get(index) else {
            return;
        };
        if m.kind != crate::models::Kind::Base {
            return;
        }
        let path = m.path.to_string_lossy().to_string();
        if self.config.model_path() == path {
            self.say("Model already selected", true);
            return;
        }
        let mut config = self.config.clone();
        if let Err(e) = config.set_model(&path) {
            self.say(format!("Could not save settings. {e}"), false);
            return;
        }
        self.config = config;
        let name = self.config.model_id();
        self.say(format!("Selected {name}"), true);
    }

    /// Load an adapter, or leave it out.
    pub fn toggle_lora(&mut self, index: usize) {
        let Some(a) = self.adapters.get(index) else {
            return;
        };
        let path = a.path.to_string_lossy().to_string();
        let loaded = self.config.active_loras().contains(&path);
        let mut config = self.config.clone();
        if let Err(e) = config.set_lora(!loaded, &path) {
            self.say(format!("Could not save settings. {e}"), false);
            return;
        }
        self.config = config;
        self.say(
            format!(
                "{} is {}",
                a.name,
                if loaded { "disabled" } else { "enabled" }
            ),
            true,
        );
    }

    /// How strong the adapters are.
    pub fn scale_lora(&mut self, delta: f64) {
        let scale = ((self.config.lora_scale + delta) * 100.0).round() / 100.0;
        let scale = scale.clamp(0.0, 2.0);
        let mut config = self.config.clone();
        if let Err(e) = config.set_lora_scale(scale) {
            self.say(format!("Could not save settings. {e}"), false);
            return;
        }
        self.config = config;
        self.say(
            format!("Adapter strength ×{}", crate::config::scale_text(scale)),
            true,
        );
    }

    /// Turn the MTP draft head on or off.
    pub fn toggle_mtp(&mut self) {
        let on = !self.config.mtp_enabled(self.profile());
        if on && self.config.profile_mtp_model(self.profile()).is_none() {
            self.say("MTP requires a draft head file", false);
            return;
        }
        let serve = self.config.serve_profile.clone();
        let mut config = self.config.clone();
        // the profile that is about to run follows the switch, so the two
        // never disagree
        if let Some(p) = config.profiles.iter_mut().find(|p| p.name == serve) {
            p.mtp = on;
        }
        if let Err(e) = config.set_mtp(on) {
            self.say(format!("Could not save settings. {e}"), false);
            return;
        }
        self.config = config;
        self.say(if on { "MTP enabled" } else { "MTP disabled" }, true);
    }

    fn rail(&self, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .flex()
            .flex_col()
            .pt_2()
            .gap_1()
            .w(px(theme::RAIL))
            .h_full()
            .flex_shrink_0()
            .bg(theme::surface())
            .border_r_1()
            .border_color(theme::border())
            .children(Tab::ALL.into_iter().map(|tab| {
                let active = tab == self.tab;
                let color = if active {
                    theme::accent()
                } else {
                    theme::text_dim()
                };
                div()
                    .w_full()
                    .h(px(64.))
                    .flex_shrink_0()
                    .border_l(px(3.))
                    .border_color(if active {
                        color
                    } else {
                        gpui::transparent_black()
                    })
                    .when(active, |d| d.bg(theme::surface_active()))
                    .child(
                        Button::new(format!("nav-{}", tab.title()))
                            .ghost()
                            .compact()
                            .p_0()
                            .size_full()
                            .accessibility_label(tab.title())
                            .child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .items_center()
                                    .gap_1()
                                    .child(widgets::nav_icon(tab, color))
                                    .child(
                                        div()
                                            .text_size(px(12.))
                                            .text_color(color)
                                            .child(tab.title()),
                                    ),
                            )
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.tab = tab;
                                this.reveal_profile = true;
                                this.status = None;
                                cx.notify();
                            })),
                    )
            }))
    }

    fn server_state(&self) -> (&'static str, Hsla) {
        if self.stopping {
            return ("Stopping", theme::warn());
        }
        match &self.stats {
            Some(s) if s.loading => ("Loading", theme::warn()),
            Some(s) if s.unloaded => ("Unloaded", theme::text_muted()),
            Some(_) if self.live.rates.prefill.is_some() => ("Prefilling", theme::prefill()),
            Some(s) if s.busy && s.live_tokens > 0 => ("Decoding", theme::decode()),
            Some(s) if s.busy => ("Busy", theme::ok()),
            Some(s) if s.model.is_empty() => ("No model", theme::warn()),
            Some(_) => ("Ready", theme::ok()),
            None if self.info.server.is_some() => ("Connecting", theme::warn()),
            None if !self.probed => ("Checking", theme::text_muted()),
            None => ("Offline", theme::text_muted()),
        }
    }

    fn topbar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let (state, tone) = self.server_state();
        let notice = self
            .status
            .as_ref()
            .filter(|(_, ok, at)| !ok || at.elapsed().as_secs() < 5);
        let action = if self.server_up() {
            Button::new("stop-server")
                .danger()
                .compact()
                .icon(Icon::new(IconName::Square))
                .label("Stop")
                .disabled(self.stopping || self.info.server.is_none())
                .on_click(cx.listener(|this, _, _, cx| {
                    this.stop_server(None);
                    cx.notify();
                }))
        } else {
            Button::new("start-server")
                .primary()
                .compact()
                .shadow(theme::hard_shadow())
                .icon(Icon::new(IconName::Play))
                .label("Start")
                .disabled(!self.probed || self.stopping)
                .on_click(cx.listener(|this, _, _, cx| {
                    this.start_server();
                    cx.notify();
                }))
        };

        div()
            .flex()
            .items_center()
            .gap_4()
            .h(px(theme::TOPBAR))
            .px_4()
            .flex_shrink_0()
            .border_b_1()
            .border_color(theme::border())
            .child(
                div()
                    .flex_shrink_0()
                    .text_size(px(20.))
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(theme::text())
                    .child(self.tab.title()),
            )
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .truncate()
                    .text_size(px(13.))
                    .when_some(notice, |d, (message, ok, _)| {
                        d.text_color(if *ok {
                            theme::text_dim()
                        } else {
                            theme::warn()
                        })
                        .child(message.clone())
                    }),
            )
            .child(
                div()
                    .flex()
                    .flex_shrink_0()
                    .items_center()
                    .gap_2()
                    .child(widgets::lamp(tone))
                    .child(div().text_size(px(13.)).text_color(tone).child(state)),
            )
            .child(
                div().flex().flex_shrink_0().gap_2().child(action).child(
                    Button::new("refresh")
                        .ghost()
                        .compact()
                        .icon(Icon::new(IconName::RefreshCw))
                        .tooltip("Refresh models, profiles and hardware")
                        .accessibility_label("Refresh")
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.refresh();
                            this.say("Refreshing", true);
                            cx.notify();
                        })),
                ),
            )
    }

    fn statusbar(&self) -> impl IntoElement {
        let ctx = self
            .stats
            .as_ref()
            .map(|s| s.ctx)
            .filter(|&n| n > 0)
            .or_else(|| self.info.server.as_ref()?.ctx.map(u64::from));
        let profile = if self.server_up() {
            display_name(self.running_profile().unwrap_or("Custom")).to_owned()
        } else {
            display_name(&self.profile().name).to_owned()
        };
        let generation = crate::sys::num(&self.info.pcie_gen_now);
        let slow = self.info.gpu_util >= 50 && generation < self.info.pcie_gen_capable;
        let rate = |label, speed: Option<f64>, color| {
            div()
                .flex()
                .flex_shrink_0()
                .items_center()
                .gap_2()
                .child(widgets::tag(label))
                .child(
                    div()
                        .text_color(if speed.is_some() {
                            color
                        } else {
                            theme::text_dim()
                        })
                        .child(widgets::optional_rate(speed)),
                )
        };
        div()
            .flex()
            .items_center()
            .gap_4()
            .px_4()
            .h(px(theme::STATUSBAR))
            .flex_shrink_0()
            .border_t_1()
            .border_color(theme::border())
            .bg(theme::surface())
            .font_family(theme::MONO)
            .text_size(px(12.))
            .text_color(theme::text_dim())
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .min_w_0()
                    .child(div().truncate().text_color(theme::text()).child(profile))
                    .when_some(ctx, |d, n| d.child(widgets::tag(ctx_text(n)))),
            )
            .child(rate("Prefill", self.live.rates.prefill, theme::prefill()))
            .child(rate("Decode", self.live.rates.decode, theme::decode()))
            .child(
                div()
                    .ml_auto()
                    .flex_shrink_0()
                    .child(if self.info.vram_total > 0 {
                        format!("{} MiB free", widgets::count(self.info.vram_free()))
                    } else {
                        "VRAM —".into()
                    }),
            )
            .when(generation > 0, |d| {
                d.child(
                    div()
                        .flex_shrink_0()
                        .text_color(if slow {
                            theme::warn()
                        } else {
                            theme::text_muted()
                        })
                        .child(format!("PCIe {generation}")),
                )
            })
    }

    /// The page itself.
    fn page(&mut self, cx: &mut Context<Self>) -> AnyElement {
        match self.tab {
            Tab::Profiles => profiles::render(self, cx),
            Tab::Models => models::render(self, cx),
            Tab::Requests => requests::render(self, cx),
            Tab::Logs => logs::render(self, cx),
            Tab::Doctor => doctor::render(self, cx),
        }
    }
}

impl Render for Brain {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let height = window.viewport_size().height;
        if self.last_height != height {
            self.reveal_profile = true;
            self.last_height = height;
        }
        let title = div()
            .flex()
            .items_center()
            .gap_2()
            .child(widgets::mark(16., theme::accent()))
            .child(
                div()
                    .text_size(px(15.))
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(theme::text())
                    .child("brain"),
            )
            .child(
                div()
                    .text_size(px(12.))
                    .text_color(theme::text_muted())
                    .child(format!("RustingStrata  /  {}", self.config.addr)),
            );

        div()
            .size_full()
            .bg(theme::bg())
            .overflow_hidden()
            .font_family(theme::SANS)
            .child(
                div()
                    .flex()
                    .flex_col()
                    .size_full()
                    .child(
                        TitleBar::new()
                            .child(title)
                            .h(px(theme::TITLEBAR))
                            .bg(theme::surface())
                            .border_b_1()
                            .border_color(theme::border()),
                    )
                    .child(
                        div().flex().flex_1().min_h_0().child(self.rail(cx)).child(
                            div()
                                .flex()
                                .flex_col()
                                .flex_1()
                                .min_w_0()
                                .child(self.topbar(cx))
                                .child(
                                    div()
                                        .id("page-content")
                                        .flex_1()
                                        .min_h_0()
                                        .overflow_y_scroll()
                                        .child(self.page(cx)),
                                )
                                .child(self.statusbar()),
                        ),
                    ),
            )
    }
}

/// A context length, the way people say it out loud: "128K".
pub fn ctx_text(tokens: u64) -> String {
    if tokens >= 1024 && tokens.is_multiple_of(1024) {
        format!("{}K", tokens / 1024)
    } else if tokens >= 1024 {
        format!("{:.1}K", tokens as f64 / 1024.0)
    } else {
        tokens.to_string()
    }
}

/// The size the window opens at.
pub fn window_size() -> (f32, f32) {
    (940.0, 620.0)
}

/// The icon of the window: the mark of the app, drawn at 64 pixels.
///
/// It is the same drawing as the icon in the menu and the mark in the title
/// bar, so the window, the menu and the taskbar all carry the same thing.
pub fn window_icon() -> Option<std::sync::Arc<image::RgbaImage>> {
    use image::RgbaImage;

    // the mark is written on a grid of sixteen squares; each one is four
    // pixels of the icon
    const SCALE: u32 = 4;
    const N: u32 = 16;

    let size = N * SCALE;
    let mut pixels = vec![0u8; (size * size * 4) as usize];

    // Match the desktop icon in assets/brain.svg.
    for pixel in pixels.as_chunks_mut::<4>().0 {
        pixel.copy_from_slice(&[0x20, 0x19, 0x1b, 0xff]);
    }

    // the mark itself, in the peach of the accent
    for (x, y) in widgets::MARK {
        for dy in 0..SCALE {
            for dx in 0..SCALE {
                let at = (((*y as u32 * SCALE + dy) * size + *x as u32 * SCALE + dx) * 4) as usize;
                pixels[at..at + 4].copy_from_slice(&[0xe5, 0xa5, 0x80, 0xff]);
            }
        }
    }

    RgbaImage::from_raw(size, size, pixels).map(std::sync::Arc::new)
}
