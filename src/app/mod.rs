//! The window: the state of the tool, the shell around the pages, and the pages.

pub mod doctor;
pub mod logs;
pub mod models;
pub mod poller;
pub mod profiles;
pub mod requests;
pub mod widgets;

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use gpui::prelude::*;
use gpui::{
    AnyElement, Context, Entity, FontWeight, Hsla, IntoElement, Render, Styled, Subscription,
    Window, div, px,
};
use gpui_component::button::{Button, ButtonVariants};
use gpui_component::{Icon, TitleBar};
use gpui_kit_assets::IconName;

use crate::config::{Config, Profile};
use crate::models::{Adapter, Model};
use crate::stats::{ModelMeta, Stats};
use crate::sys::{Check, SysInfo};
use crate::theme;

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
        Tab::ALL.into_iter().find(|tab| {
            tab.title().eq_ignore_ascii_case(name)
                || tab.title().to_lowercase() == name.to_lowercase()
        })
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

    /// The line under the title: what the page is for.
    pub fn subtitle(&self) -> &'static str {
        match self {
            Tab::Profiles => "the context sizes, and how fast each one runs",
            Tab::Models => "the models, the adapters and the draft head",
            Tab::Requests => "the answers the server gave, and how fast",
            Tab::Logs => "what the server wrote down",
            Tab::Doctor => "whether this machine can run the model",
        }
    }

    pub fn icon(&self) -> IconName {
        match self {
            Tab::Profiles => IconName::SlidersHorizontal,
            Tab::Models => IconName::Cpu,
            Tab::Requests => IconName::Activity,
            Tab::Logs => IconName::ScrollText,
            Tab::Doctor => IconName::Stethoscope,
        }
    }
}

/// The window: everything the pages read, and everything they can change.
pub struct Brain {
    pub config: Config,
    pub tab: Tab,
    pub info: SysInfo,
    /// what the server says about itself
    pub stats: Option<Stats>,
    /// the model list the server answers to
    pub model_meta: Option<ModelMeta>,
    /// the models, the draft head and the projector that are on disk
    pub models: Vec<Model>,
    /// the LoRA adapters that are on disk
    pub adapters: Vec<Adapter>,
    /// the profile that is picked in the profiles page
    pub selected: usize,
    /// the result of the last doctor run
    pub doctor: Vec<Check>,
    /// the speed the server is producing tokens at right now
    pub live_tok_s: f64,
    /// the last few speeds, for the little graph
    pub history: VecDeque<f32>,
    /// the last thing that happened, and whether it was good
    pub status: Option<(String, bool)>,
    /// the profile to start once the running server has gone
    pub switching: Option<Profile>,
    /// when the switch started, so a server that will not go can be killed
    switching_since: Option<Instant>,
    /// the lines of the server log
    pub log_lines: Vec<String>,
    /// what the log page is looking for
    pub log_filter: String,
    /// which lines the log page shows
    pub log_level: logs::Level,
    /// the box the log page filters with
    pub filter_input: Entity<gpui_component::input::InputState>,
    /// the subscription that keeps the filter in step with the box
    pub filter_subscription: Option<Subscription>,
    /// whether the log page keeps up with the newest line
    pub log_follow: bool,
    /// the poller stops when this is set
    pub stop: Arc<AtomicBool>,
    /// the doctor runs when this is set: the checks are slow
    pub doctor_wanted: Arc<AtomicBool>,

    last_live_tokens: u64,
    last_live_at: Option<Instant>,
    doctor_at: Option<Instant>,
    /// a run of the checks is on its way
    doctor_pending: bool,
}

impl Brain {
    pub fn new(
        config: Config,
        filter_input: Entity<gpui_component::input::InputState>,
        tab: Tab,
    ) -> anyhow::Result<Self> {
        let selected = config
            .profiles
            .iter()
            .position(|p| p.name == config.serve_profile)
            .unwrap_or(0);
        let models = crate::models::discover(std::path::Path::new(&config.models_dir));
        let adapters = crate::models::adapters(std::path::Path::new(&config.lora_dir));
        Ok(Brain {
            // the machine is looked at by the poller, so the window opens
            // straight away and the numbers arrive a moment later
            info: crate::sys::SysInfo::default(),
            models,
            adapters,
            config,
            tab,
            stats: None,
            model_meta: None,
            selected,
            doctor: Vec::new(),
            live_tok_s: 0.0,
            history: VecDeque::new(),
            status: None,
            switching: None,
            switching_since: None,
            log_lines: Vec::new(),
            log_filter: String::new(),
            log_level: logs::Level::All,
            filter_input,
            filter_subscription: None,
            log_follow: true,
            stop: Arc::new(AtomicBool::new(false)),
            doctor_wanted: Arc::new(AtomicBool::new(false)),
            last_live_tokens: 0,
            last_live_at: None,
            doctor_at: None,
            doctor_pending: false,
        })
    }

    /// Start the poller and listen to the filter box.
    pub fn wire(&mut self, cx: &mut Context<Self>) {
        // the filter box and the filter the page uses
        self.filter_subscription = Some(cx.subscribe(
            &self.filter_input,
            |this, _entity, event, cx| {
                if matches!(event, gpui_component::input::InputEvent::Change) {
                    this.log_filter = this.filter_input.read(cx).value().to_string();
                }
                cx.notify();
            },
        ));

        // the poller: a thread of its own that watches the server
        let (tx, rx) = async_channel::unbounded::<poller::Found>();
        poller::start(
            self.config.clone(),
            tx,
            self.stop.clone(),
            self.doctor_wanted.clone(),
        );

        cx.spawn(async move |this, cx| {
            while let Ok(found) = rx.recv().await {
                let _ = this.update(cx, |this, cx| {
                    this.take(found);
                    cx.notify();
                });
            }
        })
        .detach();
    }

    /// Take what the poller found.
    pub fn take(&mut self, found: poller::Found) {
        match found {
            poller::Found::Stats(stats) => self.apply_stats(*stats),
            poller::Found::Meta(meta) => self.model_meta = Some(*meta),
            poller::Found::Machine(info) => {
                let was_up = self.info.server.is_some();
                self.info = *info;
                if was_up && self.info.server.is_none() {
                    self.stats = None;
                    self.say("the server went away", false);
                }
                self.tick();
            }
            poller::Found::Log(lines) => self.log_lines = lines,
            poller::Found::Doctor(checks) => {
                self.doctor = checks;
                self.doctor_at = Some(Instant::now());
                self.doctor_pending = false;
            }
        }
    }

    // ---- what is running -------------------------------------------------

    /// Is the server up?
    ///
    /// The stats answer quicker than the look at the machine does, so the
    /// server is known to be up long before the card has been read.
    pub fn server_up(&self) -> bool {
        self.info.server.is_some() || self.stats.is_some()
    }

    /// The profile that is highlighted.
    pub fn profile(&self) -> &Profile {
        &self.config.profiles[self.selected.min(self.config.profiles.len() - 1)]
    }

    /// The profile the server is started with.
    pub fn serve_profile(&self) -> &Profile {
        self.config
            .profile(&self.config.serve_profile)
            .unwrap_or_else(|| self.profile())
    }

    /// The profile the running server uses, or the one that would start.
    pub fn running_profile(&self) -> &Profile {
        if let Some(srv) = &self.info.server {
            if let Some(name) = &srv.profile
                && let Some(found) = self.config.profile(name)
            {
                return found;
            }
            if let (Some(ctx), Some(kv), Some(chunk)) = (srv.ctx, srv.kv.as_deref(), srv.chunk)
                && let Some(found) = self.config.profile_of(ctx, kv, chunk)
            {
                return found;
            }
        }
        self.serve_profile()
    }

    // ---- the numbers -----------------------------------------------------

    /// Take the new numbers from the server and work out how fast it is
    /// producing tokens right now.
    pub fn apply_stats(&mut self, stats: Stats) {
        let now = Instant::now();
        if stats.busy {
            match self.last_live_at {
                Some(at) if stats.live_tokens >= self.last_live_tokens => {
                    let dt = now.duration_since(at).as_secs_f64();
                    if dt > 0.05 {
                        self.live_tok_s = (stats.live_tokens - self.last_live_tokens) as f64 / dt;
                    }
                }
                _ => self.live_tok_s = 0.0,
            }
        } else {
            self.live_tok_s = 0.0;
        }
        self.last_live_tokens = stats.live_tokens;
        self.last_live_at = Some(now);

        self.history.push_back(self.live_tok_s as f32);
        while self.history.len() > 60 {
            self.history.pop_front();
        }
        self.stats = Some(stats);
    }

    /// Look at the machine again and at the files on disk.
    pub fn refresh(&mut self) {
        self.info = crate::sys::SysInfo::probe(&self.config);
        self.models = crate::models::discover(std::path::Path::new(&self.config.models_dir));
        self.adapters = crate::models::adapters(std::path::Path::new(&self.config.lora_dir));
        self.doctor_at = None;
        self.doctor_pending = false;
        self.take_the_profiles_from_the_file();
    }

    /// Take the profiles from the config file when they are changed there.
    ///
    /// The table in the file is the one that counts, so a hand-made change
    /// is picked up while the app is open.
    fn take_the_profiles_from_the_file(&mut self) {
        let fresh = Config::profiles_from_file();
        if fresh.is_empty() {
            return;
        }
        let changed = fresh.len() != self.config.profiles.len()
            || fresh
                .iter()
                .zip(self.config.profiles.iter())
                .any(|(a, b)| a.name != b.name);
        if changed {
            self.config.profiles = fresh;
        }
    }

    /// The doctor runs a few commands, so it is done on the thread of the
    /// poller: the window asks for the checks and waits for the answer, and
    /// it never freezes while they run.
    pub fn update_doctor(&mut self) {
        if self.tab != Tab::Doctor || self.doctor_pending {
            return;
        }
        let fresh = self
            .doctor_at
            .map(|t| t.elapsed() < std::time::Duration::from_secs(5))
            .unwrap_or(false);
        if fresh {
            return;
        }
        self.doctor_pending = true;
        self.doctor_wanted.store(true, Ordering::SeqCst);
    }

    /// Say something in the status bar.
    pub fn say(&mut self, message: impl Into<String>, ok: bool) {
        self.status = Some((message.into(), ok));
    }

    // ---- actions ---------------------------------------------------------

    /// Start the server on the picked profile.
    pub fn start_server(&mut self) {
        let profile = self.profile().clone();

        // a server that runs another profile has to go first: the context
        // lives in the server, so there is no way to change it in place
        if self.info.server.is_some() {
            let running = self.info.server.as_ref().and_then(|s| s.profile.clone());
            let server_vision = self.info.server.as_ref().map(|s| s.vision).unwrap_or(false);
            if running.as_deref() == Some(profile.name.as_str())
                && server_vision == self.config.vision
            {
                self.remember_profile(&profile.name);
                self.say("the server is already running on this profile", false);
                return;
            }
            self.switching = Some(profile.clone());
            self.switching_since = Some(Instant::now());
            self.say(
                format!(
                    "switching to {} - the old server is unloading the model",
                    profile.name
                ),
                true,
            );
            crate::server::ask_to_stop();
            return;
        }

        self.start_the_server(profile);
    }

    /// Finish a switch: when the old server has gone, start the new one.
    pub fn tick(&mut self) {
        if self.switching.is_none() {
            return;
        }
        if crate::sys::server_pid().is_none() {
            let profile = self.switching.take().expect("a profile");
            self.switching_since = None;
            self.info.server = None;
            self.start_the_server(profile);
        } else if self
            .switching_since
            .map(|t| t.elapsed() > std::time::Duration::from_secs(20))
            .unwrap_or(false)
        {
            // it is not going away on its own: make it
            crate::server::kill();
        }
    }

    /// Start a server on this profile.
    fn start_the_server(&mut self, profile: Profile) {
        let warning = if !self.config.active_loras().is_empty() {
            self.info
                .last_error
                .as_deref()
                .filter(|e| {
                    e.to_lowercase().contains("out of memory") || e.contains("VRAM margin")
                })
                .map(|_| {
                    " - the last start did not fit: the adapter and the model do not fit on this card"
                })
        } else {
            None
        };
        match crate::server::start(&self.config, &profile, self.config.vision) {
            Ok(pid) => {
                let image = self.config.vision;
                let output = self.config.opencode_output(&profile);
                let synced = match crate::opencode::sync(
                    profile.ctx,
                    output,
                    image,
                    &self.config.profile_model_id(&profile),
                ) {
                    Ok(()) => format!(" · opencode now allows {} tokens", profile.ctx),
                    Err(e) => format!(" · opencode was not updated: {e}"),
                };
                self.say(
                    format!(
                        "server started (pid {pid}, profile {}){synced} - loading the model{}",
                        profile.name,
                        warning.unwrap_or("")
                    ),
                    true,
                );
                self.refresh();
            }
            Err(e) => self.say(format!("could not start the server: {e}"), false),
        }
    }

    /// Stop the server.
    pub fn stop_server(&mut self) {
        if crate::server::stop() {
            self.say("server stopped", true);
        } else {
            self.say("no server was running", false);
        }
        self.stats = None;
        self.switching = None;
        self.refresh();
    }

    /// Move the pick. The profile it lands on is remembered, so the next
    /// start - of the app or of the server - uses it.
    pub fn select_profile(&mut self, index: usize) {
        if index < self.config.profiles.len() {
            self.selected = index;
            let name = self.config.profiles[index].name.clone();
            self.remember_profile(&name);
            self.say(
                format!("{name} is now the serve profile - it is remembered"),
                true,
            );
        }
    }

    /// Remember a profile as the one the server runs with.
    pub fn remember_profile(&mut self, name: &str) {
        if let Err(e) = self.config.set_serve_profile(name) {
            self.say(format!("could not save the config: {e}"), false);
        }
    }

    /// Turn the vision projector on or off.
    pub fn toggle_vision(&mut self) {
        if self.config.vision && self.config.mmproj_model().is_none() {
            self.say("there is no projector file next to the model", false);
            return;
        }
        let on = !self.config.vision;
        let mut config = self.config.clone();
        if let Err(e) = config.set_vision(on) {
            self.say(format!("could not save the config: {e}"), false);
            return;
        }
        self.config.vision = on;
        let running = self.info.server.as_ref().map(|s| s.vision).unwrap_or(false);
        if running != on {
            self.say(
                format!(
                    "the vision projector is {} - start the server again for it to take",
                    if on { "on" } else { "off" }
                ),
                true,
            );
        } else {
            self.say(
                format!("the vision projector is {}", if on { "on" } else { "off" }),
                true,
            );
        }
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
            self.say(format!("{} is already the model", m.name), false);
            return;
        }
        let mut config = self.config.clone();
        if let Err(e) = config.set_model(&path) {
            self.say(format!("could not save the config: {e}"), false);
            return;
        }
        self.config = config;
        let name = self.config.model_id();
        let running = self.info.server.is_some();
        self.say(
            format!(
                "{name} is now the model - {} the server with it",
                if running { "restart" } else { "start" }
            ),
            true,
        );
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
            self.say(format!("could not save the config: {e}"), false);
            return;
        }
        self.config = config;
        self.say(
            format!(
                "{} is {}",
                a.name,
                if loaded { "left out" } else { "loaded" }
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
            self.say(format!("could not save the config: {e}"), false);
            return;
        }
        self.config = config;
        self.say(
            format!(
                "the adapters are at {} strength",
                crate::config::scale_text(scale)
            ),
            true,
        );
    }

    /// Turn the MTP draft head on or off.
    pub fn toggle_mtp(&mut self) {
        let on = !self.config.mtp;
        let serve = self.config.serve_profile.clone();
        let mut config = self.config.clone();
        // the profile that is about to run follows the switch, so the two
        // never disagree
        if let Some(p) = config.profiles.iter_mut().find(|p| p.name == serve) {
            p.mtp = on;
        }
        if let Err(e) = config.set_mtp(on) {
            self.say(format!("could not save the config: {e}"), false);
            return;
        }
        self.config = config;
        let head = self.config.mtp_model();
        self.say(
            format!(
                "the mtp draft head is {}{}",
                if on { "on" } else { "off" },
                match (on, head) {
                    (true, Some(h)) => format!(
                        " ({} · {} draft)",
                        std::path::Path::new(&h)
                            .file_name()
                            .map(|n| n.to_string_lossy().to_string())
                            .unwrap_or_default(),
                        self.config.mtp_drafts
                    ),
                    _ => String::new(),
                }
            ),
            true,
        );
    }

    // ---- the shell -------------------------------------------------------

    /// The rail on the left: the pages, and the light that says the server is up.
    fn rail(&mut self, cx: &mut Context<Self>) -> impl IntoElement {
        let running = self.server_up();

        let nav = Tab::ALL.into_iter().fold(
            div().flex().flex_col().items_center().gap_1(),
            |nav, tab| nav.child(self.nav_item(tab, cx)),
        );

        div()
            .flex()
            .flex_col()
            .items_center()
            .w(px(theme::RAIL))
            .h_full()
            .flex_shrink_0()
            .bg(theme::surface())
            .border_r_1()
            .border_color(theme::border())
            // the pages
            .child(
                div()
                    .flex_1()
                    .flex()
                    .flex_col()
                    .items_center()
                    .pt_2()
                    .child(nav),
            )
            // the server light
            .child(
                div()
                    .flex()
                    .flex_col()
                    .items_center()
                    .gap_1()
                    .pb_3()
                    .child(widgets::lamp(if running {
                        theme::ok()
                    } else {
                        theme::text_muted()
                    }))
                    .child(
                        div()
                            .text_size(px(12.))
                            .font_family(theme::MONO)
                            .text_color(theme::text_muted())
                            .child(if running { "up" } else { "off" }),
                    ),
            )
    }

    /// One entry in the rail.
    fn nav_item(&mut self, tab: Tab, cx: &mut Context<Self>) -> impl IntoElement {
        let active = self.tab == tab;
        div()
            .flex()
            .items_center()
            .justify_center()
            .w(px(32.))
            .h(px(32.))
            .rounded(px(theme::RADIUS_CONTROL))
            .bg(if active {
                theme::surface_active()
            } else {
                gpui::transparent_black()
            })
            .hover(|style| style.bg(theme::surface_raised()))
            .child(
                Button::new(format!("nav-{}", tab.title()))
                    .ghost()
                    .compact()
                    .w_full()
                    .h_full()
                    .icon(
                        Icon::new(tab.icon())
                            .size(px(widgets::ICON))
                            .text_color(if active {
                                theme::text()
                            } else {
                                theme::text_dim()
                            }),
                    )
                    .tooltip(tab.title())
                    .on_click(cx.listener(move |this, _, _window, cx| {
                        this.tab = tab;
                        cx.notify();
                    })),
            )
    }

    /// The bar over the page: what the page is, and what you can do to it.
    fn topbar(&mut self, cx: &mut Context<Self>) -> impl IntoElement {
        let live = self.server_up();

        div()
            .flex()
            .items_center()
            .justify_between()
            .gap_4()
            .h(px(theme::TOPBAR))
            .px_4()
            .flex_shrink_0()
            .border_b_1()
            .border_color(theme::border())
            .child(
                div()
                    .flex()
                    .items_baseline()
                    .gap_2()
                    .min_w_0()
                    .child(
                        div()
                            .text_size(px(15.))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(theme::text())
                            .child(self.tab.title()),
                    )
                    .child(
                        div()
                            .text_size(px(12.))
                            .truncate()
                            .text_color(theme::text_muted())
                            .child(self.tab.subtitle()),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(if live {
                        Button::new("stop-server")
                            .danger()
                            .compact()
                            .icon(Icon::new(IconName::Square))
                            .label("Stop")
                            .on_click(cx.listener(|this, _, _window, cx| {
                                this.stop_server();
                                cx.notify();
                            }))
                    } else {
                        Button::new("start-server")
                            .primary()
                            .compact()
                            .shadow(theme::hard_shadow())
                            .icon(Icon::new(IconName::Play))
                            .label("Start")
                            .on_click(cx.listener(|this, _, _window, cx| {
                                this.start_server();
                                cx.notify();
                            }))
                    })
                    .child(
                        Button::new("refresh")
                            .ghost()
                            .compact()
                            .icon(Icon::new(IconName::RefreshCw))
                            .tooltip("Look at the machine again")
                            .on_click(cx.listener(|this, _, _window, cx| {
                                this.refresh();
                                this.say("looked at the machine again", true);
                                cx.notify();
                            })),
                    ),
            )
    }

    /// The line at the bottom: what is running now, and what happened last.
    fn statusbar(&mut self, _cx: &mut Context<Self>) -> impl IntoElement {
        let live = self.server_up();
        let busy = self.stats.as_ref().map(|s| s.busy).unwrap_or(false);
        let (message, ok) = match &self.status {
            Some((message, ok)) => (message.clone(), *ok),
            None => (String::new(), true),
        };
        let tone = if ok { theme::ok() } else { theme::warn() };

        let known = self.info.vram_total > 0;
        let state = if busy {
            "working"
        } else if live {
            "live"
        } else if !known {
            "starting"
        } else {
            "offline"
        };

        let profile = self.running_profile().name.clone();
        let ctx = self
            .stats
            .as_ref()
            .map(|s| s.ctx)
            .or_else(|| {
                self.info
                    .server
                    .as_ref()
                    .and_then(|s| s.ctx)
                    .map(|c| c as u64)
            })
            .unwrap_or(0);
        let tok = self.live_tok_s;
        // the card belongs to the model, so the number is what is left of
        // it: the driver holds a piece of it for itself, and that is
        // not ours to give away
        let vram = if known {
            format!("{} MiB free", widgets::count(self.info.vram_free()))
        } else {
            "—".to_string()
        };
        let addr = self.config.addr.clone();
        // the link to the card: it only means something while the card is
        // working, so it shows up then and stays out of the way otherwise
        let gen_now = crate::sys::num(&self.info.pcie_gen_now);
        let capable = self.info.pcie_gen_capable;
        let slow = self.info.gpu_util >= 50 && capable > 0 && gen_now > 0 && gen_now < capable;
        let link = if gen_now == 0 {
            String::new()
        } else {
            format!("gen{gen_now}")
        };
        let link_color = if slow {
            theme::warn()
        } else {
            theme::text_muted()
        };

        let num = |text: String, color: Hsla| {
            div()
                .text_size(px(12.))
                .font_family(theme::MONO)
                .text_color(color)
                .child(text)
        };
        let sep = || {
            div()
                .text_size(px(12.))
                .font_family(theme::MONO)
                .text_color(theme::text_muted())
                .child("·")
        };

        div()
            .flex()
            .items_center()
            .justify_between()
            .gap_4()
            .h(px(theme::STATUSBAR))
            .px_4()
            .flex_shrink_0()
            .border_t_1()
            .border_color(theme::border())
            .bg(theme::surface())
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .min_w_0()
                    .overflow_hidden()
                    .child(widgets::lamp(if live {
                        theme::ok()
                    } else {
                        theme::text_muted()
                    }))
                    .child(num(state.to_string(), theme::text_dim()))
                    .child(sep())
                    .child(num(profile, theme::text()))
                    .child(sep())
                    .child(num(
                        if ctx == 0 {
                            "—".to_string()
                        } else {
                            ctx_text(ctx)
                        },
                        theme::text_dim(),
                    ))
                    .child(sep())
                    .child(num(
                        widgets::rate(tok),
                        if tok > 0.0 {
                            theme::accent()
                        } else {
                            theme::text_muted()
                        },
                    ))
                    .child(sep())
                    .child(num(vram, theme::text_muted()))
                    .when(!link.is_empty(), |d| {
                        d.child(sep()).child(num(link.clone(), link_color))
                    })
                    .child(sep())
                    .child(num(addr, theme::text_muted())),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .min_w_0()
                    .when(!message.is_empty(), |d| d.child(widgets::lamp(tone)))
                    .child(
                        div()
                            .text_size(px(12.))
                            .truncate()
                            .text_color(theme::text_dim())
                            .child(message),
                    ),
            )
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
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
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
                    .child("· RustinStrata on your own card"),
            );

        div()
            .size_full()
            .bg(theme::bg())
            .overflow_hidden()
            // the pixel face is set here, on the root, so that every word in
            // the window is set in it: the parts of the kit that draw their
            // own text inherit it too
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
                                .child(self.statusbar(cx)),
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

/// The colour a quality should have: a high quality is a good thing.
pub fn quality_color(pct: f64) -> Hsla {
    theme::quality_color(pct)
}

/// Stop the poller when the window goes away.
impl Drop for Brain {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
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

    // the page behind the mark, the same brown the window sits on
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
