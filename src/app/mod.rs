//! The window: the state of the tool, the shell around the pages, and the pages.

pub mod doctor;
mod live;
pub mod logs;
pub mod models;
pub mod poller;
pub mod power;
pub mod profiles;
pub mod requests;
pub mod tune;
pub mod widgets;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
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
    Tune,
    Models,
    Power,
    Requests,
    Logs,
    Doctor,
}

impl Tab {
    pub const ALL: [Tab; 7] = [
        Tab::Profiles,
        Tab::Tune,
        Tab::Models,
        Tab::Power,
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
            Tab::Tune => "Tune",
            Tab::Models => "Models",
            Tab::Power => "Power",
            Tab::Requests => "Requests",
            Tab::Logs => "Logs",
            Tab::Doctor => "Doctor",
        }
    }
}

pub(super) struct PendingOpenCode {
    pid: u32,
    target: crate::opencode::Target,
    started_at: Instant,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BrowseTarget {
    ModelFile,
    DraftFile,
    MmprojFile,
    AddFolder,
    SetModelsDir,
    SetLoraDir,
}

pub(super) struct ModelEditor {
    pub original_path: Option<String>,
    pub path_input: Entity<gpui_component::input::InputState>,
    pub name_input: Entity<gpui_component::input::InputState>,
    pub draft_input: Entity<gpui_component::input::InputState>,
    pub mmproj_input: Entity<gpui_component::input::InputState>,
    pub engine: Option<String>,
    pub draft_is_mtp: bool,
    pub swa_full: Option<bool>,
}

/// Shared state for the seven pages.
pub struct Brain {
    config: Config,
    tab: Tab,
    info: SysInfo,
    probed: bool,
    stats: Option<Stats>,
    live: live::Live,
    models: Vec<Model>,
    adapters: Vec<Adapter>,
    editing_model: Option<ModelEditor>,
    selected: usize,
    profile_order: profiles::Order,
    profile_scroll: gpui::ScrollHandle,
    reveal_profile: bool,
    last_height: gpui::Pixels,
    editing_profile: Option<Profile>,
    editing_original_name: Option<String>,
    editing_auto_name: bool,
    profile_name_input: Entity<gpui_component::input::InputState>,
    _profile_name_subscription: gpui::Subscription,
    tune: tune::TuneState,
    status: Option<(String, bool, Instant)>,
    power_applying: bool,
    stopping: bool,
    switching: Option<Profile>,
    pending_opencode: Option<PendingOpenCode>,
    opencode_active: bool,
    saw_not_ready: bool,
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
    found_tx: async_channel::Sender<poller::Found>,
}

impl Brain {
    pub fn new(
        config: Config,
        filter_input: Entity<gpui_component::input::InputState>,
        profile_name_input: Entity<gpui_component::input::InputState>,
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
        let profile_name_subscription = cx.subscribe(&profile_name_input, |this, _, event, cx| {
            if matches!(event, gpui_component::input::InputEvent::Change) {
                let text = this.profile_name_input.read(cx).value().to_string();
                if let Some(ref mut d) = this.editing_profile
                    && d.name != text
                {
                    d.name = text;
                    this.editing_auto_name = false;
                    cx.notify();
                }
            }
        });

        let (tx, rx) = async_channel::bounded(64);
        let work = poller::start(config.clone(), tx.clone())?;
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

        let mut tune = tune::TuneState::default();
        if let Some(entry) = crate::tuner::load_tune_history(&config.model_path()) {
            tune.load_history(entry);
        }

        Ok(Self {
            config,
            tab,
            info: SysInfo::default(),
            probed: false,
            stats: None,
            live: live::Live::default(),
            models,
            adapters,
            editing_model: None,
            selected,
            profile_order: profiles::Order::Profile,
            profile_scroll: gpui::ScrollHandle::new(),
            reveal_profile: true,
            last_height: px(0.),
            editing_profile: None,
            editing_original_name: None,
            editing_auto_name: false,
            profile_name_input,
            _profile_name_subscription: profile_name_subscription,
            tune,
            status: None,
            power_applying: false,
            stopping: false,
            switching: None,
            pending_opencode: None,
            opencode_active: crate::opencode::has_backup(),
            saw_not_ready: false,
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
            found_tx: tx,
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
                if let Some(stats) = self.stats.clone() {
                    if stats.is_ready() {
                        if self
                            .pending_opencode
                            .as_ref()
                            .is_some_and(|p| at >= p.started_at)
                        {
                            let pending = self.pending_opencode.take().unwrap();
                            self.saw_not_ready = false;
                            if self.config.opencode_auto {
                                let target = crate::opencode::Target {
                                    addr: pending.target.addr,
                                    ctx: if stats.ctx > 0 {
                                        stats.ctx as u32
                                    } else {
                                        pending.target.ctx
                                    },
                                    output: pending.target.output,
                                    image: pending.target.image,
                                    model_id: if !stats.model.is_empty() {
                                        stats.model
                                    } else {
                                        pending.target.model_id
                                    },
                                };
                                match self.apply_opencode(&target) {
                                    Ok(()) => self.say(
                                        format!("Ready · OpenCode → strata/{}", target.model_id),
                                        true,
                                    ),
                                    Err(e) => self
                                        .say(format!("Ready · OpenCode config failed: {e}"), false),
                                }
                            }
                        } else if self.saw_not_ready
                            && self.pending_opencode.is_none()
                            && self.info.server.is_some()
                        {
                            self.saw_not_ready = false;
                            if self.config.opencode_auto && !self.opencode_active {
                                let target = self.current_opencode_target(&stats);
                                match self.apply_opencode(&target) {
                                    Ok(()) => self.say(
                                        format!("Ready · OpenCode → strata/{}", target.model_id),
                                        true,
                                    ),
                                    Err(e) => self
                                        .say(format!("Ready · OpenCode config failed: {e}"), false),
                                }
                            }
                        }
                    } else {
                        self.saw_not_ready = true;
                    }
                }
            }
            Found::Machine(info) => {
                let was_up = self.info.server.is_some();
                self.opencode_active = crate::opencode::has_backup();
                let exited_before_ready = self.pending_opencode.as_ref().is_some_and(|p| {
                    p.started_at.elapsed() >= std::time::Duration::from_secs(2)
                        && info.server.is_none()
                        && !crate::sys::is_pid_running(p.pid)
                });
                if exited_before_ready {
                    self.pending_opencode = None;
                    self.say(
                        "Server exited before becoming ready. Check Logs for details.",
                        false,
                    );
                }
                self.info = *info;
                self.probed = true;
                if self.info.server.is_none() {
                    self.saw_not_ready = true;
                    if was_up && !self.stopping {
                        self.clear_stats();
                        self.pending_opencode = None;
                        if self.opencode_active {
                            match self.revert_opencode() {
                                Ok(true) => self.say(
                                    "Server exited · OpenCode reverted. Check Logs for details.",
                                    false,
                                ),
                                Ok(false) => {
                                    self.say("Server exited. Check Logs for details.", false);
                                }
                                Err(e) => self.say(
                                    format!("Server exited · OpenCode revert failed: {e}"),
                                    false,
                                ),
                            }
                        } else {
                            self.say("Server exited. Check Logs for details.", false);
                        }
                    } else if !self.stopping
                        && self.pending_opencode.is_none()
                        && self.stats.is_none()
                        && self.opencode_active
                    {
                        match self.revert_opencode() {
                            Ok(true) => {
                                self.say("Server offline · OpenCode reverted to last config", true);
                            }
                            Err(e) => self.say(
                                format!("Server offline · OpenCode revert failed: {e}"),
                                false,
                            ),
                            Ok(false) => {}
                        }
                    }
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
                self.pending_opencode = None;
                let next = self.switching.take();
                if let Err(e) = result {
                    self.say(format!("Could not stop server. {e}"), false);
                    return;
                }
                self.clear_stats();
                self.info.server = None;
                self.saw_not_ready = true;
                let reverted = if self.opencode_active {
                    Some(self.revert_opencode())
                } else {
                    None
                };
                if let Some(profile) = next {
                    self.start_the_server(profile);
                } else {
                    match reverted {
                        Some(Ok(true)) => self.say("Server stopped · OpenCode reverted", true),
                        Some(Err(e)) => self.say(
                            format!("Server stopped · OpenCode revert failed: {e}"),
                            false,
                        ),
                        _ => self.say("Server stopped", true),
                    }
                }
            }
            Found::Tune(event) => {
                let finished = match &event {
                    crate::tuner::TuneEvent::Finished { summary, ok, .. } => {
                        Some((summary.clone(), *ok))
                    }
                    _ => None,
                };
                if let crate::tuner::TuneEvent::ProfilesSynced(ref profiles) = event {
                    let current_name = self.profile().name.clone();
                    self.config.profiles = profiles.clone();
                    self.selected = self
                        .config
                        .profiles
                        .iter()
                        .position(|p| p.name == current_name)
                        .unwrap_or(0);
                }
                if let Some(updated) = self.tune.apply(event) {
                    let current_name = self.profile().name.clone();
                    if let Some(gpu) = updated.tuned_gpu.clone() {
                        self.config.gpu_profile = gpu;
                    }
                    let idx = self.config.upsert_profile(updated);
                    if let Some(pos) = self
                        .config
                        .profiles
                        .iter()
                        .position(|p| p.name == current_name)
                    {
                        self.selected = pos;
                    } else {
                        self.selected = idx;
                    }
                }
                if let Some((summary, ok)) = finished {
                    self.doctor_at = None;
                    self.say(summary, ok);
                    let _ = self
                        .work
                        .send(poller::Work::Refresh(Box::new(self.config.clone())));
                }
            }
            Found::PowerApplied(result) => {
                self.power_applying = false;
                match result {
                    Ok(msg) => self.say(msg, true),
                    Err(e) => self.say(format!("{e}"), false),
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
        self.opencode_active = crate::opencode::has_backup();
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

    fn current_opencode_target(&self, stats: &Stats) -> crate::opencode::Target {
        let profile = self
            .info
            .server
            .as_ref()
            .and_then(|s| s.profile.as_deref())
            .and_then(|name| self.config.profile(name))
            .unwrap_or_else(|| self.profile());
        let ctx = if stats.ctx > 0 {
            stats.ctx as u32
        } else {
            self.info
                .server
                .as_ref()
                .and_then(|s| s.ctx)
                .unwrap_or(profile.ctx)
        };
        let image = self
            .info
            .server
            .as_ref()
            .map(|s| s.vision)
            .unwrap_or_else(|| self.vision_enabled());
        let model_id = if !stats.model.is_empty() {
            stats.model.clone()
        } else {
            self.config.profile_model_id(profile)
        };
        crate::opencode::Target {
            addr: self.config.addr.clone(),
            ctx,
            output: self.config.opencode_output(profile),
            image,
            model_id,
        }
    }

    fn apply_opencode(&mut self, target: &crate::opencode::Target) -> anyhow::Result<()> {
        let res = crate::opencode::apply(target);
        self.opencode_active = crate::opencode::has_backup();
        self.doctor_at = None;
        if res.is_ok() {
            crate::opencode::reload_async();
        }
        res
    }

    fn revert_opencode(&mut self) -> anyhow::Result<bool> {
        let res = crate::opencode::revert();
        self.opencode_active = crate::opencode::has_backup();
        self.doctor_at = None;
        if matches!(res, Ok(true)) {
            crate::opencode::reload_async();
        }
        res
    }

    pub fn toggle_opencode_auto(&mut self) {
        let on = !self.config.opencode_auto;
        let mut config = self.config.clone();
        if let Err(e) = config.set_opencode_auto(on) {
            self.say(format!("Could not save settings. {e}"), false);
            return;
        }
        self.config = config;
        self.doctor_at = None;

        if on && let Some(st) = self.stats.clone().filter(|s| s.is_ready()) {
            let target = self.current_opencode_target(&st);
            match self.apply_opencode(&target) {
                Ok(()) => self.say(
                    format!("OpenCode auto-config enabled · strata/{}", target.model_id),
                    true,
                ),
                Err(e) => self.say(
                    format!("OpenCode auto-config enabled · sync failed: {e}"),
                    false,
                ),
            }
        } else if !on && self.opencode_active {
            match self.revert_opencode() {
                Ok(true) => self.say(
                    "OpenCode auto-config disabled · Reverted to last config",
                    true,
                ),
                Ok(false) => self.say("OpenCode auto-config disabled", true),
                Err(e) => self.say(
                    format!("OpenCode auto-config disabled · revert failed: {e}"),
                    false,
                ),
            }
        } else {
            self.say(
                if on {
                    "OpenCode auto-config enabled"
                } else {
                    "OpenCode auto-config disabled"
                },
                true,
            );
        }
    }

    fn start_the_server(&mut self, profile: Profile) {
        let vision = self.config.vision && self.config.profile_mmproj_model(&profile).is_some();
        match crate::server::start(&self.config, &profile, vision) {
            Ok(pid) => {
                let target = crate::opencode::Target {
                    addr: self.config.addr.clone(),
                    ctx: profile.ctx,
                    output: self.config.opencode_output(&profile),
                    image: vision,
                    model_id: self.config.profile_model_id(&profile),
                };
                self.pending_opencode = Some(PendingOpenCode {
                    pid,
                    target,
                    started_at: Instant::now(),
                });
                self.saw_not_ready = true;
                self.say(
                    format!("Loading {} · PID {pid}", display_name(&profile.name)),
                    true,
                );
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
        self.pending_opencode = None;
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
        self.editing_profile = None;
        self.editing_original_name = None;
        self.editing_auto_name = false;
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
        self.select_model_path(&path, None);
    }

    fn select_model_path(&mut self, path: &str, custom_msg: Option<String>) {
        let mut config = self.config.clone();
        let created = match config.set_model(path) {
            Ok(created) => created,
            Err(e) => {
                self.say(format!("Could not save settings. {e}"), false);
                return;
            }
        };
        if created {
            // a model seen for the first time gets its own profile matrix
            let hw = crate::tuner::HardwareProfile::from_sys(&self.info, &config);
            let opts = crate::tuner::TuneOptions::from_config(&config);
            let generated = crate::tuner::generate_profiles(&hw, &opts);
            config.apply_generated_profiles(generated, hw.gpu_name.clone(), true);
            if let Err(e) = config.save() {
                self.say(format!("Could not save generated profiles. {e}"), false);
                return;
            }
        }
        self.selected = config
            .profiles
            .iter()
            .position(|p| p.name == config.serve_profile)
            .unwrap_or(0);
        self.reveal_profile = true;
        self.editing_profile = None;
        self.editing_original_name = None;
        self.editing_auto_name = false;
        self.config = config;
        self.doctor_at = None;
        if !self.tune.running {
            if let Some(entry) = crate::tuner::load_tune_history(&self.config.model_path()) {
                self.tune.load_history(entry);
            } else {
                self.tune.clear_history();
            }
        }
        let _ = self
            .work
            .send(poller::Work::Refresh(Box::new(self.config.clone())));
        let name = self.config.model_id();
        self.say(
            custom_msg.unwrap_or_else(|| format!("Selected {name}")),
            true,
        );
    }

    /// Open the inline editor to add a new GGUF model from anywhere on disk.
    pub fn begin_add_model(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let path_input = cx.new(|cx| {
            gpui_component::input::InputState::new(window, cx).placeholder("/path/to/model.gguf")
        });
        let name_input = cx.new(|cx| {
            gpui_component::input::InputState::new(window, cx).placeholder("Auto (from filename)")
        });
        let draft_input = cx.new(|cx| {
            gpui_component::input::InputState::new(window, cx)
                .placeholder("Auto-detect companion (optional)")
        });
        let mmproj_input = cx.new(|cx| {
            gpui_component::input::InputState::new(window, cx)
                .placeholder("Auto-detect mmproj (optional)")
        });
        self.editing_model = Some(ModelEditor {
            original_path: None,
            path_input,
            name_input,
            draft_input,
            mmproj_input,
            engine: None,
            draft_is_mtp: true,
            swa_full: None,
        });
    }

    /// Open the inline editor to configure an existing discovered or custom model.
    pub fn begin_edit_model(&mut self, path: String, window: &mut Window, cx: &mut Context<Self>) {
        let norm = crate::models::first_shard(std::path::Path::new(&path));
        let entry = self
            .config
            .model_entry(std::path::Path::new(&norm))
            .cloned()
            .unwrap_or_else(|| crate::config::ModelEntry {
                path: norm.clone(),
                ..crate::config::ModelEntry::default()
            });
        let (draft_val, draft_is_mtp) = if let Some(ref mtp) = entry.mtp_model {
            (mtp.clone(), true)
        } else if let Some(ref d) = entry.draft_model {
            (d.clone(), false)
        } else {
            let is_llama = self.config.engine_for_model(std::path::Path::new(&norm))
                == crate::server::Engine::LlamaServer;
            (String::new(), !is_llama)
        };
        let path_val = entry.path.clone();
        let name_val = entry.name.clone().unwrap_or_default();
        let mmproj_val = entry.mmproj_model.clone().unwrap_or_default();

        let path_input = cx.new(|cx| {
            gpui_component::input::InputState::new(window, cx)
                .placeholder("/path/to/model.gguf")
                .default_value(path_val)
        });
        let name_input = cx.new(|cx| {
            gpui_component::input::InputState::new(window, cx)
                .placeholder("Auto (from filename)")
                .default_value(name_val)
        });
        let draft_input = cx.new(|cx| {
            gpui_component::input::InputState::new(window, cx)
                .placeholder("Auto-detect companion (optional)")
                .default_value(draft_val)
        });
        let mmproj_input = cx.new(|cx| {
            gpui_component::input::InputState::new(window, cx)
                .placeholder("Auto-detect mmproj (optional)")
                .default_value(mmproj_val)
        });
        self.editing_model = Some(ModelEditor {
            original_path: Some(norm),
            path_input,
            name_input,
            draft_input,
            mmproj_input,
            engine: entry.normalized_engine().map(str::to_string),
            draft_is_mtp,
            swa_full: entry.swa_full,
        });
    }

    pub fn cancel_edit_model(&mut self) {
        self.editing_model = None;
    }

    /// Open the OS native file or folder picker for a model, companion, or scan folder.
    pub(super) fn browse_path(
        &mut self,
        target: BrowseTarget,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let (files, directories, title) = match target {
            BrowseTarget::ModelFile => (true, false, "Select GGUF model file"),
            BrowseTarget::DraftFile => (true, false, "Select MTP / Draft GGUF file"),
            BrowseTarget::MmprojFile => (true, false, "Select vision mmproj GGUF file"),
            BrowseTarget::AddFolder => (false, true, "Add folder to scan for GGUF models"),
            BrowseTarget::SetModelsDir => (false, true, "Choose primary models folder"),
            BrowseTarget::SetLoraDir => (false, true, "Choose LoRA adapters folder"),
        };
        let rx = cx.prompt_for_paths(gpui::PathPromptOptions {
            files,
            directories,
            multiple: false,
            prompt: Some(title.into()),
        });
        cx.spawn_in(window, async move |this, cx| match rx.await {
            Ok(Ok(Some(paths))) => {
                if let Some(picked) = paths.into_iter().next() {
                    let _ = this.update_in(cx, |this, window, cx| {
                        this.apply_browsed_path(target, picked, window, cx);
                        cx.notify();
                    });
                }
            }
            Ok(Err(e)) => {
                let _ = this.update_in(cx, |this, _, cx| {
                    this.say(
                        format!("File picker unavailable ({e}) — paste the path directly"),
                        false,
                    );
                    cx.notify();
                });
            }
            _ => {}
        })
        .detach();
    }

    fn apply_browsed_path(
        &mut self,
        target: BrowseTarget,
        picked: std::path::PathBuf,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        match target {
            BrowseTarget::ModelFile => {
                let norm = crate::models::first_shard(&picked);
                if let Some(ref editor) = self.editing_model {
                    editor
                        .path_input
                        .update(cx, |s, cx| s.set_value(norm, window, cx));
                }
            }
            BrowseTarget::DraftFile => {
                let norm = crate::models::first_shard(&picked);
                let is_mtp = picked
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.to_ascii_lowercase().starts_with("mtp-"));
                if let Some(ref mut editor) = self.editing_model {
                    editor.draft_is_mtp = is_mtp;
                    editor
                        .draft_input
                        .update(cx, |s, cx| s.set_value(norm, window, cx));
                }
            }
            BrowseTarget::MmprojFile => {
                let norm = crate::models::first_shard(&picked);
                if let Some(ref editor) = self.editing_model {
                    editor
                        .mmproj_input
                        .update(cx, |s, cx| s.set_value(norm, window, cx));
                }
            }
            BrowseTarget::AddFolder => self.add_models_folder(picked),
            BrowseTarget::SetModelsDir => self.set_models_dir(picked),
            BrowseTarget::SetLoraDir => self.set_lora_dir(picked),
        }
    }

    pub fn save_edited_model(&mut self, cx: &mut Context<Self>) {
        let Some(editor) = self.editing_model.as_ref() else {
            return;
        };
        let raw_path = editor.path_input.read(cx).value().trim().to_string();
        let name_val = editor.name_input.read(cx).value().trim().to_string();
        let draft_val = editor.draft_input.read(cx).value().trim().to_string();
        let mmproj_val = editor.mmproj_input.read(cx).value().trim().to_string();
        let engine = editor.engine.clone();
        let draft_is_mtp = editor.draft_is_mtp;
        let swa_full = editor.swa_full;
        let original_path = editor.original_path.clone();

        if raw_path.is_empty() {
            self.say("Choose or enter a .gguf model path first", false);
            return;
        }
        let abs_path =
            std::path::absolute(&raw_path).unwrap_or_else(|_| std::path::PathBuf::from(&raw_path));
        if !abs_path.is_file() {
            self.say(
                format!("Model file not found: {}", abs_path.display()),
                false,
            );
            return;
        }
        if !abs_path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            self.say("Model file must be a .gguf file", false);
            return;
        }
        if !draft_val.is_empty() && !std::path::Path::new(&draft_val).is_file() {
            self.say(format!("Draft / MTP file not found: {draft_val}"), false);
            return;
        }
        if !mmproj_val.is_empty() && !std::path::Path::new(&mmproj_val).is_file() {
            self.say(format!("Vision mmproj file not found: {mmproj_val}"), false);
            return;
        }

        let norm_path = crate::models::first_shard(&abs_path);
        let resolved_is_llama = match engine.as_deref() {
            Some("llama-server") | Some("llama-puli") => true,
            Some("rustingstrata") => false,
            _ => {
                crate::server::Engine::for_model(std::path::Path::new(&norm_path))
                    == crate::server::Engine::LlamaServer
            }
        };
        let (mtp_model, draft_model) = if draft_val.is_empty() {
            (None, None)
        } else if !resolved_is_llama && draft_is_mtp {
            (Some(draft_val), None)
        } else {
            (None, Some(draft_val))
        };

        let entry = crate::config::ModelEntry {
            path: norm_path.clone(),
            name: (!name_val.is_empty()).then_some(name_val),
            engine,
            mtp_model,
            draft_model,
            mmproj_model: (!mmproj_val.is_empty()).then_some(mmproj_val),
            swa_full: resolved_is_llama.then_some(swa_full).flatten(),
        };

        let mut config = self.config.clone();
        if let Some(ref orig) = original_path
            && orig != &norm_path
        {
            let _ = config.remove_model_entry(orig);
        }
        let saved_path = match config.upsert_model_entry(entry) {
            Ok(p) => p,
            Err(e) => {
                self.say(format!("Could not save model. {e}"), false);
                return;
            }
        };

        let is_new = original_path.is_none();
        self.config = config;
        self.models = self.config.found();
        self.adapters = self.config.found_adapters();
        self.editing_model = None;
        self.selected = self
            .config
            .profiles
            .iter()
            .position(|p| p.name == self.config.serve_profile)
            .unwrap_or(0);
        self.doctor_at = None;

        let display = self
            .config
            .model_display_name(std::path::Path::new(&saved_path));
        if is_new && self.config.model_path() != saved_path {
            self.select_model_path(&saved_path, Some(format!("Added and selected {display}")));
        } else {
            let _ = self
                .work
                .send(poller::Work::Refresh(Box::new(self.config.clone())));
            self.say(
                if is_new {
                    format!("Added {display}")
                } else {
                    format!("Updated {display}")
                },
                true,
            );
        }
    }

    pub fn remove_edited_model(&mut self) {
        let Some(orig) = self
            .editing_model
            .as_ref()
            .and_then(|e| e.original_path.clone())
        else {
            return;
        };
        let was_custom_only = self
            .config
            .is_custom_only_model(std::path::Path::new(&orig));
        let display = self.config.model_display_name(std::path::Path::new(&orig));
        let mut config = self.config.clone();
        match config.remove_model_entry(&orig) {
            Ok(true) => {
                self.config = config;
                self.models = self.config.found();
                self.adapters = self.config.found_adapters();
                self.editing_model = None;
                self.selected = self
                    .config
                    .profiles
                    .iter()
                    .position(|p| p.name == self.config.serve_profile)
                    .unwrap_or(0);
                self.doctor_at = None;
                let _ = self
                    .work
                    .send(poller::Work::Refresh(Box::new(self.config.clone())));
                self.say(
                    if was_custom_only {
                        format!("Removed {display}")
                    } else {
                        format!("Reset overrides for {display}")
                    },
                    true,
                );
            }
            Ok(false) => {
                self.editing_model = None;
                self.say("No saved overrides to clear", true);
            }
            Err(e) => self.say(format!("Could not remove model. {e}"), false),
        }
    }

    pub fn rescan_models(&mut self) {
        self.models = self.config.found();
        self.adapters = self.config.found_adapters();
        self.doctor_at = None;
        let _ = self
            .work
            .send(poller::Work::Refresh(Box::new(self.config.clone())));
        let base_count = self
            .models
            .iter()
            .filter(|m| m.kind == crate::models::Kind::Base)
            .count();
        self.say(
            format!(
                "Found {base_count} model(s) · {} adapter(s)",
                self.adapters.len()
            ),
            true,
        );
    }

    pub fn add_models_folder(&mut self, dir: std::path::PathBuf) {
        if !dir.is_dir() {
            self.say(format!("Folder not found: {}", dir.display()), false);
            return;
        }
        let path = dir.to_string_lossy().to_string();
        let mut config = self.config.clone();
        match config.add_extra_models_dir(&path) {
            Ok(true) => {
                self.config = config;
                self.models = self.config.found();
                self.doctor_at = None;
                let _ = self
                    .work
                    .send(poller::Work::Refresh(Box::new(self.config.clone())));
                let base_count = self
                    .models
                    .iter()
                    .filter(|m| m.kind == crate::models::Kind::Base)
                    .count();
                self.say(
                    format!("Added folder {path} ({base_count} models total)"),
                    true,
                );
            }
            Ok(false) => self.say("Folder is already scanned", true),
            Err(e) => self.say(format!("Could not add folder. {e}"), false),
        }
    }

    pub fn remove_models_folder(&mut self, dir: String) {
        let mut config = self.config.clone();
        match config.remove_extra_models_dir(&dir) {
            Ok(true) => {
                self.config = config;
                self.models = self.config.found();
                self.doctor_at = None;
                let _ = self
                    .work
                    .send(poller::Work::Refresh(Box::new(self.config.clone())));
                self.say(format!("Removed folder {dir}"), true);
            }
            Ok(false) => {}
            Err(e) => self.say(format!("Could not remove folder. {e}"), false),
        }
    }

    pub fn set_models_dir(&mut self, dir: std::path::PathBuf) {
        if !dir.is_dir() {
            self.say(format!("Folder not found: {}", dir.display()), false);
            return;
        }
        let path = dir.to_string_lossy().to_string();
        let mut config = self.config.clone();
        if let Err(e) = config.set_models_dir(&path) {
            self.say(format!("Could not save models folder. {e}"), false);
            return;
        }
        self.config = config;
        self.models = self.config.found();
        self.doctor_at = None;
        let _ = self
            .work
            .send(poller::Work::Refresh(Box::new(self.config.clone())));
        self.say(format!("Primary models folder set to {path}"), true);
    }

    pub fn set_lora_dir(&mut self, dir: std::path::PathBuf) {
        if !dir.is_dir() {
            self.say(format!("Folder not found: {}", dir.display()), false);
            return;
        }
        let path = dir.to_string_lossy().to_string();
        let mut config = self.config.clone();
        if let Err(e) = config.set_lora_dir(&path) {
            self.say(format!("Could not save LoRA folder. {e}"), false);
            return;
        }
        self.config = config;
        self.adapters = self.config.found_adapters();
        let _ = self
            .work
            .send(poller::Work::Refresh(Box::new(self.config.clone())));
        self.say(
            format!(
                "LoRA folder set to {path} ({} adapters)",
                self.adapters.len()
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

    /// Update and persist the active model's default sampling parameters.
    pub fn update_sampling(
        &mut self,
        msg: impl Into<String>,
        f: impl FnOnce(&mut crate::config::SamplingConfig),
    ) {
        let mut sampling = self.config.sampling.clone();
        f(&mut sampling);
        let mut config = self.config.clone();
        if let Err(e) = config.set_sampling(sampling) {
            self.say(format!("Could not save sampling settings. {e}"), false);
            return;
        }
        self.config = config;
        self.say(msg, true);
    }

    /// Update and persist desired GPU/CPU power limits without applying them yet.
    pub fn update_power(
        &mut self,
        msg: impl Into<String>,
        f: impl FnOnce(&mut crate::config::PowerConfig),
    ) {
        let mut power = self.config.power.clone();
        f(&mut power);
        let mut config = self.config.clone();
        if let Err(e) = config.set_power(power) {
            self.say(format!("Could not save power settings. {e}"), false);
            return;
        }
        self.config = config;
        self.say(msg, true);
    }

    /// Apply saved GPU/CPU power limits via `pkexec` on the background worker thread.
    pub fn apply_power_limits(&mut self) {
        if self.power_applying {
            return;
        }
        let cmds = match crate::power::build_apply_commands(&self.config.power, &self.info.power) {
            Ok(c) => c,
            Err(e) => {
                self.say(format!("{e}"), false);
                return;
            }
        };
        if cmds.is_empty() {
            self.say("No applicable power limits selected", false);
            return;
        }
        if self
            .work
            .send(poller::Work::ApplyPower(
                cmds,
                "Power limits applied".into(),
            ))
            .is_err()
        {
            self.say("Power controls unavailable", false);
            return;
        }
        self.power_applying = true;
        self.say("Applying power limits (authenticate in prompt)…", true);
    }

    /// Restore GPU and CPU hardware power limits to their defaults via `pkexec`.
    pub fn reset_hardware_power(&mut self) {
        if self.power_applying {
            return;
        }
        let cmds = crate::power::build_reset_commands(&self.info.power);
        if cmds.is_empty() {
            self.say("No resettable hardware limits detected", false);
            return;
        }
        let mut config = self.config.clone();
        if let Err(e) = config.set_power(crate::config::PowerConfig::default()) {
            self.say(format!("Could not clear power settings. {e}"), false);
            return;
        }
        self.config = config;
        if self
            .work
            .send(poller::Work::ApplyPower(
                cmds,
                "Hardware power limits reset to defaults".into(),
            ))
            .is_err()
        {
            self.say("Power controls unavailable", false);
            return;
        }
        self.power_applying = true;
        self.say(
            "Resetting hardware power limits (authenticate in prompt)…",
            true,
        );
    }

    /// Turn the draft head (MTP or DFlash) on or off.
    pub fn toggle_mtp(&mut self) {
        let on = !self.config.mtp_enabled(self.profile());
        if on
            && self.config.profile_mtp_model(self.profile()).is_none()
            && self.config.profile_draft_model(self.profile()).is_none()
        {
            self.say("Draft requires an MTP or DFlash draft file", false);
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
        self.say(
            if on {
                "Draft enabled"
            } else {
                "Draft disabled"
            },
            true,
        );
    }

    /// Update desktop VRAM reserve (`--vram-margin`) in MiB.
    pub fn set_vram_margin(&mut self, mb: u64) {
        let cap = self.info.vram_total.saturating_sub(1024);
        let mb = if cap > 0 { mb.min(cap) } else { mb };
        let mut config = self.config.clone();
        if let Err(e) = config.set_vram_margin(mb) {
            self.say(format!("Could not save VRAM reserve. {e}"), false);
            return;
        }
        self.config = config;
        self.doctor_at = None;
        let _ = self
            .work
            .send(poller::Work::Refresh(Box::new(self.config.clone())));
        self.say(
            if mb > 0 {
                format!("Desktop VRAM reserve set to {} MiB", widgets::count(mb))
            } else {
                "Desktop VRAM reserve set to engine default".into()
            },
            true,
        );
    }

    pub fn step_vram_margin(&mut self, delta: i64) {
        let next = (self.config.vram_margin_mb as i64 + delta).max(0) as u64;
        self.set_vram_margin(next);
    }

    pub fn set_ram_margin(&mut self, mb: u64) {
        let mut config = self.config.clone();
        if let Err(e) = config.set_ram_margin(mb) {
            self.say(format!("Could not save RAM reserve. {e}"), false);
            return;
        }
        self.config = config;
        self.say(
            format!("Host RAM reserve set to {} MiB", widgets::count(mb)),
            true,
        );
    }

    pub fn set_renderer(&mut self, renderer: &str) {
        let mut config = self.config.clone();
        if let Err(e) = config.set_renderer(renderer) {
            self.say(format!("Could not save renderer. {e}"), false);
            return;
        }
        self.config = config;
        self.doctor_at = None;
        self.say(
            format!("Window renderer set to {renderer} (restart UI to apply)"),
            true,
        );
    }

    pub fn apply_recommended_reserves(&mut self) {
        let hw = crate::tuner::HardwareProfile::from_sys(&self.info, &self.config);
        let vram = hw.recommended_vram_margin_mb();
        let ram = hw.recommended_ram_margin_mb();
        let renderer = crate::gpu::recommended(hw.has_igpu);
        let mut config = self.config.clone();
        config.vram_margin_mb = vram;
        config.ram_margin_mb = ram;
        config.renderer = renderer.into();
        if let Err(e) = config.save() {
            self.say(format!("Could not save reserves. {e}"), false);
            return;
        }
        self.config = config;
        self.doctor_at = None;
        let _ = self
            .work
            .send(poller::Work::Refresh(Box::new(self.config.clone())));
        self.say(
            format!(
                "Applied reserves: {} MiB VRAM · {} MiB RAM · renderer {renderer}",
                widgets::count(vram),
                widgets::count(ram)
            ),
            true,
        );
    }

    pub fn toggle_tune_kv(&mut self, kv: &str) {
        let mut config = self.config.clone();
        if let Err(e) = config.toggle_tune_kv(kv) {
            self.say(format!("Could not save KV filter. {e}"), false);
            return;
        }
        self.config = config;
        let active = self
            .config
            .enabled_tune_kvs()
            .iter()
            .map(|k| k.to_uppercase())
            .collect::<Vec<_>>()
            .join(", ");
        self.say(format!("Tune KVs: {active}"), true);
    }

    pub fn toggle_tune_context_k(&mut self, ctx_k: u32) {
        let mut config = self.config.clone();
        if let Err(e) = config.toggle_tune_context_k(ctx_k) {
            self.say(format!("Could not save context filter. {e}"), false);
            return;
        }
        self.config = config;
        let count = self.config.enabled_tune_contexts_k().len();
        self.say(format!("Tune contexts: {count} selected"), true);
    }

    pub fn toggle_tune_mtp(&mut self, on_variant: bool) {
        let mut config = self.config.clone();
        if let Err(e) = config.toggle_tune_mtp(on_variant) {
            self.say(format!("Could not save MTP option. {e}"), false);
            return;
        }
        self.config = config;
        let is_llama = self.config.active_engine() == crate::server::Engine::LlamaServer;
        let label = match (self.config.tune_mtp_on, self.config.tune_mtp_off, is_llama) {
            (true, true, true) => "DFlash ON & OFF",
            (true, false, true) => "DFlash ON only",
            (false, _, true) => "DFlash OFF only",
            (true, true, false) => "MTP ON & OFF",
            (true, false, false) => "MTP ON only",
            (false, _, false) => "MTP OFF only",
        };
        self.say(format!("Tune variants: {label}"), true);
    }

    pub fn toggle_tune_host_kv(&mut self) {
        let mut config = self.config.clone();
        let is_llama = config.active_engine() == crate::server::Engine::LlamaServer;
        match config.toggle_tune_host_kv() {
            Ok(on) => {
                self.config = config;
                self.say(
                    if on {
                        if is_llama {
                            "HostKV (--no-kv-offload) enabled"
                        } else {
                            "HostKV (--kv-host all) enabled"
                        }
                    } else {
                        "HostKV disabled"
                    },
                    true,
                );
            }
            Err(e) => self.say(format!("Could not save setting. {e}"), false),
        }
    }

    pub fn toggle_tune_find_max_ctx(&mut self) {
        let mut config = self.config.clone();
        match config.toggle_tune_find_max_ctx() {
            Ok(on) => {
                self.config = config;
                self.say(
                    if on {
                        "Find Max Ctx enabled after Full Matrix"
                    } else {
                        "Find Max Ctx disabled"
                    },
                    true,
                );
            }
            Err(e) => self.say(format!("Could not save setting. {e}"), false),
        }
    }

    pub fn toggle_tune_realistic_prompt(&mut self) {
        let mut config = self.config.clone();
        match config.toggle_tune_realistic_prompt() {
            Ok(on) => {
                self.config = config;
                self.say(
                    if on {
                        "Realistic multi-domain benchmark prompt enabled"
                    } else {
                        "Using rustingstrata built-in benchmark prose"
                    },
                    true,
                );
            }
            Err(e) => self.say(format!("Could not save setting. {e}"), false),
        }
    }

    pub fn update_tune_targets(&mut self, f: impl FnOnce(&mut crate::config::TuneTargets)) {
        let mut targets = self.config.tune_targets.clone();
        f(&mut targets);
        let mut config = self.config.clone();
        if let Err(e) = config.set_tune_targets(targets) {
            self.say(format!("Could not save tune targets. {e}"), false);
            return;
        }
        self.config = config;
        self.say(
            format!("Targets: {}", self.config.tune_targets.summary()),
            true,
        );
    }

    pub fn reset_tune_targets(&mut self) {
        self.update_tune_targets(|t| *t = crate::config::TuneTargets::default());
    }

    pub fn generate_profiles(&mut self, replace: bool) {
        let hw = crate::tuner::HardwareProfile::from_sys(&self.info, &self.config);
        let opts = crate::tuner::TuneOptions::from_config(&self.config);
        let generated = crate::tuner::generate_profiles(&hw, &opts);
        let count = generated.len();
        let mut config = self.config.clone();
        config.apply_generated_profiles(generated, hw.gpu_name.clone(), replace);
        if let Err(e) = config.save() {
            self.say(format!("Could not save generated profiles. {e}"), false);
            return;
        }
        self.selected = config
            .profiles
            .iter()
            .position(|p| p.name == config.serve_profile)
            .unwrap_or(0);
        self.reveal_profile = true;
        self.editing_profile = None;
        self.editing_original_name = None;
        self.editing_auto_name = false;
        self.config = config;
        self.doctor_at = None;
        let _ = self
            .work
            .send(poller::Work::Refresh(Box::new(self.config.clone())));
        self.say(
            format!(
                "Generated {count} profiles for {} ({} AI budget)",
                hw.gpu_name,
                crate::sys::mib(hw.ai_budget_mb)
            ),
            true,
        );
    }

    pub fn start_tune(&mut self, mode: crate::tuner::TuneMode) {
        if self.tune.running || self.stopping {
            return;
        }
        let model_path = self.config.model_path();
        if model_path.is_empty() || !std::path::Path::new(&model_path).is_file() {
            self.say(
                "Model file not ready yet — wait for the GGUF file to arrive",
                false,
            );
            return;
        }
        let cancel = Arc::new(AtomicBool::new(false));
        let title = mode.title();
        self.tune.reset_for(&mode, cancel.clone());
        self.tab = Tab::Tune;
        if let Err(e) = poller::start_tune(
            self.config.clone(),
            mode,
            self.tune.depth,
            cancel,
            self.found_tx.clone(),
        ) {
            self.tune.running = false;
            self.tune.cancel = None;
            self.say(format!("Could not start auto-tune. {e}"), false);
            return;
        }
        self.say(format!("Running {title}…"), true);
    }

    pub fn cancel_tune(&mut self) {
        if let Some(ref cancel) = self.tune.cancel {
            cancel.store(true, Ordering::Relaxed);
            self.say("Cancelling auto-tune…", true);
        }
    }

    pub fn pick_tune_trial(&mut self, index: usize) {
        if self.tune.running || self.stopping {
            return;
        }
        let Some(record) = self.tune.trials.get(index).cloned() else {
            return;
        };
        if !record.ok {
            return;
        }
        let Some(chosen) = record.profile else {
            self.say("This trial has no saved settings to apply", false);
            return;
        };
        let mut chosen = *chosen;
        let mut config = self.config.clone();
        if chosen.name.trim().is_empty() {
            chosen.name = config.unique_auto_name(&chosen, None);
        } else if self.tune.mode_label == crate::tuner::TuneMode::FullSuite.title()
            && let Some(existing) = config
                .profiles
                .iter()
                .find(|p| crate::tuner::is_same_candidate(p, &chosen))
                .map(|p| p.name.clone())
        {
            chosen.name = existing;
        }
        if chosen.mtp
            && (config.profile_mtp_model(&chosen).is_some()
                || config.profile_draft_model(&chosen).is_some())
        {
            config.mtp = true;
        }
        let idx = config.upsert_profile(chosen.clone());
        config.serve_profile = chosen.name.clone();
        if let Some(gpu) = chosen.tuned_gpu.clone().filter(|s| !s.is_empty()) {
            config.gpu_profile = gpu;
        }
        if let Err(e) = config.save() {
            self.say(format!("Could not save selected trial. {e}"), false);
            return;
        }
        self.config = config;
        self.selected = idx;
        self.reveal_profile = true;
        self.editing_profile = None;
        self.editing_original_name = None;
        self.editing_auto_name = false;
        self.tune.best = Some(chosen.clone());
        self.tune.picked_trial = Some(index);
        self.tune.summary = Some((
            format!(
                "Selected {} ({}): {} ctx · {} · chunk {} · {:.1} prefill / {:.1} decode tok/s",
                chosen.name,
                record.label,
                ctx_text(chosen.ctx as u64),
                chosen.kv.to_uppercase(),
                chosen.chunk,
                chosen.prefill_tok_s,
                chosen.decode_tok_s
            ),
            true,
        ));
        let _ = crate::tuner::save_tune_history(&self.config.model_path(), &self.tune.to_history());
        let _ = self
            .work
            .send(poller::Work::Refresh(Box::new(self.config.clone())));
        self.say(
            format!(
                "Selected {} from trial {}",
                display_name(&chosen.name),
                record.label
            ),
            true,
        );
    }

    pub fn clear_tune_history(&mut self) {
        if self.tune.running {
            return;
        }
        self.tune.clear_history();
        let _ = crate::tuner::save_tune_history(&self.config.model_path(), &self.tune.to_history());
        self.say("Cleared tuning monitor history", true);
    }

    pub fn sync_profile_name_input(&mut self, window: &mut gpui::Window, cx: &mut Context<Self>) {
        if let Some(ref d) = self.editing_profile {
            let name = d.name.clone();
            self.profile_name_input
                .update(cx, |state, cx| state.set_value(name, window, cx));
        }
    }

    pub fn apply_auto_profile_name(&mut self, window: &mut gpui::Window, cx: &mut Context<Self>) {
        if !self.editing_auto_name {
            return;
        }
        if let Some(ref draft) = self.editing_profile {
            let auto = self
                .config
                .unique_auto_name(draft, self.editing_original_name.as_deref());
            if let Some(ref mut d) = self.editing_profile {
                d.name = auto;
            }
            self.sync_profile_name_input(window, cx);
        }
    }

    pub fn toggle_editing_auto_name(&mut self, window: &mut gpui::Window, cx: &mut Context<Self>) {
        self.editing_auto_name = !self.editing_auto_name;
        if self.editing_auto_name {
            self.apply_auto_profile_name(window, cx);
        }
    }

    pub fn begin_edit_profile(&mut self, window: &mut gpui::Window, cx: &mut Context<Self>) {
        let p = self.profile().clone();
        self.editing_auto_name = false;
        self.editing_original_name = Some(p.name.clone());
        self.editing_profile = Some(p);
        self.sync_profile_name_input(window, cx);
    }

    pub fn begin_new_profile(&mut self, window: &mut gpui::Window, cx: &mut Context<Self>) {
        let hw = crate::tuner::HardwareProfile::from_sys(&self.info, &self.config);
        let mut draft = Profile {
            ctx: if hw.ai_budget_mb >= 7_000 {
                65536
            } else {
                32768
            },
            kv: if hw.is_llama {
                "q4_0".into()
            } else {
                "q4".into()
            },
            chunk: if hw.ai_budget_mb >= 7_000 { 1024 } else { 512 },
            effort: "high".into(),
            mtp: hw.has_mtp,
            mtp_drafts: hw.has_mtp.then_some(if hw.is_llama { 4 } else { 1 }),
            ple_rows: (!hw.is_llama).then(|| {
                if hw.ram_total_mb >= 24_000 {
                    "auto".into()
                } else {
                    "disk".into()
                }
            }),
            pin: !hw.is_llama && hw.cores >= 6,
            quality_pct: 100.0,
            goal: "custom".into(),
            tuned_gpu: Some(hw.gpu_name),
            ..Profile::default()
        };
        draft.name = self.config.unique_auto_name(&draft, None);
        self.editing_original_name = None;
        self.editing_auto_name = true;
        self.editing_profile = Some(draft);
        self.sync_profile_name_input(window, cx);
    }

    pub fn duplicate_profile(&mut self, window: &mut gpui::Window, cx: &mut Context<Self>) {
        let mut copy = self
            .editing_profile
            .clone()
            .unwrap_or_else(|| self.profile().clone());
        let base = copy.name.clone();
        let mut n = 2usize;
        copy.name = loop {
            let candidate = format!("{base}-{n}");
            if self.config.profile(&candidate).is_none() {
                break candidate;
            }
            n += 1;
        };
        copy.prefill_tok_s = 0.0;
        copy.decode_tok_s = 0.0;
        copy.vram_used_mb = None;
        self.editing_original_name = None;
        self.editing_auto_name = false;
        self.editing_profile = Some(copy);
        self.sync_profile_name_input(window, cx);
        self.say("Editing duplicate — click Save to add", true);
    }

    pub fn cancel_edit_profile(&mut self) {
        self.editing_profile = None;
        self.editing_original_name = None;
        self.editing_auto_name = false;
    }

    pub fn save_edited_profile(&mut self, cx: &mut Context<Self>) {
        let trimmed = self.profile_name_input.read(cx).value().trim().to_string();
        if trimmed.is_empty() {
            self.say("Profile name cannot be empty", false);
            return;
        }
        if self.editing_original_name.as_deref() != Some(trimmed.as_str())
            && self.config.profile(&trimmed).is_some()
        {
            self.say(format!("A profile named '{trimmed}' already exists"), false);
            return;
        }
        let Some(mut draft) = self.editing_profile.take() else {
            return;
        };
        let original = self.editing_original_name.take();
        self.editing_auto_name = false;
        draft.name = trimmed;
        if let Some(orig_name) = original.as_deref()
            && let Some(old) = self.config.profile(orig_name)
        {
            let perf_changed = old.ctx != draft.ctx
                || old.kv != draft.kv
                || old.k != draft.k
                || old.v != draft.v
                || old.chunk != draft.chunk
                || old.mtp != draft.mtp
                || old.mtp_drafts != draft.mtp_drafts
                || old.kv_host != draft.kv_host
                || old.ple_rows != draft.ple_rows
                || old.spec_type != draft.spec_type
                || old.parallel != draft.parallel
                || old.vram_margin_mb != draft.vram_margin_mb
                || old.pin != draft.pin
                || old.prefill_cpu != draft.prefill_cpu
                || old.fast_cpu != draft.fast_cpu;
            if perf_changed {
                draft.prefill_tok_s = 0.0;
                draft.decode_tok_s = 0.0;
                draft.vram_used_mb = None;
                draft.works = true;
            }
        }
        draft.quality_pct = Profile::quality_for_kv(&draft.kv);
        let name = draft.name.clone();
        let mut config = self.config.clone();
        let idx = config.replace_profile(original.as_deref(), draft);
        config.serve_profile = name.clone();
        if let Err(e) = config.save() {
            self.say(format!("Could not save profile. {e}"), false);
            return;
        }
        self.config = config;
        self.selected = idx;
        self.reveal_profile = true;
        self.say(format!("Saved profile {}", display_name(&name)), true);
    }

    pub fn delete_selected_profile(&mut self) {
        let name = self
            .editing_original_name
            .clone()
            .unwrap_or_else(|| self.profile().name.clone());
        let mut config = self.config.clone();
        if !config.remove_profile(&name) {
            self.say("Keep at least one profile", false);
            return;
        }
        if let Err(e) = config.save() {
            self.say(format!("Could not delete profile. {e}"), false);
            return;
        }
        self.editing_profile = None;
        self.editing_original_name = None;
        self.editing_auto_name = false;
        self.selected = config
            .profiles
            .iter()
            .position(|p| p.name == config.serve_profile)
            .unwrap_or(0);
        self.config = config;
        self.say(format!("Deleted {}", display_name(&name)), true);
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
                    .h(px(56.))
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
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .gap_1()
                                            .child(widgets::nav_icon(tab, color))
                                            .when(tab == Tab::Tune && self.tune.running, |d| {
                                                d.child(widgets::lamp(theme::ok()))
                                            }),
                                    )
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
            Tab::Tune => tune::render(self, cx),
            Tab::Models => models::render(self, cx),
            Tab::Power => power::render(self, cx),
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
                    .child(format!(
                        "{}  /  {}",
                        self.config.engine_label_for_model(std::path::Path::new(
                            &self.config.model_path()
                        )),
                        self.config.addr
                    )),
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
