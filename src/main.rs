//! Desktop monitor and CLI for RustingStrata.

mod app;
mod config;
mod gpu;
mod models;
mod opencode;
mod server;
mod stats;
mod sys;
mod theme;

use anyhow::Result;
use gpui::prelude::*;
use gpui::{App, Bounds, Context, WindowBounds, WindowOptions, px, size};
use gpui_component::input::InputState;
use gpui_kit::assets::AllAssets;

use config::{Config, Profile};
use sys::SysInfo;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let command = args.first().map(|s| s.as_str());

    // Handle help and malformed options before touching a running server.
    if matches!(command, Some("help")) || has_flag(&args, "--help") || has_flag(&args, "-h") {
        usage();
        return Ok(());
    }
    if let Some((name, options)) = args.split_first() {
        validate_options(name, options)?;
    }
    match command {
        Some("serve") => return serve(&Cli::new()?, &args[1..]),
        Some("stop") => return stop(),
        Some("status") => return status(&Cli::new()?),
        Some("doctor") => {
            for check in sys::doctor(&Config::load()?) {
                println!("{:<5?}  {} · {}", check.state, check.name, check.detail);
                if let Some(extra) = check.extra.filter(|s| !s.is_empty()) {
                    println!("       {extra}");
                }
            }
            return Ok(());
        }
        Some("--version") | Some("-V") => {
            println!("brain {}", env!("CARGO_PKG_VERSION"));
            return Ok(());
        }
        Some("profiles") => {
            list_profiles(&Cli::new()?);
            return Ok(());
        }
        Some("models") => {
            list_models(&Cli::new()?);
            return Ok(());
        }
        Some("sync") => return sync(&Cli::new()?),
        Some("gui") => return gui(&args[1..]),
        None => {}
        Some(other) => {
            eprintln!("brain: unknown command '{other}'");
            usage();
            std::process::exit(1);
        }
    }

    gui(&args)
}

// ---------------------------------------------------------------------------
// the window
// ---------------------------------------------------------------------------

/// Open the window.
fn gui(args: &[String]) -> Result<()> {
    let config = Config::load()?;
    let (width, height) = app::window_size();

    // the card the window is drawn on. This has to happen before GPUI opens
    // the window, because the Vulkan loader reads the environment when it
    // loads the driver.
    let renderer = gpu::Renderer::from_text(&config.renderer);
    match gpu::select(renderer) {
        gpu::Renderer::Nvidia => eprintln!("brain: NVIDIA renderer"),
        gpu::Renderer::Intel => eprintln!("brain: Intel renderer"),
        gpu::Renderer::Auto => eprintln!("brain: using the session renderer"),
    }

    // the page to open on: "brain gui --page logs"
    let tab = match flag(args, "--page").or_else(|| flag(args, "-p")) {
        Some(name) => match app::Tab::from_name(&name) {
            Some(tab) => tab,
            None => {
                eprintln!("brain: '{name}' is not a page");
                eprintln!("Choose profiles, models, requests, logs or doctor");
                std::process::exit(1);
            }
        },
        None => app::Tab::Profiles,
    };

    gpui_kit::application()
        .with_assets(AllAssets)
        .run(move |cx: &mut App| {
            // the kit's own layers first, then our palette over the top
            gpui_kit::init(cx);
            theme::apply(cx);

            let options = WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(Bounds::centered(
                    None,
                    size(px(width), px(height)),
                    cx,
                ))),
                window_min_size: Some(size(px(720.), px(480.))),
                // the icon of the window is the mark of the app, and the app
                // id points at the entry in the menu, so the taskbar shows
                // the same drawing
                icon: app::window_icon(),
                app_id: Some("brain.desktop".into()),
                ..gpui_component::TitleBar::window_options()
            };

            let config = config.clone();
            gpui_kit::open_window(options, cx, move |window, cx| {
                // the name the window carries outside of itself: the list of
                // windows, the task bar and the switcher show this
                window.set_window_title("Brain");

                // the box the log page filters with
                let filter = cx.new(|cx: &mut Context<InputState>| {
                    InputState::new(window, cx).placeholder("Search logs")
                });
                cx.new(|cx: &mut Context<app::Brain>| {
                    match app::Brain::new(config.clone(), filter, tab, cx) {
                        Ok(brain) => brain,
                        Err(e) => {
                            eprintln!("brain: {e}");
                            std::process::exit(1);
                        }
                    }
                })
            })
            .detach_and_log_err(cx);
            cx.activate(true);
        });
    Ok(())
}

// ---------------------------------------------------------------------------
// the command line
// ---------------------------------------------------------------------------

/// What the commands know about the machine.
struct Cli {
    config: Config,
    info: SysInfo,
}

impl Cli {
    fn new() -> Result<Self> {
        let config = Config::load()?;
        let info = SysInfo::probe(&config);
        Ok(Cli { config, info })
    }

    /// The profile the server starts with.
    fn serve_profile(&self) -> &Profile {
        self.config
            .profile(&self.config.serve_profile)
            .unwrap_or_else(|| self.config.profiles.first().expect("a profile"))
    }

    /// Can the server read a picture?
    fn vision(&self) -> bool {
        match self.info.server.as_ref() {
            Some(srv) => srv.vision,
            None => {
                self.config.vision
                    && self
                        .config
                        .profile_mmproj_model(self.serve_profile())
                        .is_some()
            }
        }
    }
}

fn usage() {
    println!(
        "\
brain — RustingStrata monitor

  brain                      Open the desktop app
  brain gui --page <name>    Open profiles, models, requests, logs or doctor
  brain serve                Start the default profile
  brain serve --context 32K  Start with a different context
  brain stop                 Stop the server
  brain status               Show server state, memory and throughput
  brain doctor               Run system checks
  brain profiles             List profiles and benchmarks
  brain models               List model files, adapters and draft heads
  brain sync                 Update OpenCode limits and input types

Options for brain serve

  --context <n>     Profile name or context size, e.g. Q4-64K or 65536
  --effort <e>      none, off, minimal, low, medium, high, xhigh or max
  --kv <format>     KV cache format, e.g. f16, q8, q4 or q2
  --chunk <n>       Prefill chunk size in tokens
  --model <file>    Model name or GGUF path
  --lora <file>     Adapter name or path. Repeat to combine adapters.
  --no-lora         Disable adapters
  --lora-scale <f>  Adapter strength from 0 to 2
  --mtp             Enable the MTP draft head
  --no-mtp          Disable MTP
  --mtp-drafts <n>  Draft tokens per step
  --vision          Enable image input using the CPU projector
  --no-vision       Disable image input
  --save            Save overrides to the chosen profile
  --dry-run         Show launch settings without starting a server
"
    );
}

/// Start the server from the command line.
fn serve(cli: &Cli, args: &[String]) -> Result<()> {
    let mut profile = cli.serve_profile().clone();
    let mut config = cli.config.clone();

    // the vision projector: off unless it is asked for, because the card
    // has no room for the encoder and a picture is not needed always
    let mut vision = cli.config.vision;
    if has_flag(args, "--vision") {
        vision = true;
    }
    if has_flag(args, "--no-vision") {
        vision = false;
    }
    // ---- the model --------------------------------------------------------
    if let Some(value) = flag(args, "--model").or_else(|| flag(args, "-m")) {
        match find_model(cli, &value) {
            Some(path) => config.model = path,
            None => {
                eprintln!("brain: unknown model '{value}'");
                eprintln!("Available options");
                for m in cli.config.found() {
                    if m.kind == crate::models::Kind::Base {
                        eprintln!("  {}", m.name);
                    }
                }
                std::process::exit(1);
            }
        }
    }

    // ---- the adapters -----------------------------------------------------
    // the adapters that are given are loaded, and the ones that are not
    // given are left out
    let mut loras: Option<Vec<String>> = None;
    if has_flag(args, "--no-lora") {
        loras = Some(Vec::new());
    }
    for value in flags(args, "--lora") {
        let list = loras.get_or_insert_with(|| config.active_loras());
        match find_adapter(cli, &value) {
            Some(path) => {
                if !list.contains(&path) {
                    list.push(path);
                }
            }
            None => {
                eprintln!("brain: unknown adapter '{value}'");
                eprintln!("Available options");
                for a in cli.config.found_adapters() {
                    eprintln!("  {}", a.name);
                }
                std::process::exit(1);
            }
        }
    }
    if let Some(list) = loras {
        config.lora = list;
        config.lora_off.clear();
    }
    if let Some(value) = flag(args, "--lora-scale") {
        match value.parse::<f64>() {
            Ok(scale) if scale.is_finite() => config.lora_scale = scale.clamp(0.0, 2.0),
            _ => {
                eprintln!("brain: invalid adapter strength '{value}'");
                std::process::exit(1);
            }
        }
    }

    // ---- the draft head ---------------------------------------------------
    if has_flag(args, "--mtp") {
        config.mtp = true;
    }
    if has_flag(args, "--no-mtp") {
        config.mtp = false;
    }
    if let Some(value) = flag(args, "--mtp-drafts") {
        match value.parse::<u32>() {
            Ok(n) => config.mtp_drafts = n.max(1),
            Err(_) => {
                eprintln!("brain: '{value}' is not a number of drafts");
                std::process::exit(1);
            }
        }
    }

    if let Some(value) = flag(args, "--context").or_else(|| flag(args, "-c")) {
        match cli.config.profile_for_context(&value) {
            Some(p) => profile = p,
            None => {
                eprintln!("brain: unknown profile or context size '{value}'");
                eprintln!("Available options");
                for p in &cli.config.profiles {
                    eprintln!("  {:<6} ctx {}", p.name, p.ctx);
                }
                std::process::exit(1);
            }
        }
    }
    if flag(args, "--model").or_else(|| flag(args, "-m")).is_some() {
        profile.model = None;
    }
    if has_flag(args, "--lora") || has_flag(args, "--no-lora") {
        profile.lora = None;
    }
    if vision && config.profile_mmproj_model(&profile).is_none() {
        anyhow::ensure!(
            !has_flag(args, "--vision"),
            "No mmproj file in {}",
            config.models_dir
        );
        vision = false;
    }
    if has_flag(args, "--mtp") {
        profile.mtp = true;
    }
    if let Some(effort) = flag(args, "--effort") {
        profile.effort = effort;
    }
    if let Some(kv) = flag(args, "--kv") {
        profile.kv = kv;
        profile.k = None;
        profile.v = None;
    }
    if has_flag(args, "--no-mtp") {
        profile.mtp = false;
    }
    if let Some(chunk) = flag(args, "--chunk") {
        match chunk.parse::<u32>() {
            Ok(n) => profile.chunk = n,
            Err(_) => {
                eprintln!("brain: invalid prefill chunk size '{chunk}'");
                std::process::exit(1);
            }
        }
    }

    if has_flag(args, "--dry-run") {
        println!(
            "Profile {}\n  ctx {} · kv {} · chunk {} · effort {}",
            profile.name, profile.ctx, profile.kv, profile.chunk, profile.effort
        );
        println!("  model: {}", config.profile_model_id(&profile));
        let loras = config.profile_lora(&profile);
        if loras.is_empty() {
            println!("  lora: none");
        } else {
            println!(
                "  lora: {} (x{})",
                loras
                    .iter()
                    .map(|p| std::path::Path::new(p)
                        .file_stem()
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_default())
                    .collect::<Vec<_>>()
                    .join(" + "),
                crate::config::scale_text(config.lora_scale)
            );
        }
        println!(
            "  mtp: {}{}",
            if config.mtp_enabled(&profile) {
                "on"
            } else {
                "off"
            },
            match config.profile_mtp_model(&profile) {
                Some(m) => format!(
                    " ({})",
                    std::path::Path::new(&m)
                        .file_name()
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_default()
                ),
                None => " (file missing)".to_string(),
            }
        );
        match (vision, config.profile_mmproj_model(&profile)) {
            (true, Some(p)) => println!("  vision: {p} (CPU)"),
            (true, None) => println!("  vision: projector missing"),
            (false, Some(_)) => println!("  vision: off"),
            (false, None) => println!("  vision: off (no projector)"),
        }
        if !profile.works {
            println!("  Unsupported KV format on this GPU");
        }
        return Ok(());
    }

    if !profile.works {
        eprintln!("brain: unsupported KV format {} on this GPU", profile.kv);
        std::process::exit(1);
    }

    anyhow::ensure!(
        std::path::Path::new(&config.profile_model(&profile)).is_file(),
        "Missing model file. Use --model or update ~/.config/brain/config.toml"
    );

    if has_flag(args, "--save")
        && let Some(saved) = config.profiles.iter_mut().find(|p| p.name == profile.name)
    {
        *saved = profile.clone();
    }

    // a server that runs another profile has to go first: the context
    // lives in the server, so there is no way to change it in place
    if let Some(srv) = &cli.info.server {
        let running = srv.profile.clone();
        // the projector is part of what the server is: a server without it
        // cannot read a picture, so it has to be restarted for it. The same
        // goes for the model, the adapters and the draft head.
        let the_same = srv.matches(&config, &profile, vision);
        if the_same {
            println!("Already running (PID {})", srv.pid);
            // what runs is what is remembered, so the next start comes back
            // to this state
            remember(&mut config, &profile, vision);
            return Ok(());
        }
        println!(
            "Switching from {} to {}",
            running.as_deref().unwrap_or("another profile"),
            profile.name
        );
        server::stop_pid(srv.pid)?;
    }

    let pid = server::start(&config, &profile, vision)?;
    println!(
        "Starting {} (PID {pid})\n  ctx {} · kv {} · chunk {} · effort {}\n  model {}\n  http://{}/\n  log {}",
        profile.name,
        profile.ctx,
        profile.kv,
        profile.chunk,
        profile.effort,
        config.profile_model_id(&profile),
        config.addr,
        config.log_file
    );
    // opencode has to know the new context, or it cuts the prompt short
    let output = config.opencode_output(&profile);
    match opencode::sync(
        profile.ctx,
        output,
        vision,
        &config.profile_model_id(&profile),
    ) {
        Ok(()) => println!("  OpenCode · {} context · {output} output", profile.ctx),
        Err(e) => println!("  OpenCode sync failed. {e}"),
    }
    // what runs is what is remembered, so the next start - of the app or of
    // the server - comes back to this state
    remember(&mut config, &profile, vision);
    Ok(())
}

/// Remember what the server runs with: the profile, the projector, the
/// model, the adapters and the draft head.
fn remember(config: &mut Config, profile: &Profile, vision: bool) {
    config.serve_profile = profile.name.clone();
    config.vision = vision;
    if let Err(e) = config.save() {
        println!("  Failed to save settings. {e}");
        return;
    }
    println!("  Default profile · {}", profile.name);
}

/// Tell opencode which context the server runs with, how long a reply may
/// be, and what the model can take.
fn sync(cli: &Cli) -> Result<()> {
    let ctx = match &cli.info.server {
        Some(srv) => srv.ctx,
        None => Some(cli.serve_profile().ctx),
    };
    let Some(ctx) = ctx else {
        eprintln!("brain: no server and no profile to take the context from");
        std::process::exit(1);
    };
    let image = cli.vision();
    let profile = cli
        .info
        .server
        .as_ref()
        .and_then(|srv| srv.profile.as_deref())
        .and_then(|name| cli.config.profile(name))
        .unwrap_or_else(|| cli.serve_profile());
    let output = cli.config.opencode_output(profile);
    let model = cli
        .info
        .server
        .as_ref()
        .and_then(|s| s.model.as_deref())
        .map(|path| crate::models::name_of(std::path::Path::new(path)))
        .unwrap_or_else(|| cli.config.profile_model_id(profile));
    match opencode::sync(ctx, output, image, &model) {
        Ok(()) => println!(
            "OpenCode · {ctx} context · {output} output · {}",
            if image {
                "text and images"
            } else {
                "text only"
            }
        ),
        Err(e) => {
            eprintln!("brain: {e}");
            std::process::exit(1);
        }
    }
    Ok(())
}

/// Stop the server.
fn stop() -> Result<()> {
    if server::stop()? {
        println!("Server stopped");
    } else {
        println!("Server already stopped");
    }
    Ok(())
}

/// What the server is doing, in one screen of text.
fn status(cli: &Cli) -> Result<()> {
    let stats = stats::fetch(&cli.config.addr);
    match &cli.info.server {
        Some(srv) => println!(
            "Server running · PID {} · {}",
            srv.pid,
            srv.profile.as_deref().unwrap_or("Custom")
        ),
        None if stats.is_some() => println!("Server responding at {}", cli.config.addr),
        None => println!("Server offline"),
    }
    if cli.info.vram_usable() > 0 {
        println!(
            "  GPU        {} free of {} usable · {} MiB reserved",
            crate::sys::mib(cli.info.vram_free()),
            crate::sys::mib(cli.info.vram_usable()),
            cli.info.vram_reserved
        );
    }
    if let Some(st) = stats {
        if st.busy && !st.loading && !st.unloaded {
            use server::log::{Progress, Reader};
            let mut reader = Reader::default();
            reader.poll(&cli.config.log_file);
            match reader.progress() {
                Progress::Prefill(rate) if st.live_tokens == 0 => {
                    println!("  live       prefill {rate:.1} tok/s")
                }
                Progress::Decode(rate) => println!("  live       decode {rate:.1} tok/s"),
                _ => println!("  live       {} generated tokens", st.live_tokens),
            }
        }
        println!(
            "  model      {}\n  context    {}\n  device     {} ({})\n  vram       {} of {}\n  experts    {} GPU · {} CPU\n  requests   {} · {} prompt tokens · {} reply tokens\n  uptime     {}",
            st.model,
            st.ctx,
            st.device,
            st.backend,
            crate::sys::mib(st.vram.0 / 1024 / 1024),
            crate::sys::mib(st.vram.1 / 1024 / 1024),
            st.experts.0,
            st.experts.1,
            st.requests,
            st.prompt_tokens,
            st.completion_tokens,
            stats::uptime(st.uptime_s)
        );
        if let Some(r) = st.recent.last() {
            println!(
                "  last       {} tokens · {:.1} tok/s decode · {:.1} tok/s prefill",
                r.completion_tokens,
                r.decode_tok_s(),
                r.prefill_tok_s()
            );
        }
    }
    Ok(())
}

/// The context profiles, with their measured speeds.
fn list_profiles(cli: &Cli) {
    // the name column is as wide as the longest name: a profile the tuner
    // made carries its speed in the name
    let width = cli
        .config
        .profiles
        .iter()
        .map(|p| p.label().len())
        .max()
        .unwrap_or(12)
        .clamp(12, 34)
        + 1;
    println!(
        "  {:<w$}{:<9}{:<9}{:<8}{:<6}{:>9}{:>9}",
        "profile",
        "ctx",
        "kv",
        "chunk",
        "mtp",
        "prefill",
        "decode",
        w = width
    );
    for p in &cli.config.profiles {
        println!(
            "  {:<w$}{:<9}{:<9}{:<8}{:<6}{:>9}{:>9}",
            p.label(),
            p.ctx,
            p.kv,
            p.chunk,
            if p.mtp { "on" } else { "off" },
            format!("{:.1}", p.prefill_tok_s),
            format!("{:.1}", p.decode_tok_s),
            w = width
        );
    }
}

/// The models, the adapters and the draft head that are on disk.
fn list_models(cli: &Cli) {
    println!("Models · {}", cli.config.models_dir);
    for m in cli.config.found() {
        let kind = match m.kind {
            crate::models::Kind::Base => "model",
            crate::models::Kind::Mtp => "draft",
            crate::models::Kind::Mmproj => "projector",
        };
        println!(
            "  {:<8} {:<52} {:>8.1} GiB",
            kind,
            m.name,
            m.size as f64 / 1073741824.0
        );
    }
    println!("\nAdapters · {}", cli.config.lora_dir);
    for a in cli.config.found_adapters() {
        println!("  {:<52} {:>8.0} MiB", a.name, a.size as f64 / 1048576.0);
    }
    let active = cli.config.active_loras();
    if active.is_empty() {
        println!("\nNo adapters selected");
    } else {
        println!("\nSelected adapters (×{})", cli.config.lora_scale);
        for path in active {
            let name = std::path::Path::new(&path)
                .file_stem()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default();
            println!("  {name}");
        }
    }
}

// ---------------------------------------------------------------------------
// the little helpers
// ---------------------------------------------------------------------------

/// Is the flag in the list?
fn validate_options(command: &str, args: &[String]) -> Result<()> {
    let mut args = args.iter();
    while let Some(option) = args.next() {
        match (command, option.as_str()) {
            (
                "serve",
                "--dry-run" | "--save" | "--vision" | "--no-vision" | "--mtp" | "--no-mtp"
                | "--no-lora",
            ) => continue,
            ("gui", "--page" | "-p")
            | (
                "serve",
                "--context" | "-c" | "--model" | "-m" | "--effort" | "--kv" | "--chunk" | "--lora"
                | "--lora-scale" | "--mtp-drafts",
            ) => {
                anyhow::ensure!(
                    args.next().is_some_and(
                        |v| !v.is_empty() && (!v.starts_with('-') || v.parse::<f64>().is_ok())
                    ),
                    "{option} requires a value"
                );
            }
            _ => anyhow::bail!("Unexpected argument '{option}' for brain {command}"),
        }
    }
    Ok(())
}

fn has_flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

/// The word after the flag.
fn flag(args: &[String], name: &str) -> Option<String> {
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if a == name {
            return it.next().cloned();
        }
    }
    None
}

/// Every word after every mention of the flag.
fn flags(args: &[String], name: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if a == name
            && let Some(v) = it.next()
        {
            out.push(v.clone());
        }
    }
    out
}

// The server starts in HOME, and saved paths must work from any directory.
fn launch_file(value: &str) -> Option<String> {
    let path = std::path::absolute(value).ok()?;
    if !path.is_file() {
        return None;
    }
    path.into_os_string().into_string().ok()
}

/// A model we know: by path, or by name.
fn find_model(cli: &Cli, value: &str) -> Option<String> {
    if let Some(path) = launch_file(value) {
        return Some(path);
    }
    cli.config
        .found()
        .into_iter()
        .find(|m| m.name == value && m.kind == models::Kind::Base)
        .map(|m| m.path.to_string_lossy().to_string())
}

/// An adapter we know: by path, or by name.
fn find_adapter(cli: &Cli, value: &str) -> Option<String> {
    if let Some(path) = launch_file(value) {
        return Some(path);
    }
    cli.config
        .found_adapters()
        .into_iter()
        .find(|a| a.name == value)
        .map(|a| a.path.to_string_lossy().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relative_launch_files_survive_a_change_of_directory() {
        let path = launch_file("./Cargo.toml").unwrap();
        assert_eq!(
            std::path::Path::new(&path),
            std::path::absolute("Cargo.toml").unwrap()
        );
        assert!(launch_file(".").is_none());
    }

    #[test]
    fn validate_cli_before_changing_servers() {
        for line in [
            "--dryrun",
            "--context",
            "--chunk --dry-run",
            "--lora --save",
        ] {
            let args = line
                .split_whitespace()
                .map(str::to_string)
                .collect::<Vec<_>>();
            assert!(validate_options("serve", &args).is_err());
        }
        assert!(validate_options("stop", &["--dry-run".into()]).is_err());
        let valid = [
            "-c",
            "64K",
            "--chunk",
            "0",
            "--lora",
            "my file",
            "--dry-run",
        ];
        assert!(validate_options("serve", &valid.map(String::from)).is_ok());
    }
}
