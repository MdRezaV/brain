//! brain - a monitor and a switch for the local RustingStrata server.
//!
//! Without a command it opens the window. The commands are the same ones the
//! tool has always had: they start and stop the server and say what it is
//! doing, without a window in the way.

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

    // the commands that do not open the window
    match command {
        Some("serve") => return serve(&Cli::new()?, &args[1..]),
        Some("stop") => return stop(),
        Some("status") => return status(&Cli::new()?),
        Some("profiles") => {
            list_profiles(&Cli::new()?);
            return Ok(());
        }
        Some("models") => {
            list_models(&Cli::new()?);
            return Ok(());
        }
        Some("sync") => return sync(&Cli::new()?),
        Some("help") | Some("--help") | Some("-h") => {
            usage();
            return Ok(());
        }
        Some("gui") => return gui(&args[1..]),
        None => {}
        Some(other) => {
            eprintln!("brain: '{other}' is not a command");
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
        gpu::Renderer::Nvidia => eprintln!("brain: the window is drawn by the NVIDIA card"),
        gpu::Renderer::Intel => eprintln!("brain: the window is drawn by the Intel iGPU"),
        gpu::Renderer::Auto => eprintln!("brain: the window follows the session's renderer"),
    }

    // the page to open on: "brain gui --page logs"
    let tab = match flag(args, "--page").or_else(|| flag(args, "-p")) {
        Some(name) => match app::Tab::from_name(&name) {
            Some(tab) => tab,
            None => {
                eprintln!("brain: '{name}' is not a page");
                eprintln!("brain: the pages are: profiles, models, requests, logs, doctor");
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
                    InputState::new(window, cx).placeholder("Search")
                });
                cx.new(|cx: &mut Context<app::Brain>| {
                    let mut brain = match app::Brain::new(config.clone(), filter, tab) {
                        Ok(brain) => brain,
                        Err(e) => {
                            eprintln!("brain: {e}");
                            std::process::exit(1);
                        }
                    };
                    brain.wire(cx);
                    brain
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
            None => self.config.vision,
        }
    }

    /// How many reply tokens opencode may ask for.
    fn opencode_output(&self) -> u32 {
        self.config.opencode_output(self.serve_profile())
    }
}

fn usage() {
    println!(
        "\
brain - the local LLM server on your own GPU

  brain                     open the window
  brain gui --page logs     open the window on that page
  brain serve               start the server (the default profile)
  brain serve --context 32K start it with another context
  brain stop                stop the server
  brain status              what the server is doing right now
  brain profiles            the context profiles and their measured speeds
  brain models              the models, the adapters and the draft head
  brain sync                write the running context into the opencode config

  --context <n>   the context length: 16K, 32K, 64K, 96K, 128K (or a number)
  --effort <e>    the reasoning effort: none, off, minimal, low, medium,
                  high, xhigh, max
  --kv <f>        the KV cache format: f16, q8, q4, q2
  --chunk <n>     the prefill chunk in tokens
  --model <m>     the model to run: a name or a path to a .gguf file
  --lora <a>      load an adapter (a name or a path); may be given twice
  --no-lora       load no adapter at all
  --lora-scale <f> how strong the adapters are (1 is the full strength)
  --mtp           use the MTP draft head
  --no-mtp        leave out the MTP draft head (frees about 135 MB of VRAM,
                  and the answers come out a little slower)
  --mtp-drafts <n>  how many tokens the draft head writes ahead
  --vision        load the vision projector, so the server can read a
                  picture (the encoder stays in the RAM, it costs no VRAM)
  --no-vision     start without the projector
  --save          make this profile the one 'brain serve' uses from now on
  --dry-run       print what would be started and stop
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
    if vision && cli.config.mmproj_model().is_none() {
        eprintln!("brain: there is no projector file next to the model");
        eprintln!(
            "brain: it would be an mmproj-*.gguf in {}",
            cli.config.models_dir
        );
        std::process::exit(1);
    }

    // ---- the model --------------------------------------------------------
    if let Some(value) = flag(args, "--model").or_else(|| flag(args, "-m")) {
        match find_model(cli, &value) {
            Some(path) => {
                if path != config.model {
                    println!("the model: {}", model_name(&path));
                }
                config.model = path;
            }
            None => {
                eprintln!("brain: '{value}' is not a model we know");
                eprintln!("brain: the ones we have are:");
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
                eprintln!("brain: '{value}' is not an adapter we know");
                eprintln!("brain: the ones we have are:");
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
            Ok(scale) => config.lora_scale = scale.clamp(0.0, 2.0),
            Err(_) => {
                eprintln!("brain: '{value}' is not a strength");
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
        profile.mtp = false;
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
            Some(p) => {
                if p.ctx != profile.ctx {
                    println!(
                        "the {} profile: ctx {} · kv {} · chunk {}",
                        p.name, p.ctx, p.kv, p.chunk
                    );
                }
                profile = p;
            }
            None => {
                eprintln!("brain: '{value}' is not a context we know");
                eprintln!("brain: the ones we have are:");
                for p in &cli.config.profiles {
                    eprintln!("  {:<6} ctx {}", p.name, p.ctx);
                }
                std::process::exit(1);
            }
        }
    }
    if let Some(effort) = flag(args, "--effort") {
        profile.effort = effort;
    }
    if let Some(kv) = flag(args, "--kv") {
        profile.kv = kv;
    }
    if has_flag(args, "--no-mtp") {
        profile.mtp = false;
    }
    if let Some(chunk) = flag(args, "--chunk") {
        match chunk.parse::<u32>() {
            Ok(n) => profile.chunk = n,
            Err(_) => {
                eprintln!("brain: '{chunk}' is not a chunk size");
                std::process::exit(1);
            }
        }
    }

    if has_flag(args, "--dry-run") {
        println!(
            "would start the {} profile:\n  ctx {} · kv {} · chunk {} · effort {}",
            profile.name, profile.ctx, profile.kv, profile.chunk, profile.effort
        );
        println!("  model: {}", model_name(&config.model_path()));
        let loras = config.active_loras();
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
            match config.mtp_model() {
                Some(m) => format!(
                    " ({})",
                    std::path::Path::new(&m)
                        .file_name()
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_default()
                ),
                None => " (there is no head file)".to_string(),
            }
        );
        match (vision, config.mmproj_model()) {
            (true, Some(p)) => println!("  vision: {p} (the encoder stays in the RAM)"),
            (true, None) => println!("  vision: asked for, but there is no projector file"),
            (false, Some(_)) => println!("  vision: off - the model cannot see pictures"),
            (false, None) => println!("  vision: off - there is no projector file"),
        }
        if !profile.works {
            println!("  but this format does not run on this card");
        }
        return Ok(());
    }

    if !profile.works {
        eprintln!("brain: the {} KV does not run on this card", profile.kv);
        eprintln!("brain: its CUDA kernels never finish compiling here.");
        eprintln!("brain: use one of the Q2, Q4 or Q8 profiles instead.");
        std::process::exit(1);
    }

    // a server that runs another profile has to go first: the context
    // lives in the server, so there is no way to change it in place
    if let Some(srv) = &cli.info.server {
        let running = srv.profile.clone();
        // the projector is part of what the server is: a server without it
        // cannot read a picture, so it has to be restarted for it. The same
        // goes for the model, the adapters and the draft head.
        let the_same = running.as_deref() == Some(profile.name.as_str())
            && srv.vision == vision
            && srv.model.as_deref()
                == Some(
                    crate::models::first_shard(std::path::Path::new(
                        &config.profile_model(&profile),
                    ))
                    .as_str(),
                )
            && srv.mtp == config.mtp_enabled(&profile)
            && srv.lora == config.profile_lora(&profile);
        if the_same {
            println!(
                "the server is already running on this profile (pid {})",
                srv.pid
            );
            // what runs is what is remembered, so the next start comes back
            // to this state
            remember(&mut config, &profile, vision);
            return Ok(());
        }
        println!(
            "the server runs on {} - stopping it and switching to {}",
            running.as_deref().unwrap_or("another profile"),
            profile.name
        );
        server::stop();
    }

    if has_flag(args, "--save") {
        if let Err(e) = cli.config.save_profile(&profile) {
            eprintln!("brain: could not save the config: {e}");
        } else {
            println!("the {} profile is now the default", profile.name);
        }
    }

    let pid = server::start(&config, &profile, vision)?;
    println!(
        "started the {} profile (pid {pid})\n  ctx {} · kv {} · chunk {} · effort {}\n  model {}\n  http://{}/\n  the model takes about a minute to load\n  the log: {}",
        profile.name,
        profile.ctx,
        profile.kv,
        profile.chunk,
        profile.effort,
        model_name(&config.model_path()),
        config.addr,
        config.log_file
    );
    // opencode has to know the new context, or it cuts the prompt short
    let output = config.opencode_output(&profile);
    match opencode::sync(profile.ctx, output, vision, &config.model_id()) {
        Ok(()) => println!(
            "  opencode now allows {} tokens\n  and a reply of up to {output} tokens",
            profile.ctx
        ),
        Err(e) => println!("  opencode was not updated: {e}"),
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
        println!("  the settings were not remembered: {e}");
        return;
    }
    println!("  {} is now the profile", profile.name);
    println!(
        "  the vision projector is {}",
        if vision { "on" } else { "off" }
    );
    println!("  the model is {}", model_name(&config.model_path()));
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
    let output = cli.opencode_output();
    match opencode::sync(ctx, output, image, &cli.config.model_id()) {
        Ok(()) => println!(
            "opencode now allows {ctx} tokens\n  and a reply of up to {output} tokens\n  and knows the model takes {}",
            if image { "pictures too" } else { "text only" }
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
    if server::stop() {
        println!("the server is stopped");
    } else {
        println!("no server was running");
    }
    Ok(())
}

/// What the server is doing, in one screen of text.
fn status(cli: &Cli) -> Result<()> {
    match &cli.info.server {
        Some(srv) => {
            println!(
                "the server runs (pid {}) on the {} profile",
                srv.pid,
                srv.profile.clone().unwrap_or_else(|| "custom".into())
            );
        }
        None => {
            println!("no server is running");
        }
    }
    // the card, whatever the server is doing: the memory that is there
    // for the model, and what the driver holds back
    if cli.info.vram_usable() > 0 {
        let mut line = format!(
            "  card       {} of {} free for the model",
            crate::sys::mib(cli.info.vram_free()),
            crate::sys::mib(cli.info.vram_usable())
        );
        if cli.info.vram_reserved > 0 {
            line.push_str(&format!(
                " ({} MiB are held by the driver for the display)",
                cli.info.vram_reserved
            ));
        }
        println!("{line}");
    }
    if let Some(st) = stats::fetch(&cli.config.addr) {
        println!(
            "  model      {}\n  context    {}\n  device     {} ({})\n  vram       {} of {}\n  experts    {} on the card · {} on the cpu\n  requests   {} · {} prompt tokens · {} reply tokens\n  up         {}",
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
                "  last       {} tokens at {:.1} tok/s decode, {:.0} tok/s prefill",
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
        "  {:<w$}{:<9}{:<9}{:<8}{:<6}{:>8}",
        "profile",
        "ctx",
        "kv",
        "chunk",
        "mtp",
        "prefill",
        w = width
    );
    for p in &cli.config.profiles {
        println!(
            "  {:<w$}{:<9}{:<9}{:<8}{:<6}{:>8}",
            p.label(),
            p.ctx,
            p.kv,
            p.chunk,
            if p.mtp { "on" } else { "off" },
            format!("{:.0}", p.prefill_tok_s),
            w = width
        );
    }
}

/// The models, the adapters and the draft head that are on disk.
fn list_models(cli: &Cli) {
    println!("the models in {}", cli.config.models_dir);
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
    println!("\nthe adapters in {}", cli.config.lora_dir);
    for a in cli.config.found_adapters() {
        println!("  {:<52} {:>8.0} MiB", a.name, a.size as f64 / 1048576.0);
    }
    let active = cli.config.active_loras();
    if active.is_empty() {
        println!("\nno adapter is loaded");
    } else {
        println!("\nthe loaded adapters (x{})", cli.config.lora_scale);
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

/// A model we know: by path, or by name.
fn find_model(cli: &Cli, value: &str) -> Option<String> {
    let path = std::path::Path::new(value);
    if path.exists() {
        return Some(value.to_string());
    }
    cli.config
        .found()
        .into_iter()
        .find(|m| m.name == value)
        .map(|m| m.path.to_string_lossy().to_string())
}

/// An adapter we know: by path, or by name.
fn find_adapter(cli: &Cli, value: &str) -> Option<String> {
    let path = std::path::Path::new(value);
    if path.exists() {
        return Some(value.to_string());
    }
    cli.config
        .found_adapters()
        .into_iter()
        .find(|a| a.name == value)
        .map(|a| a.path.to_string_lossy().to_string())
}

/// The name of a model file, without the folder and without the suffix.
fn model_name(path: &str) -> String {
    std::path::Path::new(path)
        .file_stem()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| path.to_string())
}
