//! Desktop monitor and CLI for RustingStrata.

mod app;
mod config;
mod gpu;
mod help;
mod models;
mod opencode;
mod power;
mod server;
mod stats;
mod sys;
mod theme;
mod tuner;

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
    if command == Some("help") {
        return help_cmd(&args[1..]);
    }
    if has_flag(&args, "--help") || has_flag(&args, "-h") {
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
        Some("doctor") => return doctor_cmd(&args[1..]),
        Some("--version") | Some("-V") => {
            println!("brain {}", env!("CARGO_PKG_VERSION"));
            return Ok(());
        }
        Some("profiles") => return profiles_cmd(&Cli::new()?, &args[1..]),
        Some("tune") => return tune_cmd(&Cli::new()?, &args[1..]),
        Some("config") => return config_cmd(&Cli::new()?, &args[1..]),
        Some("models") => return models_cmd(&Cli::new()?, &args[1..]),
        Some("power") => return power_cmd(&Cli::new()?, &args[1..]),
        Some("sync") => return sync(&Cli::new()?, &args[1..]),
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
        gpu::Renderer::Amd => eprintln!("brain: AMD renderer"),
        gpu::Renderer::Intel => eprintln!("brain: Intel renderer"),
        gpu::Renderer::Software => eprintln!("brain: software (CPU) renderer"),
        gpu::Renderer::Auto => eprintln!("brain: using the session renderer"),
    }

    // the page to open on: "brain gui --page logs"
    let tab = match flag(args, "--page").or_else(|| flag(args, "-p")) {
        Some(name) => match app::Tab::from_name(&name) {
            Some(tab) => tab,
            None => {
                eprintln!("brain: '{name}' is not a page");
                eprintln!(
                    "Choose profiles, tune, models, power, requests, logs, doctor or settings"
                );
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
                // the box the profile editor edits profile names with
                let profile_name = cx.new(|cx: &mut Context<InputState>| {
                    InputState::new(window, cx).placeholder("Profile name")
                });
                cx.new(|cx: &mut Context<app::Brain>| {
                    match app::Brain::new(config.clone(), filter, profile_name, tab, cx) {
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
brain — local LLM server monitor & auto-tuner

  brain                      Open the desktop app
  brain gui --page <name>    Open profiles, tune, models, power, requests, logs, doctor or settings
  brain serve                Start the default profile
  brain serve --context 32K  Start with a different context
  brain stop                 Stop the server
  brain status               Show server state, memory and throughput
  brain doctor [--issues]    Run categorized system checks (add --guide [topic] for setup help)
  brain help [topic]         Show CLI usage or a setup guide (quickstart, drivers, cuda, engines, models, config, opencode, fixes, all)
  brain profiles             List profiles and benchmarks
  brain profiles generate    Create hardware-tailored profiles for this GPU
  brain tune                 Auto-tune full matrix, max-speed, max-prefill, max-context, balanced or all
  brain config               View or update machine, compute, path, binary and renderer settings
  brain models               List, add, configure or remove models and scan folders
  brain power                Show or apply GPU and CPU power/frequency limits
  brain sync [--revert]      Update OpenCode for the running model, or revert to last config

Options for brain serve

  --context <n>        Profile name or context size, e.g. Q4-64K or 65536
  --effort <e>         none, off, minimal, low, medium, high, xhigh or max
  --kv <format>        KV cache format, e.g. f16, q8, q4 or q2
  --kv-host <all|N>    Keep KV cache in host RAM (all or from layer N)
  --chunk <n>          Prefill chunk size in tokens
  --vram-margin <mb>   VRAM reserved for desktop apps in MiB (0 = engine default)
  --ple-rows <mode>    auto, ram or disk for Qwen4 PLE table
  --parallel <n>       Concurrent request slots
  --spec-type <type>   Speculative lookup cascade (suffix, ngram-cache, ...)
  --pin / --no-pin     Pin CPU expert threads to physical cores
  --prefill-cpu        Use CPU for experts missing from VRAM during prefill
  --fast-cpu           Use faster approximate CPU expert GEMV kernels
  --model <file>       Model name or GGUF path
  --lora <file>        Adapter name or path. Repeat to combine adapters.
  --no-lora            Disable adapters
  --lora-scale <f>     Adapter strength from 0 to 2
  --mtp                Enable the MTP draft head
  --no-mtp             Disable MTP
  --mtp-drafts <n>     Draft tokens per step
  --vision             Enable image input using the CPU projector
  --no-vision          Disable image input
  --no-wait            Skip waiting for readiness and auto-configuring OpenCode
  --save               Save overrides to the chosen profile
  --dry-run            Show launch settings without starting a server

Options for brain config

  --auto                     Auto-detect recommended backend, reserves & renderer for this PC
  --addr <host:port>         Server bind address (e.g. 127.0.0.1:8080 or 0.0.0.0:8080)
  --log-file <path>          Server log file path
  --backend <b|auto>         Compute backend: auto, cuda, vulkan, hip or cpu
  --device <d>               GPU device index(es) or backend names (e.g. 0, 1, 0,1, Vulkan0)
  --split <ratio|auto>       Multi-GPU layer split (e.g. 50,50 or auto)
  --threads <n|auto>         CPU worker thread count (0 or auto = engine default)
  --vram-margin <mb>         Desktop VRAM reserve in MiB (0 = engine default)
  --ram-margin <mb>          Host RAM reserve in MiB (0 = engine default)
  --cache-ram <mb|default>   Host prefix cache RAM in MiB (0 = off, default = engine default)
  --max-ram <mb|off>         Absolute host RAM cap in MiB for RustingStrata (0/off = use margin)
  --gpu-layers <n|all>       llama-server GPU layers (all/auto = 999, 0 = CPU only)
  --flash-attn <mode>        llama-server Flash Attention: on, auto or off
  --strata-bin <path|auto>   Custom rustingstrata binary path (auto = search PATH)
  --llama-bin <path|auto>    Custom llama-server binary path (auto = search PATH)
  --puli-bin <path|auto>     Custom llama-puli binary path (auto = search PATH)
  --extra-strata-args <args> Extra flags appended to rustingstrata ('clear' to remove)
  --extra-llama-args <args>  Extra flags appended to llama-server ('clear' to remove)
  --bench-prompt <file|auto> Custom benchmark prompt text file ('default'/'auto' for built-in)
  --models-dir <dir>         Primary folder scanned for GGUF models
  --lora-dir <dir>           Folder scanned for LoRA adapter GGUF files
  --renderer <r>             Window Vulkan renderer: software, auto, nvidia, amd or intel
  --opencode-auto            Auto-configure OpenCode on ready and revert on stop
  --no-opencode-auto         Leave OpenCode configuration manual
  --opencode-config <p|auto> Custom path to opencode.json ('default'/'auto' for standard path)
  --opencode-output <n|auto> OpenCode reply token cap ('auto' = 1/4 of context)

Commands for brain models

  brain models                                      List models, folders and adapters
  brain models add <file.gguf> [options]            Register or configure a GGUF model
    --name <label>         Custom display name / OpenCode alias
    --engine <e>           auto, rustingstrata, llama-server or llama-puli
    --mtp-model <file>     Explicit RustingStrata MTP draft head GGUF
    --draft-model <file>   Explicit DFlash / DSpark / EAGLE draft model GGUF
    --mmproj <file>        Explicit vision projector GGUF
    --swa-full / --no-swa-full Toggle llama.cpp --swa-full override
    --select               Select this model and generate profiles if new
  brain models remove <name-or-path>                Remove custom model or clear overrides
  brain models dir [set|add|remove <dir>]           Manage scanned model folders

Options for brain tune

  --mode <m>           full, max-speed, max-prefill, max-context, balanced, extended, all or calibrate
  --profile <name>     Optimize one specific profile
  --extended           Keep KV, ctx & VRAM reserve fixed; test chunk, HostKV, MTP, PLE, Spec, CPU & refine
  --depth <d>          quick, standard or thorough
  --kv <list>          Comma-separated KV formats for this run (e.g. q2,q4)
  --contexts <list>    Comma-separated context sizes in K (e.g. 32,64,128)
  --vram-margin <mb>   Override desktop VRAM reserve for this run
  --min-prefill <tps>  Minimum required prefill tok/s (floor constraint)
  --prefill-cap <tps>  Ignore prefill gains above this tok/s (tie-breaker only)
  --cap-prefill        Treat prefill above --min-prefill as optional
  --min-decode <tps>   Minimum required decode tok/s (floor constraint)
  --cap-decode         Treat decode above --min-decode as optional
  --decode-weight <w>  Relative decode weight in scoring (default 0.65)
  --prefill-weight <w> Relative prefill weight in scoring (default 0.35)
  --min-quality <pct>  Minimum acceptable KV quality percent
  --max-vram <mb>      Optional peak VRAM cap in MiB
  --pp <tokens>        Override benchmark prompt length
  --tg <tokens>        Override benchmark generation length
  --reps <n>           Override benchmark repeat count
  --bench-prompt <f>   Custom prompt text file for benchmarking
  --no-realistic-prompt Use synthetic token prompt instead of realistic engineering prompt
  --no-host-kv         Skip Host-RAM KV candidates in Extended Tune
  --no-mtp-sweep       Skip MTP / DFlash draft sweep in Extended & Optimize Tune
  --no-spec-sweep      Skip speculative lookup stage in Extended Tune
  --no-cpu-sweep       Skip CPU flag stage in Extended Tune
  --refine / --no-refine Toggle Stage 6 refinement & confirmation pass in Extended Tune

Options for brain power

  --gpu <watts>        Set NVIDIA GPU power limit in watts
  --cpu-watts <watts>  Set CPU RAPL PL1 (sustained) power limit in watts
  --cpu-pl2 <watts>    Set CPU RAPL PL2 (burst) power limit in watts
  --cpu-mhz <mhz>      Cap maximum CPU frequency in MHz
  --turbo / --no-turbo Enable or disable CPU turbo/boost
  --epp <pref>         Energy performance preference (power, balance_power, ...)
  --reset              Restore hardware default GPU and CPU limits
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
    let mut model_changed = false;
    if let Some(value) = flag(args, "--model").or_else(|| flag(args, "-m")) {
        match find_model(cli, &value) {
            Some(path) => {
                // each model brings its own profiles and tuning settings
                if let Err(e) = config.set_model(&path) {
                    eprintln!("brain: could not save model: {e}");
                    std::process::exit(1);
                }
                model_changed = true;
            }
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
    if model_changed {
        profile = config
            .profile(&config.serve_profile)
            .or_else(|| config.profiles.first())
            .cloned()
            .unwrap_or_default();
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
        match config.profile_for_context(&value) {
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
    if let Some(margin) = flag(args, "--vram-margin") {
        match margin.parse::<u64>() {
            Ok(mb) => profile.vram_margin_mb = Some(mb),
            Err(_) => {
                eprintln!("brain: invalid VRAM reserve '{margin}'");
                std::process::exit(1);
            }
        }
    }
    if let Some(kv_host) = flag(args, "--kv-host") {
        profile.kv_host =
            if kv_host.eq_ignore_ascii_case("none") || kv_host.eq_ignore_ascii_case("gpu") {
                None
            } else {
                Some(kv_host)
            };
    }
    if let Some(ple) = flag(args, "--ple-rows") {
        profile.ple_rows = Some(ple);
    }
    if let Some(par) = flag(args, "--parallel") {
        match par.parse::<u32>() {
            Ok(n) if n >= 1 => profile.parallel = Some(n),
            _ => {
                eprintln!("brain: invalid parallel slot count '{par}'");
                std::process::exit(1);
            }
        }
    }
    if let Some(spec) = flag(args, "--spec-type") {
        profile.spec_type = if spec.eq_ignore_ascii_case("none") {
            None
        } else {
            Some(spec)
        };
    }
    if has_flag(args, "--pin") {
        profile.pin = true;
    }
    if has_flag(args, "--no-pin") {
        profile.pin = false;
    }
    if has_flag(args, "--prefill-cpu") {
        profile.prefill_cpu = true;
    }
    if has_flag(args, "--no-prefill-cpu") {
        profile.prefill_cpu = false;
    }
    if has_flag(args, "--fast-cpu") {
        profile.fast_cpu = true;
    }
    if has_flag(args, "--no-fast-cpu") {
        profile.fast_cpu = false;
    }

    if has_flag(args, "--dry-run") {
        let model_path =
            crate::models::first_shard(std::path::Path::new(&config.profile_model(&profile)));
        let engine = config.engine_for_model(std::path::Path::new(&model_path));
        if engine == server::Engine::LlamaServer {
            let (k_src, v_src) = match (&profile.k, &profile.v) {
                (Some(k), Some(v)) => (k.as_str(), v.as_str()),
                _ => (profile.kv.as_str(), profile.kv.as_str()),
            };
            let k_label = server::map_llama_kv(k_src).unwrap_or(k_src);
            let v_label = server::map_llama_kv(v_src).unwrap_or(v_src);
            let swa = if config.swa_full_for_model(std::path::Path::new(&model_path)) {
                " (swa-full)"
            } else {
                ""
            };
            let (batch, ubatch) = server::llama_batch_sizes(&profile);
            let kv_host_tag = if server::is_llama_kv_host(profile.kv_host.as_deref()) {
                " (no-kv-offload)"
            } else {
                ""
            };
            println!(
                "Profile {}\n  engine {}\n  ctx {}{} · kv {}/{}{} · batch {} · ubatch {} · effort {}",
                profile.name,
                config.engine_label_for_model(std::path::Path::new(&model_path)),
                profile.ctx.max(512),
                swa,
                k_label,
                v_label,
                kv_host_tag,
                batch,
                ubatch,
                profile.effort
            );
            if server::map_llama_kv(k_src).is_none() || server::map_llama_kv(v_src).is_none() {
                println!(
                    "  warning: KV format '{k_src}/{v_src}' is not supported by llama-server (use {})",
                    config::ALL_LLAMA_KV_FORMATS.join(", ")
                );
            }
            if let Some(par) = profile.parallel.filter(|&n| n > 1) {
                println!("  parallel slots: {par}");
            }
            if let Some(cache_ram) = config.cache_ram_mb {
                println!("  cache-ram: {cache_ram} MiB");
            }
            if let Some(spec) = profile
                .spec_type
                .as_deref()
                .filter(|s| server::is_llama_spec_type(s))
            {
                println!("  speculative lookup: {spec}");
            }
            let sampling = config.profile_sampling(&profile);
            if !sampling.is_auto() {
                println!("  sampling: {}", sampling.summary());
            }
            println!("  model: {}", config.profile_model_id(&profile));
            let draft = config.profile_draft_model(&profile);
            println!(
                "  draft: {}",
                match (config.mtp_enabled(&profile), draft) {
                    (true, Some(d)) =>
                        format!("DFlash ×{} ({d})", config.effective_mtp_drafts(&profile)),
                    (true, None) => "on (no dflash/dspark file)".into(),
                    (false, _) => "off".into(),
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
        let margin = config.effective_vram_margin(&profile);
        println!(
            "Profile {}\n  ctx {} · kv {}{} · chunk {} · effort {}",
            profile.name,
            profile.ctx,
            profile.kv,
            profile
                .kv_host
                .as_deref()
                .map(|h| format!(" (host: {h})"))
                .unwrap_or_default(),
            profile.chunk,
            profile.effort
        );
        println!(
            "  vram reserve: {}",
            if margin > 0 {
                format!("{margin} MiB")
            } else {
                "engine default (512 MiB)".into()
            }
        );
        if config.ram_margin_mb > 0 {
            println!("  ram reserve: {} MiB", config.ram_margin_mb);
        }
        if let Some(ple) = &profile.ple_rows {
            println!("  ple rows: {ple}");
        }
        if let Some(par) = profile.parallel.filter(|&n| n > 1) {
            println!("  parallel slots: {par}");
        }
        if let Some(spec) = &profile.spec_type {
            println!("  speculative lookup: {spec}");
        }
        if profile.pin || profile.prefill_cpu || profile.fast_cpu {
            let mut opts = Vec::new();
            if profile.pin {
                opts.push("pin");
            }
            if profile.prefill_cpu {
                opts.push("prefill-cpu");
            }
            if profile.fast_cpu {
                opts.push("fast-cpu");
            }
            println!("  cpu options: {}", opts.join(" "));
        }
        let sampling = config.profile_sampling(&profile);
        if !sampling.is_auto() {
            println!("  sampling: {}", sampling.summary());
        }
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
                format!("on (×{} drafts)", config.effective_mtp_drafts(&profile))
            } else {
                "off".into()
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
            if config.opencode_auto
                && !opencode::has_backup()
                && let Some(st) = stats::fetch(&config.addr)
                && st.is_ready()
            {
                let target = opencode::Target {
                    addr: config.addr.clone(),
                    ctx: if st.ctx > 0 {
                        st.ctx as u32
                    } else {
                        profile.ctx
                    },
                    output: config.opencode_output(&profile),
                    image: vision,
                    model_id: if !st.model.is_empty() {
                        st.model
                    } else {
                        config.profile_model_id(&profile)
                    },
                };
                match opencode::apply_with(config.opencode_config_path.as_deref(), &target) {
                    Ok(()) => {
                        let _ = opencode::reload();
                        println!(
                            "  OpenCode · strata/{} · {} context · {} output",
                            target.model_id, target.ctx, target.output
                        );
                    }
                    Err(e) => println!("  OpenCode config failed. {e}"),
                }
            }
            return Ok(());
        }
        println!(
            "Switching from {} to {}",
            running.as_deref().unwrap_or("another profile"),
            profile.name
        );
        server::stop_pid(srv.pid)?;
        if opencode::has_backup()
            && matches!(
                opencode::revert_with(config.opencode_config_path.as_deref()),
                Ok(true)
            )
        {
            let _ = opencode::reload();
        }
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
    // what runs is what is remembered, so the next start - of the app or of
    // the server - comes back to this state
    remember(&mut config, &profile, vision);
    if config.opencode_auto {
        if has_flag(args, "--no-wait") {
            println!("  OpenCode · skipped (--no-wait); run 'brain sync' once ready");
        } else {
            println!("  Waiting for server to become ready…");
            match server::wait_ready(&config.addr, pid, std::time::Duration::from_secs(300)) {
                Ok(st) => {
                    let target = opencode::Target {
                        addr: config.addr.clone(),
                        ctx: if st.ctx > 0 {
                            st.ctx as u32
                        } else {
                            profile.ctx
                        },
                        output: config.opencode_output(&profile),
                        image: vision,
                        model_id: if !st.model.is_empty() {
                            st.model
                        } else {
                            config.profile_model_id(&profile)
                        },
                    };
                    match opencode::apply_with(config.opencode_config_path.as_deref(), &target) {
                        Ok(()) => {
                            let _ = opencode::reload();
                            println!(
                                "  OpenCode · strata/{} · {} context · {} output",
                                target.model_id, target.ctx, target.output
                            );
                        }
                        Err(e) => println!("  OpenCode config failed. {e}"),
                    }
                }
                Err(e) => {
                    eprintln!(
                        "brain: {e} (OpenCode was not modified; check {})",
                        config.log_file
                    );
                    return Err(e);
                }
            }
        }
    }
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
/// be, and what the model can take — or revert to the last saved config.
fn sync(cli: &Cli, args: &[String]) -> Result<()> {
    let oc_custom = cli.config.opencode_config_path.as_deref();
    if has_flag(args, "--revert") {
        match opencode::revert_with(oc_custom) {
            Ok(true) => {
                let _ = opencode::reload();
                println!("OpenCode reverted to previous config");
            }
            Ok(false) => println!("No saved OpenCode config to revert"),
            Err(e) => {
                eprintln!("brain: {e}");
                std::process::exit(1);
            }
        }
        return Ok(());
    }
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
    let target = opencode::Target {
        addr: cli.config.addr.clone(),
        ctx,
        output,
        image,
        model_id: model,
    };
    match opencode::apply_with(oc_custom, &target) {
        Ok(()) => {
            let _ = opencode::reload();
            println!(
                "OpenCode · strata/{} · {ctx} context · {output} output · {}",
                target.model_id,
                if image {
                    "text and images"
                } else {
                    "text only"
                }
            );
        }
        Err(e) => {
            eprintln!("brain: {e}");
            std::process::exit(1);
        }
    }
    Ok(())
}

/// Stop the server.
fn stop() -> Result<()> {
    let cfg = Config::load().ok();
    let stopped = match cfg.as_ref() {
        Some(c) => server::stop_for(c)?,
        None => server::stop()?,
    };
    let reverted =
        opencode::revert_with(cfg.as_ref().and_then(|c| c.opencode_config_path.as_deref()));
    if stopped {
        println!("Server stopped");
    } else {
        println!("Server already stopped");
    }
    match reverted {
        Ok(true) => {
            let _ = opencode::reload();
            println!("  OpenCode reverted to previous config");
        }
        Ok(false) => {}
        Err(e) => println!("  OpenCode revert failed. {e}"),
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
    if let Some(mut st) = stats {
        let mut reader = server::log::Reader::default();
        if (st.busy || st.backend == "llama.cpp") && !st.loading && !st.unloaded {
            reader.poll(&cli.config.log_file);
            reader.apply_llama_stats(&mut st);
        }
        if st.busy && !st.loading && !st.unloaded {
            use server::log::Progress;
            match reader.progress() {
                Progress::Prefill(rate) if st.live_tokens == 0 => {
                    println!("  live       prefill {rate:.1} tok/s")
                }
                Progress::Decode(rate) => println!("  live       decode {rate:.1} tok/s"),
                _ => println!("  live       {} generated tokens", st.live_tokens),
            }
        }
        let vram_used_mib = if st.vram.0 > 0 {
            st.vram.0 / 1024 / 1024
        } else {
            cli.info.server_vram()
        };
        let vram_total_mib = if st.vram.1 > 0 {
            st.vram.1 / 1024 / 1024
        } else {
            cli.info.vram_total
        };
        let device_label = if st.device.is_empty() {
            cli.info.gpu_name.as_str()
        } else {
            st.device.as_str()
        };
        println!(
            "  model      {}\n  context    {}\n  device     {} ({})\n  vram       {} of {}",
            st.model,
            st.ctx,
            device_label,
            st.backend,
            crate::sys::mib(vram_used_mib),
            crate::sys::mib(vram_total_mib),
        );
        if st.experts.0 > 0 || st.experts.1 > 0 {
            println!("  experts    {} GPU · {} CPU", st.experts.0, st.experts.1);
        }
        println!(
            "  requests   {} · {} prompt tokens · {} reply tokens\n  uptime     {}",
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

/// `brain profiles` or `brain profiles generate [--replace] [--kv q2,q4]`.
fn profiles_cmd(cli: &Cli, args: &[String]) -> Result<()> {
    if args.first().map(String::as_str) == Some("generate") {
        let replace = has_flag(&args[1..], "--replace");
        let hw = tuner::HardwareProfile::from_sys(&cli.info, &cli.config);
        let mut cfg = cli.config.clone();
        if let Some(kvs) = flag(&args[1..], "--kv") {
            let parsed = parse_kv_list(&kvs)?;
            cfg.tune_kvs = parsed;
        }
        let opts = tuner::TuneOptions::from_config(&cfg);
        let generated = tuner::generate_profiles(&hw, &opts);
        let count = generated.len();
        cfg.apply_generated_profiles(generated, hw.gpu_name.clone(), replace);
        cfg.save()?;
        println!(
            "{} {count} profiles for {} ({} · {} MiB AI budget, {} MiB desktop reserve)",
            if replace { "Replaced with" } else { "Merged" },
            hw.gpu_name,
            hw.tier_label(),
            hw.ai_budget_mb,
            hw.vram_margin_mb
        );
        println!("Default profile · {}", cfg.serve_profile);
        return Ok(());
    }
    list_profiles(cli);
    Ok(())
}

fn parse_kv_list(raw: &str) -> Result<Vec<String>> {
    let list: Vec<String> = raw
        .split(',')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    anyhow::ensure!(
        !list.is_empty(),
        "No KV formats provided (use e.g. q2,q4,q8,f16)"
    );
    Ok(list)
}

fn parse_ctx_k_list(raw: &str) -> Result<Vec<u32>> {
    let mut list = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim().trim_end_matches(['k', 'K']);
        if trimmed.is_empty() {
            continue;
        }
        let v = trimmed
            .parse::<u32>()
            .map_err(|_| anyhow::anyhow!("Invalid context size '{part}' (use e.g. 32,64,128)"))?;
        anyhow::ensure!(v > 0, "Context size must be positive");
        list.push(v);
    }
    anyhow::ensure!(!list.is_empty(), "No context sizes provided");
    list.sort_unstable();
    list.dedup();
    Ok(list)
}

/// `brain config [options]` — view or update machine, compute, memory, path, and integration settings.
fn config_cmd(cli: &Cli, args: &[String]) -> Result<()> {
    let mut cfg = cli.config.clone();
    let hw = tuner::HardwareProfile::from_sys(&cli.info, &cfg);
    let mut changed = false;

    let is_clear = |s: &str| {
        matches!(
            s.trim().to_ascii_lowercase().as_str(),
            "" | "auto" | "default" | "none" | "clear" | "off"
        )
    };

    if has_flag(args, "--auto") {
        cfg.vram_margin_mb = hw.recommended_vram_margin_mb();
        cfg.ram_margin_mb = hw.recommended_ram_margin_mb();
        cfg.renderer = gpu::recommended(hw.has_igpu).into();
        cfg.backend = if cli.info.vram_total == 0 {
            "cpu".into()
        } else {
            "auto".into()
        };
        changed = true;
    }
    if let Some(v) = flag(args, "--addr") {
        anyhow::ensure!(
            v.contains(':') && !v.trim().is_empty(),
            "Invalid server address '{v}' (expected HOST:PORT)"
        );
        cfg.addr = v.trim().to_string();
        changed = true;
    }
    if let Some(v) = flag(args, "--log-file") {
        cfg.log_file = if is_clear(&v) {
            format!("{}/serve.log", cfg.state_dir)
        } else {
            v.trim().to_string()
        };
        changed = true;
    }
    if let Some(v) = flag(args, "--backend") {
        let norm = match v.trim().to_ascii_lowercase().as_str() {
            "auto" => "auto",
            "cuda" => "cuda",
            "vulkan" | "vk" => "vulkan",
            "hip" | "rocm" => "hip",
            "cpu" | "none" => "cpu",
            other => {
                anyhow::bail!("Unknown backend '{other}' (use auto, cuda, vulkan, hip, or cpu)")
            }
        };
        cfg.backend = norm.to_string();
        changed = true;
    }
    if let Some(v) = flag(args, "--device") {
        cfg.gpu_devices = if v.trim().is_empty() {
            "0".into()
        } else {
            v.trim().to_string()
        };
        changed = true;
    }
    if let Some(v) = flag(args, "--split") {
        cfg.layer_split = (!is_clear(&v)).then(|| v.trim().to_string());
        changed = true;
    }
    if let Some(v) = flag(args, "--threads") {
        cfg.cpu_threads = if is_clear(&v) {
            None
        } else {
            let n: u32 = v
                .parse()
                .map_err(|_| anyhow::anyhow!("Invalid CPU thread count '{v}'"))?;
            (n > 0).then_some(n)
        };
        changed = true;
    }
    if let Some(v) = flag(args, "--vram-margin") {
        cfg.vram_margin_mb = v
            .parse()
            .map_err(|_| anyhow::anyhow!("Invalid VRAM reserve '{v}'"))?;
        changed = true;
    }
    if let Some(v) = flag(args, "--ram-margin") {
        cfg.ram_margin_mb = v
            .parse()
            .map_err(|_| anyhow::anyhow!("Invalid RAM reserve '{v}'"))?;
        changed = true;
    }
    if let Some(v) = flag(args, "--cache-ram") {
        cfg.cache_ram_mb =
            match v.trim().to_ascii_lowercase().as_str() {
                "default" | "auto" | "clear" => None,
                "off" | "none" => Some(0),
                _ => Some(v.parse().map_err(|_| {
                    anyhow::anyhow!("Invalid --cache-ram '{v}' (MiB, 0, or default)")
                })?),
            };
        changed = true;
    }
    if let Some(v) = flag(args, "--max-ram") {
        cfg.max_ram_mb = if is_clear(&v) {
            None
        } else {
            let mb: u64 = v
                .parse()
                .map_err(|_| anyhow::anyhow!("Invalid --max-ram '{v}' (MiB or off)"))?;
            (mb > 0).then_some(mb)
        };
        changed = true;
    }
    if let Some(v) = flag(args, "--gpu-layers") {
        cfg.llama_gpu_layers = match v.trim().to_ascii_lowercase().as_str() {
            "all" | "auto" | "default" => None,
            _ => Some(
                v.parse()
                    .map_err(|_| anyhow::anyhow!("Invalid --gpu-layers '{v}' (number or all)"))?,
            ),
        };
        changed = true;
    }
    if let Some(v) = flag(args, "--flash-attn") {
        let norm = match v.trim().to_ascii_lowercase().as_str() {
            "on" | "true" | "1" => "on",
            "auto" => "auto",
            "off" | "false" | "0" => "off",
            other => anyhow::bail!("Invalid --flash-attn '{other}' (use on, auto, or off)"),
        };
        cfg.llama_flash_attn = norm.to_string();
        changed = true;
    }
    if let Some(v) = flag(args, "--strata-bin") {
        cfg.rustingstrata_bin = (!is_clear(&v)).then(|| v.trim().to_string());
        changed = true;
    }
    if let Some(v) = flag(args, "--llama-bin") {
        cfg.llama_server_bin = (!is_clear(&v)).then(|| v.trim().to_string());
        changed = true;
    }
    if let Some(v) = flag(args, "--puli-bin") {
        cfg.llama_puli_bin = (!is_clear(&v)).then(|| v.trim().to_string());
        changed = true;
    }
    if let Some(v) = flag(args, "--extra-strata-args") {
        cfg.extra_strata_args = (!is_clear(&v)).then(|| v.trim().to_string());
        changed = true;
    }
    if let Some(v) = flag(args, "--extra-llama-args") {
        cfg.extra_llama_args = (!is_clear(&v)).then(|| v.trim().to_string());
        changed = true;
    }
    if let Some(v) = flag(args, "--bench-prompt") {
        cfg.bench_prompt_file = if is_clear(&v) {
            None
        } else {
            let p = launch_file(&v)
                .ok_or_else(|| anyhow::anyhow!("Benchmark prompt file not found: '{v}'"))?;
            Some(p)
        };
        changed = true;
    }
    if let Some(v) = flag(args, "--renderer") {
        cfg.renderer = gpu::Renderer::from_text(&v).as_str().to_string();
        changed = true;
    }
    if let Some(v) = flag(args, "--models-dir") {
        let abs = std::path::absolute(&v)
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or(v);
        anyhow::ensure!(
            std::path::Path::new(&abs).is_dir(),
            "Models directory not found: '{abs}'"
        );
        cfg.models_dir = abs;
        changed = true;
    }
    if let Some(v) = flag(args, "--lora-dir") {
        let abs = std::path::absolute(&v)
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or(v);
        anyhow::ensure!(
            std::path::Path::new(&abs).is_dir(),
            "LoRA directory not found: '{abs}'"
        );
        cfg.lora_dir = abs;
        changed = true;
    }
    if has_flag(args, "--opencode-auto") {
        cfg.opencode_auto = true;
        changed = true;
    }
    if has_flag(args, "--no-opencode-auto") {
        cfg.opencode_auto = false;
        changed = true;
    }
    if let Some(v) = flag(args, "--opencode-config") {
        cfg.opencode_config_path = (!is_clear(&v)).then(|| {
            std::path::absolute(&v)
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_else(|_| v.trim().to_string())
        });
        changed = true;
    }
    if let Some(v) = flag(args, "--opencode-output") {
        cfg.opencode_output = if is_clear(&v) {
            None
        } else {
            let n: u32 = v
                .parse()
                .map_err(|_| anyhow::anyhow!("Invalid --opencode-output '{v}'"))?;
            (n > 0).then_some(n)
        };
        changed = true;
    }
    if changed {
        cfg.save()?;
    }

    let hw = tuner::HardwareProfile::from_sys(&cli.info, &cfg);
    println!("Machine · {}", hw.gpu_name);
    println!(
        "  topology       {}",
        if hw.has_igpu {
            "Dual-GPU (iGPU + dGPU)"
        } else {
            "Single-GPU desktop"
        }
    );
    println!(
        "  VRAM total     {} MiB ({} MiB driver reserved)",
        hw.vram_total_mb, hw.vram_reserved_mb
    );
    println!(
        "  VRAM reserve   {} MiB (recommended {} MiB)",
        cfg.vram_margin_mb,
        hw.recommended_vram_margin_mb()
    );
    println!(
        "  AI VRAM budget {} MiB ({})",
        hw.ai_budget_mb,
        hw.tier_label()
    );
    println!(
        "  RAM reserve    {} MiB (of {} MiB total{})",
        cfg.ram_margin_mb,
        hw.ram_total_mb,
        cfg.max_ram_mb
            .map(|m| format!(", max-ram cap {m} MiB"))
            .unwrap_or_default()
    );
    println!(
        "  cache-ram      {}",
        cfg.cache_ram_mb
            .map(|m| format!("{m} MiB"))
            .unwrap_or_else(|| "engine default".into())
    );
    println!("  address        http://{}", cfg.addr);
    println!("  log file       {}", cfg.log_file);
    println!(
        "  compute        backend {} · device {} · split {} · threads {}",
        cfg.normalized_backend(),
        cfg.effective_gpu_devices(),
        cfg.layer_split.as_deref().unwrap_or("auto"),
        cfg.cpu_threads
            .map(|n| n.to_string())
            .unwrap_or_else(|| "auto".into())
    );
    println!(
        "  llama.cpp      gpu-layers {} · flash-attn {}",
        cfg.effective_llama_gpu_layers(),
        cfg.effective_flash_attn()
    );
    println!("  models dir     {}", cfg.models_dir);
    println!("  lora dir       {}", cfg.lora_dir);
    println!(
        "  binaries       rustingstrata={} · llama-server={} · llama-puli={}",
        cfg.rustingstrata_cmd(),
        cfg.llama_server_bin
            .as_deref()
            .unwrap_or(server::LLAMA_SERVER_BIN),
        cfg.llama_puli_bin
            .as_deref()
            .unwrap_or(server::LLAMA_PULI_BIN)
    );
    if let Some(ref extra) = cfg.extra_strata_args {
        println!("  strata args    {extra}");
    }
    if let Some(ref extra) = cfg.extra_llama_args {
        println!("  llama args     {extra}");
    }
    println!(
        "  bench prompt   {}",
        cfg.bench_prompt_file
            .as_deref()
            .unwrap_or("built-in realistic prompt")
    );
    println!("  renderer       {}", cfg.renderer);
    println!(
        "  opencode       {} · {} · output {}",
        if cfg.opencode_auto { "auto" } else { "manual" },
        cfg.opencode_config_path_buf().display(),
        cfg.opencode_output
            .map(|n| n.to_string())
            .unwrap_or_else(|| "auto".into())
    );
    println!(
        "  profiles       {} ({})",
        cfg.profiles.len(),
        if cfg.gpu_profile.is_empty() {
            "default starter table"
        } else {
            &cfg.gpu_profile
        }
    );
    Ok(())
}

/// `brain tune [--mode ...] [--profile ...] [--depth ...] [--kv ...] [--contexts ...] [--vram-margin ...]`
fn tune_cmd(cli: &Cli, args: &[String]) -> Result<()> {
    let mut cfg = cli.config.clone();
    if let Some(margin) = flag(args, "--vram-margin") {
        cfg.vram_margin_mb = margin
            .parse()
            .map_err(|_| anyhow::anyhow!("Invalid VRAM reserve '{margin}'"))?;
    }
    if let Some(kvs) = flag(args, "--kv") {
        cfg.tune_kvs = parse_kv_list(&kvs)?;
    }
    if let Some(ctxs) = flag(args, "--contexts") {
        cfg.tune_contexts_k = parse_ctx_k_list(&ctxs)?;
    }
    if let Some(v) = flag(args, "--min-prefill") {
        let val: f64 = v
            .parse()
            .map_err(|_| anyhow::anyhow!("Invalid --min-prefill '{v}'"))?;
        anyhow::ensure!(
            val.is_finite() && val >= 0.0,
            "--min-prefill must be non-negative"
        );
        cfg.tune_targets.min_prefill_tok_s = (val > 0.0).then_some(val);
    }
    if let Some(v) = flag(args, "--prefill-cap") {
        let val: f64 = v
            .parse()
            .map_err(|_| anyhow::anyhow!("Invalid --prefill-cap '{v}'"))?;
        anyhow::ensure!(
            val.is_finite() && val >= 0.0,
            "--prefill-cap must be non-negative"
        );
        cfg.tune_targets.prefill_cap_tok_s = (val > 0.0).then_some(val);
    }
    if has_flag(args, "--cap-prefill") {
        cfg.tune_targets.prefill_optional_above_min = true;
    }
    if let Some(v) = flag(args, "--min-decode") {
        let val: f64 = v
            .parse()
            .map_err(|_| anyhow::anyhow!("Invalid --min-decode '{v}'"))?;
        anyhow::ensure!(
            val.is_finite() && val >= 0.0,
            "--min-decode must be non-negative"
        );
        cfg.tune_targets.min_decode_tok_s = (val > 0.0).then_some(val);
    }
    if has_flag(args, "--cap-decode") {
        cfg.tune_targets.decode_optional_above_min = true;
    }
    if let Some(v) = flag(args, "--decode-weight") {
        let val: f64 = v
            .parse()
            .map_err(|_| anyhow::anyhow!("Invalid --decode-weight '{v}'"))?;
        anyhow::ensure!(
            val.is_finite() && val >= 0.0,
            "--decode-weight must be non-negative"
        );
        cfg.tune_targets.decode_weight = val;
    }
    if let Some(v) = flag(args, "--prefill-weight") {
        let val: f64 = v
            .parse()
            .map_err(|_| anyhow::anyhow!("Invalid --prefill-weight '{v}'"))?;
        anyhow::ensure!(
            val.is_finite() && val >= 0.0,
            "--prefill-weight must be non-negative"
        );
        cfg.tune_targets.prefill_weight = val;
    }
    if let Some(v) = flag(args, "--min-quality") {
        let val: f64 = v
            .parse()
            .map_err(|_| anyhow::anyhow!("Invalid --min-quality '{v}'"))?;
        anyhow::ensure!(
            val.is_finite() && (0.0..=100.0).contains(&val),
            "--min-quality must be between 0 and 100"
        );
        cfg.tune_targets.min_quality_pct = (val > 0.0).then_some(val);
    }
    if let Some(v) = flag(args, "--max-vram") {
        let val: u64 = v
            .parse()
            .map_err(|_| anyhow::anyhow!("Invalid --max-vram '{v}'"))?;
        cfg.tune_targets.max_vram_mb = (val > 0).then_some(val);
    }
    if let Some(v) = flag(args, "--pp") {
        let val: u32 = v
            .parse()
            .map_err(|_| anyhow::anyhow!("Invalid --pp '{v}'"))?;
        anyhow::ensure!(val >= 64, "--pp must be at least 64");
        cfg.tune_targets.bench_pp = Some(val);
    }
    if let Some(v) = flag(args, "--tg") {
        let val: u32 = v
            .parse()
            .map_err(|_| anyhow::anyhow!("Invalid --tg '{v}'"))?;
        anyhow::ensure!(val >= 1, "--tg must be at least 1");
        cfg.tune_targets.bench_tg = Some(val);
    }
    if let Some(v) = flag(args, "--reps") {
        let val: u32 = v
            .parse()
            .map_err(|_| anyhow::anyhow!("Invalid --reps '{v}'"))?;
        anyhow::ensure!(val >= 1, "--reps must be at least 1");
        cfg.tune_targets.bench_reps = Some(val);
    }
    if has_flag(args, "--refine") {
        cfg.tune_targets.refine_pass = true;
    }
    if has_flag(args, "--no-refine") {
        cfg.tune_targets.refine_pass = false;
    }
    if let Some(prompt_path) = flag(args, "--bench-prompt") {
        let resolved = launch_file(&prompt_path)
            .ok_or_else(|| anyhow::anyhow!("Benchmark prompt file not found: '{prompt_path}'"))?;
        cfg.bench_prompt_file = Some(resolved);
    }
    if has_flag(args, "--no-realistic-prompt") {
        cfg.tune_realistic_prompt = false;
    }
    if has_flag(args, "--no-host-kv") {
        cfg.tune_targets.allow_host_kv = false;
    }
    if has_flag(args, "--no-mtp-sweep") {
        cfg.tune_targets.allow_mtp_sweep = false;
    }
    if has_flag(args, "--no-spec-sweep") {
        cfg.tune_targets.allow_spec_sweep = false;
    }
    if has_flag(args, "--no-cpu-sweep") {
        cfg.tune_targets.allow_cpu_sweep = false;
    }
    let depth = match flag(args, "--depth") {
        Some(d) => tuner::TuneDepth::parse(&d).ok_or_else(|| {
            anyhow::anyhow!("Unknown depth '{d}' (use quick, standard, thorough)")
        })?,
        None => tuner::TuneDepth::Standard,
    };
    let mode = if has_flag(args, "--extended") {
        let name = flag(args, "--profile").unwrap_or_else(|| cfg.serve_profile.clone());
        tuner::TuneMode::ExtendedProfile(name)
    } else if let Some(m) = flag(args, "--mode") {
        if m.trim().eq_ignore_ascii_case("extended") {
            let name = flag(args, "--profile").unwrap_or_else(|| cfg.serve_profile.clone());
            tuner::TuneMode::ExtendedProfile(name)
        } else {
            tuner::TuneMode::parse(&m).ok_or_else(|| {
                anyhow::anyhow!(
                    "Unknown mode '{m}' (use full, max-speed, max-prefill, max-context, balanced, extended, all, calibrate)"
                )
            })?
        }
    } else if let Some(name) = flag(args, "--profile") {
        tuner::TuneMode::SingleProfile(name)
    } else {
        tuner::TuneMode::FullSuite
    };

    let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    tuner::run_tune(cfg, mode, depth, cancel, |ev| match ev {
        tuner::TuneEvent::Started { mode, total } => {
            println!(
                "Auto-tune · {mode} ({total} trials · depth {})",
                depth.label()
            );
        }
        tuner::TuneEvent::Step {
            index,
            total,
            label,
            detail,
        } => {
            println!("[{index}/{total}] {label} — {detail}");
        }
        tuner::TuneEvent::Trial(t) => {
            if t.ok {
                let tag = if t.confirmed {
                    if t.targets_met { "CONF" } else { "MISS" }
                } else if t.targets_met {
                    "PASS"
                } else {
                    "MISS"
                };
                let mut extras = Vec::new();
                if let Some(m) = t.vram_used_mb {
                    extras.push(format!("VRAM {m} MiB"));
                }
                let jitter_pct = if t.expert_hit_pct.is_some() {
                    t.prefill_spread_pct.or(t.decode_spread_pct)
                } else {
                    t.decode_spread_pct.or(t.prefill_spread_pct)
                };
                if let Some(sp) = jitter_pct.filter(|v| *v >= 0.1) {
                    extras.push(format!("±{sp:.1}%"));
                }
                if let Some(hit) = t.expert_hit_pct {
                    extras.push(format!("hit {hit:.1}%"));
                }
                if let Some(acc) = t.draft_accept_pct {
                    extras.push(format!("draft {acc:.0}%"));
                }
                if !t.targets_met {
                    extras.push(t.detail.clone());
                }
                let suffix = if extras.is_empty() {
                    String::new()
                } else {
                    format!(" · {}", extras.join(" · "))
                };
                println!(
                    "  {tag}  prefill {:6.1} tok/s · decode {:5.1} tok/s{suffix}",
                    t.prefill_tok_s, t.decode_tok_s,
                );
            } else {
                println!("  FAIL  {}", t.detail);
            }
        }
        tuner::TuneEvent::Best(p) => {
            println!(
                "  Best {}: ctx {} · kv {} · chunk {} · {:.1}/{:.1} tok/s",
                p.name, p.ctx, p.kv, p.chunk, p.prefill_tok_s, p.decode_tok_s
            );
        }
        tuner::TuneEvent::ProfileUpdated(_) | tuner::TuneEvent::ProfilesSynced(_) => {}
        tuner::TuneEvent::Log(line) => println!("  {line}"),
        tuner::TuneEvent::Finished { summary, .. } => println!("Done · {summary}"),
    })?;
    Ok(())
}

/// The context profiles, with their measured speeds.
fn list_profiles(cli: &Cli) {
    // the name column is as wide as the longest name
    let width = cli
        .config
        .profiles
        .iter()
        .map(|p| p.name.len())
        .max()
        .unwrap_or(14)
        .clamp(14, 28)
        + 2;
    println!(
        "  {:<w$}{:<10}{:<8}{:<10}{:<7}{:<6}{:>9}{:>9}",
        "profile",
        "goal",
        "ctx",
        "kv",
        "chunk",
        "mtp",
        "prefill",
        "decode",
        w = width
    );
    for p in &cli.config.profiles {
        let kv = if p.kv_host.as_deref().is_some_and(|h| !h.is_empty()) {
            format!("{}·ram", p.kv)
        } else {
            p.kv.clone()
        };
        let mtp = if cli.config.mtp_enabled(p) {
            format!("×{}", cli.config.effective_mtp_drafts(p))
        } else {
            "off".into()
        };
        let fmt_rate = |v: f64| {
            if v > 0.0 {
                format!("{v:.1}")
            } else {
                "—".into()
            }
        };
        println!(
            "  {:<w$}{:<10}{:<8}{:<10}{:<7}{:<6}{:>9}{:>9}",
            p.name,
            p.goal_label().unwrap_or("—"),
            format!("{}K", p.ctx / 1024),
            kv,
            p.chunk,
            mtp,
            fmt_rate(p.prefill_tok_s),
            fmt_rate(p.decode_tok_s),
            w = width
        );
    }
}

/// Manage models and scanned model folders (`brain models [add|remove|dir ...]`).
fn models_cmd(cli: &Cli, args: &[String]) -> Result<()> {
    match args.first().map(String::as_str) {
        None => {
            list_models(cli);
            Ok(())
        }
        Some("add") => {
            let raw_path = args
                .get(1)
                .filter(|s| !s.starts_with('-'))
                .ok_or_else(|| anyhow::anyhow!("brain models add requires a .gguf file path"))?;
            let abs = launch_file(raw_path)
                .ok_or_else(|| anyhow::anyhow!("Model file not found: '{raw_path}'"))?;
            anyhow::ensure!(
                std::path::Path::new(&abs)
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("gguf")),
                "Model file must be a .gguf file: '{abs}'"
            );
            let norm = models::first_shard(std::path::Path::new(&abs));
            let mut cfg = cli.config.clone();
            let mut entry = cfg
                .model_entry(std::path::Path::new(&norm))
                .cloned()
                .unwrap_or_else(|| config::ModelEntry {
                    path: norm.clone(),
                    ..config::ModelEntry::default()
                });
            entry.path = norm.clone();

            let rest = &args[2..];
            if let Some(name) = flag(rest, "--name") {
                entry.name = (!name.trim().is_empty()).then_some(name);
            }
            if let Some(engine) = flag(rest, "--engine") {
                let norm_eng = engine.trim().to_ascii_lowercase();
                anyhow::ensure!(
                    matches!(
                        norm_eng.as_str(),
                        "auto"
                            | "rustingstrata"
                            | "strata"
                            | "llama-server"
                            | "llama"
                            | "llama-puli"
                            | "puli"
                    ),
                    "Unknown engine '{engine}' (use auto, rustingstrata, llama-server, or llama-puli)"
                );
                entry.engine = (norm_eng != "auto").then_some(norm_eng);
            }
            if let Some(mtp) = flag(rest, "--mtp-model") {
                let p = launch_file(&mtp)
                    .ok_or_else(|| anyhow::anyhow!("MTP file not found: '{mtp}'"))?;
                entry.mtp_model = Some(p);
            }
            if let Some(draft) = flag(rest, "--draft-model") {
                let p = launch_file(&draft)
                    .ok_or_else(|| anyhow::anyhow!("Draft model file not found: '{draft}'"))?;
                entry.draft_model = Some(p);
            }
            if let Some(mmproj) = flag(rest, "--mmproj") {
                let p = launch_file(&mmproj)
                    .ok_or_else(|| anyhow::anyhow!("Vision mmproj file not found: '{mmproj}'"))?;
                entry.mmproj_model = Some(p);
            }
            if has_flag(rest, "--swa-full") {
                entry.swa_full = Some(true);
            }
            if has_flag(rest, "--no-swa-full") {
                entry.swa_full = Some(false);
            }

            let saved_path = cfg.upsert_model_entry(entry)?;
            if has_flag(rest, "--select") {
                let created = cfg.set_model(&saved_path)?;
                if created {
                    let hw = tuner::HardwareProfile::from_sys(&cli.info, &cfg);
                    let opts = tuner::TuneOptions::from_config(&cfg);
                    let generated = tuner::generate_profiles(&hw, &opts);
                    cfg.apply_generated_profiles(generated, hw.gpu_name.clone(), true);
                    cfg.save()?;
                }
            }
            let display = cfg.model_display_name(std::path::Path::new(&saved_path));
            let eng = cfg.engine_label_for_model(std::path::Path::new(&saved_path));
            println!("Saved model {display} ({eng}) -> {saved_path}");
            Ok(())
        }
        Some("remove") => {
            let target = args.get(1).filter(|s| !s.starts_with('-')).ok_or_else(|| {
                anyhow::anyhow!("brain models remove requires a model name or path")
            })?;
            let resolved = find_model(cli, target).unwrap_or_else(|| target.clone());
            let mut cfg = cli.config.clone();
            if cfg.remove_model_entry(&resolved)? {
                println!("Removed model entry for {resolved}");
            } else {
                anyhow::bail!("No saved custom model or override found for '{target}'");
            }
            Ok(())
        }
        Some("dir") => match args.get(1).map(String::as_str) {
            None => {
                println!("Model folders:");
                for (i, d) in cli.config.all_models_dirs().iter().enumerate() {
                    let role = if i == 0 { "primary" } else { "extra" };
                    println!("  {:<8} {d}", role);
                }
                Ok(())
            }
            Some(action @ ("set" | "add" | "remove")) => {
                let raw = args.get(2).ok_or_else(|| {
                    anyhow::anyhow!("brain models dir {action} requires a folder path")
                })?;
                let abs = std::path::absolute(raw)
                    .map(|p| p.to_string_lossy().to_string())
                    .unwrap_or_else(|_| raw.clone());
                let mut cfg = cli.config.clone();
                match action {
                    "set" => {
                        anyhow::ensure!(
                            std::path::Path::new(&abs).is_dir(),
                            "Folder not found: '{abs}'"
                        );
                        cfg.set_models_dir(&abs)?;
                        println!("Primary models folder set to {abs}");
                    }
                    "add" => {
                        anyhow::ensure!(
                            std::path::Path::new(&abs).is_dir(),
                            "Folder not found: '{abs}'"
                        );
                        if cfg.add_extra_models_dir(&abs)? {
                            println!("Added model folder {abs}");
                        } else {
                            println!("Model folder already configured: {abs}");
                        }
                    }
                    "remove" => {
                        if cfg.remove_extra_models_dir(&abs)? || cfg.remove_extra_models_dir(raw)? {
                            println!("Removed model folder {raw}");
                        } else {
                            anyhow::bail!("Extra model folder not found in config: '{raw}'");
                        }
                    }
                    _ => unreachable!(),
                }
                Ok(())
            }
            Some(other) => anyhow::bail!("Unknown dir subcommand '{other}' (use set, add, remove)"),
        },
        Some(other) => anyhow::bail!("Unknown models subcommand '{other}' (use add, remove, dir)"),
    }
}

/// The models, the adapters and the draft head that are on disk.
fn list_models(cli: &Cli) {
    let dirs = cli.config.all_models_dirs();
    println!("Models · {}", dirs.join(" · "));
    for m in cli.config.found() {
        let kind = match m.kind {
            crate::models::Kind::Base => "model",
            crate::models::Kind::Mtp => "mtp",
            crate::models::Kind::Draft => "draft",
            crate::models::Kind::Mmproj => "projector",
        };
        let label = if m.kind == crate::models::Kind::Base {
            let name = cli.config.model_display_name(&m.path);
            let eng = cli.config.engine_label_for_model(&m.path);
            let tag = if cli.config.is_custom_only_model(&m.path) {
                " [custom]"
            } else if cli.config.model_entry(&m.path).is_some() {
                " [override]"
            } else {
                ""
            };
            format!("{name} ({eng}){tag}")
        } else {
            m.name.clone()
        };
        println!(
            "  {:<9} {:<56} {:>8.1} GiB",
            kind,
            label,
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

/// `brain power [--gpu W] [--cpu-watts W] [--cpu-pl2 W] [--cpu-mhz MHz] [--turbo|--no-turbo] [--epp PREF] [--reset]`
fn power_cmd(cli: &Cli, args: &[String]) -> Result<()> {
    let state = &cli.info.power;
    if has_flag(args, "--reset") {
        let cmds = power::build_reset_commands(state);
        power::run_privileged_commands(&cmds)?;
        let mut cfg = cli.config.clone();
        cfg.set_power(config::PowerConfig::default())?;
        println!("Hardware power limits reset to defaults");
        return Ok(());
    }

    let mut cfg = cli.config.clone();
    let mut changed = false;
    if let Some(v) = flag(args, "--gpu") {
        cfg.power.gpu_limit_w = Some(
            v.parse()
                .map_err(|_| anyhow::anyhow!("Invalid GPU power limit '{v}'"))?,
        );
        changed = true;
    }
    if let Some(v) = flag(args, "--cpu-watts") {
        cfg.power.cpu_pl1_w = Some(
            v.parse()
                .map_err(|_| anyhow::anyhow!("Invalid CPU PL1 limit '{v}'"))?,
        );
        changed = true;
    }
    if let Some(v) = flag(args, "--cpu-pl2") {
        cfg.power.cpu_pl2_w = Some(
            v.parse()
                .map_err(|_| anyhow::anyhow!("Invalid CPU PL2 limit '{v}'"))?,
        );
        changed = true;
    }
    if let Some(v) = flag(args, "--cpu-mhz") {
        cfg.power.cpu_max_freq_mhz = Some(
            v.parse()
                .map_err(|_| anyhow::anyhow!("Invalid CPU max frequency '{v}'"))?,
        );
        changed = true;
    }
    if has_flag(args, "--turbo") {
        cfg.power.cpu_turbo = Some(true);
        changed = true;
    }
    if has_flag(args, "--no-turbo") {
        cfg.power.cpu_turbo = Some(false);
        changed = true;
    }
    if let Some(v) = flag(args, "--epp") {
        cfg.power.cpu_epp = Some(v);
        changed = true;
    }

    if changed {
        let cmds = power::build_apply_commands(&cfg.power, state)?;
        power::run_privileged_commands(&cmds)?;
        cfg.save()?;
        println!("Power limits applied");
        return Ok(());
    }

    println!("GPU power");
    if state.gpu.available {
        println!("  device       {}", state.gpu.name);
        println!(
            "  draw / limit {} / {} W (default {} W, range {}–{} W)",
            state
                .gpu
                .draw_w
                .map(|v| format!("{v:.1}"))
                .unwrap_or_else(|| "—".into()),
            state
                .gpu
                .limit_w
                .map(|v| format!("{v:.0}"))
                .unwrap_or_else(|| "—".into()),
            state
                .gpu
                .default_w
                .map(|v| format!("{v:.0}"))
                .unwrap_or_else(|| "—".into()),
            state
                .gpu
                .min_w
                .map(|v| format!("{v:.0}"))
                .unwrap_or_else(|| "—".into()),
            state
                .gpu
                .max_w
                .map(|v| format!("{v:.0}"))
                .unwrap_or_else(|| "—".into()),
        );
        if let Some(t) = state.gpu.temp_c {
            println!("  temperature  {t:.0} °C");
        }
    } else {
        println!("  unavailable (nvidia-smi not found)");
    }

    println!("\nCPU power");
    if !state.cpu.model.is_empty() {
        println!(
            "  model        {} ({} cores)",
            state.cpu.model, state.cpu.cores
        );
    }
    if state.cpu.rapl_available {
        let fmt_pl = |w: Option<u32>| match w {
            Some(v) if v > 500 => "unlocked".into(),
            Some(v) => format!("{v} W"),
            None => "—".into(),
        };
        println!(
            "  RAPL PL1/PL2 {} / {} (TDP {})",
            fmt_pl(state.cpu.pl1_w),
            fmt_pl(state.cpu.pl2_w),
            fmt_pl(state.cpu.tdp_w)
        );
    }
    if let (Some(cur), Some(cap), Some(max)) = (
        state.cpu.freq_cur_mhz,
        state.cpu.freq_cap_mhz,
        state.cpu.freq_max_mhz,
    ) {
        println!("  frequency    {cur} MHz avg (cap {cap} / max {max} MHz)");
    }
    if let Some(turbo) = state.cpu.turbo_enabled {
        println!("  turbo        {}", if turbo { "on" } else { "off" });
    }
    if let Some(ref epp) = state.cpu.epp_current {
        println!("  EPP          {epp}");
    }
    if let Some(t) = state.cpu.temp_c {
        println!("  temperature  {t:.0} °C");
    }
    Ok(())
}

fn help_cmd(args: &[String]) -> Result<()> {
    match args {
        [] => {
            usage();
            Ok(())
        }
        [topic] if topic.eq_ignore_ascii_case("all") => {
            print!("{}", help::format_cli(None));
            Ok(())
        }
        [topic] => match help::HelpTopic::parse(topic) {
            Some(t) => {
                print!("{}", help::format_cli(Some(t)));
                Ok(())
            }
            None => {
                eprintln!(
                    "brain: unknown help topic '{topic}'\nTopics: quickstart, drivers, toolkits (cuda/rocm), engines (strata/llama), models, config, opencode, fixes, all"
                );
                std::process::exit(1);
            }
        },
        _ => {
            eprintln!("Usage: brain help [topic]");
            std::process::exit(1);
        }
    }
}

fn doctor_cmd(args: &[String]) -> Result<()> {
    if let Some(pos) = args.iter().position(|a| a == "--guide") {
        let next = args.get(pos + 1).filter(|v| !v.starts_with('-'));
        match next.map(String::as_str) {
            None | Some("all") => print!("{}", help::format_cli(None)),
            Some(raw) => {
                let topic = help::HelpTopic::parse(raw).ok_or_else(|| {
                    anyhow::anyhow!(
                        "Unknown guide topic '{raw}' (use quickstart, drivers, cuda, engines, models, config, opencode, fixes, or all)"
                    )
                })?;
                print!("{}", help::format_cli(Some(topic)));
            }
        }
        return Ok(());
    }

    let issues_only = has_flag(args, "--issues");
    let checks = sys::doctor(&Config::load()?);
    let mut passed = 0usize;
    let mut warned = 0usize;
    let mut failed = 0usize;
    for c in &checks {
        match c.state {
            sys::CheckState::Pass => passed += 1,
            sys::CheckState::Warn => warned += 1,
            sys::CheckState::Fail => failed += 1,
        }
    }

    let mut printed_section = false;
    for cat in sys::CheckCategory::ALL {
        let rows: Vec<&sys::Check> = checks
            .iter()
            .filter(|c| c.category == cat)
            .filter(|c| !issues_only || c.state != sys::CheckState::Pass)
            .collect();
        if rows.is_empty() {
            continue;
        }
        if printed_section {
            println!();
        }
        printed_section = true;
        println!("== {} ==", cat.title());
        for check in rows {
            println!("{:<5?}  {} · {}", check.state, check.name, check.detail);
            if let Some(extra) = check.extra.as_deref().filter(|s| !s.is_empty()) {
                println!("       {extra}");
            }
            if let Some(fix) = check.fix.as_deref().filter(|s| !s.is_empty()) {
                println!("       Fix: {fix}");
            }
        }
    }

    if issues_only && !printed_section {
        println!("All {passed} checks passed.");
    } else {
        println!("\nSummary: {passed} passed · {warned} warnings · {failed} failed");
        if warned + failed > 0 {
            println!(
                "Tip: run 'brain doctor --guide' or 'brain help <topic>' for full setup & fix instructions."
            );
        }
    }
    Ok(())
}

/// Is the flag in the list?
fn validate_options(command: &str, args: &[String]) -> Result<()> {
    if command == "models" {
        return validate_models_options(args);
    }
    if command == "doctor" {
        return validate_doctor_options(args);
    }
    let mut args = args.iter();
    while let Some(option) = args.next() {
        match (command, option.as_str()) {
            (
                "serve",
                "--dry-run" | "--save" | "--vision" | "--no-vision" | "--mtp" | "--no-mtp"
                | "--no-lora" | "--pin" | "--no-pin" | "--prefill-cpu" | "--no-prefill-cpu"
                | "--fast-cpu" | "--no-fast-cpu" | "--no-wait",
            ) => continue,
            ("profiles", "generate" | "--replace") => continue,
            (
                "tune",
                "--extended"
                | "--cap-prefill"
                | "--cap-decode"
                | "--refine"
                | "--no-refine"
                | "--no-realistic-prompt"
                | "--no-host-kv"
                | "--no-mtp-sweep"
                | "--no-spec-sweep"
                | "--no-cpu-sweep",
            ) => continue,
            ("power", "--reset" | "--turbo" | "--no-turbo") => continue,
            ("config", "--auto" | "--opencode-auto" | "--no-opencode-auto") => continue,
            ("sync", "--revert") => continue,
            ("config", "--extra-strata-args" | "--extra-llama-args") => {
                anyhow::ensure!(
                    args.next().is_some_and(|v| !v.is_empty()),
                    "{option} requires a value"
                );
            }
            ("gui", "--page" | "-p")
            | (
                "serve",
                "--context" | "-c" | "--model" | "-m" | "--effort" | "--kv" | "--kv-host"
                | "--chunk" | "--vram-margin" | "--ple-rows" | "--parallel" | "--spec-type"
                | "--lora" | "--lora-scale" | "--mtp-drafts",
            )
            | ("profiles", "--kv")
            | (
                "tune",
                "--mode" | "--profile" | "--depth" | "--vram-margin" | "--kv" | "--contexts"
                | "--min-prefill" | "--prefill-cap" | "--min-decode" | "--decode-weight"
                | "--prefill-weight" | "--min-quality" | "--max-vram" | "--pp" | "--tg" | "--reps"
                | "--bench-prompt",
            )
            | ("power", "--gpu" | "--cpu-watts" | "--cpu-pl2" | "--cpu-mhz" | "--epp")
            | (
                "config",
                "--addr" | "--log-file" | "--backend" | "--device" | "--split" | "--threads"
                | "--vram-margin" | "--ram-margin" | "--cache-ram" | "--max-ram" | "--gpu-layers"
                | "--flash-attn" | "--strata-bin" | "--llama-bin" | "--puli-bin" | "--bench-prompt"
                | "--renderer" | "--models-dir" | "--lora-dir" | "--opencode-config"
                | "--opencode-output",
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

fn validate_doctor_options(args: &[String]) -> Result<()> {
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--issues" => i += 1,
            "--guide" => {
                i += 1;
                if let Some(topic) = args.get(i).filter(|v| !v.starts_with('-')) {
                    anyhow::ensure!(
                        topic.eq_ignore_ascii_case("all")
                            || help::HelpTopic::parse(topic).is_some(),
                        "Unknown guide topic '{topic}' (use quickstart, drivers, cuda, engines, models, config, opencode, fixes, or all)"
                    );
                    i += 1;
                }
            }
            other => anyhow::bail!("Unexpected argument '{other}' for brain doctor"),
        }
    }
    Ok(())
}

fn validate_models_options(args: &[String]) -> Result<()> {
    match args.first().map(String::as_str) {
        None => Ok(()),
        Some("add") => {
            anyhow::ensure!(
                args.get(1)
                    .is_some_and(|v| !v.is_empty() && !v.starts_with('-')),
                "brain models add requires a model file path"
            );
            let mut it = args[2..].iter();
            while let Some(opt) = it.next() {
                match opt.as_str() {
                    "--select" | "--swa-full" | "--no-swa-full" => continue,
                    "--name" | "--engine" | "--mtp-model" | "--draft-model" | "--mmproj" => {
                        anyhow::ensure!(
                            it.next()
                                .is_some_and(|v| !v.is_empty() && !v.starts_with('-')),
                            "{opt} requires a value"
                        );
                    }
                    _ => anyhow::bail!("Unexpected argument '{opt}' for brain models add"),
                }
            }
            Ok(())
        }
        Some("remove") => {
            anyhow::ensure!(
                args.len() == 2 && !args[1].is_empty() && !args[1].starts_with('-'),
                "Usage: brain models remove <name-or-path>"
            );
            Ok(())
        }
        Some("dir") => match args.get(1).map(String::as_str) {
            None => Ok(()),
            Some("set" | "add" | "remove") => {
                anyhow::ensure!(
                    args.len() == 3 && !args[2].is_empty() && !args[2].starts_with('-'),
                    "Usage: brain models dir {} <path>",
                    args[1]
                );
                Ok(())
            }
            Some(other) => {
                anyhow::bail!("Unexpected argument '{other}' for brain models dir")
            }
        },
        Some(other) => anyhow::bail!("Unexpected argument '{other}' for brain models"),
    }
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

/// A model we know: by path, filename group name, or custom display name.
fn find_model(cli: &Cli, value: &str) -> Option<String> {
    if let Some(path) = launch_file(value) {
        return Some(models::first_shard(std::path::Path::new(&path)));
    }
    cli.config
        .found()
        .into_iter()
        .find(|m| {
            m.kind == models::Kind::Base
                && (m.name == value
                    || cli
                        .config
                        .model_display_name(&m.path)
                        .eq_ignore_ascii_case(value))
        })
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
            "--vram-margin",
            "2048",
            "--kv-host",
            "all",
            "--pin",
            "--lora",
            "my file",
            "--dry-run",
        ];
        assert!(validate_options("serve", &valid.map(String::from)).is_ok());
        assert!(
            validate_options(
                "tune",
                &[
                    "--mode",
                    "full",
                    "--depth",
                    "quick",
                    "--kv",
                    "q2,q4",
                    "--contexts",
                    "32,64,128",
                    "--vram-margin",
                    "2048"
                ]
                .map(String::from)
            )
            .is_ok()
        );
        assert!(
            validate_options(
                "profiles",
                &["generate", "--replace", "--kv", "q2,q4"].map(String::from)
            )
            .is_ok()
        );
        assert!(
            validate_options(
                "config",
                &["--vram-margin", "2048", "--auto"].map(String::from)
            )
            .is_ok()
        );
        assert!(validate_options("serve", &["--no-wait".into()]).is_ok());
        assert!(validate_options("serve", &["--fast-cpu".into(), "--no-fast-cpu".into()]).is_ok());
        assert!(validate_options("sync", &["--revert".into()]).is_ok());
        assert!(validate_options("config", &["--opencode-auto".into()]).is_ok());
        assert!(validate_options("config", &["--no-opencode-auto".into()]).is_ok());
        assert!(
            validate_options(
                "tune",
                &[
                    "--profile",
                    "Q4-64K",
                    "--extended",
                    "--no-host-kv",
                    "--no-mtp-sweep",
                    "--no-spec-sweep",
                    "--no-cpu-sweep",
                    "--no-realistic-prompt",
                    "--bench-prompt",
                    "Cargo.toml"
                ]
                .map(String::from)
            )
            .is_ok()
        );
        assert!(
            validate_options(
                "power",
                &[
                    "--gpu",
                    "140",
                    "--cpu-watts",
                    "45",
                    "--cpu-pl2",
                    "65",
                    "--cpu-mhz",
                    "3600",
                    "--no-turbo",
                    "--epp",
                    "balance_power",
                ]
                .map(String::from)
            )
            .is_ok()
        );
        assert!(validate_options("power", &["--reset".into()]).is_ok());
        assert!(
            validate_options(
                "models",
                &[
                    "add",
                    "/models/Gemma-27B.gguf",
                    "--name",
                    "Gemma 27B",
                    "--engine",
                    "llama-server",
                    "--draft-model",
                    "/models/draft.gguf",
                    "--mmproj",
                    "/models/mmproj.gguf",
                    "--swa-full",
                    "--select",
                ]
                .map(String::from)
            )
            .is_ok()
        );
        assert!(validate_options("models", &["remove", "Gemma 27B"].map(String::from)).is_ok());
        assert!(
            validate_options("models", &["dir", "add", "/mnt/models"].map(String::from)).is_ok()
        );
        assert!(validate_options("models", &["dir"].map(String::from)).is_ok());
        assert!(validate_options("models", &["add"].map(String::from)).is_err());
        assert!(
            validate_options(
                "config",
                &[
                    "--addr",
                    "0.0.0.0:8080",
                    "--backend",
                    "vulkan",
                    "--device",
                    "0,1",
                    "--split",
                    "30,70",
                    "--threads",
                    "8",
                    "--cache-ram",
                    "4096",
                    "--max-ram",
                    "24576",
                    "--gpu-layers",
                    "32",
                    "--flash-attn",
                    "auto",
                    "--strata-bin",
                    "/opt/bin/rustingstrata",
                    "--llama-bin",
                    "/opt/bin/llama-server",
                    "--puli-bin",
                    "/opt/bin/llama-puli",
                    "--extra-strata-args",
                    "--arena --rpc 10.0.0.2:8090",
                    "--extra-llama-args",
                    "--mlock --no-mmap",
                    "--bench-prompt",
                    "default",
                    "--renderer",
                    "amd",
                    "--opencode-config",
                    "/tmp/opencode.json",
                    "--opencode-output",
                    "16384",
                    "--models-dir",
                    "/mnt/models",
                    "--lora-dir",
                    "/mnt/loras",
                ]
                .map(String::from)
            )
            .is_ok()
        );
        assert!(validate_options("doctor", &[]).is_ok());
        assert!(validate_options("doctor", &["--issues".into()]).is_ok());
        assert!(validate_options("doctor", &["--guide".into()]).is_ok());
        assert!(validate_options("doctor", &["--guide".into(), "cuda".into()]).is_ok());
        assert!(validate_options("doctor", &["--guide".into(), "all".into()]).is_ok());
        assert!(validate_options("doctor", &["--guide".into(), "bogus".into()]).is_err());
        assert!(validate_options("doctor", &["--bogus".into()]).is_err());
    }
}
