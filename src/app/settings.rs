//! General machine, hardware, compute, memory, engine path, and integration settings.

use gpui::prelude::*;
use gpui::{AnyElement, Context, FontWeight, SharedString, Styled, div, px};
use gpui_component::button::{Button, ButtonVariants};
use gpui_component::input::Input;
use gpui_component::{Disableable, Icon, Sizable};
use gpui_kit_assets::IconName;

use super::{Brain, BrowseTarget, ctx_text, widgets};
use crate::theme;

/// Non-scrolling structured card matching the panel header visual language so the
/// Settings page scrolls smoothly as a single document without nested scrollbars.
fn section(
    title: impl Into<SharedString>,
    subtitle: Option<String>,
    action: Option<AnyElement>,
    body: impl IntoElement,
) -> impl IntoElement {
    div()
        .flex()
        .flex_col()
        .w_full()
        .rounded(px(theme::RADIUS_PANEL))
        .bg(theme::surface())
        .border_1()
        .border_color(theme::border())
        .child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .px_3()
                .h(px(40.))
                .flex_shrink_0()
                .border_b_1()
                .border_color(theme::border())
                .child(
                    div()
                        .text_size(px(14.))
                        .truncate()
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(theme::text())
                        .child(title.into()),
                )
                .when_some(subtitle, |d, sub| {
                    d.child(
                        div()
                            .text_size(px(12.))
                            .truncate()
                            .text_color(theme::text_muted())
                            .child(sub),
                    )
                })
                .when_some(action, |d, act| {
                    d.child(div().flex_1().min_w_0()).child(act)
                }),
        )
        .child(div().p_3().flex().flex_col().gap_3().child(body))
}

fn field_row(label: impl Into<SharedString>, control: impl IntoElement) -> impl IntoElement {
    div()
        .flex()
        .flex_col()
        .gap_1()
        .child(
            div()
                .text_size(px(12.))
                .text_color(theme::text_dim())
                .child(label.into()),
        )
        .child(control)
}

fn bin_exists(cmd: &str) -> bool {
    let p = std::path::Path::new(cmd);
    if p.is_file() {
        return true;
    }
    if let Ok(path) = std::env::var("PATH") {
        for dir in path.split(':') {
            if !dir.is_empty() && std::path::Path::new(dir).join(cmd).is_file() {
                return true;
            }
        }
    }
    false
}

pub fn render(app: &mut Brain, cx: &mut Context<Brain>) -> AnyElement {
    let Some(inputs) = app.settings_inputs.as_ref() else {
        return div().into_any_element();
    };

    let hw = crate::tuner::HardwareProfile::from_sys(&app.info, &app.config);
    let busy = app.tune.running || app.stopping;
    let config_path = crate::config::Config::path().to_string_lossy().to_string();

    let addr_input = inputs.addr_input.clone();
    let log_file_input = inputs.log_file_input.clone();
    let gpu_devices_input = inputs.gpu_devices_input.clone();
    let layer_split_input = inputs.layer_split_input.clone();
    let bench_prompt_input = inputs.bench_prompt_input.clone();
    let opencode_path_input = inputs.opencode_path_input.clone();
    let strata_bin_input = inputs.strata_bin_input.clone();
    let llama_bin_input = inputs.llama_bin_input.clone();
    let puli_bin_input = inputs.puli_bin_input.clone();
    let extra_strata_input = inputs.extra_strata_input.clone();
    let extra_llama_input = inputs.extra_llama_input.clone();

    let cur_backend = app.config.normalized_backend();
    let cur_devices = app.config.effective_gpu_devices();
    let cur_addr = app.config.addr.clone();
    let cur_threads = app.config.cpu_threads;
    let cur_ngl = app.config.llama_gpu_layers;
    let cur_fa = app.config.effective_flash_attn();
    let cur_vram = app.config.vram_margin_mb;
    let cur_ram = app.config.ram_margin_mb;
    let cur_cache_ram = app.config.cache_ram_mb;
    let cur_max_ram = app.config.max_ram_mb;
    let cur_renderer = app.config.renderer.clone();
    let cur_oc_output = app.config.opencode_output;

    // ---- Top summary bar: Detected machine & quick actions -----------------
    let detected_gpu = if app.info.gpu_name.is_empty() {
        "No discrete GPU detected (CPU mode ready)".to_string()
    } else if app.info.vram_total > 0 {
        format!(
            "{} · {} VRAM",
            app.info.gpu_name,
            crate::sys::mib(app.info.vram_total)
        )
    } else {
        app.info.gpu_name.clone()
    };
    let host_summary = format!(
        "{} RAM · {} cores · {} · Config {}",
        crate::sys::mib(hw.ram_total_mb),
        hw.cores,
        if hw.has_igpu {
            "Dual-GPU"
        } else {
            "Single-GPU"
        },
        config_path
    );

    let top_bar = div()
        .flex()
        .items_center()
        .justify_between()
        .gap_3()
        .flex_wrap()
        .px_4()
        .py_3()
        .w_full()
        .bg(theme::surface())
        .border_1()
        .border_color(theme::border())
        .child(
            div()
                .flex()
                .flex_col()
                .gap_1()
                .min_w_0()
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap_2()
                        .child(widgets::lamp(if app.info.vram_total > 0 {
                            theme::ok()
                        } else {
                            theme::accent()
                        }))
                        .child(
                            div()
                                .text_size(px(14.))
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(theme::text())
                                .child(detected_gpu),
                        )
                        .child(widgets::tag(format!("Backend {}", cur_backend.to_uppercase()))),
                )
                .child(widgets::tag(host_summary)),
        )
        .child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(
                    Button::new("settings-auto-pc")
                        .primary()
                        .compact()
                        .disabled(busy)
                        .icon(Icon::new(IconName::RefreshCw))
                        .label("Auto-detect PC")
                        .tooltip("Apply recommended backend, VRAM/RAM reserves, and Vulkan UI renderer for this machine")
                        .on_click(cx.listener(|this, _, window, cx| {
                            this.auto_detect_pc(window, cx);
                            cx.notify();
                        })),
                )
                .child(
                    Button::new("settings-reset-defaults")
                        .ghost()
                        .compact()
                        .disabled(busy)
                        .label("Reset defaults")
                        .tooltip("Reset general settings to portable defaults while keeping your models and profiles")
                        .on_click(cx.listener(|this, _, window, cx| {
                            this.reset_general_settings(window, cx);
                            cx.notify();
                        })),
                ),
        );

    // ---- Card 1: Server & Network -----------------------------------------
    let addr_presets: &[(&str, &str)] = &[
        ("Local :8080", "127.0.0.1:8080"),
        ("LAN :8080", "0.0.0.0:8080"),
        ("Local :11434", "127.0.0.1:11434"),
    ];

    let network_card = section(
        "Server & Network",
        Some("Bind address & logs".into()),
        Some(
            Button::new("settings-save-net")
                .primary()
                .compact()
                .disabled(busy)
                .label("Apply")
                .on_click(cx.listener(|this, _, _, cx| {
                    this.save_network_settings(cx);
                    cx.notify();
                }))
                .into_any_element(),
        ),
        div()
            .flex()
            .flex_col()
            .gap_3()
            .child(field_row(
                "Bind address (HOST:PORT)",
                div()
                    .flex()
                    .flex_col()
                    .gap_2()
                    .child(Input::new(&addr_input).small())
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_1()
                            .flex_wrap()
                            .children(addr_presets.iter().map(|&(label, preset)| {
                                widgets::chip(
                                    format!("addr-preset-{preset}"),
                                    label,
                                    cur_addr == preset,
                                    cx.listener(move |this, _, window, cx| {
                                        this.set_addr_preset(preset, window, cx);
                                        cx.notify();
                                    }),
                                )
                            })),
                    ),
            ))
            .child(field_row(
                "Server log file",
                div()
                    .flex()
                    .items_center()
                    .gap_1()
                    .child(div().flex_1().min_w_0().child(Input::new(&log_file_input).small()))
                    .child(
                        Button::new("settings-browse-log")
                            .secondary()
                            .compact()
                            .label("Browse…")
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.browse_path(BrowseTarget::SetLogFile, window, cx);
                            })),
                    )
                    .child(
                        Button::new("settings-default-log")
                            .ghost()
                            .compact()
                            .label("Default")
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.reset_log_file_default(window, cx);
                                cx.notify();
                            })),
                    ),
            ))
            .child(widgets::kv("State dir", app.config.state_dir.clone()))
            .child(widgets::tag(
                "Changing address or log file updates live monitoring immediately. Restart a running server to bind a new port.",
            )),
    );

    // ---- Card 2: Compute & Hardware ---------------------------------------
    let backend_choices: &[(&str, &str)] = &[
        ("auto", "Auto"),
        ("cuda", "CUDA"),
        ("vulkan", "Vulkan"),
        ("hip", "HIP"),
        ("cpu", "CPU"),
    ];
    let device_presets: &[&str] = &["0", "1", "0,1"];
    let thread_presets: &[(&str, Option<u32>)] = &[
        ("Auto", None),
        ("4", Some(4)),
        ("6", Some(6)),
        ("8", Some(8)),
        ("12", Some(12)),
        ("16", Some(16)),
    ];
    let ngl_presets: &[(&str, Option<u32>)] = &[
        ("All (999)", None),
        ("CPU (0)", Some(0)),
        ("16", Some(16)),
        ("32", Some(32)),
        ("48", Some(48)),
    ];
    let fa_choices: &[(&str, &str)] = &[("on", "On"), ("auto", "Auto"), ("off", "Off")];

    let compute_card =
        section(
            "Compute & Hardware",
            Some("Backend, multi-GPU & threads".into()),
            Some(
                Button::new("settings-save-compute")
                    .primary()
                    .compact()
                    .disabled(busy)
                    .label("Apply")
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.save_compute_text_settings(cx);
                        cx.notify();
                    }))
                    .into_any_element(),
            ),
            div()
                .flex()
                .flex_col()
                .gap_3()
                .child(field_row(
                    "Inference backend (CUDA / Vulkan / ROCm HIP / CPU)",
                    div().flex().items_center().gap_1().flex_wrap().children(
                        backend_choices.iter().map(|&(key, label)| {
                            widgets::chip(
                                format!("backend-{key}"),
                                label,
                                cur_backend == key,
                                cx.listener(move |this, _, _, cx| {
                                    this.set_backend(key);
                                    cx.notify();
                                }),
                            )
                        }),
                    ),
                ))
                .child(field_row(
                    "GPU device(s) (--device / --main-gpu)",
                    div()
                        .flex()
                        .items_center()
                        .gap_1()
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .child(Input::new(&gpu_devices_input).small()),
                        )
                        .children(device_presets.iter().map(|&preset| {
                            widgets::chip(
                                format!("dev-preset-{preset}"),
                                preset,
                                cur_devices == preset,
                                cx.listener(move |this, _, window, cx| {
                                    this.set_gpu_devices_preset(preset, window, cx);
                                    cx.notify();
                                }),
                            )
                        })),
                ))
                .child(field_row(
                    "Multi-GPU layer split (--split / --tensor-split)",
                    div()
                        .flex()
                        .items_center()
                        .gap_1()
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .child(Input::new(&layer_split_input).small()),
                        )
                        .child(
                            Button::new("settings-clear-split")
                                .ghost()
                                .compact()
                                .label("Auto")
                                .on_click(cx.listener(|this, _, window, cx| {
                                    this.clear_layer_split(window, cx);
                                    cx.notify();
                                })),
                        ),
                ))
                .child(field_row(
                    "CPU worker threads (--threads)",
                    div()
                        .flex()
                        .items_center()
                        .gap_1()
                        .flex_wrap()
                        .child(
                            Button::new("threads-down")
                                .ghost()
                                .compact()
                                .icon(Icon::new(IconName::Minus))
                                .accessibility_label("Decrease CPU threads")
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.step_cpu_threads(-1);
                                    cx.notify();
                                })),
                        )
                        .child(
                            div()
                                .w(px(46.))
                                .text_center()
                                .text_size(px(12.))
                                .font_family(theme::MONO)
                                .text_color(theme::accent())
                                .child(match cur_threads {
                                    Some(n) => n.to_string(),
                                    None => "Auto".into(),
                                }),
                        )
                        .child(
                            Button::new("threads-up")
                                .ghost()
                                .compact()
                                .icon(Icon::new(IconName::Plus))
                                .accessibility_label("Increase CPU threads")
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.step_cpu_threads(1);
                                    cx.notify();
                                })),
                        )
                        .children(thread_presets.iter().map(|&(label, val)| {
                            widgets::chip(
                                format!("threads-preset-{label}"),
                                label,
                                cur_threads == val,
                                cx.listener(move |this, _, _, cx| {
                                    this.set_cpu_threads(val);
                                    cx.notify();
                                }),
                            )
                        })),
                ))
                .child(field_row(
                    "llama.cpp GPU layers (--n-gpu-layers)",
                    div().flex().items_center().gap_1().flex_wrap().children(
                        ngl_presets.iter().map(|&(label, val)| {
                            widgets::chip(
                                format!("ngl-preset-{label}"),
                                label,
                                cur_ngl == val,
                                cx.listener(move |this, _, _, cx| {
                                    this.set_llama_gpu_layers(val);
                                    cx.notify();
                                }),
                            )
                        }),
                    ),
                ))
                .child(field_row(
                    "llama.cpp Flash Attention (--flash-attn)",
                    div()
                        .flex()
                        .items_center()
                        .gap_1()
                        .children(fa_choices.iter().map(|&(key, label)| {
                            widgets::chip(
                                format!("fa-{key}"),
                                label,
                                cur_fa == key,
                                cx.listener(move |this, _, _, cx| {
                                    this.set_llama_flash_attn(key);
                                    cx.notify();
                                }),
                            )
                        })),
                )),
        );

    // ---- Card 3: Memory & Reserves ----------------------------------------
    let vram_presets: &[(&str, u64)] = &[
        ("Engine", 0),
        ("512M", 512),
        ("1G", 1024),
        ("2G", 2048),
        ("3G", 3072),
        ("4G", 4096),
    ];
    let ram_presets: &[(&str, u64)] = &[
        ("Engine", 0),
        ("512M", 512),
        ("2G", 2048),
        ("4G", 4096),
        ("8G", 8192),
    ];
    let cache_ram_presets: &[(&str, Option<u64>)] = &[
        ("Default", None),
        ("Off (0)", Some(0)),
        ("1G", Some(1024)),
        ("2G", Some(2048)),
        ("4G", Some(4096)),
        ("8G", Some(8192)),
        ("16G", Some(16384)),
    ];
    let max_ram_presets: &[(&str, Option<u64>)] = &[
        ("Off", None),
        ("8G", Some(8192)),
        ("16G", Some(16384)),
        ("24G", Some(24576)),
        ("32G", Some(32768)),
        ("48G", Some(49152)),
        ("64G", Some(65536)),
    ];

    let memory_card =
        section(
            "Memory & Reserves",
            Some(format!(
                "AI VRAM budget {}",
                crate::sys::mib(hw.ai_budget_mb)
            )),
            None,
            div()
                .flex()
                .flex_col()
                .gap_3()
                .child(field_row(
                    "Desktop VRAM reserve (--vram-margin)",
                    div()
                        .flex()
                        .items_center()
                        .gap_1()
                        .flex_wrap()
                        .child(
                            Button::new("set-vram-down")
                                .ghost()
                                .compact()
                                .disabled(busy || cur_vram == 0)
                                .icon(Icon::new(IconName::Minus))
                                .accessibility_label("Decrease VRAM reserve")
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.step_vram_margin(-256);
                                    cx.notify();
                                })),
                        )
                        .child(
                            div()
                                .w(px(70.))
                                .text_center()
                                .text_size(px(12.))
                                .font_family(theme::MONO)
                                .text_color(theme::accent())
                                .child(if cur_vram > 0 {
                                    format!("{} MiB", widgets::count(cur_vram))
                                } else {
                                    "Engine".into()
                                }),
                        )
                        .child(
                            Button::new("set-vram-up")
                                .ghost()
                                .compact()
                                .disabled(busy)
                                .icon(Icon::new(IconName::Plus))
                                .accessibility_label("Increase VRAM reserve")
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.step_vram_margin(256);
                                    cx.notify();
                                })),
                        )
                        .children(vram_presets.iter().map(|&(label, mb)| {
                            widgets::chip(
                                format!("set-vram-{mb}"),
                                label,
                                cur_vram == mb,
                                cx.listener(move |this, _, _, cx| {
                                    this.set_vram_margin(mb);
                                    cx.notify();
                                }),
                            )
                        })),
                ))
                .child(field_row(
                    "Host RAM reserve for OS & desktop (--ram-margin)",
                    div().flex().items_center().gap_1().flex_wrap().children(
                        ram_presets.iter().map(|&(label, mb)| {
                            widgets::chip(
                                format!("set-ram-{mb}"),
                                label,
                                cur_ram == mb,
                                cx.listener(move |this, _, _, cx| {
                                    this.set_ram_margin(mb);
                                    cx.notify();
                                }),
                            )
                        }),
                    ),
                ))
                .child(field_row(
                    "Host prefix cache RAM (--cache-ram)",
                    div().flex().items_center().gap_1().flex_wrap().children(
                        cache_ram_presets.iter().map(|&(label, val)| {
                            widgets::chip(
                                format!("set-cram-{label}"),
                                label,
                                cur_cache_ram == val,
                                cx.listener(move |this, _, _, cx| {
                                    this.set_cache_ram(val);
                                    cx.notify();
                                }),
                            )
                        }),
                    ),
                ))
                .child(field_row(
                    "Absolute host RAM cap (--max-ram, RustingStrata)",
                    div().flex().items_center().gap_1().flex_wrap().children(
                        max_ram_presets.iter().map(|&(label, val)| {
                            widgets::chip(
                                format!("set-maxram-{label}"),
                                label,
                                cur_max_ram == val,
                                cx.listener(move |this, _, _, cx| {
                                    this.set_max_ram(val);
                                    cx.notify();
                                }),
                            )
                        }),
                    ),
                )),
        );

    // ---- Card 4: Desktop & OpenCode Integration ---------------------------
    let renderer_choices: &[(&str, &str, crate::gpu::Renderer)] = &[
        ("software", "Software", crate::gpu::Renderer::Software),
        ("auto", "Auto", crate::gpu::Renderer::Auto),
        ("nvidia", "NVIDIA", crate::gpu::Renderer::Nvidia),
        ("amd", "AMD", crate::gpu::Renderer::Amd),
        ("intel", "Intel", crate::gpu::Renderer::Intel),
    ];
    let installed_icds: Vec<&str> = renderer_choices
        .iter()
        .filter(|&&(_, _, r)| r != crate::gpu::Renderer::Auto && crate::gpu::has_icd(r))
        .map(|&(_, label, _)| label)
        .collect();
    let oc_out_presets: &[(&str, Option<u32>)] = &[
        ("Auto (¼ ctx)", None),
        ("8K", Some(8192)),
        ("16K", Some(16384)),
        ("32K", Some(32768)),
    ];

    let desktop_card = section(
        "Desktop & OpenCode",
        Some("UI renderer & editor sync".into()),
        None,
        div()
            .flex()
            .flex_col()
            .gap_3()
            .child(field_row(
                "Window Vulkan renderer (restart GUI to apply)",
                div()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .child(div().flex().items_center().gap_1().flex_wrap().children(
                        renderer_choices.iter().map(|&(key, label, variant)| {
                            let installed = crate::gpu::has_icd(variant);
                            let display = if installed {
                                label.to_string()
                            } else {
                                format!("{label} (n/a)")
                            };
                            widgets::chip(
                                format!("set-renderer-{key}"),
                                display,
                                cur_renderer.eq_ignore_ascii_case(key),
                                cx.listener(move |this, _, _, cx| {
                                    this.set_renderer(key);
                                    cx.notify();
                                }),
                            )
                        }),
                    ))
                    .child(widgets::tag(if installed_icds.is_empty() {
                        "Detected Vulkan ICDs: session default only".to_string()
                    } else {
                        format!("Installed Vulkan ICDs: {}", installed_icds.join(" · "))
                    })),
            ))
            .child(div().h(px(1.)).w_full().bg(theme::border_soft()))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_3()
                    .px_2()
                    .py(px(6.))
                    .bg(theme::surface_raised())
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .flex()
                            .flex_col()
                            .gap_1()
                            .child(
                                div()
                                    .text_size(px(13.))
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(theme::text())
                                    .child("OpenCode auto-configure"),
                            )
                            .child(widgets::tag(if app.opencode_active {
                                "Active · Reverts automatically when server stops"
                            } else {
                                "Point OpenCode at local server on ready & revert on stop"
                            })),
                    )
                    .child(widgets::pixel_switch(
                        "settings-opencode-auto",
                        app.config.opencode_auto,
                        cx.listener(|this, _, _, cx| {
                            this.toggle_opencode_auto();
                            cx.notify();
                        }),
                    )),
            )
            .child(field_row(
                "OpenCode config file (opencode.json)",
                div()
                    .flex()
                    .items_center()
                    .gap_1()
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .child(Input::new(&opencode_path_input).small()),
                    )
                    .child(
                        Button::new("settings-browse-oc")
                            .secondary()
                            .compact()
                            .label("Browse…")
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.browse_path(BrowseTarget::SetOpenCodeConfig, window, cx);
                            })),
                    )
                    .child(
                        Button::new("settings-save-oc")
                            .primary()
                            .compact()
                            .label("Apply")
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.save_opencode_path(cx);
                                cx.notify();
                            })),
                    )
                    .child(
                        Button::new("settings-default-oc")
                            .ghost()
                            .compact()
                            .label("Default")
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.reset_opencode_path(window, cx);
                                cx.notify();
                            })),
                    ),
            ))
            .child(field_row(
                "OpenCode reply limit (max_tokens)",
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .flex_wrap()
                    .child(div().flex().items_center().gap_1().flex_wrap().children(
                        oc_out_presets.iter().map(|&(label, val)| {
                            widgets::chip(
                                format!("oc-out-{label}"),
                                label,
                                cur_oc_output == val,
                                cx.listener(move |this, _, _, cx| {
                                    this.set_opencode_output(val);
                                    cx.notify();
                                }),
                            )
                        }),
                    ))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_1()
                            .child(
                                Button::new("settings-sync-oc")
                                    .secondary()
                                    .compact()
                                    .label("Sync now")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.sync_opencode_now();
                                        cx.notify();
                                    })),
                            )
                            .child(
                                Button::new("settings-revert-oc")
                                    .ghost()
                                    .compact()
                                    .disabled(!app.opencode_active)
                                    .label("Revert")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.revert_opencode_now();
                                        cx.notify();
                                    })),
                            ),
                    ),
            )),
    );

    // ---- Card 5 (Full width): Paths, Engine Binaries & Extra CLI Flags ----
    let resolved_strata = app.config.rustingstrata_cmd();
    let strata_ok = bin_exists(&resolved_strata);
    let resolved_llama = app
        .config
        .llama_server_bin
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| {
            crate::server::llama_server_cmd_for_bin(crate::server::LLAMA_SERVER_BIN)
        });
    let llama_ok = bin_exists(&resolved_llama);
    let resolved_puli = app
        .config
        .llama_puli_bin
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| crate::server::llama_server_cmd_for_bin(crate::server::LLAMA_PULI_BIN));
    let puli_ok = bin_exists(&resolved_puli);

    let bin_row = |id_prefix: &'static str,
                   title: &'static str,
                   resolved: String,
                   ok: bool,
                   input_entity: gpui::Entity<gpui_component::input::InputState>,
                   browse_target: BrowseTarget,
                   clear_key: &'static str,
                   cx: &mut Context<Brain>| {
        div()
            .flex()
            .flex_col()
            .gap_1()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_2()
                            .child(widgets::lamp(if ok {
                                theme::ok()
                            } else {
                                theme::text_muted()
                            }))
                            .child(
                                div()
                                    .text_size(px(12.))
                                    .text_color(theme::text_dim())
                                    .child(title),
                            ),
                    )
                    .child(widgets::tag(if ok {
                        format!("Found: {resolved}")
                    } else {
                        format!("Not found ({resolved})")
                    })),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_1()
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .child(Input::new(&input_entity).small()),
                    )
                    .child(
                        Button::new(format!("browse-{id_prefix}"))
                            .secondary()
                            .compact()
                            .label("Browse…")
                            .on_click(cx.listener(move |this, _, window, cx| {
                                this.browse_path(browse_target, window, cx);
                            })),
                    )
                    .child(
                        Button::new(format!("clear-{id_prefix}"))
                            .ghost()
                            .compact()
                            .label("Auto")
                            .on_click(cx.listener(move |this, _, window, cx| {
                                this.clear_engine_bin(clear_key, window, cx);
                                cx.notify();
                            })),
                    ),
            )
    };

    let active_profile_ctx = ctx_text(app.profile().ctx as u64);
    let paths_card = section(
        "Paths, Engine Binaries & Extra CLI Flags",
        Some(format!("Active profile {} ({active_profile_ctx})", app.profile().name)),
        Some(
            Button::new("settings-save-paths")
                .primary()
                .compact()
                .disabled(busy)
                .label("Save paths & flags")
                .on_click(cx.listener(|this, _, _, cx| {
                    this.save_paths_and_flags(cx);
                    cx.notify();
                }))
                .into_any_element(),
        ),
        div()
            .flex()
            .flex_col()
            .gap_3()
            .child(
                div()
                    .flex()
                    .gap_3()
                    .w_full()
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap_2()
                            .px_2()
                            .py(px(6.))
                            .bg(theme::surface_raised())
                            .child(
                                div()
                                    .min_w_0()
                                    .flex()
                                    .flex_col()
                                    .child(
                                        div()
                                            .text_size(px(11.))
                                            .text_color(theme::text_muted())
                                            .child("Primary models folder"),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(12.))
                                            .font_family(theme::MONO)
                                            .truncate()
                                            .text_color(theme::text())
                                            .child(app.config.models_dir.clone()),
                                    ),
                            )
                            .child(
                                Button::new("settings-browse-models-dir")
                                    .secondary()
                                    .compact()
                                    .label("Browse…")
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.browse_path(BrowseTarget::SetModelsDir, window, cx);
                                    })),
                            ),
                    )
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap_2()
                            .px_2()
                            .py(px(6.))
                            .bg(theme::surface_raised())
                            .child(
                                div()
                                    .min_w_0()
                                    .flex()
                                    .flex_col()
                                    .child(
                                        div()
                                            .text_size(px(11.))
                                            .text_color(theme::text_muted())
                                            .child("LoRA adapters folder"),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(12.))
                                            .font_family(theme::MONO)
                                            .truncate()
                                            .text_color(theme::text())
                                            .child(app.config.lora_dir.clone()),
                                    ),
                            )
                            .child(
                                Button::new("settings-browse-lora-dir")
                                    .secondary()
                                    .compact()
                                    .label("Browse…")
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.browse_path(BrowseTarget::SetLoraDir, window, cx);
                                    })),
                            ),
                    ),
            )
            .child(field_row(
                "Custom benchmark prompt file (--prompt-file)",
                div()
                    .flex()
                    .items_center()
                    .gap_1()
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .child(Input::new(&bench_prompt_input).small()),
                    )
                    .child(
                        Button::new("settings-browse-prompt")
                            .secondary()
                            .compact()
                            .label("Browse…")
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.browse_path(BrowseTarget::SetBenchPrompt, window, cx);
                            })),
                    )
                    .child(
                        Button::new("settings-clear-prompt")
                            .ghost()
                            .compact()
                            .label("Built-in")
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.clear_bench_prompt(window, cx);
                                cx.notify();
                            })),
                    ),
            ))
            .child(div().h(px(1.)).w_full().bg(theme::border_soft()))
            .child(bin_row(
                "strata-bin",
                "rustingstrata executable",
                resolved_strata,
                strata_ok,
                strata_bin_input,
                BrowseTarget::SetStrataBin,
                "rustingstrata",
                cx,
            ))
            .child(bin_row(
                "llama-bin",
                "llama-server executable",
                resolved_llama,
                llama_ok,
                llama_bin_input,
                BrowseTarget::SetLlamaBin,
                "llama-server",
                cx,
            ))
            .child(bin_row(
                "puli-bin",
                "llama-puli executable (optional TQ1_G fallback)",
                resolved_puli,
                puli_ok,
                puli_bin_input,
                BrowseTarget::SetPuliBin,
                "llama-puli",
                cx,
            ))
            .child(div().h(px(1.)).w_full().bg(theme::border_soft()))
            .child(
                div()
                    .flex()
                    .gap_3()
                    .w_full()
                    .child(
                        div().flex_1().min_w_0().child(field_row(
                            "Extra rustingstrata CLI flags",
                            Input::new(&extra_strata_input).small(),
                        )),
                    )
                    .child(
                        div().flex_1().min_w_0().child(field_row(
                            "Extra llama-server CLI flags",
                            Input::new(&extra_llama_input).small(),
                        )),
                    ),
            )
            .child(widgets::tag(
                "Supports shell-style quoting (e.g. --chat-template \"/path/with spaces/tpl.jinja\"). Appended to serve & bench invocations.",
            )),
    );

    div()
        .flex()
        .flex_col()
        .gap_3()
        .p_4()
        .w_full()
        .child(top_bar)
        .child(
            div()
                .flex()
                .gap_3()
                .w_full()
                .child(div().flex_1().min_w_0().child(network_card))
                .child(div().flex_1().min_w_0().child(compute_card)),
        )
        .child(
            div()
                .flex()
                .gap_3()
                .w_full()
                .child(div().flex_1().min_w_0().child(memory_card))
                .child(div().flex_1().min_w_0().child(desktop_card)),
        )
        .child(paths_card)
        .into_any_element()
}
