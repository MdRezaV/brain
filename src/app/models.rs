//! The models: what is on disk, what is loaded, and what the card can hold.

use gpui::prelude::*;
use gpui::{AnyElement, Context, FontWeight, IntoElement, Styled, div, px};
use gpui_component::Icon;
use gpui_component::button::{Button, ButtonVariants};
use gpui_component::input::Input;
use gpui_kit_assets::IconName;

use crate::app::widgets;
use crate::app::{Brain, BrowseTarget, ModelEditor};
use crate::theme;

fn render_model_editor(app: &Brain, editor: &ModelEditor, cx: &mut Context<Brain>) -> AnyElement {
    let is_new = editor.original_path.is_none();
    let orig_path = editor.original_path.clone();
    let is_custom_only = orig_path
        .as_deref()
        .is_some_and(|p| app.config.is_custom_only_model(std::path::Path::new(p)));
    let has_saved_entry = orig_path
        .as_deref()
        .is_some_and(|p| app.config.model_entry(std::path::Path::new(p)).is_some());

    let path_text = editor.path_input.read(cx).value().trim().to_string();
    let auto_engine_label = if !path_text.is_empty() {
        crate::server::Engine::label_for_model(std::path::Path::new(&path_text))
    } else {
        "rustingstrata"
    };
    let resolved_is_llama = match editor.engine.as_deref() {
        Some("llama-server") | Some("llama-puli") => true,
        Some("rustingstrata") => false,
        _ => {
            !path_text.is_empty()
                && crate::server::Engine::for_model(std::path::Path::new(&path_text))
                    == crate::server::Engine::LlamaServer
        }
    };

    let row = |label: &'static str, controls: AnyElement| {
        div()
            .flex()
            .items_center()
            .justify_between()
            .gap_3()
            .py(px(5.))
            .border_b_1()
            .border_color(theme::border_soft())
            .child(
                div()
                    .w(px(110.))
                    .flex_shrink_0()
                    .text_size(px(12.))
                    .text_color(theme::text_dim())
                    .child(label),
            )
            .child(div().flex_1().min_w_0().child(controls))
    };

    let header = div()
        .flex()
        .items_center()
        .justify_between()
        .gap_2()
        .pb_2()
        .border_b_1()
        .border_color(theme::border())
        .child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(
                    div()
                        .text_size(px(13.))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(theme::accent())
                        .child(if is_new {
                            "Add GGUF model"
                        } else {
                            "Configure model"
                        }),
                )
                .child(widgets::tag(if is_new {
                    "Any folder · saved to config.toml"
                } else if is_custom_only {
                    "Custom model"
                } else {
                    "Auto-discovered"
                })),
        )
        .child(
            div()
                .flex()
                .items_center()
                .gap_1()
                .when(!is_new && has_saved_entry, |d| {
                    d.child(
                        Button::new("model-ed-remove")
                            .danger()
                            .compact()
                            .label(if is_custom_only {
                                "Remove"
                            } else {
                                "Reset overrides"
                            })
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.remove_edited_model();
                                cx.notify();
                            })),
                    )
                })
                .child(
                    Button::new("model-ed-cancel")
                        .ghost()
                        .compact()
                        .label("Cancel")
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.cancel_edit_model();
                            cx.notify();
                        })),
                )
                .child(
                    Button::new("model-ed-save")
                        .primary()
                        .compact()
                        .label(if is_new { "Add model" } else { "Save" })
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.save_edited_model(cx);
                            cx.notify();
                        })),
                ),
        );

    let engine_chips = div()
        .flex()
        .items_center()
        .gap_1()
        .flex_wrap()
        .children(crate::config::ENGINE_CHOICES.iter().map(|&(key, label)| {
            let active = match (editor.engine.as_deref(), key) {
                (None, "auto") => true,
                (Some(cur), k) => cur == k,
                _ => false,
            };
            widgets::chip(
                format!("model-ed-engine-{key}"),
                label,
                active,
                cx.listener(move |this, _, _, cx| {
                    if let Some(ref mut ed) = this.editing_model {
                        ed.engine = if key == "auto" {
                            None
                        } else {
                            Some(key.to_string())
                        };
                        if matches!(key, "llama-server" | "llama-puli") {
                            ed.draft_is_mtp = false;
                        }
                        cx.notify();
                    }
                }),
            )
        }))
        .when(editor.engine.is_none(), |d| {
            d.child(widgets::tag(format!("→ {auto_engine_label}")))
        });

    let swa_row = resolved_is_llama.then(|| {
        let swa_opts: &[(&str, Option<bool>)] = &[
            ("Auto", None),
            ("On (--swa-full)", Some(true)),
            ("Off", Some(false)),
        ];
        row(
            "SWA full",
            div()
                .flex()
                .items_center()
                .gap_1()
                .flex_wrap()
                .children(swa_opts.iter().map(|&(label, val)| {
                    widgets::chip(
                        format!("model-ed-swa-{label}"),
                        label,
                        editor.swa_full == val,
                        cx.listener(move |this, _, _, cx| {
                            if let Some(ref mut ed) = this.editing_model {
                                ed.swa_full = val;
                                cx.notify();
                            }
                        }),
                    )
                }))
                .into_any_element(),
        )
    });

    let draft_input = editor.draft_input.clone();
    let mmproj_input = editor.mmproj_input.clone();

    div()
        .flex()
        .flex_col()
        .gap_1()
        .p_3()
        .mb_2()
        .bg(theme::surface_raised())
        .border_1()
        .border_color(theme::accent())
        .rounded(px(theme::RADIUS_TAG))
        .child(header)
        .child(row(
            "Model (.gguf)",
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(
                    Input::new(&editor.path_input)
                        .flex_1()
                        .h(px(28.))
                        .bordered(true),
                )
                .child(
                    Button::new("model-ed-browse-file")
                        .secondary()
                        .compact()
                        .label("Browse…")
                        .on_click(cx.listener(|this, _, window, cx| {
                            this.browse_path(BrowseTarget::ModelFile, window, cx);
                        })),
                )
                .into_any_element(),
        ))
        .child(row(
            "Display name",
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(
                    Input::new(&editor.name_input)
                        .flex_1()
                        .h(px(28.))
                        .bordered(true),
                )
                .into_any_element(),
        ))
        .child(row("Engine", engine_chips.into_any_element()))
        .when_some(swa_row, |d, r| d.child(r))
        .child(row(
            if resolved_is_llama {
                "Draft model"
            } else {
                "MTP / Draft"
            },
            div()
                .flex()
                .items_center()
                .gap_1()
                .child(
                    Input::new(&editor.draft_input)
                        .flex_1()
                        .h(px(28.))
                        .bordered(true),
                )
                .when(!resolved_is_llama, |d| {
                    d.child(widgets::chip(
                        "model-ed-draft-mtp",
                        "MTP",
                        editor.draft_is_mtp,
                        cx.listener(|this, _, _, cx| {
                            if let Some(ref mut ed) = this.editing_model {
                                ed.draft_is_mtp = true;
                                cx.notify();
                            }
                        }),
                    ))
                    .child(widgets::chip(
                        "model-ed-draft-ext",
                        "Draft",
                        !editor.draft_is_mtp,
                        cx.listener(|this, _, _, cx| {
                            if let Some(ref mut ed) = this.editing_model {
                                ed.draft_is_mtp = false;
                                cx.notify();
                            }
                        }),
                    ))
                })
                .child(
                    Button::new("model-ed-browse-draft")
                        .secondary()
                        .compact()
                        .label("Browse…")
                        .on_click(cx.listener(|this, _, window, cx| {
                            this.browse_path(BrowseTarget::DraftFile, window, cx);
                        })),
                )
                .child(
                    Button::new("model-ed-clear-draft")
                        .ghost()
                        .compact()
                        .label("Auto")
                        .on_click(cx.listener(move |_, _, window, cx| {
                            draft_input.update(cx, |s, cx| s.set_value(String::new(), window, cx));
                            cx.notify();
                        })),
                )
                .into_any_element(),
        ))
        .child(row(
            "Vision mmproj",
            div()
                .flex()
                .items_center()
                .gap_1()
                .child(
                    Input::new(&editor.mmproj_input)
                        .flex_1()
                        .h(px(28.))
                        .bordered(true),
                )
                .child(
                    Button::new("model-ed-browse-mmproj")
                        .secondary()
                        .compact()
                        .label("Browse…")
                        .on_click(cx.listener(|this, _, window, cx| {
                            this.browse_path(BrowseTarget::MmprojFile, window, cx);
                        })),
                )
                .child(
                    Button::new("model-ed-clear-mmproj")
                        .ghost()
                        .compact()
                        .label("Auto")
                        .on_click(cx.listener(move |_, _, window, cx| {
                            mmproj_input.update(cx, |s, cx| s.set_value(String::new(), window, cx));
                            cx.notify();
                        })),
                )
                .into_any_element(),
        ))
        .into_any_element()
}

pub fn render(app: &mut Brain, cx: &mut Context<Brain>) -> AnyElement {
    let current = app.config.model_path();
    let active_loras = app.config.active_loras();
    let running_model = app
        .stats
        .as_ref()
        .filter(|s| !s.unloaded)
        .map(|s| s.model.as_str());

    let total = app.info.vram_total;
    let driver = app.info.vram_reserved.min(total);
    let used = app.info.vram_used.min(total - driver);
    let server = app.info.server_vram().min(used);
    let adapters = if app.info.server.as_ref().is_some_and(|s| !s.lora.is_empty()) {
        app.info.lora_vram_mb.unwrap_or(0).min(server)
    } else {
        0
    };
    let model = server - adapters;
    let free = app.info.vram_free();
    let reserve = app.config.vram_margin_mb;
    let warn_floor = reserve.max(512);
    let free_color = if free < warn_floor {
        theme::warn()
    } else {
        theme::ok()
    };

    let card = div()
        .flex()
        .items_center()
        .gap_4()
        .px_4()
        .py_3()
        .flex_shrink_0()
        .w_full()
        .rounded(px(theme::RADIUS_PANEL))
        .bg(theme::surface())
        .border_1()
        .border_color(theme::border())
        .child(
            div()
                .flex()
                .flex_col()
                .gap(px(4.))
                .w(px(144.))
                .flex_shrink_0()
                .child(
                    div()
                        .text_size(px(12.))
                        .text_color(theme::text_muted())
                        .child("GPU memory"),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap_2()
                        .child(
                            div()
                                .text_size(px(24.))
                                .font_family(theme::MONO)
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(if total > 0 {
                                    theme::text()
                                } else {
                                    theme::text_muted()
                                })
                                .child(if total > 0 {
                                    widgets::count(free)
                                } else {
                                    "—".to_string()
                                }),
                        )
                        .child(
                            div()
                                .text_size(px(12.))
                                .font_family(theme::MONO)
                                .text_color(theme::text_muted())
                                .mt(px(8.))
                                .child("MiB free"),
                        ),
                )
                .when(reserve > 0, |d| {
                    d.child(widgets::tag(format!(
                        "Reserve {} MiB",
                        widgets::count(reserve)
                    )))
                }),
        )
        .child(div().flex_1().min_w_0().child(widgets::meter(
            total,
            vec![
                widgets::Part {
                    name: "Model",
                    mib: model,
                    color: theme::accent(),
                },
                widgets::Part {
                    name: "LoRA",
                    mib: adapters,
                    color: theme::text_dim(),
                },
                widgets::Part {
                    name: "Driver",
                    mib: driver,
                    color: theme::text_muted(),
                },
                widgets::Part {
                    name: "Other",
                    mib: used - server,
                    color: theme::info(),
                },
                widgets::Part {
                    name: "Free",
                    mib: free,
                    color: free_color,
                },
            ],
        )));

    // ---- the base models --------------------------------------------------

    let primary_dir = app.config.models_dir.clone();
    let extra_dirs = app.config.extra_models_dirs.clone();
    let base_count = app
        .models
        .iter()
        .filter(|m| m.kind == crate::models::Kind::Base)
        .count();

    let models: Vec<AnyElement> = app
        .models
        .iter()
        .enumerate()
        .filter(|(_, m)| m.kind == crate::models::Kind::Base)
        .map(|(i, m)| {
            let idx = i;
            let path = m.path.to_string_lossy().to_string();
            let edit_path = path.clone();
            let picked = path == current;
            let display = app.config.model_display_name(&m.path);
            let live =
                running_model == Some(m.name.as_str()) || running_model == Some(display.as_str());
            let engine_label = app.config.engine_label_for_model(&m.path);
            let has_override = app.config.model_entry(&m.path).is_some();
            let is_custom_only = app.config.is_custom_only_model(&m.path);
            let outside_primary = !primary_dir.is_empty() && !m.path.starts_with(&primary_dir);
            let parent_hint = outside_primary
                .then(|| m.path.parent().map(|p| p.to_string_lossy().to_string()))
                .flatten();
            let meta_line = match parent_hint {
                Some(dir) => format!(
                    "{} · {} · {dir}",
                    crate::sys::size_text(crate::sys::gib(m.size)),
                    m.shards_label(),
                ),
                None => format!(
                    "{} · {}",
                    crate::sys::size_text(crate::sys::gib(m.size)),
                    m.shards_label(),
                ),
            };
            let title_text = if app
                .config
                .model_entry(&m.path)
                .and_then(|e| e.name.as_deref())
                .is_some_and(|s| !s.trim().is_empty())
            {
                display
            } else {
                m.family()
            };

            div()
                .id(format!("model-row-{i}"))
                .flex()
                .items_center()
                .gap_3()
                .px_2()
                .py(px(8.))
                .rounded(px(theme::RADIUS_TAG))
                .cursor_pointer()
                .bg(if picked {
                    theme::surface_active()
                } else {
                    gpui::transparent_black()
                })
                .when(!picked, |d| {
                    d.hover(|style| style.bg(theme::surface_raised()))
                })
                .on_click(cx.listener(move |this, _, _window, cx| {
                    this.choose_model(idx);
                    cx.notify();
                }))
                .child(widgets::lamp(if live {
                    theme::ok()
                } else {
                    gpui::transparent_black()
                }))
                .child(widgets::badge(IconName::Box, theme::text_dim()))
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
                                .font_weight(if picked {
                                    FontWeight::MEDIUM
                                } else {
                                    FontWeight::NORMAL
                                })
                                .text_color(if picked {
                                    theme::text()
                                } else {
                                    theme::text_dim()
                                })
                                .truncate()
                                .child(title_text),
                        )
                        .child(
                            div()
                                .text_size(px(12.))
                                .font_family(theme::MONO)
                                .text_color(theme::text_muted())
                                .truncate()
                                .child(meta_line),
                        ),
                )
                .when(is_custom_only, |d| d.child(widgets::tag("custom")))
                .child(widgets::tag(engine_label))
                .when(!m.quant().is_empty(), |d| d.child(widgets::tag(m.quant())))
                .when(picked || live, |d| {
                    d.child(
                        div()
                            .text_size(px(12.))
                            .text_color(if live { theme::ok() } else { theme::accent() })
                            .child(if live { "Running" } else { "Selected" }),
                    )
                })
                .child(
                    Button::new(("edit-model", i))
                        .ghost()
                        .compact()
                        .label(if has_override { "Config" } else { "Edit" })
                        .tooltip("Configure engine, display name, or draft/vision companions")
                        .on_click(cx.listener(move |this, _, window, cx| {
                            this.begin_edit_model(edit_path.clone(), window, cx);
                            cx.notify();
                        })),
                )
                .into_any_element()
        })
        .collect();

    let folders_strip = div()
        .flex()
        .items_center()
        .justify_between()
        .gap_2()
        .flex_wrap()
        .px_2()
        .py(px(6.))
        .mb_1()
        .bg(theme::bg())
        .border_1()
        .border_color(theme::border_soft())
        .rounded(px(theme::RADIUS_TAG))
        .child(
            div()
                .flex()
                .items_center()
                .gap_1()
                .flex_wrap()
                .flex_1()
                .min_w_0()
                .child(
                    div()
                        .text_size(px(11.))
                        .text_color(theme::text_muted())
                        .mr_1()
                        .child("Folders"),
                )
                .child(widgets::tag(primary_dir.clone()))
                .children(extra_dirs.iter().enumerate().map(|(di, dir)| {
                    let dir_rm = dir.clone();
                    div()
                        .flex()
                        .items_center()
                        .gap_1()
                        .pl_2()
                        .pr_1()
                        .py(px(1.))
                        .bg(theme::surface_raised())
                        .border_1()
                        .border_color(theme::border())
                        .rounded(px(theme::RADIUS_TAG))
                        .child(
                            div()
                                .text_size(px(11.))
                                .font_family(theme::MONO)
                                .text_color(theme::text_dim())
                                .child(dir.clone()),
                        )
                        .child(
                            Button::new(("rm-models-dir", di))
                                .ghost()
                                .compact()
                                .label("×")
                                .tooltip("Stop scanning this folder")
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.remove_models_folder(dir_rm.clone());
                                    cx.notify();
                                })),
                        )
                })),
        )
        .child(
            Button::new("change-primary-models-dir")
                .ghost()
                .compact()
                .label("Change primary")
                .tooltip("Choose the primary models directory")
                .on_click(cx.listener(|this, _, window, cx| {
                    this.browse_path(BrowseTarget::SetModelsDir, window, cx);
                })),
        );

    let editor_el = app
        .editing_model
        .as_ref()
        .map(|ed| render_model_editor(app, ed, cx));

    let list_el: AnyElement = if models.is_empty() {
        widgets::empty(
            IconName::Box,
            "No GGUF models found — click + Add model or + Folder",
        )
    } else {
        div()
            .flex()
            .flex_col()
            .gap_1()
            .children(models)
            .into_any_element()
    };

    let models_body = div()
        .flex()
        .flex_col()
        .gap_1()
        .when_some(editor_el, |d, el| d.child(el))
        .child(folders_strip)
        .child(list_el);

    let models_actions = div()
        .flex()
        .items_center()
        .gap_1()
        .child(
            Button::new("rescan-models")
                .ghost()
                .compact()
                .icon(Icon::new(IconName::RefreshCw))
                .label("Rescan")
                .tooltip("Rescan model folders for newly added GGUF files")
                .on_click(cx.listener(|this, _, _, cx| {
                    this.rescan_models();
                    cx.notify();
                })),
        )
        .child(
            Button::new("add-models-folder")
                .secondary()
                .compact()
                .icon(Icon::new(IconName::Plus))
                .label("Folder")
                .tooltip("Add another directory to scan for GGUF models")
                .on_click(cx.listener(|this, _, window, cx| {
                    this.browse_path(BrowseTarget::AddFolder, window, cx);
                })),
        )
        .child(
            Button::new("add-custom-model")
                .primary()
                .compact()
                .icon(Icon::new(IconName::Plus))
                .label("Add model")
                .tooltip("Add a GGUF model from anywhere on disk")
                .on_click(cx.listener(|this, _, window, cx| {
                    this.begin_add_model(window, cx);
                    cx.notify();
                })),
        );

    let folder_count = app.config.all_models_dirs().len();
    let models_subtitle = if folder_count > 1 {
        format!("{base_count} models · {folder_count} folders")
    } else {
        format!("{base_count} models · {}", app.config.models_dir)
    };
    let models_panel = widgets::panel_with(
        "Base models",
        Some(models_subtitle),
        Some(models_actions.into_any_element()),
        models_body,
    );

    // ---- the adapters ------------------------------------------------------

    let adapters: Vec<AnyElement> = app
        .adapters
        .iter()
        .enumerate()
        .map(|(i, a)| {
            let path = a.path.to_string_lossy().to_string();
            let loaded = active_loras.contains(&path);
            div()
                .flex()
                .items_center()
                .gap_3()
                .px_2()
                .py(px(8.))
                .rounded(px(theme::RADIUS_TAG))
                .bg(theme::surface_raised())
                .child(widgets::badge(IconName::Layers, theme::text_dim()))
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
                                .truncate()
                                .child(a.name.clone()),
                        )
                        .child(
                            div()
                                .text_size(px(12.))
                                .font_family(theme::MONO)
                                .text_color(theme::text_muted())
                                .child(format!("{:.0} MiB", a.size as f64 / 1048576.0)),
                        ),
                )
                .child(widgets::pixel_switch(
                    format!("adapter-{}", i),
                    loaded,
                    cx.listener(move |this, _event, _window, cx| {
                        this.toggle_lora(i);
                        cx.notify();
                    }),
                ))
                .into_any_element()
        })
        .collect();

    let strength = app.config.lora_scale;
    let adapters_body: AnyElement = if adapters.is_empty() {
        widgets::empty(IconName::Layers, "No adapters found")
    } else {
        div()
            .flex()
            .flex_col()
            .gap_1()
            .children(adapters)
            .into_any_element()
    };

    let adapters_panel = widgets::panel_with(
        "LoRA adapters",
        Some(app.config.lora_dir.clone()),
        Some(
            Button::new("change-lora-dir")
                .ghost()
                .compact()
                .label("Folder")
                .tooltip("Choose LoRA adapters directory")
                .on_click(cx.listener(|this, _, window, cx| {
                    this.browse_path(BrowseTarget::SetLoraDir, window, cx);
                }))
                .into_any_element(),
        ),
        div().flex().flex_col().gap_3().child(adapters_body).child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap_3()
                .px_2()
                .py(px(8.))
                .rounded(px(theme::RADIUS_TAG))
                .bg(theme::surface_raised())
                .child(
                    div()
                        .text_size(px(13.))
                        .text_color(theme::text_dim())
                        .child("Strength"),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap_2()
                        .child(
                            Button::new("lora-down")
                                .ghost()
                                .compact()
                                .icon(Icon::new(IconName::Minus))
                                .accessibility_label("Decrease strength")
                                .on_click(cx.listener(|this, _, _window, cx| {
                                    this.scale_lora(-0.05);
                                    cx.notify();
                                })),
                        )
                        .child(
                            div()
                                .w(px(48.))
                                .text_center()
                                .text_size(px(12.))
                                .font_family(theme::MONO)
                                .text_color(theme::text())
                                .child(crate::config::scale_text(strength)),
                        )
                        .child(
                            Button::new("lora-up")
                                .ghost()
                                .compact()
                                .icon(Icon::new(IconName::Plus))
                                .accessibility_label("Increase strength")
                                .on_click(cx.listener(|this, _, _window, cx| {
                                    this.scale_lora(0.05);
                                    cx.notify();
                                })),
                        ),
                ),
        ),
    );

    // ---- the draft head and the projector ----------------------------------

    let profile = app.profile();
    let mtp_file = app.config.profile_mtp_model(profile);
    let draft_file = app.config.profile_draft_model(profile);
    let mmproj_file = app.config.profile_mmproj_model(profile);
    let effective_drafts = app.config.effective_mtp_drafts(profile);
    let file_label = |p: &str| crate::models::name_of(std::path::Path::new(p));
    let mtp_note = match (mtp_file.as_deref(), draft_file.as_deref()) {
        (Some(_), _) if !app.config.mtp_enabled(profile) => {
            format!("Disabled for {}", super::display_name(&profile.name))
        }
        (Some(m), _) => match effective_drafts {
            1 => format!("1 draft · {}", file_label(m)),
            n => format!("{n} drafts · {}", file_label(m)),
        },
        (None, Some(_)) if !app.config.mtp_enabled(profile) => {
            format!("Disabled for {}", super::display_name(&profile.name))
        }
        (None, Some(d)) => format!("Draft ×{effective_drafts} · {}", file_label(d)),
        (None, None) => "No MTP or draft file found".into(),
    };
    let vision_note = match mmproj_file.as_deref() {
        Some(m) => format!("CPU · {}", file_label(m)),
        None => "No mmproj file found".into(),
    };
    let opencode_note = if app.opencode_active {
        "Active · reverts on stop"
    } else if app.config.opencode_auto && app.pending_opencode.is_some() {
        "Waiting for server ready…"
    } else if app.config.opencode_auto {
        "Configure on ready · revert on stop"
    } else {
        "Off · manual brain sync"
    };

    let switches = widgets::panel(
        "Model options",
        Some("Apply on start".into()),
        div()
            .flex()
            .flex_col()
            .gap_1()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_3()
                    .px_2()
                    .py(px(8.))
                    .rounded(px(theme::RADIUS_TAG))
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
                                    .child("Draft head (MTP / DFlash)"),
                            )
                            .child(
                                div()
                                    .text_size(px(12.))
                                    .font_family(theme::MONO)
                                    .truncate()
                                    .text_color(theme::text_muted())
                                    .child(mtp_note),
                            ),
                    )
                    .child(widgets::pixel_switch(
                        "mtp",
                        app.config.mtp_enabled(app.profile()),
                        cx.listener(|this, _event, _window, cx| {
                            this.toggle_mtp();
                            cx.notify();
                        }),
                    )),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_3()
                    .px_2()
                    .py(px(8.))
                    .rounded(px(theme::RADIUS_TAG))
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
                                    .child("Vision projector"),
                            )
                            .child(
                                div()
                                    .text_size(px(12.))
                                    .font_family(theme::MONO)
                                    .truncate()
                                    .text_color(theme::text_muted())
                                    .child(vision_note),
                            ),
                    )
                    .child(widgets::pixel_switch(
                        "vision",
                        app.config.vision,
                        cx.listener(|this, _event, _window, cx| {
                            this.toggle_vision();
                            cx.notify();
                        }),
                    )),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_3()
                    .px_2()
                    .py(px(8.))
                    .rounded(px(theme::RADIUS_TAG))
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
                                    .child("OpenCode auto-config"),
                            )
                            .child(
                                div()
                                    .text_size(px(12.))
                                    .font_family(theme::MONO)
                                    .truncate()
                                    .text_color(theme::text_muted())
                                    .child(opencode_note),
                            ),
                    )
                    .child(widgets::pixel_switch(
                        "opencode-auto",
                        app.config.opencode_auto,
                        cx.listener(|this, _event, _window, cx| {
                            this.toggle_opencode_auto();
                            cx.notify();
                        }),
                    )),
            ),
    );

    let sampling = app.config.sampling.clone();
    let step_opt_f64 = |id: &'static str,
                        label: &'static str,
                        value: Option<f64>,
                        default_val: f64,
                        step: f64,
                        min: f64,
                        max: f64,
                        getter: fn(&crate::config::SamplingConfig) -> Option<f64>,
                        setter: fn(&mut crate::config::SamplingConfig, Option<f64>),
                        cx: &mut Context<Brain>| {
        let text = value
            .map(crate::config::SamplingConfig::format_f64)
            .unwrap_or_else(|| "Auto".into());
        div()
            .flex()
            .items_center()
            .justify_between()
            .gap_2()
            .px_2()
            .py(px(6.))
            .rounded(px(theme::RADIUS_TAG))
            .bg(theme::surface_raised())
            .child(
                div()
                    .text_size(px(12.))
                    .text_color(theme::text_dim())
                    .truncate()
                    .child(label),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_1()
                    .flex_shrink_0()
                    .child(widgets::chip(
                        format!("samp-{id}-auto"),
                        "Auto",
                        value.is_none(),
                        cx.listener(move |this, _, _, cx| {
                            this.update_sampling(format!("{label}: Auto (GGUF default)"), |s| {
                                setter(s, None);
                            });
                            cx.notify();
                        }),
                    ))
                    .child(
                        Button::new(format!("samp-{id}-down"))
                            .ghost()
                            .compact()
                            .icon(Icon::new(IconName::Minus))
                            .accessibility_label(format!("Decrease {label}"))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                let base = getter(&this.config.sampling).unwrap_or(default_val);
                                let next = ((base - step) * 100.0).round() / 100.0;
                                let clamped = next.clamp(min, max);
                                let shown = crate::config::SamplingConfig::format_f64(clamped);
                                this.update_sampling(format!("{label}: {shown}"), |s| {
                                    setter(s, Some(clamped));
                                });
                                cx.notify();
                            })),
                    )
                    .child(
                        div()
                            .w(px(44.))
                            .text_center()
                            .text_size(px(12.))
                            .font_family(theme::MONO)
                            .text_color(if value.is_some() {
                                theme::accent()
                            } else {
                                theme::text_muted()
                            })
                            .child(text),
                    )
                    .child(
                        Button::new(format!("samp-{id}-up"))
                            .ghost()
                            .compact()
                            .icon(Icon::new(IconName::Plus))
                            .accessibility_label(format!("Increase {label}"))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                let base = getter(&this.config.sampling).unwrap_or(default_val);
                                let next = ((base + step) * 100.0).round() / 100.0;
                                let clamped = next.clamp(min, max);
                                let shown = crate::config::SamplingConfig::format_f64(clamped);
                                this.update_sampling(format!("{label}: {shown}"), |s| {
                                    setter(s, Some(clamped));
                                });
                                cx.notify();
                            })),
                    ),
            )
            .into_any_element()
    };

    let top_k_row = {
        let value = sampling.top_k;
        let text = value
            .map(|v| v.to_string())
            .unwrap_or_else(|| "Auto".into());
        div()
            .flex()
            .items_center()
            .justify_between()
            .gap_2()
            .px_2()
            .py(px(6.))
            .rounded(px(theme::RADIUS_TAG))
            .bg(theme::surface_raised())
            .child(
                div()
                    .text_size(px(12.))
                    .text_color(theme::text_dim())
                    .child("Top-K"),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_1()
                    .flex_shrink_0()
                    .child(widgets::chip(
                        "samp-topk-auto",
                        "Auto",
                        value.is_none(),
                        cx.listener(|this, _, _, cx| {
                            this.update_sampling("Top-K: Auto (GGUF default)", |s| {
                                s.top_k = None;
                            });
                            cx.notify();
                        }),
                    ))
                    .child(
                        Button::new("samp-topk-down")
                            .ghost()
                            .compact()
                            .icon(Icon::new(IconName::Minus))
                            .accessibility_label("Decrease Top-K")
                            .on_click(cx.listener(|this, _, _, cx| {
                                let base = this.config.sampling.top_k.unwrap_or(20);
                                let next = base.saturating_sub(5);
                                this.update_sampling(format!("Top-K: {next}"), |s| {
                                    s.top_k = Some(next);
                                });
                                cx.notify();
                            })),
                    )
                    .child(
                        div()
                            .w(px(44.))
                            .text_center()
                            .text_size(px(12.))
                            .font_family(theme::MONO)
                            .text_color(if value.is_some() {
                                theme::accent()
                            } else {
                                theme::text_muted()
                            })
                            .child(text),
                    )
                    .child(
                        Button::new("samp-topk-up")
                            .ghost()
                            .compact()
                            .icon(Icon::new(IconName::Plus))
                            .accessibility_label("Increase Top-K")
                            .on_click(cx.listener(|this, _, _, cx| {
                                let base = this.config.sampling.top_k.unwrap_or(20);
                                let next = (base + 5).min(200);
                                this.update_sampling(format!("Top-K: {next}"), |s| {
                                    s.top_k = Some(next);
                                });
                                cx.notify();
                            })),
                    ),
            )
            .into_any_element()
    };

    let penalty_last_n_row = {
        let presets: &[(&str, Option<i32>)] = &[
            ("Auto", None),
            ("0", Some(0)),
            ("64", Some(64)),
            ("128", Some(128)),
            ("256", Some(256)),
            ("All", Some(-1)),
        ];
        div()
            .flex()
            .items_center()
            .justify_between()
            .gap_2()
            .px_2()
            .py(px(6.))
            .rounded(px(theme::RADIUS_TAG))
            .bg(theme::surface_raised())
            .child(
                div()
                    .text_size(px(12.))
                    .text_color(theme::text_dim())
                    .truncate()
                    .child("Penalty last-N"),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_1()
                    .flex_shrink_0()
                    .children(presets.iter().map(|&(label, val)| {
                        widgets::chip(
                            format!("samp-lastn-{label}"),
                            label,
                            sampling.penalty_last_n == val,
                            cx.listener(move |this, _, _, cx| {
                                this.update_sampling(format!("Penalty last-N: {label}"), |s| {
                                    s.penalty_last_n = val;
                                });
                                cx.notify();
                            }),
                        )
                    })),
            )
            .into_any_element()
    };

    let force_sampling_row = div()
        .flex()
        .items_center()
        .justify_between()
        .gap_3()
        .px_2()
        .py(px(6.))
        .rounded(px(theme::RADIUS_TAG))
        .bg(theme::surface_raised())
        .child(
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .flex_col()
                .gap(px(2.))
                .child(
                    div()
                        .text_size(px(12.))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(theme::text())
                        .child("Force sampling"),
                )
                .child(
                    div()
                        .text_size(px(11.))
                        .font_family(theme::MONO)
                        .truncate()
                        .text_color(theme::text_muted())
                        .child("Ignore client request overrides"),
                ),
        )
        .child(widgets::pixel_switch(
            "samp-force",
            sampling.force_sampling,
            cx.listener(|this, _, _, cx| {
                let next = !this.config.sampling.force_sampling;
                this.update_sampling(
                    if next {
                        "Force sampling enabled"
                    } else {
                        "Force sampling disabled"
                    },
                    |s| s.force_sampling = next,
                );
                cx.notify();
            }),
        ))
        .into_any_element();

    let preset_qwen = crate::config::SamplingConfig {
        temp: Some(0.6),
        top_k: Some(20),
        top_p: Some(0.95),
        min_p: Some(0.0),
        presence_penalty: Some(1.5),
        ..crate::config::SamplingConfig::default()
    };
    let preset_greedy = crate::config::SamplingConfig {
        temp: Some(0.0),
        ..crate::config::SamplingConfig::default()
    };
    let preset_creative = crate::config::SamplingConfig {
        temp: Some(1.0),
        top_k: Some(40),
        top_p: Some(0.95),
        min_p: Some(0.05),
        ..crate::config::SamplingConfig::default()
    };

    let sampling_actions = div()
        .flex()
        .items_center()
        .gap_1()
        .child(widgets::chip(
            "samp-preset-auto",
            "Auto",
            sampling.is_auto(),
            cx.listener(|this, _, _, cx| {
                this.update_sampling("Sampling reset to Auto (GGUF defaults)", |s| {
                    *s = crate::config::SamplingConfig::default();
                });
                cx.notify();
            }),
        ))
        .child(widgets::chip(
            "samp-preset-qwen",
            "Qwen",
            sampling.approx_eq(&preset_qwen),
            cx.listener(move |this, _, _, cx| {
                let p = preset_qwen.clone();
                this.update_sampling("Applied Qwen sampling preset", |s| *s = p);
                cx.notify();
            }),
        ))
        .child(widgets::chip(
            "samp-preset-greedy",
            "Greedy",
            sampling.approx_eq(&preset_greedy),
            cx.listener(move |this, _, _, cx| {
                let p = preset_greedy.clone();
                this.update_sampling("Applied Greedy sampling preset", |s| *s = p);
                cx.notify();
            }),
        ))
        .child(widgets::chip(
            "samp-preset-creative",
            "Creative",
            sampling.approx_eq(&preset_creative),
            cx.listener(move |this, _, _, cx| {
                let p = preset_creative.clone();
                this.update_sampling("Applied Creative sampling preset", |s| *s = p);
                cx.notify();
            }),
        ));

    let sampling_left = div()
        .flex_1()
        .min_w_0()
        .flex()
        .flex_col()
        .gap_1()
        .child(step_opt_f64(
            "temp",
            "Temperature",
            sampling.temp,
            0.7,
            0.05,
            0.0,
            2.0,
            |s| s.temp,
            |s, v| s.temp = v,
            cx,
        ))
        .child(step_opt_f64(
            "think-temp",
            "Think temp",
            sampling.think_temp,
            0.6,
            0.05,
            0.0,
            2.0,
            |s| s.think_temp,
            |s, v| s.think_temp = v,
            cx,
        ))
        .child(step_opt_f64(
            "answer-temp",
            "Answer temp",
            sampling.answer_temp,
            0.7,
            0.05,
            0.0,
            2.0,
            |s| s.answer_temp,
            |s, v| s.answer_temp = v,
            cx,
        ))
        .child(top_k_row)
        .child(step_opt_f64(
            "top-p",
            "Top-P",
            sampling.top_p,
            0.95,
            0.05,
            0.0,
            1.0,
            |s| s.top_p,
            |s, v| s.top_p = v,
            cx,
        ))
        .child(step_opt_f64(
            "min-p",
            "Min-P",
            sampling.min_p,
            0.05,
            0.01,
            0.0,
            1.0,
            |s| s.min_p,
            |s, v| s.min_p = v,
            cx,
        ));

    let sampling_right = div()
        .flex_1()
        .min_w_0()
        .flex()
        .flex_col()
        .gap_1()
        .child(step_opt_f64(
            "pres",
            "Presence penalty",
            sampling.presence_penalty,
            1.5,
            0.1,
            0.0,
            2.0,
            |s| s.presence_penalty,
            |s, v| s.presence_penalty = v,
            cx,
        ))
        .child(step_opt_f64(
            "freq",
            "Frequency penalty",
            sampling.frequency_penalty,
            0.1,
            0.1,
            0.0,
            2.0,
            |s| s.frequency_penalty,
            |s, v| s.frequency_penalty = v,
            cx,
        ))
        .child(step_opt_f64(
            "repeat",
            "Repeat penalty",
            sampling.repeat_penalty,
            1.1,
            0.05,
            1.0,
            2.0,
            |s| s.repeat_penalty,
            |s, v| s.repeat_penalty = v,
            cx,
        ))
        .child(penalty_last_n_row)
        .child(step_opt_f64(
            "dry",
            "DRY multiplier",
            sampling.dry_multiplier,
            0.8,
            0.1,
            0.0,
            2.0,
            |s| s.dry_multiplier,
            |s, v| s.dry_multiplier = v,
            cx,
        ))
        .child(force_sampling_row);

    let sampling_panel = widgets::panel_with(
        "Sampling parameters",
        Some(format!(
            "{} · Per-model · Auto = GGUF default",
            app.config.model_id()
        )),
        Some(sampling_actions.into_any_element()),
        div()
            .flex()
            .gap_3()
            .w_full()
            .child(sampling_left)
            .child(sampling_right),
    );

    let models_panel_height = if app.editing_model.is_some() {
        480.0
    } else {
        (140.0
            + (base_count.max(1) as f32).min(5.0) * 52.0
            + if extra_dirs.is_empty() { 0.0 } else { 24.0 })
        .clamp(224.0, 420.0)
    };

    div()
        .flex()
        .flex_col()
        .gap_3()
        .p_4()
        .w_full()
        .child(card)
        .child(
            div()
                .h(px(models_panel_height))
                .w_full()
                .flex_shrink_0()
                .child(models_panel),
        )
        .child(
            div()
                .flex()
                .gap_3()
                .h(px(256.))
                .w_full()
                .flex_shrink_0()
                .child(div().flex_1().min_w_0().child(adapters_panel))
                .child(div().flex_1().min_w_0().child(switches)),
        )
        .child(
            div()
                .h(px(336.))
                .w_full()
                .flex_shrink_0()
                .child(sampling_panel),
        )
        .into_any_element()
}
