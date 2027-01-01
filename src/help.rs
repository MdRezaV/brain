//! Structured setup, configuration, and troubleshooting guide shared by the
//! Doctor UI and `brain help` / `brain doctor --guide` CLI.

/// Topic identifiers linking failing Doctor checks directly to relevant setup steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HelpTopic {
    QuickStart,
    Drivers,
    Toolkits,
    Engines,
    Models,
    Config,
    OpenCode,
    Troubleshooting,
}

impl HelpTopic {
    pub const ALL: [HelpTopic; 8] = [
        HelpTopic::QuickStart,
        HelpTopic::Drivers,
        HelpTopic::Toolkits,
        HelpTopic::Engines,
        HelpTopic::Models,
        HelpTopic::Config,
        HelpTopic::OpenCode,
        HelpTopic::Troubleshooting,
    ];

    pub fn slug(self) -> &'static str {
        match self {
            HelpTopic::QuickStart => "quickstart",
            HelpTopic::Drivers => "drivers",
            HelpTopic::Toolkits => "toolkits",
            HelpTopic::Engines => "engines",
            HelpTopic::Models => "models",
            HelpTopic::Config => "config",
            HelpTopic::OpenCode => "opencode",
            HelpTopic::Troubleshooting => "troubleshooting",
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            HelpTopic::QuickStart => "Quick Start",
            HelpTopic::Drivers => "GPU Drivers",
            HelpTopic::Toolkits => "CUDA & Toolkits",
            HelpTopic::Engines => "Engines",
            HelpTopic::Models => "Models & LoRAs",
            HelpTopic::Config => "Config & Tuning",
            HelpTopic::OpenCode => "OpenCode",
            HelpTopic::Troubleshooting => "Fixes",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "quickstart" | "start" | "setup" | "overview" => Some(Self::QuickStart),
            "drivers" | "driver" | "gpu" | "vulkan" => Some(Self::Drivers),
            "toolkits" | "toolkit" | "cuda" | "rocm" | "hip" | "nvrtc" => Some(Self::Toolkits),
            "engines" | "engine" | "strata" | "rustingstrata" | "llama" | "llama-server" => {
                Some(Self::Engines)
            }
            "models" | "model" | "gguf" | "lora" => Some(Self::Models),
            "config" | "settings" | "tune" | "tuning" | "power" => Some(Self::Config),
            "opencode" | "sync" => Some(Self::OpenCode),
            "troubleshooting" | "fixes" | "fix" | "errors" => Some(Self::Troubleshooting),
            _ => None,
        }
    }
}

/// One step or troubleshooting card within a help topic.
pub struct HelpCard {
    pub title: &'static str,
    pub body: &'static str,
    pub code: Option<&'static str>,
}

pub fn cards_for(topic: HelpTopic) -> &'static [HelpCard] {
    match topic {
        HelpTopic::QuickStart => QUICKSTART_CARDS,
        HelpTopic::Drivers => DRIVER_CARDS,
        HelpTopic::Toolkits => TOOLKIT_CARDS,
        HelpTopic::Engines => ENGINE_CARDS,
        HelpTopic::Models => MODEL_CARDS,
        HelpTopic::Config => CONFIG_CARDS,
        HelpTopic::OpenCode => OPENCODE_CARDS,
        HelpTopic::Troubleshooting => TROUBLESHOOTING_CARDS,
    }
}

/// Render a topic (or all topics) as plain text for CLI output.
pub fn format_cli(topic: Option<HelpTopic>) -> String {
    let mut out = String::new();
    let list: Vec<HelpTopic> = match topic {
        Some(t) => vec![t],
        None => HelpTopic::ALL.to_vec(),
    };
    for (ti, t) in list.iter().enumerate() {
        if ti > 0 {
            out.push('\n');
        }
        out.push_str(&format!("== {} ({}) ==\n", t.title(), t.slug()));
        for card in cards_for(*t) {
            out.push_str(&format!("\n{}\n{}\n", card.title, card.body));
            if let Some(code) = card.code {
                for line in code.lines() {
                    out.push_str(&format!("  {line}\n"));
                }
            }
        }
    }
    out
}

const QUICKSTART_CARDS: &[HelpCard] = &[
    HelpCard {
        title: "1. Verify hardware & drivers",
        body: "Install your GPU driver (NVIDIA proprietary/open, AMD amdgpu + RADV, or Intel ANV) and Mesa llvmpipe so Brain's window uses zero VRAM. Re-run Doctor Checks until Hardware & Drivers pass.",
        code: Some(
            "nvidia-smi                      # NVIDIA GPUs\nls /dev/dri/renderD*            # AMD / Intel GPUs\nls /usr/share/vulkan/icd.d/     # Installed Vulkan ICDs",
        ),
    },
    HelpCard {
        title: "2. Install compute runtime & an inference engine",
        body: "Install CUDA + NVRTC (for RustingStrata CUDA / llama.cpp CUDA), Vulkan ICDs (cross-vendor), or ROCm/HIP (AMD). Then install rustingstrata and/or llama-server on PATH (or set custom paths in Settings).",
        code: Some("rustingstrata --version\nllama-server --list-devices"),
    },
    HelpCard {
        title: "3. Add a GGUF model",
        body: "Place .gguf files in ~/models (or any folder). Open Models → + Folder or + Add model, or register from CLI.",
        code: Some(
            "mkdir -p ~/models ~/models/LoRA\nbrain models dir set ~/models\nbrain models add ~/models/YourModel-Q4_K_M.gguf --select",
        ),
    },
    HelpCard {
        title: "4. Auto-configure this PC & generate profiles",
        body: "Apply recommended VRAM/RAM reserves and UI renderer for your machine, build starter profiles for your GPU, then benchmark or auto-tune.",
        code: Some(
            "brain config --auto\nbrain profiles generate --replace\nbrain doctor\nbrain serve",
        ),
    },
];

const DRIVER_CARDS: &[HelpCard] = &[
    HelpCard {
        title: "NVIDIA driver (CUDA + nvidia-smi)",
        body: "Install the NVIDIA driver matching your kernel and reboot. Verify nvidia-smi reports your card, driver version, and VRAM.",
        code: Some(
            "# Arch / CachyOS\nsudo pacman -S nvidia-open nvidia-utils   # or nvidia-dkms for Turing/older\n\n# Ubuntu / Debian\nsudo ubuntu-drivers install\n\n# Fedora (RPM Fusion)\nsudo dnf install akmod-nvidia xorg-x11-drv-nvidia-cuda",
        ),
    },
    HelpCard {
        title: "AMD Radeon driver & permissions",
        body: "The amdgpu kernel driver is built into Linux. Install Mesa RADV for Vulkan, and ensure your user belongs to the render and video groups (log out/in after adding).",
        code: Some(
            "# Arch\nsudo pacman -S vulkan-radeon vulkan-icd-loader\n\n# Ubuntu / Debian / Fedora\nsudo apt install mesa-vulkan-drivers      # Debian/Ubuntu\nsudo dnf install mesa-vulkan-drivers      # Fedora\n\n# GPU compute device permissions\nsudo usermod -aG render,video \"$USER\"",
        ),
    },
    HelpCard {
        title: "Intel Arc / iGPU driver",
        body: "Install Mesa ANV Vulkan drivers and verify /dev/dri/renderD128 is accessible by your user.",
        code: Some(
            "# Arch\nsudo pacman -S vulkan-intel vulkan-icd-loader\n\n# Ubuntu / Debian\nsudo apt install mesa-vulkan-drivers\n\n# Fedora\nsudo dnf install mesa-vulkan-drivers",
        ),
    },
    HelpCard {
        title: "Zero-VRAM GUI software renderer (llvmpipe)",
        body: "Brain defaults to Mesa llvmpipe (CPU Vulkan) so the desktop window uses 0 MiB of GPU VRAM. Install the software Vulkan ICD if missing, or switch Settings → UI renderer to Auto / Intel / AMD.",
        code: Some(
            "# Arch\nsudo pacman -S vulkan-swrast\n\n# Ubuntu / Debian\nsudo apt install mesa-vulkan-drivers\n\n# Fedora\nsudo dnf install mesa-vulkan-drivers\n\n# Or disable software renderer:\nbrain config --renderer auto",
        ),
    },
    HelpCard {
        title: "Single-GPU desktop vs dual-GPU laptop",
        body: "If your desktop compositor (KWin, GNOME, Hyprland) runs on the same GPU as inference, reserve 1,024–2,048 MiB of VRAM so apps stay responsive. Dual-GPU laptops can keep the desktop on the iGPU and use a smaller reserve.",
        code: Some(
            "brain config --auto\n# Or set explicitly:\nbrain config --vram-margin 2048 --ram-margin 4096",
        ),
    },
];

const TOOLKIT_CARDS: &[HelpCard] = &[
    HelpCard {
        title: "CUDA Toolkit & NVRTC (required for RustingStrata CUDA)",
        body: "RustingStrata compiles GPU kernels at runtime with libnvrtc. Install the CUDA toolkit and make sure libnvrtc.so is on the dynamic linker path.",
        code: Some(
            "# Arch\nsudo pacman -S cuda\n\n# Ubuntu / Debian\nsudo apt install nvidia-cuda-toolkit\n\n# Fedora (NVIDIA CUDA repository)\nsudo dnf install cuda-toolkit\n\n# Ensure dynamic linker finds CUDA libraries\necho '/opt/cuda/lib64' | sudo tee /etc/ld.so.conf.d/cuda.conf\nsudo ldconfig && ldconfig -p | grep nvrtc",
        ),
    },
    HelpCard {
        title: "Vulkan compute backend (NVIDIA, AMD, Intel)",
        body: "Works across all GPU vendors without CUDA or ROCm. Install vulkan-icd-loader and your vendor ICD, then select Vulkan in Settings.",
        code: Some(
            "# Arch\nsudo pacman -S vulkan-icd-loader vulkan-tools\n\n# Ubuntu / Debian\nsudo apt install libvulkan1 vulkan-tools\n\n# Verify & select\nvulkaninfo --summary\nbrain config --backend vulkan",
        ),
    },
    HelpCard {
        title: "AMD ROCm / HIP backend",
        body: "For AMD discrete GPUs running RustingStrata HIP or llama.cpp ROCm, install the HIP runtime and verify with rocminfo.",
        code: Some(
            "# Arch\nsudo pacman -S hip-runtime-amd rocminfo\n\n# Verify & select\nrocminfo | grep -E 'Name:|Marketing'\nbrain config --backend hip",
        ),
    },
    HelpCard {
        title: "CPU-only mode (no discrete GPU)",
        body: "Brain supports CPU-only machines cleanly. Set Backend to CPU so RustingStrata omits --gpu and llama-server sets --n-gpu-layers 0 --device none.",
        code: Some(
            "brain config --backend cpu --gpu-layers 0\nbrain config --threads 8    # optional physical core count",
        ),
    },
];

const ENGINE_CARDS: &[HelpCard] = &[
    HelpCard {
        title: "RustingStrata (default engine)",
        body: "Download the latest Linux release from GitHub or build from source, place it in ~/.local/bin/rustingstrata, and run calibration once per model/GPU.",
        code: Some(
            "# Official repository\n# https://github.com/RustingStudio/RustingStrata\n\n# After placing binary in ~/.local/bin:\nchmod +x ~/.local/bin/rustingstrata\nrustingstrata --version\nrustingstrata update\n\n# Calibrate for your GPU (or Tune -> Calibrate Engine):\nrustingstrata calibrate --model ~/models/YourModel.gguf",
        ),
    },
    HelpCard {
        title: "llama.cpp (llama-server)",
        body: "Install from your distro or build llama-server with the GPU backend matching your card. Verify GPU detection with --list-devices.",
        code: Some(
            "git clone https://github.com/ggml-org/llama.cpp.git\ncd llama.cpp\n\n# Pick one backend:\ncmake -B build -DGGML_CUDA=ON      # NVIDIA\ncmake -B build -DGGML_VULKAN=ON    # Any GPU (AMD/Intel/NVIDIA)\ncmake -B build -DGGML_HIP=ON       # AMD ROCm\ncmake -B build                     # CPU only\n\ncmake --build build --target llama-server -j\ninstall -Dm755 build/bin/llama-server ~/.local/bin/llama-server\nllama-server --list-devices",
        ),
    },
    HelpCard {
        title: "Optional llama-puli & custom binary paths",
        body: "Only TQ1_G quantized models need patched llama-puli. If your engine binaries live outside PATH, point Brain to them in Settings → Paths & Binaries or via CLI.",
        code: Some(
            "brain config --strata-bin /custom/path/rustingstrata\nbrain config --llama-bin /custom/path/llama-server\nbrain config --puli-bin ~/.local/bin/llama-puli",
        ),
    },
    HelpCard {
        title: "Recommended Linux utilities",
        body: "setsid and pgrep (util-linux / procps) are required to launch and monitor detached servers. Optional tools enable Power limits (polkit/pkexec), cache stats (fincore), and GL renderer checks (glxinfo).",
        code: Some(
            "# Arch\nsudo pacman -S util-linux procps-ng polkit pciutils mesa-utils\n\n# Ubuntu / Debian\nsudo apt install util-linux procps policykit-1 pciutils mesa-utils\n\n# Fedora\nsudo dnf install util-linux procps-ng polkit pciutils glx-utils",
        ),
    },
];

const MODEL_CARDS: &[HelpCard] = &[
    HelpCard {
        title: "Folder layout & automatic discovery",
        body: "Brain scans models_dir plus any extra folders recursively (skipping LoRA folders). Multi-part GGUF splits (*-00001-of-00003.gguf) are grouped automatically and launched via shard 1.",
        code: Some(
            "~/models/\n  Qwen-35B-Q4_K_M.gguf           # Base model\n  mtp-Qwen-35B-Q4_K_M.gguf       # Optional RustingStrata MTP head\n  dflash-Model-Q4_K.gguf         # Optional DFlash / DSpark drafter\n  mmproj-Qwen-35B-BF16.gguf      # Optional vision projector (runs on CPU)\n~/models/LoRA/\n  adapter.gguf                   # Optional LoRA adapters",
        ),
    },
    HelpCard {
        title: "Adding models & per-model overrides",
        body: "Add models from any folder or override engine, display alias, draft head, vision projector, or --swa-full in Models → Add/Edit or via CLI.",
        code: Some(
            "brain models dir add /mnt/data/gguf\nbrain models add /mnt/data/gguf/Gemma-27B.gguf \\\n  --name \"Gemma-27B\" --engine llama-server --select",
        ),
    },
];

const CONFIG_CARDS: &[HelpCard] = &[
    HelpCard {
        title: "Configuration file (~/.config/brain/config.toml)",
        body: "Created automatically on first launch. Every global option can be edited in the Settings tab or via `brain config`. Each model stores its own profile table, tuning filters, and sampling parameters.",
        code: Some(
            "models_dir = \"/home/user/models\"\nlora_dir = \"/home/user/models/LoRA\"\naddr = \"127.0.0.1:8080\"\nbackend = \"auto\"          # auto, cuda, vulkan, hip, cpu\ngpu_devices = \"0\"         # 0, 1, 0,1, Vulkan0\n# layer_split = \"50,50\"   # optional multi-GPU split\n# cpu_threads = 8         # optional --threads override\nvram_margin_mb = 2048\nram_margin_mb = 4096\n# cache_ram_mb = 4096\nllama_flash_attn = \"on\"   # on, auto, off\nrenderer = \"software\"     # software, auto, nvidia, amd, intel\nopencode_auto = true",
        ),
    },
    HelpCard {
        title: "Multi-GPU & LAN access",
        body: "Use comma-separated device indices and split ratios for multi-GPU rigs. Bind 0.0.0.0:8080 to serve models across your local network.",
        code: Some(
            "brain config --device 0,1 --split 40,60\nbrain config --addr 0.0.0.0:8080\nbrain serve --dry-run",
        ),
    },
    HelpCard {
        title: "Generating profiles & auto-tuning",
        body: "After changing GPUs or VRAM reserves, regenerate profiles for your hardware, then run Balanced or Extended Tune to measure actual prefill and decode speeds.",
        code: Some(
            "brain profiles generate --replace\nbrain tune --mode balanced --depth standard\nbrain tune --profile Q4-64K --extended",
        ),
    },
];

const OPENCODE_CARDS: &[HelpCard] = &[
    HelpCard {
        title: "Automatic OpenCode sync & safe revert",
        body: "When OpenCode auto-sync is enabled, Brain waits until the server reports ready, backs up ~/.config/opencode/opencode.json to ~/.local/state/brain/opencode-backup.json, updates providers.strata (baseURL, model ID, context, output cap, image capability), and calls `opencode reload`. Stopping the server restores your previous config.",
        code: Some(
            "brain sync            # Apply immediately for running/selected model\nbrain sync --revert   # Restore backed-up opencode.json",
        ),
    },
    HelpCard {
        title: "Custom OpenCode path & reply token cap",
        body: "Reasoning tokens share max_tokens with tool call arguments. Brain defaults to 1/4 of context (clamped 8K–32K). Override either the output cap or config file path in Settings or CLI.",
        code: Some(
            "brain config --opencode-output 16384\nbrain config --opencode-config ~/.config/opencode/opencode.json\nbrain config --no-opencode-auto   # manage OpenCode manually",
        ),
    },
];

const TROUBLESHOOTING_CARDS: &[HelpCard] = &[
    HelpCard {
        title: "Out of Memory (CUDA / Vulkan OOM)",
        body: "The model + KV cache + prefill buffer exceeded free VRAM. Reduce context size, switch KV to Q4 or Q2, enable HostKV, lower prefill chunk (256/128), disable LoRA/MTP, or raise VRAM reserve.",
        code: Some("brain serve --context 32K --kv q4 --chunk 256 --kv-host all"),
    },
    HelpCard {
        title: "CUDA / NVRTC compile error or timeout",
        body: "RustingStrata needs libnvrtc.so from the CUDA toolkit and fails if a proxy library is injected via LD_PRELOAD. Install CUDA (see CUDA & Toolkits), avoid unsupported KV quants on older cards, or switch to Vulkan.",
        code: Some(
            "ldconfig -p | grep nvrtc\nbrain config --backend vulkan   # fallback without CUDA",
        ),
    },
    HelpCard {
        title: "llama-server reports no GPU backend",
        body: "Your llama-server binary was built CPU-only or lacks the GGML GPU shared library. Rebuild with -DGGML_CUDA=ON / -DGGML_VULKAN=ON / -DGGML_HIP=ON, or switch Brain to CPU mode.",
        code: Some(
            "llama-server --list-devices\nbrain config --backend cpu --gpu-layers 0   # run on CPU",
        ),
    },
    HelpCard {
        title: "Port already in use",
        body: "Another service (Ollama, Docker, or a stray server) is bound to your configured port. Check which process holds the port, stop it, or change Settings → Bind address.",
        code: Some("ss -tlnp | grep 8080\nbrain config --addr 127.0.0.1:8081"),
    },
    HelpCard {
        title: "Slow decode or PCIe link downshift",
        body: "If Doctor flags low PCIe link speed under load or decode well below benchmark, set your OS power profile to Performance, check GPU/CPU temperatures in Power, and run calibration.",
        code: Some("rustingstrata calibrate --model ~/models/YourModel.gguf\nbrain power"),
    },
    HelpCard {
        title: "GUI fails to open or file picker unavailable",
        body: "If the configured Vulkan ICD is missing, switch renderer to auto or install Mesa llvmpipe. Native file dialogs require xdg-desktop-portal (plus portal-kde or portal-gtk); otherwise paste paths directly.",
        code: Some(
            "brain config --renderer auto\n# Arch portals:\nsudo pacman -S xdg-desktop-portal xdg-desktop-portal-gtk",
        ),
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_topics_parse_and_have_non_empty_cards() {
        for topic in HelpTopic::ALL {
            assert_eq!(HelpTopic::parse(topic.slug()), Some(topic));
            assert!(
                !cards_for(topic).is_empty(),
                "topic {:?} should have cards",
                topic
            );
        }
        assert_eq!(HelpTopic::parse("cuda"), Some(HelpTopic::Toolkits));
        assert_eq!(HelpTopic::parse("rustingstrata"), Some(HelpTopic::Engines));
        assert_eq!(HelpTopic::parse("fixes"), Some(HelpTopic::Troubleshooting));
        assert!(!format_cli(None).is_empty());
    }
}
