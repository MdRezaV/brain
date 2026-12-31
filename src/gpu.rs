//! Which device the window is drawn on.
//!
//! By default the window is drawn on the CPU: the Vulkan loader is pinned to
//! Mesa's software driver (llvmpipe), so GPUI sees only a CPU adapter and
//! the window uses no VRAM at all. The NVIDIA RTX 3050 is left for the model
//! server alone, and the Intel iGPU carries no graphics either.
//!
//! The desktop renders on the Intel iGPU and the NVIDIA RTX 3050 is left for
//! the model server alone, so the session pins the Vulkan loader to the Intel
//! ICD (`VK_ICD_FILENAMES` and `VK_DRIVER_FILES` in `/etc/environment` and
//! `~/.config/environment.d/50-kwin-igpu.conf`). The window is a part of the
//! desktop, so it is drawn there as well: the NVIDIA card carries no graphics
//! at all, and every MiB of it is the model's.
//!
//! The device is still asked for by name, and it has to be asked for before the
//! window is opened, because the loader reads the environment when it loads
//! the driver:
//!
//! - `VK_DRIVER_FILES` is read first and `VK_ICD_FILENAMES` second, so both
//!   have to point at the same ICD. Setting only `VK_ICD_FILENAMES` (which
//!   is what the old `rustingstrata-nvidia` wrapper did) leaves the loader on
//!   the Intel card, because the session's `VK_DRIVER_FILES` still wins.
//! - the loader reads the environment when it loads the driver, so this has
//!   to happen before GPUI opens the window.
//!
//! CUDA is not touched by any of this: the server that `brain` starts talks
//! to the card over CUDA and does not care which Vulkan driver the loader
//! would have picked.

use std::path::Path;

/// the Vulkan ICD of the NVIDIA card
pub const NVIDIA_ICD: &str = "/usr/share/vulkan/icd.d/nvidia_icd.json";
/// the Vulkan ICD of the Intel iGPU
pub const INTEL_ICD: &str = "/usr/share/vulkan/icd.d/intel_icd.json";
/// the Vulkan ICD of Mesa's software driver (llvmpipe): CPU rasterization,
/// no GPU, no VRAM
pub const SOFTWARE_ICD: &str = "/usr/share/vulkan/icd.d/lvp_icd.json";

/// The renderer the window wants.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Renderer {
    /// the NVIDIA card
    Nvidia,
    /// the Intel iGPU
    Intel,
    /// the CPU (llvmpipe software rasterizer)
    Software,
    /// whatever the session already says
    Auto,
}

impl Renderer {
    /// Read the choice out of the config.
    ///
    /// An unknown word is treated as "auto" rather than as an error: a
    /// misspelled line in the config should not keep the window from opening.
    pub fn from_text(text: &str) -> Renderer {
        match text.trim().to_ascii_lowercase().as_str() {
            "nvidia" | "dgpu" | "rtx" => Renderer::Nvidia,
            "intel" | "igpu" => Renderer::Intel,
            "software" | "cpu" | "llvmpipe" => Renderer::Software,
            _ => Renderer::Auto,
        }
    }
}

/// The renderer brain recommends for a machine: software when the llvmpipe
/// ICD is installed (no VRAM), else the Intel iGPU on a dual-GPU machine,
/// else whatever the session already says.
pub fn recommended(has_igpu: bool) -> &'static str {
    if Path::new(SOFTWARE_ICD).exists() {
        "software"
    } else if has_igpu {
        "intel"
    } else {
        "auto"
    }
}

/// Point the Vulkan loader at the card the window should be drawn on.
///
/// Returns the card that was picked, and says so on stderr when the wanted
/// one is not installed, so the window still opens on whatever is there.
pub fn select(renderer: Renderer) -> Renderer {
    let icd = match renderer {
        Renderer::Nvidia => NVIDIA_ICD,
        Renderer::Intel => INTEL_ICD,
        Renderer::Software => SOFTWARE_ICD,
        Renderer::Auto => return Renderer::Auto,
    };

    if !Path::new(icd).exists() {
        eprintln!(
            "brain: {} is not installed - the window is drawn by the other card",
            icd
        );
        return Renderer::Auto;
    }

    // the loader reads VK_DRIVER_FILES first and only then VK_ICD_FILENAMES,
    // so both are set: the session pins both at the Intel card.
    // SAFETY: the window is the only thread at this point, and nothing else
    // reads these variables until the loader is done with them.
    unsafe {
        std::env::set_var("VK_ICD_FILENAMES", icd);
        std::env::set_var("VK_DRIVER_FILES", icd);
    }

    renderer
}

#[cfg(test)]
mod tests {
    use super::Renderer;

    #[test]
    fn software_aliases_map_to_software() {
        assert_eq!(Renderer::from_text("software"), Renderer::Software);
        assert_eq!(Renderer::from_text("CPU"), Renderer::Software);
        assert_eq!(Renderer::from_text(" llvmpipe "), Renderer::Software);
    }

    #[test]
    fn existing_aliases_stay_put() {
        assert_eq!(Renderer::from_text("nvidia"), Renderer::Nvidia);
        assert_eq!(Renderer::from_text("dgpu"), Renderer::Nvidia);
        assert_eq!(Renderer::from_text("intel"), Renderer::Intel);
        assert_eq!(Renderer::from_text("igpu"), Renderer::Intel);
        assert_eq!(Renderer::from_text("auto"), Renderer::Auto);
        assert_eq!(Renderer::from_text("nonsense"), Renderer::Auto);
    }
}
