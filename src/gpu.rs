//! Which Vulkan device the desktop window is drawn on.
//!
//! By default the window is drawn on the CPU when Mesa's software driver
//! (llvmpipe) is installed, so GPUI sees only a CPU adapter and uses zero
//! VRAM. That leaves every MiB of the discrete GPU available to the LLM server.
//!
//! On dual-GPU machines (e.g. Intel or AMD iGPU alongside a discrete GPU),
//! users can also pin the window to the iGPU so the discrete GPU stays free.
//! The Vulkan loader reads `VK_DRIVER_FILES` first and `VK_ICD_FILENAMES`
//! second when loading the driver, so both variables are set before GPUI opens
//! the window. CUDA/HIP compute used by the model server is unaffected.

use std::path::{Path, PathBuf};

/// Standard Vulkan ICD search directories across Linux distributions
/// (Arch, Ubuntu/Debian, Fedora/RHEL, openSUSE, NixOS, local builds).
const ICD_DIRS: &[&str] = &[
    "/usr/share/vulkan/icd.d",
    "/etc/vulkan/icd.d",
    "/run/opengl-driver/share/vulkan/icd.d",
    "/usr/local/share/vulkan/icd.d",
];

/// The renderer the window wants.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Renderer {
    /// NVIDIA GPU
    Nvidia,
    /// AMD GPU (RADV / AMDVLK)
    Amd,
    /// Intel iGPU / Arc GPU (ANV)
    Intel,
    /// CPU software rasterizer (Mesa llvmpipe, zero VRAM)
    Software,
    /// Follow whatever the desktop session already configures
    Auto,
}

impl Renderer {
    /// Read the choice out of config text.
    ///
    /// An unknown word is treated as `"auto"` rather than an error so a typo in
    /// `config.toml` never prevents the desktop window from opening.
    pub fn from_text(text: &str) -> Renderer {
        match text.trim().to_ascii_lowercase().as_str() {
            "nvidia" | "dgpu" | "rtx" => Renderer::Nvidia,
            "amd" | "radeon" | "radv" => Renderer::Amd,
            "intel" | "igpu" => Renderer::Intel,
            "software" | "cpu" | "llvmpipe" => Renderer::Software,
            _ => Renderer::Auto,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Renderer::Nvidia => "nvidia",
            Renderer::Amd => "amd",
            Renderer::Intel => "intel",
            Renderer::Software => "software",
            Renderer::Auto => "auto",
        }
    }
}

/// Match filename prefixes used by distro Vulkan ICD JSON manifests.
fn icd_prefixes(renderer: Renderer) -> &'static [&'static str] {
    match renderer {
        Renderer::Nvidia => &["nvidia_icd"],
        Renderer::Amd => &["radeon_icd", "amd_icd", "amd_pro_icd"],
        Renderer::Intel => &["intel_icd", "intel_hasvk_icd"],
        Renderer::Software => &["lvp_icd"],
        Renderer::Auto => &[],
    }
}

/// Find the best matching Vulkan ICD file for `renderer` inside `dirs`.
fn find_icd_in_dirs(renderer: Renderer, dirs: &[&Path]) -> Option<PathBuf> {
    let prefixes = icd_prefixes(renderer);
    if prefixes.is_empty() {
        return None;
    }
    let arch = std::env::consts::ARCH;
    for dir in dirs {
        // Prefer exact un-suffixed or host-architecture filenames first.
        for prefix in prefixes {
            for candidate_name in [
                format!("{prefix}.json"),
                format!("{prefix}.{arch}.json"),
                format!("{prefix}_x86_64.json"),
            ] {
                let path = dir.join(candidate_name);
                if path.is_file() {
                    return Some(path);
                }
            }
        }
        // Fallback: scan directory for any matching `<prefix>*.json` (avoiding 32-bit i686 on 64-bit hosts).
        let Ok(entries) = std::fs::read_dir(dir) else {
            continue;
        };
        let mut matches: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                let Some(name) = p.file_name().and_then(|n| n.to_str()) else {
                    return false;
                };
                if !name.ends_with(".json") || (arch != "x86" && name.contains("i686")) {
                    return false;
                }
                prefixes.iter().any(|pref| name.starts_with(pref))
            })
            .collect();
        matches.sort();
        if let Some(first) = matches.into_iter().next() {
            return Some(first);
        }
    }
    None
}

/// Locate the installed Vulkan ICD JSON path for `renderer`, if any.
pub fn find_icd(renderer: Renderer) -> Option<PathBuf> {
    let dirs: Vec<&Path> = ICD_DIRS.iter().map(Path::new).collect();
    find_icd_in_dirs(renderer, &dirs)
}

/// True when a Vulkan ICD for `renderer` is installed on this host (always true for `Auto`).
pub fn has_icd(renderer: Renderer) -> bool {
    renderer == Renderer::Auto || find_icd(renderer).is_some()
}

/// The renderer brain recommends for a machine: software when the llvmpipe
/// ICD is installed (no VRAM), else Intel/AMD iGPU when a dual-GPU setup is
/// detected, else whatever the session already uses.
pub fn recommended(has_igpu: bool) -> &'static str {
    if has_icd(Renderer::Software) {
        "software"
    } else if has_igpu && has_icd(Renderer::Intel) {
        "intel"
    } else if has_igpu && has_icd(Renderer::Amd) {
        "amd"
    } else {
        "auto"
    }
}

/// Point the Vulkan loader at the device the window should be drawn on.
///
/// Returns the renderer actually selected, falling back to `Auto` if the
/// requested ICD is not installed on this host.
pub fn select(renderer: Renderer) -> Renderer {
    if renderer == Renderer::Auto {
        return Renderer::Auto;
    }

    let Some(icd) = find_icd(renderer) else {
        eprintln!(
            "brain: no Vulkan ICD installed for {} - falling back to session renderer",
            renderer.as_str()
        );
        return Renderer::Auto;
    };

    // The loader reads VK_DRIVER_FILES first and only then VK_ICD_FILENAMES,
    // so both are set to override any desktop session environment pin.
    // SAFETY: the window is single-threaded at startup before GPUI initializes Vulkan.
    unsafe {
        std::env::set_var("VK_ICD_FILENAMES", &icd);
        std::env::set_var("VK_DRIVER_FILES", &icd);
    }

    renderer
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn software_aliases_map_to_software() {
        assert_eq!(Renderer::from_text("software"), Renderer::Software);
        assert_eq!(Renderer::from_text("CPU"), Renderer::Software);
        assert_eq!(Renderer::from_text(" llvmpipe "), Renderer::Software);
    }

    #[test]
    fn vendor_aliases_and_amd_map_cleanly() {
        assert_eq!(Renderer::from_text("nvidia"), Renderer::Nvidia);
        assert_eq!(Renderer::from_text("dgpu"), Renderer::Nvidia);
        assert_eq!(Renderer::from_text("amd"), Renderer::Amd);
        assert_eq!(Renderer::from_text("Radeon"), Renderer::Amd);
        assert_eq!(Renderer::from_text("radv"), Renderer::Amd);
        assert_eq!(Renderer::from_text("intel"), Renderer::Intel);
        assert_eq!(Renderer::from_text("igpu"), Renderer::Intel);
        assert_eq!(Renderer::from_text("auto"), Renderer::Auto);
        assert_eq!(Renderer::from_text("nonsense"), Renderer::Auto);
    }

    #[test]
    fn finds_multi_distro_icd_filenames() {
        let dir = std::env::temp_dir().join(format!(
            "brain-icd-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let lvp = dir.join("lvp_icd.x86_64.json");
        let radv = dir.join("radeon_icd.x86_64.json");
        let radv32 = dir.join("radeon_icd.i686.json");
        let intel = dir.join("intel_icd.x86_64.json");
        std::fs::write(&lvp, "{}").unwrap();
        std::fs::write(&radv, "{}").unwrap();
        std::fs::write(&radv32, "{}").unwrap();
        std::fs::write(&intel, "{}").unwrap();

        let dirs = [dir.as_path()];
        assert_eq!(find_icd_in_dirs(Renderer::Software, &dirs), Some(lvp));
        assert_eq!(find_icd_in_dirs(Renderer::Amd, &dirs), Some(radv));
        assert_eq!(find_icd_in_dirs(Renderer::Intel, &dirs), Some(intel));
        assert_eq!(find_icd_in_dirs(Renderer::Nvidia, &dirs), None);

        std::fs::remove_dir_all(&dir).unwrap();
    }
}
