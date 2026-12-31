//! The model files on disk: the base models, the MTP draft head, the vision
//! projector and the LoRA adapters.
//!
//! A model can be split over several files (`name-00001-of-00003.gguf`). The
//! server is given the first shard and finds the rest itself, so the shards
//! are put together here as one model with the size of all of them.
//!
//! The MTP head and the projector live next to the model as well, but they
//! are not models: they are the parts of the server that the model needs. So
//! they are found and told apart, and never offered as a model to run.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// What a file is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// a model the server can run
    Base,
    /// the MTP draft head: the part that writes the next tokens ahead
    Mtp,
    /// a separate DFlash/DFlash2 drafter GGUF (Muse-Glimmer)
    Draft,
    /// the vision projector: the part that reads a picture
    Mmproj,
}

/// One model: the file the server is given and the shards behind it.
#[derive(Debug, Clone)]
pub struct Model {
    /// the file the server is given: the first shard of a split
    pub path: PathBuf,
    /// every file of it, in order
    pub shards: Vec<PathBuf>,
    /// the name without the shard numbers
    pub name: String,
    /// the size of all the shards together
    pub size: u64,
    pub kind: Kind,
}

impl Model {
    /// The name of the model without the quantisation: "Qwen4-35B-A3B" for
    /// "Qwen4-35B-A3B-Q4_K_M".
    pub fn family(&self) -> String {
        split_quant(&self.name)
            .map(|(family, _)| family.to_string())
            .unwrap_or_else(|| self.name.clone())
    }

    /// The quantisation of the model: "Q4_K_M" or "2.5bpw".
    pub fn quant(&self) -> String {
        split_quant(&self.name)
            .map(|(_, quant)| quant.to_string())
            .unwrap_or_default()
    }

    /// How the files are put together: "3 shards" or "one file".
    pub fn shards_label(&self) -> String {
        if self.shards.len() > 1 {
            format!("{} shards", self.shards.len())
        } else {
            "one file".to_string()
        }
    }
}

/// A LoRA adapter: a small file of factors that are put on top of the model.
#[derive(Debug, Clone)]
pub struct Adapter {
    pub path: PathBuf,
    pub name: String,
    pub size: u64,
}

/// The quantisations that are written at the end of a model name.
///
/// The longest one comes first, so "Q4_K_M" is found before "Q4_0".
const QUANTS: &[&str] = &[
    "IQ2_XXS",
    "IQ3_XXS",
    "IQ4_XS",
    "IQ4_NL",
    "UD-Q2_K_XL",
    "UD-Q4_K_XL",
    "PTQ1_0",
    "Q2_K_S",
    "Q3_K_M",
    "Q3_K_S",
    "Q4_K_M",
    "Q4_K_S",
    "Q5_K_M",
    "Q5_K_S",
    "TQ1_G",
    "TQ1_0",
    "TQ2_0",
    "TQ2_T",
    "TQK6",
    "TQK7",
    "Q6_K",
    "Q2_K",
    "Q4_0",
    "Q4_1",
    "Q5_0",
    "Q8_0",
    "F16",
    "F32",
    "BF16",
];

/// True for Loyal Puli's packed ternary `TQ1_G` GGUF format, which needs the
/// patched `llama-puli` fallback binary instead of upstream `llama-server`.
pub fn is_tq1_g(path: &Path) -> bool {
    let name = name_of(path).to_ascii_uppercase();
    name.ends_with("-TQ1_G") || name.ends_with("_TQ1_G") || name.contains("-TQ1_G-")
}

/// True for Meta's Muse-Glimmer family. Standard `llama-server` (llama.cpp)
/// keeps attention and KV cache on the GPU for it and runs the DFlash2 drafter;
/// RustingStrata's CUDA path keeps attention on the CPU.
pub fn is_muse_glimmer(path: &Path) -> bool {
    name_of(path).to_ascii_lowercase().contains("muse-glimmer")
}

/// Split "Name-Quant" into the family and the quantisation at the end.
///
/// Besides the fixed quant names this understands Ora's bits-per-weight names
/// such as "2.5bpw" and "3.1bpw".
fn split_quant(name: &str) -> Option<(&str, &str)> {
    for q in QUANTS {
        if let Some(rest) = name.strip_suffix(q)
            && rest.ends_with('-')
        {
            return Some((rest.trim_end_matches('-'), q));
        }
    }
    let (head, tail) = name.rsplit_once('-')?;
    let lower = tail.to_ascii_lowercase();
    let digits = lower.strip_suffix("bpw")?;
    if !digits.is_empty()
        && digits.chars().all(|c| c.is_ascii_digit() || c == '.')
        && digits.chars().any(|c| c.is_ascii_digit())
    {
        return Some((head, tail));
    }
    None
}

/// "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf" is the first shard of the
/// model "Qwen4-35B-A3B-Q4_K_M".
///
/// The numbers are the ones the split uses: five digits, so a name that ends
/// in "-00001-of-00003" is a shard and not a model that happens to have a
/// number in it.
pub fn split_shard(name: &str) -> Option<(String, u32, u32)> {
    let stem = name.strip_suffix(".gguf")?;
    let (head, total) = stem.rsplit_once("-of-")?;
    let (prefix, index) = head.rsplit_once('-')?;
    // the numbers are five digits: "00001"
    if index.len() != 5 || total.len() != 5 {
        return None;
    }
    let index: u32 = index.parse().ok()?;
    let total: u32 = total.parse().ok()?;
    if index == 0 || total == 0 || index > total {
        return None;
    }
    Some((prefix.to_string(), index, total))
}

/// The name a file belongs to: the model name without the shard numbers.
pub fn group_name(name: &str) -> String {
    match split_shard(name) {
        Some((prefix, _, _)) => prefix,
        None => name.strip_suffix(".gguf").unwrap_or(name).to_string(),
    }
}

/// What a file is for, judged by its name.
pub fn kind_of(name: &str) -> Kind {
    let lower = name.to_lowercase();
    if lower.starts_with("mtp-") {
        Kind::Mtp
    } else if lower.starts_with("dflash-") || lower.starts_with("dspark-") {
        Kind::Draft
    } else if lower.starts_with("mmproj") {
        Kind::Mmproj
    } else {
        Kind::Base
    }
}

/// Every model file in a folder, scanning up to two nested directory levels
/// (such as `<dir>/<name>`, `<dir>/<name>/base`, or `<dir>/<org>/<model>`)
/// while skipping `LoRA` and hidden folders.
///
/// The shards of a split model are put together, so one model is one entry
/// with the size of all of its files.
pub fn discover(dir: &Path) -> Vec<Model> {
    let mut files: Vec<(String, PathBuf, u64)> = Vec::new();
    let mut seen: std::collections::BTreeSet<PathBuf> = std::collections::BTreeSet::new();
    let mut scan = |folder: &Path| {
        let Ok(entries) = std::fs::read_dir(folder) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if !name.to_lowercase().ends_with(".gguf") {
                continue;
            }
            let Ok(md) = entry.metadata() else { continue };
            if seen.insert(path.clone()) {
                files.push((name.to_string(), path, md.len()));
            }
        }
    };
    let list_subdirs = |parent: &Path| -> Vec<PathBuf> {
        let Ok(entries) = std::fs::read_dir(parent) else {
            return Vec::new();
        };
        let mut subs: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_dir()
                    && p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| !n.starts_with('.') && !n.eq_ignore_ascii_case("lora"))
            })
            .collect();
        subs.sort();
        subs
    };

    scan(dir);
    for sub in list_subdirs(dir) {
        scan(&sub);
        for nested in list_subdirs(&sub) {
            scan(&nested);
        }
    }
    group_files(files)
}

fn group_files(mut files: Vec<(String, PathBuf, u64)>) -> Vec<Model> {
    files.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    // the shards of a split model belong together (keyed by parent dir + prefix so
    // identical filenames in different folders never collide)
    type ShardList = Vec<(u32, PathBuf, u64)>;
    let mut groups: BTreeMap<(PathBuf, String), ShardList> = BTreeMap::new();
    let mut singles: Vec<(String, PathBuf, u64)> = Vec::new();
    for (name, path, size) in files {
        match split_shard(&name) {
            Some((prefix, index, _)) => {
                let parent = path.parent().map(Path::to_path_buf).unwrap_or_default();
                groups
                    .entry((parent, prefix))
                    .or_default()
                    .push((index, path, size));
            }
            None => singles.push((name, path, size)),
        }
    }

    let mut out: Vec<Model> = Vec::new();
    for ((_, prefix), mut shards) in groups {
        shards.sort_by_key(|(i, _, _)| *i);
        let paths: Vec<PathBuf> = shards.iter().map(|(_, p, _)| p.clone()).collect();
        let size = shards.iter().map(|(_, _, s)| *s).sum();
        // the server is given the first shard: it finds the rest itself
        let path = paths.first().cloned().unwrap_or_default();
        out.push(Model {
            path,
            shards: paths,
            name: prefix.clone(),
            size,
            kind: kind_of(&prefix),
        });
    }
    for (name, path, size) in singles {
        out.push(Model {
            path: path.clone(),
            shards: vec![path],
            name: group_name(&name),
            size,
            kind: kind_of(&name),
        });
    }
    out.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.path.cmp(&b.path)));
    out
}

/// Inspect one GGUF file anywhere on disk (combining sibling shards if split).
///
/// `kind_override` lets an explicitly registered base model or companion file keep its
/// intended role regardless of filename prefix.
pub fn inspect_file(path: &Path, kind_override: Option<Kind>) -> Option<Model> {
    let first = PathBuf::from(first_shard(path));
    if !first.is_file() {
        return None;
    }
    let name = first.file_name()?.to_str()?.to_string();
    if let Some((prefix, _, total)) = split_shard(&name) {
        let dir = first.parent().unwrap_or(Path::new(""));
        let mut shards: Vec<(u32, PathBuf, u64)> = Vec::new();
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if !p.is_file() {
                    continue;
                }
                let fname = entry.file_name().to_string_lossy().to_string();
                if let Some((op, idx, ot)) = split_shard(&fname)
                    && op == prefix
                    && ot == total
                {
                    let len = entry.metadata().map(|m| m.len()).unwrap_or(0);
                    shards.push((idx, p, len));
                }
            }
        }
        shards.sort_by_key(|(i, _, _)| *i);
        if !shards.is_empty() {
            let paths: Vec<PathBuf> = shards.iter().map(|(_, p, _)| p.clone()).collect();
            let size = shards.iter().map(|(_, _, s)| *s).sum();
            let path = paths.first().cloned().unwrap_or(first);
            return Some(Model {
                path,
                shards: paths,
                kind: kind_override.unwrap_or_else(|| kind_of(&prefix)),
                name: prefix,
                size,
            });
        }
    }
    let size = std::fs::metadata(&first).map(|m| m.len()).unwrap_or(0);
    let grouped = group_name(&name);
    Some(Model {
        path: first.clone(),
        shards: vec![first],
        kind: kind_override.unwrap_or_else(|| kind_of(&name)),
        name: grouped,
        size,
    })
}

/// Scan only immediate companion GGUFs (`Mtp`, `Draft`, `Mmproj`) in `dir`.
pub fn discover_companions_in(dir: &Path) -> Vec<Model> {
    let mut files = Vec::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !name.to_lowercase().ends_with(".gguf") {
            continue;
        }
        if kind_of(name) == Kind::Base {
            continue;
        }
        let Ok(md) = entry.metadata() else { continue };
        files.push((name.to_string(), path, md.len()));
    }
    group_files(files)
}

/// The LoRA adapters in a folder.
pub fn adapters(dir: &Path) -> Vec<Adapter> {
    let mut out: Vec<Adapter> = Vec::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return out;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !name.to_lowercase().ends_with(".gguf") {
            continue;
        }
        let Ok(md) = entry.metadata() else { continue };
        out.push(Adapter {
            name: group_name(name),
            size: md.len(),
            path,
        });
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

/// The size of a model file and the shards behind it.
pub fn model_size(path: &Path) -> u64 {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return 0;
    };
    let Some((prefix, _, total)) = split_shard(name) else {
        return std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    };
    // the shards are read together, so the size that matters is all of them
    let Some(dir) = path.parent() else {
        return 0;
    };
    let mut size = 0;
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let other = entry.file_name().to_string_lossy().to_string();
            let Some((other_prefix, _, other_total)) = split_shard(&other) else {
                continue;
            };
            if other_prefix == prefix && other_total == total {
                size += entry.metadata().map(|m| m.len()).unwrap_or(0);
            }
        }
    }
    size
}

/// The MTP head that belongs to a model.
///
/// The heads are named after the model they belong to, so only one that
/// carries the family of the model is returned.
pub fn mtp_for<'a>(models: &'a [Model], family: &str) -> Option<&'a Model> {
    if family.is_empty() {
        return None;
    }
    let needle = family.to_lowercase();
    models
        .iter()
        .filter(|m| m.kind == Kind::Mtp)
        .find(|m| m.name.to_lowercase().contains(&needle))
}

/// How many leading dash-separated tokens two model names share.
fn common_prefix_tokens(a: &str, b: &str) -> usize {
    a.to_ascii_lowercase()
        .split('-')
        .zip(b.to_ascii_lowercase().split('-'))
        .take_while(|(x, y)| x == y)
        .count()
}

/// True for browser-style duplicate download names like `"model (1)"`.
pub fn is_duplicate_name(name: &str) -> bool {
    let Some(stem) = name.strip_suffix(')') else {
        return false;
    };
    let Some((_, num)) = stem.rsplit_once(" (") else {
        return false;
    };
    !num.is_empty() && num.bytes().all(|b| b.is_ascii_digit())
}

/// The separate DFlash/DFlash2 drafter that belongs to a model (Muse-Glimmer).
///
/// The drafter is named after the base model without the variant suffix, for
/// example `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K` for the
/// `Muse-Glimmer-1.5-30B-Ora` family, so the best shared name prefix wins.
/// Ties prefer the same folder, non-duplicate filenames, and shorter clean names.
#[cfg(test)]
pub fn draft_for<'a>(models: &'a [Model], family: &str) -> Option<&'a Model> {
    draft_for_inner(models, family, None)
}

/// Like [`draft_for`], preferring drafters in the same directory as `model_path`.
pub fn draft_for_model<'a>(models: &'a [Model], model_path: &Path) -> Option<&'a Model> {
    let family = family_of(model_path);
    draft_for_inner(models, &family, model_path.parent())
}

fn draft_for_inner<'a>(
    models: &'a [Model],
    family: &str,
    preferred_dir: Option<&Path>,
) -> Option<&'a Model> {
    if family.is_empty() {
        return None;
    }
    let needle = family.to_lowercase();
    models
        .iter()
        .filter(|m| m.kind == Kind::Draft)
        .filter_map(|m| {
            let core = m
                .name
                .strip_prefix("dflash-")
                .or_else(|| m.name.strip_prefix("dspark-"))
                .unwrap_or(&m.name);
            let core = split_quant(core).map(|(head, _)| head).unwrap_or(core);
            let shared = common_prefix_tokens(family, core);
            let contained =
                m.name.to_lowercase().contains(&needle) || needle.contains(&core.to_lowercase());
            if !(shared >= 3 || contained) {
                return None;
            }
            let same_dir = preferred_dir.is_some_and(|dir| m.path.parent() == Some(dir));
            let clean = !is_duplicate_name(&m.name);
            Some(((same_dir, shared, clean), m))
        })
        .max_by(|(ka, a), (kb, b)| {
            ka.cmp(kb)
                .then_with(|| b.name.len().cmp(&a.name.len()))
                .then_with(|| b.name.cmp(&a.name))
        })
        .map(|(_, m)| m)
}

/// All matching duplicate-named drafter files next to a model (for doctor warnings).
pub fn has_duplicate_draft(models: &[Model], model_path: &Path) -> bool {
    let Some(picked) = draft_for_model(models, model_path) else {
        return false;
    };
    let dir = model_path.parent();
    models.iter().any(|m| {
        m.kind == Kind::Draft
            && m.path != picked.path
            && m.path.parent() == dir
            && is_duplicate_name(&m.name)
    })
}

/// The projector that belongs to a model.
///
/// Projectors are matched by model family so another model's projector is
/// never attached by mistake.
pub fn mmproj_for<'a>(models: &'a [Model], family: &str) -> Option<&'a Model> {
    if family.is_empty() {
        return None;
    }
    let needle = family.to_lowercase();
    models
        .iter()
        .filter(|m| m.kind == Kind::Mmproj)
        .find(|m| m.name.to_lowercase().contains(&needle))
}

/// The folder the models are in, when the one that is written down has no
/// model in it.
///
/// The models of this machine are in a folder of their own, with the
/// adapters next to it, so a folder that only holds that folder is looked
/// through as well.
pub fn find_models_dir(start: &Path) -> Option<PathBuf> {
    if discover(start).iter().any(|m| m.kind == Kind::Base) {
        return Some(start.to_path_buf());
    }
    let entries = std::fs::read_dir(start).ok()?;
    let mut found: Vec<PathBuf> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        // <folder>/<name>/base
        let base = path.join("base");
        if discover(&base).iter().any(|m| m.kind == Kind::Base) {
            found.push(base);
        } else if discover(&path).iter().any(|m| m.kind == Kind::Base) {
            found.push(path);
        }
    }
    found.sort();
    found.into_iter().next()
}

/// The file the server is given for a model: the first shard of a split.
///
/// The server finds the other shards itself, so only the first one is
/// named. A model that is not split is the file itself.
pub fn first_shard(path: &Path) -> String {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return path.to_string_lossy().to_string();
    };
    let Some((prefix, _, _)) = split_shard(name) else {
        return path.to_string_lossy().to_string();
    };
    let dir = path.parent().unwrap_or(Path::new(""));
    let wanted = format!("{prefix}-00001-of-");
    let mut found: Vec<PathBuf> = Vec::new();
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let file = entry.file_name().to_string_lossy().to_string();
            if file.starts_with(&wanted) {
                found.push(entry.path());
            }
        }
    }
    found.sort();
    found
        .first()
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_else(|| path.to_string_lossy().to_string())
}

/// The name of a model file: the model, not the shard.
pub fn name_of(path: &Path) -> String {
    match path.file_name().and_then(|n| n.to_str()) {
        Some(name) => group_name(name),
        None => path.to_string_lossy().to_string(),
    }
}

/// The family of a model file: its name without the quantisation.
///
/// "Qwen4-35B-A3B-Q4_K_M" is the family "Qwen4-35B-A3B".
pub fn family_of(path: &Path) -> String {
    let name = name_of(path);
    split_quant(&name)
        .map(|(family, _)| family.to_string())
        .unwrap_or(name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_tq1_g_family_quant_and_engine_marker() {
        let model = Model {
            path: PathBuf::from("/mnt/ext/Models/Loyal-Puli-1.5-30B/Loyal-Puli-1.5-30B-TQ1_G.gguf"),
            shards: vec![PathBuf::from(
                "/mnt/ext/Models/Loyal-Puli-1.5-30B/Loyal-Puli-1.5-30B-TQ1_G.gguf",
            )],
            name: "Loyal-Puli-1.5-30B-TQ1_G".into(),
            size: 7_603_581_504,
            kind: Kind::Base,
        };
        assert_eq!(model.family(), "Loyal-Puli-1.5-30B");
        assert_eq!(model.quant(), "TQ1_G");
        assert!(is_tq1_g(&model.path));
        assert!(!is_tq1_g(Path::new(
            "/mnt/ext/Models/Qwen4-35B-A3B/base/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf"
        )));
    }

    #[test]
    fn parses_bpw_quant_and_matches_dflash_drafter() {
        let model = Model {
            path: PathBuf::from(
                "/mnt/ext/Models/Muse-Glimmer-1.5-30B-Ora/Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf",
            ),
            shards: vec![],
            name: "Muse-Glimmer-1.5-30B-Ora-2.5bpw".into(),
            size: 8_878_616_000,
            kind: Kind::Base,
        };
        assert_eq!(model.family(), "Muse-Glimmer-1.5-30B-Ora");
        assert_eq!(model.quant(), "2.5bpw");
        assert!(is_muse_glimmer(&model.path));
        assert_eq!(
            family_of(Path::new(
                "/m/models/Muse-Glimmer-1.5-30B-Ora/Muse-Glimmer-1.5-30B-Ora-3.1bpw.gguf"
            )),
            "Muse-Glimmer-1.5-30B-Ora"
        );

        let models = vec![
            Model {
                path: PathBuf::from("/m/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"),
                shards: vec![],
                name: "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K".into(),
                size: 1,
                kind: kind_of("dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"),
            },
            Model {
                path: PathBuf::from("/m/mtp-Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf"),
                shards: vec![],
                name: "mtp-Qwen4-35B-A3B-Uncensored-Q4_K_M".into(),
                size: 1,
                kind: kind_of("mtp-Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf"),
            },
        ];
        assert_eq!(models[0].kind, Kind::Draft);
        assert_eq!(
            draft_for(&models, "Muse-Glimmer-1.5-30B-Ora").map(|m| m.name.as_str()),
            Some("dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K")
        );
        assert!(draft_for(&models, "Qwen4-35B-A3B-Uncensored").is_none());
        assert!(draft_for(&models, "").is_none());
    }

    #[test]
    fn matches_a_dflash_download_preferring_clean_filename_and_same_dir() {
        let models = vec![
            Model {
                path: PathBuf::from("/m/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"),
                shards: vec![],
                name: "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K".into(),
                size: 1,
                kind: Kind::Draft,
            },
            Model {
                path: PathBuf::from("/m/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K (1).gguf"),
                shards: vec![],
                name: "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K (1)".into(),
                size: 1,
                kind: Kind::Draft,
            },
        ];
        assert!(is_duplicate_name(
            "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K (1)"
        ));
        assert!(!is_duplicate_name("dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K"));
        let picked = draft_for(&models, "Muse-Glimmer-1.5-30B-Ora").unwrap();
        assert_eq!(picked.name, "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K");
        assert!(has_duplicate_draft(
            &models,
            Path::new("/m/Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf")
        ));
    }

    #[test]
    fn mtp_and_mmproj_match_only_their_own_family() {
        let models = vec![
            Model {
                path: PathBuf::from("/m/mtp-Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf"),
                shards: vec![],
                name: "mtp-Qwen4-35B-A3B-Uncensored-Q4_K_M".into(),
                size: 1,
                kind: Kind::Mtp,
            },
            Model {
                path: PathBuf::from("/m/mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf"),
                shards: vec![],
                name: "mmproj-Qwen4-35B-A3B-Uncensored-BF16".into(),
                size: 1,
                kind: Kind::Mmproj,
            },
        ];
        assert!(mtp_for(&models, "Qwen4-35B-A3B-Uncensored").is_some());
        assert!(mmproj_for(&models, "Qwen4-35B-A3B-Uncensored").is_some());
        assert!(mtp_for(&models, "Loyal-Puli-1.5-30B").is_none());
        assert!(mmproj_for(&models, "Loyal-Puli-1.5-30B").is_none());
        assert!(mtp_for(&models, "").is_none());
    }

    #[test]
    fn discover_scans_nested_model_and_base_dirs_but_skips_lora() {
        let root = std::env::temp_dir().join(format!(
            "brain-models-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(root.join("Loyal-Puli-1.5-30B")).unwrap();
        std::fs::create_dir_all(root.join("Qwen4-35B-A3B/base")).unwrap();
        std::fs::create_dir_all(root.join("Qwen4-35B-A3B/LoRA")).unwrap();
        std::fs::create_dir_all(root.join("LoRA")).unwrap();
        std::fs::write(
            root.join("Loyal-Puli-1.5-30B/Loyal-Puli-1.5-30B-TQ1_G.gguf"),
            b"a",
        )
        .unwrap();
        std::fs::write(
            root.join("Qwen4-35B-A3B/base/Qwen4-35B-A3B-Q4_K_M.gguf"),
            b"b",
        )
        .unwrap();
        std::fs::write(root.join("LoRA/adapter.gguf"), b"c").unwrap();

        let found = discover(&root);
        let names: Vec<&str> = found.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(
            names,
            vec!["Loyal-Puli-1.5-30B-TQ1_G", "Qwen4-35B-A3B-Q4_K_M"]
        );
        std::fs::remove_dir_all(&root).unwrap();
    }
}
