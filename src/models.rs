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
        for q in QUANTS {
            if let Some(rest) = self.name.strip_suffix(q) {
                // the quantisation is written with an underscore before it
                if rest.ends_with('-') {
                    return rest.trim_end_matches('-').to_string();
                }
            }
        }
        self.name.clone()
    }

    /// The quantisation of the model: "Q4_K_M".
    pub fn quant(&self) -> String {
        for q in QUANTS {
            if let Some(rest) = self.name.strip_suffix(q)
                && rest.ends_with('-')
            {
                return (*q).to_string();
            }
        }
        String::new()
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
    "Q2_K_S",
    "Q3_K_M",
    "Q3_K_S",
    "Q4_K_M",
    "Q4_K_S",
    "Q5_K_M",
    "Q5_K_S",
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
    } else if lower.starts_with("mmproj") {
        Kind::Mmproj
    } else {
        Kind::Base
    }
}

/// Every model file in a folder.
///
/// The shards of a split model are put together, so one model is one entry
/// with the size of all of its files.
pub fn discover(dir: &Path) -> Vec<Model> {
    let mut files: Vec<(String, PathBuf, u64)> = Vec::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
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
        files.push((name.to_string(), path, md.len()));
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));

    // the shards of a split model belong together
    let mut groups: BTreeMap<String, Vec<(u32, PathBuf, u64)>> = BTreeMap::new();
    let mut singles: Vec<(String, PathBuf, u64)> = Vec::new();
    for (name, path, size) in files {
        match split_shard(&name) {
            Some((prefix, index, _)) => {
                groups.entry(prefix).or_default().push((index, path, size));
            }
            None => singles.push((name, path, size)),
        }
    }

    let mut out: Vec<Model> = Vec::new();
    for (prefix, mut shards) in groups {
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
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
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
/// The heads are named after the model they belong to, so one that carries
/// the family of the model is the one that fits. When there is none, the
/// first head in the folder is used.
pub fn mtp_for<'a>(models: &'a [Model], family: &str) -> Option<&'a Model> {
    let heads: Vec<&Model> = models.iter().filter(|m| m.kind == Kind::Mtp).collect();
    if heads.is_empty() {
        return None;
    }
    heads
        .iter()
        .find(|m| m.name.contains(family))
        .or_else(|| heads.first())
        .copied()
}

/// The projector that belongs to a model.
pub fn mmproj_for<'a>(models: &'a [Model], family: &str) -> Option<&'a Model> {
    let projectors: Vec<&Model> = models.iter().filter(|m| m.kind == Kind::Mmproj).collect();
    if projectors.is_empty() {
        return None;
    }
    projectors
        .iter()
        .find(|m| m.name.contains(family))
        .or_else(|| projectors.first())
        .copied()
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
    for q in QUANTS {
        if let Some(rest) = name.strip_suffix(q)
            && rest.ends_with('-')
        {
            return rest.trim_end_matches('-').to_string();
        }
    }
    name
}
