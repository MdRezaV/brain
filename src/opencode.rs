//! Configure OpenCode for the running RustingStrata server and revert on stop.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Settings Brain applies to OpenCode when the server is ready.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Target {
    pub addr: String,
    pub ctx: u32,
    pub output: u32,
    pub image: bool,
    pub model_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Backup {
    version: u32,
    #[serde(default = "default_true")]
    file_existed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    config_path: Option<String>,
    had_model: bool,
    model: Option<Value>,
    had_providers: bool,
    had_strata: bool,
    strata: Option<Value>,
    applied_model: String,
}

fn default_true() -> bool {
    true
}

struct FileLock {
    file: File,
}

impl FileLock {
    fn acquire(backup: &Path) -> Result<Self> {
        let lock_path = backup.with_extension("lock");
        if let Some(parent) = lock_path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating {}", parent.display()))?;
        }
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .mode(0o600)
            .open(&lock_path)
            .with_context(|| format!("opening {}", lock_path.display()))?;
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) };
        if rc != 0 {
            return Err(std::io::Error::last_os_error())
                .with_context(|| format!("locking {}", lock_path.display()));
        }
        Ok(Self { file })
    }
}

impl Drop for FileLock {
    fn drop(&mut self) {
        unsafe {
            libc::flock(self.file.as_raw_fd(), libc::LOCK_UN);
        }
    }
}

fn home() -> String {
    crate::config::user_home()
}

/// Default OpenCode JSON configuration path (`~/.config/opencode/opencode.json`).
pub fn default_config_path() -> PathBuf {
    PathBuf::from(format!("{}/.config/opencode/opencode.json", home()))
}

/// Resolve an optional user override path to `opencode.json`.
pub fn resolve_config_path(custom: Option<&str>) -> PathBuf {
    match custom.map(str::trim).filter(|s| !s.is_empty()) {
        Some(path) => PathBuf::from(path),
        None => default_config_path(),
    }
}

fn config_path() -> PathBuf {
    default_config_path()
}

fn backup_path() -> PathBuf {
    PathBuf::from(format!(
        "{}/.local/state/brain/opencode-backup.json",
        home()
    ))
}

/// True when Brain holds a backup from an active OpenCode configuration.
pub fn has_backup() -> bool {
    backup_path().is_file()
}

/// The top-level default model currently set in OpenCode, e.g. `"strata/Qwen4"`.
#[allow(dead_code)]
pub fn active_model() -> Option<String> {
    active_model_with(None)
}

/// The top-level default model currently set in the given OpenCode config path.
pub fn active_model_with(custom: Option<&str>) -> Option<String> {
    let text = std::fs::read_to_string(resolve_config_path(custom)).ok()?;
    let json: Value = serde_json::from_str(&text).ok()?;
    active_model_in(&json)
}

fn active_model_in(json: &Value) -> Option<String> {
    match json.get("model")? {
        Value::String(s) if !s.is_empty() => Some(s.clone()),
        Value::Object(obj) => {
            let provider = obj.get("providerID")?.as_str()?;
            let model = obj.get("model")?.as_str()?;
            if provider.is_empty() || model.is_empty() {
                None
            } else {
                Some(format!("{provider}/{model}"))
            }
        }
        _ => None,
    }
}

/// The context the opencode model allows.
#[allow(dead_code)]
pub fn context_limit() -> Option<u64> {
    context_limit_with(None)
}

/// The context the opencode model allows, reading an optional custom config path.
pub fn context_limit_with(custom: Option<&str>) -> Option<u64> {
    let model = model_with(custom)?;
    model.get("limit")?.get("context")?.as_u64()
}

/// The most reply tokens opencode may ask for.
#[allow(dead_code)]
pub fn output_limit() -> Option<u64> {
    output_limit_with(None)
}

/// The most reply tokens opencode may ask for, reading an optional custom config path.
pub fn output_limit_with(custom: Option<&str>) -> Option<u64> {
    let model = model_with(custom)?;
    model.get("limit")?.get("output")?.as_u64()
}

/// What opencode thinks the model can take, like ["text"].
pub fn input_modalities_with(custom: Option<&str>) -> Option<Vec<String>> {
    let model = model_with(custom)?;
    let caps = model.get("capabilities")?;
    let input = caps.get("input")?.as_array()?;
    Some(
        input
            .iter()
            .filter_map(|v| v.as_str().map(|s| s.to_string()))
            .collect(),
    )
}

/// Does opencode think the model can take a picture?
#[allow(dead_code)]
pub fn takes_images() -> bool {
    takes_images_with(None)
}

/// Does opencode think the model can take a picture, reading an optional custom config path?
pub fn takes_images_with(custom: Option<&str>) -> bool {
    match input_modalities_with(custom) {
        Some(list) => list.iter().any(|m| m.starts_with("image")),
        None => false,
    }
}

/// The active strata model in the opencode config.
fn model_with(custom: Option<&str>) -> Option<Value> {
    let text = std::fs::read_to_string(resolve_config_path(custom)).ok()?;
    let json: Value = serde_json::from_str(&text).ok()?;
    let models = json
        .get("providers")?
        .get("strata")?
        .get("models")?
        .as_object()?;
    if let Some(active) = active_model_in(&json)
        && let Some(id) = active.strip_prefix("strata/")
        && let Some(entry) = models.get(id)
    {
        return Some(entry.clone());
    }
    models.values().next().cloned()
}

/// Back up previous `model` and `providers.strata` keys (if not already backed up)
/// and configure OpenCode to use the running local server.
#[allow(dead_code)]
pub fn apply(target: &Target) -> Result<()> {
    apply_at(&config_path(), &backup_path(), target)
}

/// Configure OpenCode at an optional custom `opencode.json` path.
pub fn apply_with(custom_config: Option<&str>, target: &Target) -> Result<()> {
    apply_at(&resolve_config_path(custom_config), &backup_path(), target)
}

/// Restore the previously backed up `model` and `providers.strata` keys while
/// preserving unrelated edits made while the server was running.
/// Returns `Ok(true)` if a backup was reverted, or `Ok(false)` if none existed.
#[allow(dead_code)]
pub fn revert() -> Result<bool> {
    revert_with(None)
}

/// Restore the previously backed up OpenCode config (honoring custom path or the path recorded in the backup).
pub fn revert_with(custom_config: Option<&str>) -> Result<bool> {
    let backup = backup_path();
    let recorded = std::fs::read_to_string(&backup)
        .ok()
        .and_then(|t| serde_json::from_str::<Backup>(&t).ok())
        .and_then(|b| b.config_path)
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from);
    let target_cfg = recorded.unwrap_or_else(|| resolve_config_path(custom_config));
    revert_at(&target_cfg, &backup)
}

/// Locate the `opencode` CLI binary on `PATH` or in standard user install paths.
fn opencode_bin() -> Option<PathBuf> {
    if let Ok(path) = std::env::var("PATH") {
        for dir in path.split(':') {
            if dir.is_empty() {
                continue;
            }
            let candidate = Path::new(dir).join("opencode");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    let home = home();
    for rel in [".opencode/bin/opencode", ".local/bin/opencode"] {
        let candidate = Path::new(&home).join(rel);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// Ask a running OpenCode service to reload its configuration.
///
/// Returns `Ok(true)` if `opencode reload` succeeded, `Ok(false)` if `opencode`
/// is not installed or no OpenCode service accepted the reload, and `Err` only
/// if spawning or waiting on the process failed.
pub fn reload() -> Result<bool> {
    let Some(bin) = opencode_bin() else {
        return Ok(false);
    };
    let mut child = Command::new(&bin)
        .arg("reload")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .with_context(|| format!("spawning {} reload", bin.display()))?;

    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        match child.try_wait()? {
            Some(status) => return Ok(status.success()),
            None if Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                return Ok(false);
            }
            None => std::thread::sleep(Duration::from_millis(25)),
        }
    }
}

/// Trigger `opencode reload` on a background thread so the UI never blocks.
pub fn reload_async() {
    let _ = std::thread::Builder::new()
        .name("brain-opencode-reload".into())
        .spawn(|| {
            let _ = reload();
        });
}

fn apply_at(config: &Path, backup: &Path, target: &Target) -> Result<()> {
    let _lock = FileLock::acquire(backup)?;

    let (json, file_existed) = if config.exists() {
        let text = std::fs::read_to_string(config)
            .with_context(|| format!("reading {}", config.display()))?;
        let value: Value =
            serde_json::from_str(&text).with_context(|| format!("parsing {}", config.display()))?;
        anyhow::ensure!(
            value.is_object(),
            "Expected JSON object in {}",
            config.display()
        );
        (value, true)
    } else {
        let parent = config
            .parent()
            .with_context(|| format!("invalid OpenCode config path {}", config.display()))?;
        anyhow::ensure!(
            parent.is_dir(),
            "OpenCode config directory not found: {}",
            parent.display()
        );
        (json!({}), false)
    };

    let mut updated = json.clone();
    let resolved_id = upsert_strata(&mut updated, target)?;

    if !backup.exists() {
        let obj = json.as_object().context("Invalid OpenCode config root")?;
        let had_model = obj.contains_key("model");
        let model = obj.get("model").cloned();
        let had_providers = obj.contains_key("providers");
        let strata = obj.get("providers").and_then(|p| p.get("strata")).cloned();
        let had_strata = strata.is_some();
        let saved = Backup {
            version: 1,
            file_existed,
            config_path: Some(config.to_string_lossy().to_string()),
            had_model,
            model,
            had_providers,
            had_strata,
            strata,
            applied_model: format!("strata/{resolved_id}"),
        };
        let encoded = format!("{}\n", serde_json::to_string_pretty(&saved)?);
        write_atomic(backup, &encoded)?;
    }

    let encoded = format!("{}\n", serde_json::to_string_pretty(&updated)?);
    write_atomic(config, &encoded)?;
    Ok(())
}

fn revert_at(config: &Path, backup: &Path) -> Result<bool> {
    let _lock = FileLock::acquire(backup)?;
    if !backup.exists() {
        return Ok(false);
    }

    let saved_text =
        std::fs::read_to_string(backup).with_context(|| format!("reading {}", backup.display()))?;
    let saved: Backup = serde_json::from_str(&saved_text)
        .with_context(|| format!("parsing {}", backup.display()))?;

    if !config.exists() {
        std::fs::remove_file(backup).with_context(|| format!("removing {}", backup.display()))?;
        return Ok(true);
    }

    let text =
        std::fs::read_to_string(config).with_context(|| format!("reading {}", config.display()))?;
    let mut json: Value =
        serde_json::from_str(&text).with_context(|| format!("parsing {}", config.display()))?;
    let obj = json
        .as_object_mut()
        .with_context(|| format!("Expected JSON object in {}", config.display()))?;

    if saved.had_model {
        obj.insert("model".to_string(), saved.model.unwrap_or(Value::Null));
    } else {
        obj.shift_remove("model");
    }

    if saved.had_strata {
        let providers = obj.entry("providers").or_insert_with(|| json!({}));
        let providers_obj = providers
            .as_object_mut()
            .context("Invalid OpenCode providers section")?;
        providers_obj.insert(
            "strata".to_string(),
            saved.strata.unwrap_or_else(|| json!({})),
        );
    } else if let Some(providers_obj) = obj.get_mut("providers").and_then(Value::as_object_mut) {
        providers_obj.shift_remove("strata");
        if !saved.had_providers && providers_obj.is_empty() {
            obj.shift_remove("providers");
        }
    }

    if !saved.file_existed && obj.is_empty() {
        std::fs::remove_file(config).with_context(|| format!("removing {}", config.display()))?;
    } else {
        let encoded = format!("{}\n", serde_json::to_string_pretty(&json)?);
        write_atomic(config, &encoded)?;
    }

    std::fs::remove_file(backup).with_context(|| format!("removing {}", backup.display()))?;
    Ok(true)
}

fn upsert_strata(json: &mut Value, target: &Target) -> Result<String> {
    let root = json
        .as_object_mut()
        .context("Expected JSON object in OpenCode config")?;

    let providers = root
        .entry("providers")
        .or_insert_with(|| json!({}))
        .as_object_mut()
        .context("Invalid OpenCode providers section")?;

    let strata = providers
        .entry("strata")
        .or_insert_with(|| json!({}))
        .as_object_mut()
        .context("Invalid OpenCode strata provider")?;

    strata
        .entry("name")
        .or_insert_with(|| Value::String("RustingStrata".to_string()));
    strata
        .entry("package")
        .or_insert_with(|| Value::String("@ai-sdk/openai-compatible".to_string()));

    let settings = strata
        .entry("settings")
        .or_insert_with(|| json!({}))
        .as_object_mut()
        .context("Invalid OpenCode strata settings")?;
    settings.insert(
        "baseURL".to_string(),
        Value::String(format!("http://{}/v1", target.addr)),
    );
    settings
        .entry("apiKey")
        .or_insert_with(|| Value::String("strata".to_string()));
    settings
        .entry("transport")
        .or_insert_with(|| Value::String("http".to_string()));
    settings.entry("timeout").or_insert(Value::Bool(false));

    let compatibility = strata
        .entry("compatibility")
        .or_insert_with(|| json!({}))
        .as_object_mut()
        .context("Invalid OpenCode strata compatibility")?;
    compatibility
        .entry("reasoningField")
        .or_insert_with(|| Value::String("reasoning_content".to_string()));

    let models = strata
        .entry("models")
        .or_insert_with(|| json!({}))
        .as_object_mut()
        .context("Invalid OpenCode strata models")?;

    let input_caps = if target.image {
        json!(["text", "image"])
    } else {
        json!(["text"])
    };

    let resolved_id = if models.is_empty() {
        let id = if target.model_id.is_empty() {
            "model".to_string()
        } else {
            target.model_id.clone()
        };
        models.insert(
            id.clone(),
            json!({
                "name": format!("{id} (Local)"),
                "limit": {
                    "context": target.ctx,
                    "output": target.output,
                },
                "capabilities": {
                    "tools": true,
                    "temperature": true,
                    "input": input_caps,
                    "output": ["text"],
                    "reasoning": {
                        "supported": true,
                        "toggle": true,
                        "effort": ["low", "medium", "high", "xhigh"],
                    },
                },
            }),
        );
        id
    } else {
        // The first entry is active. Reuse an existing target if present so
        // switching profiles never overwrites a second model with the same ID.
        let first = models
            .keys()
            .next()
            .cloned()
            .context("No Strata models in OpenCode")?;
        let target_id = if target.model_id.is_empty() {
            first.clone()
        } else {
            target.model_id.clone()
        };
        let source = if models.contains_key(&target_id) {
            target_id.as_str()
        } else {
            first.as_str()
        };
        let obj = models
            .get_mut(source)
            .and_then(Value::as_object_mut)
            .context("Invalid Strata model")?;

        if target_id != source
            || obj
                .get("name")
                .and_then(Value::as_str)
                .is_none_or(|s| s.trim().is_empty())
        {
            obj.insert(
                "name".to_string(),
                Value::String(format!("{target_id} (Local)")),
            );
        }

        let limit = obj.entry("limit").or_insert_with(|| json!({}));
        anyhow::ensure!(limit.is_object(), "Invalid OpenCode model limit");
        limit["context"] = Value::from(target.ctx);
        limit["output"] = Value::from(target.output);

        let caps = obj.entry("capabilities").or_insert_with(|| json!({}));
        anyhow::ensure!(caps.is_object(), "Invalid OpenCode model capabilities");
        caps["input"] = input_caps;
        caps["output"] = json!(["text"]);

        if target_id != first {
            let model = models
                .shift_remove(source)
                .context("Missing Strata model")?;
            models.shift_insert(0, target_id.clone(), model);
        }
        target_id
    };

    root.insert(
        "model".to_string(),
        Value::String(format!("strata/{resolved_id}")),
    );
    Ok(resolved_id)
}

fn write_atomic(path: &Path, content: &str) -> Result<()> {
    let parent = path
        .parent()
        .with_context(|| format!("missing parent directory for {}", path.display()))?;
    std::fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;

    let mode = std::fs::metadata(path)
        .map(|m| m.permissions().mode() & 0o777)
        .unwrap_or(0o600);
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("config");
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!(
        ".brain-tmp-{file_name}.{}.{seq}",
        std::process::id()
    ));

    let write_res = (|| -> Result<()> {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(mode)
            .open(&tmp)
            .with_context(|| format!("creating {}", tmp.display()))?;
        file.set_permissions(std::fs::Permissions::from_mode(mode))
            .with_context(|| format!("setting permissions on {}", tmp.display()))?;
        file.write_all(content.as_bytes())
            .with_context(|| format!("writing {}", tmp.display()))?;
        file.flush()
            .with_context(|| format!("flushing {}", tmp.display()))?;
        let _ = file.sync_all();
        drop(file);
        std::fs::rename(&tmp, path)
            .with_context(|| format!("renaming {} to {}", tmp.display(), path.display()))?;
        Ok(())
    })();

    if write_res.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    write_res
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    static TEST_DIR_SEQ: AtomicUsize = AtomicUsize::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(name: &str) -> Self {
            let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "brain-opencode-test-{name}-{}-{seq}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn config_path(&self) -> PathBuf {
            self.0.join("opencode.json")
        }

        fn backup_path(&self) -> PathBuf {
            self.0.join("state").join("opencode-backup.json")
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn read_json(path: &Path) -> Value {
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
    }

    fn write_json(path: &Path, value: &Value) {
        std::fs::write(
            path,
            format!("{}\n", serde_json::to_string_pretty(value).unwrap()),
        )
        .unwrap();
    }

    fn sample_target(model_id: &str) -> Target {
        Target {
            addr: "127.0.0.1:8080".into(),
            ctx: 65536,
            output: 16384,
            image: true,
            model_id: model_id.into(),
        }
    }

    #[test]
    fn switching_to_an_existing_model_preserves_both_entries() {
        let mut config = json!({"providers":{"strata":{"models":{
            "first":{"label":"keep"},"second":{"label":"active"}
        }}}});
        upsert_strata(&mut config, &sample_target("second")).unwrap();
        let models = &config["providers"]["strata"]["models"];
        assert_eq!(models.as_object().unwrap().keys().next().unwrap(), "second");
        assert_eq!(models["first"], json!({"label":"keep"}));
        assert_eq!(models["second"]["label"], "active");
        assert_eq!(models["second"]["limit"]["context"], 65536);
        assert_eq!(
            models["second"]["capabilities"]["input"],
            json!(["text", "image"])
        );
        assert_eq!(config["model"], "strata/second");
    }

    #[test]
    fn apply_and_revert_when_strata_absent_and_previous_model_set() {
        let dir = TempDir::new("absent-strata");
        let cfg = dir.config_path();
        let bak = dir.backup_path();
        let initial = json!({
            "model": "opencode/deepseek",
            "providers": {
                "opencode": { "settings": { "transport": "http" } }
            }
        });
        write_json(&cfg, &initial);

        apply_at(&cfg, &bak, &sample_target("Qwen4-Q4_K_M")).unwrap();
        assert!(bak.exists());
        let active = read_json(&cfg);
        assert_eq!(active["model"], "strata/Qwen4-Q4_K_M");
        assert_eq!(
            active["providers"]["strata"]["settings"]["baseURL"],
            "http://127.0.0.1:8080/v1"
        );
        assert_eq!(
            active["providers"]["strata"]["models"]["Qwen4-Q4_K_M"]["limit"]["context"],
            65536
        );
        assert_eq!(
            active["providers"]["opencode"],
            initial["providers"]["opencode"]
        );

        assert!(revert_at(&cfg, &bak).unwrap());
        assert!(!bak.exists());
        assert_eq!(read_json(&cfg), initial);
    }

    #[test]
    fn apply_and_revert_when_strata_existed_and_no_previous_model() {
        let dir = TempDir::new("existing-strata");
        let cfg = dir.config_path();
        let bak = dir.backup_path();
        let initial = json!({
            "providers": {
                "strata": {
                    "name": "CustomStrata",
                    "settings": { "baseURL": "http://127.0.0.1:9000/v1" },
                    "models": {
                        "OldModel": {
                            "name": "Old",
                            "limit": { "context": 32768, "output": 8192 },
                            "capabilities": { "input": ["text"], "output": ["text"] }
                        }
                    }
                }
            }
        });
        write_json(&cfg, &initial);

        apply_at(&cfg, &bak, &sample_target("NewModel")).unwrap();
        let active = read_json(&cfg);
        assert_eq!(active["model"], "strata/NewModel");
        assert_eq!(
            active["providers"]["strata"]["models"]["NewModel"]["name"],
            "NewModel (Local)"
        );
        assert_eq!(
            active["providers"]["strata"]["settings"]["baseURL"],
            "http://127.0.0.1:8080/v1"
        );
        assert_eq!(active["providers"]["strata"]["name"], "CustomStrata");

        assert!(revert_at(&cfg, &bak).unwrap());
        assert!(!bak.exists());
        assert_eq!(read_json(&cfg), initial);
    }

    #[test]
    fn revert_preserves_unrelated_edits_made_while_running() {
        let dir = TempDir::new("preserve-edits");
        let cfg = dir.config_path();
        let bak = dir.backup_path();
        write_json(
            &cfg,
            &json!({
                "model": "other/model",
                "plugins": ["a"]
            }),
        );

        apply_at(&cfg, &bak, &sample_target("Qwen4")).unwrap();

        let mut running = read_json(&cfg);
        running["plugins"] = json!(["a", "b"]);
        running["providers"]["extra"] = json!({"settings": {"transport": "http"}});
        write_json(&cfg, &running);

        assert!(revert_at(&cfg, &bak).unwrap());
        assert_eq!(
            read_json(&cfg),
            json!({
                "model": "other/model",
                "plugins": ["a", "b"],
                "providers": {
                    "extra": {"settings": {"transport": "http"}}
                }
            })
        );
    }

    #[test]
    fn second_apply_does_not_clobber_original_backup() {
        let dir = TempDir::new("no-clobber");
        let cfg = dir.config_path();
        let bak = dir.backup_path();
        let initial = json!({
            "model": "cloud/original",
            "providers": { "cloud": {} }
        });
        write_json(&cfg, &initial);

        apply_at(&cfg, &bak, &sample_target("FirstModel")).unwrap();
        let mut second = sample_target("SecondModel");
        second.ctx = 131072;
        second.output = 32768;
        second.image = false;
        apply_at(&cfg, &bak, &second).unwrap();

        let active = read_json(&cfg);
        assert_eq!(active["model"], "strata/SecondModel");
        assert_eq!(
            active["providers"]["strata"]["models"]["SecondModel"]["name"],
            "SecondModel (Local)"
        );
        assert_eq!(
            active["providers"]["strata"]["models"]["SecondModel"]["limit"]["context"],
            131072
        );
        assert_eq!(
            active["providers"]["strata"]["models"]["SecondModel"]["capabilities"]["input"],
            json!(["text"])
        );

        assert!(revert_at(&cfg, &bak).unwrap());
        assert_eq!(read_json(&cfg), initial);
    }

    #[test]
    fn revert_is_idempotent_when_no_backup_exists() {
        let dir = TempDir::new("idempotent");
        let cfg = dir.config_path();
        let bak = dir.backup_path();
        let initial = json!({ "model": "keep/me" });
        write_json(&cfg, &initial);

        assert!(!revert_at(&cfg, &bak).unwrap());
        assert_eq!(read_json(&cfg), initial);
    }

    #[test]
    fn apply_and_revert_preserves_object_model_and_file_permissions() {
        let dir = TempDir::new("perms-and-object-model");
        let cfg = dir.config_path();
        let bak = dir.backup_path();
        let initial = json!({
            "model": {
                "providerID": "opencode-go",
                "model": "deepseek-v4.1-flash",
                "variant": "high"
            },
            "providers": {}
        });
        write_json(&cfg, &initial);
        std::fs::set_permissions(&cfg, std::fs::Permissions::from_mode(0o600)).unwrap();

        apply_at(&cfg, &bak, &sample_target("Qwen4")).unwrap();
        assert_eq!(
            std::fs::metadata(&cfg).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert_eq!(read_json(&cfg)["model"], "strata/Qwen4");

        assert!(revert_at(&cfg, &bak).unwrap());
        assert_eq!(
            std::fs::metadata(&cfg).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert_eq!(read_json(&cfg), initial);
    }
}
