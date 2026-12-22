//! Keep the Strata provider in OpenCode aligned with the running server.

use anyhow::{Context, Result};
use serde_json::Value;
use std::path::PathBuf;

fn config_path() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/home/ed".to_string());
    PathBuf::from(format!("{home}/.config/opencode/opencode.json"))
}

/// The context the opencode model allows.
pub fn context_limit() -> Option<u64> {
    let model = model()?;
    model.get("limit")?.get("context")?.as_u64()
}

/// The most reply tokens opencode may ask for.
pub fn output_limit() -> Option<u64> {
    let model = model()?;
    model.get("limit")?.get("output")?.as_u64()
}

/// What opencode thinks the model can take, like ["text"].
pub fn input_modalities() -> Option<Vec<String>> {
    let model = model()?;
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
pub fn takes_images() -> bool {
    match input_modalities() {
        Some(list) => list.iter().any(|m| m.starts_with("image")),
        None => false,
    }
}

/// The strata model in the opencode config.
fn model() -> Option<Value> {
    let text = std::fs::read_to_string(config_path()).ok()?;
    let json: Value = serde_json::from_str(&text).ok()?;
    let models = json.get("providers")?.get("strata")?.get("models")?;
    models.as_object()?.values().next().cloned()
}

/// Update the Strata model without changing other providers.
pub fn sync(ctx: u32, output: u32, image: bool, model_id: &str) -> Result<()> {
    let path = config_path();
    let text =
        std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
    let mut json: Value =
        serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;

    update_model(&mut json, ctx, output, image, model_id)?;
    std::fs::write(&path, format!("{}\n", serde_json::to_string_pretty(&json)?))
        .with_context(|| format!("writing {}", path.display()))?;
    Ok(())
}

fn update_model(
    json: &mut Value,
    ctx: u32,
    output: u32,
    image: bool,
    model_id: &str,
) -> Result<()> {
    let models = json
        .get_mut("providers")
        .and_then(|p| p.get_mut("strata"))
        .and_then(|s| s.get_mut("models"))
        .and_then(|m| m.as_object_mut())
        .context("opencode has no strata provider")?;

    // The first entry is active. Reuse an existing target if present so
    // switching profiles never overwrites a second model with the same ID.
    let first = models
        .keys()
        .next()
        .cloned()
        .context("No Strata models in OpenCode")?;
    let target = if model_id.is_empty() {
        first.as_str()
    } else {
        model_id
    };
    let source = if models.contains_key(target) {
        target
    } else {
        first.as_str()
    };
    let obj = models
        .get_mut(source)
        .and_then(Value::as_object_mut)
        .context("Invalid Strata model")?;

    let limit = obj.entry("limit").or_insert_with(|| serde_json::json!({}));
    anyhow::ensure!(limit.is_object(), "Invalid OpenCode model limit");
    limit["context"] = Value::from(ctx);
    limit["output"] = Value::from(output);

    let caps = obj
        .entry("capabilities")
        .or_insert_with(|| serde_json::json!({}));
    anyhow::ensure!(caps.is_object(), "Invalid OpenCode model capabilities");
    caps["input"] = if image {
        serde_json::json!(["text", "image"])
    } else {
        serde_json::json!(["text"])
    };
    caps["output"] = serde_json::json!(["text"]);

    if target != first {
        let model = models
            .shift_remove(source)
            .context("Missing Strata model")?;
        models.shift_insert(0, target.to_string(), model);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn switching_to_an_existing_model_preserves_both_entries() {
        let mut config = json!({"providers":{"strata":{"models":{
            "first":{"label":"keep"},"second":{"label":"active"}
        }}}});
        update_model(&mut config, 65536, 16384, true, "second").unwrap();
        let models = &config["providers"]["strata"]["models"];
        assert_eq!(models.as_object().unwrap().keys().next().unwrap(), "second");
        assert_eq!(models["first"], json!({"label":"keep"}));
        assert_eq!(models["second"]["label"], "active");
        assert_eq!(models["second"]["limit"]["context"], 65536);
        assert_eq!(
            models["second"]["capabilities"]["input"],
            json!(["text", "image"])
        );
    }
}
