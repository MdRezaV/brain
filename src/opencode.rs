//! Keeping the opencode configuration in step with the server.
//!
//! opencode refuses a prompt that is longer than the context its model
//! allows, so the limit in opencode.json has to follow the context the
//! server was started with. When the server runs on a 160k profile and
//! opencode still thinks the model has 32k, the agent quietly loses the
//! beginning of every conversation.
//!
//! The second thing opencode has to know is what the model can take. The
//! model on this card is a text model and there is no vision projector
//! next to it, so the server refuses an image with "image input needs
//! --mmproj". opencode has to be told that before it sends one, which is
//! what `capabilities.input` is for.
//!
//! The third thing is how long a reply may be. opencode sends the output
//! limit as max_tokens, and the reasoning tokens come out of the same
//! budget. A cap that is too small cuts a tool call in the middle of its
//! arguments: the server ends with "length", opencode cannot parse the
//! arguments and throws the call away. The limit has to follow the
//! profile, so the same number that goes with the context goes with the
//! output.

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

/// Set the context the opencode model allows, how long a reply may be, what
/// the model can take, and the name it goes by.
///
/// Only these things change: everything else in the file stays as it was,
/// key order included.
///
/// `image` says whether the server has a vision projector. Without one
/// the model cannot look at a picture, and opencode has to know that
/// before it sends one.
///
/// `output` is the most reply tokens opencode may ask for. It is sent as
/// max_tokens, and the reasoning tokens are taken out of the same budget,
/// so a cap that is too small leaves no room for the arguments of a tool
/// call.
///
/// `model_id` is the name the server answers to. opencode sends the name
/// of the model in the request, so when another model is loaded the name
/// has to follow it.
pub fn sync(ctx: u32, output: u32, image: bool, model_id: &str) -> Result<()> {
    let path = config_path();
    let text =
        std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
    let mut json: Value =
        serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;

    let models = json
        .get_mut("providers")
        .and_then(|p| p.get_mut("strata"))
        .and_then(|s| s.get_mut("models"))
        .and_then(|m| m.as_object_mut())
        .context("opencode has no strata provider")?;

    // the first model is the one that is changed
    let Some(first) = models.keys().next().cloned() else {
        anyhow::bail!("opencode has no model to change");
    };
    let Some(model) = models.get_mut(&first) else {
        anyhow::bail!("opencode has no model to change");
    };
    if !model.is_object() {
        anyhow::bail!("opencode has no model to change");
    }
    let obj = model.as_object_mut().expect("an object");

    // the context the model allows
    let limit = obj
        .entry("limit")
        .or_insert_with(|| Value::Object(Default::default()));
    if limit.is_object() {
        limit["context"] = Value::from(ctx);
        // how long a reply may be: opencode sends this as max_tokens
        limit["output"] = Value::from(output);
    }

    // what the model can take: a picture only when the server has the
    // projector for it
    let caps = obj
        .entry("capabilities")
        .or_insert_with(|| Value::Object(Default::default()));
    if caps.is_object() {
        let caps = caps.as_object_mut().expect("an object");
        let mut input = vec![Value::from("text")];
        if image {
            input.push(Value::from("image"));
        }
        caps.insert("input".into(), Value::Array(input));
        caps.insert("output".into(), Value::Array(vec![Value::from("text")]));
    }

    // the name of the model follows the model that runs
    if !model_id.is_empty() && model_id != first {
        let moved = models.remove(&first).expect("the model");
        models.insert(model_id.to_string(), moved);
    }

    std::fs::write(&path, format!("{}\n", serde_json::to_string_pretty(&json)?))
        .with_context(|| format!("writing {}", path.display()))?;
    Ok(())
}
