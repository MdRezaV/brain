# Software Rendering Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make brain's window render on the CPU (llvmpipe) by default, using zero VRAM, while keeping `intel`/`nvidia`/`auto` selectable.

**Architecture:** Pin the Vulkan loader to Mesa's software ICD (`lvp_icd.json`) before GPUI opens the window, reusing the existing `gpu::select` env-pinning mechanism. GPUI then sees only a CPU adapter. Defaults and UI/doctor logic switch to software when that ICD is installed.

**Tech Stack:** Rust, GPUI 0.3.0 / wgpu, Mesa llvmpipe Vulkan driver.

**Spec:** `docs/superpowers/specs/2026-12-31-software-rendering-design.md`

## Global Constraints

- `VK_DRIVER_FILES` and `VK_ICD_FILENAMES` must both be set before GPUI opens the window (loader reads the first, then the second).
- Software ICD path: `/usr/share/vulkan/icd.d/lvp_icd.json`; missing file falls back to `Auto` (never fail to open).
- Renderer strings: `software`/`cpu`/`llvmpipe` → Software; `nvidia`/`dgpu`/`rtx` → Nvidia; `intel`/`igpu` → Intel; anything else → Auto.
- Keep `cargo fmt --check`, `cargo clippy --all-targets`, `cargo test --locked` clean; install via `./install.sh` and restart the client per `AGENTS.md`.

## Review Focus

- llvmpipe absent on a machine: `select` must return `Auto` and the window still opens (covered by Task 1 test + live launch).
- `software` selected but GPUI still picks a GPU adapter: prevented by pinning both env vars before window open (Task 1).
- Doctor reporting "Expected the Intel iGPU" failure when software is selected: fixed in Task 3.
- Existing configs with `renderer = "intel"`/`"auto"`: unchanged behaviour (Task 1 tests pin existing aliases).
- Compositor (KWin) still GPU-accelerated: accepted non-goal; only brain's rendering changes.

---

### Task 1: Software renderer in `gpu::select`

**Files:**
- Modify: `src/gpu.rs`
- Test: `src/gpu.rs` (`#[cfg(test)]` module)

**Interfaces:**
- Produces: `pub enum Renderer::{Software, Nvidia, Intel, Auto}`, `pub const SOFTWARE_ICD: &str`, `Renderer::from_text(&str) -> Renderer`, `pub fn recommended(has_igpu: bool) -> &'static str`, `pub fn select(Renderer) -> Renderer`.

- [ ] **Step 1: Write the failing test** — `from_text` maps `software`/`cpu`/`llvmpipe` (any case) to `Renderer::Software`, keeps existing aliases, unknown words to `Auto`.

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --locked gpu::`
Expected: FAIL (no `Software` variant yet).

- [ ] **Step 3: Implement** `Renderer::Software`, `SOFTWARE_ICD`, the new aliases in `from_text`, `select` handling Software via the same env pinning (missing file → `Auto`), and `recommended(has_igpu)` returning `"software"` if `SOFTWARE_ICD` exists, else `"intel"` if `has_igpu`, else `"auto"`. Update the module doc comment to cover software.

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test --locked gpu::`
Expected: PASS.

- [ ] **Step 5: Commit** — `git add src/gpu.rs && git commit -m "Add software (llvmpipe) renderer"`

### Task 2: Default and startup wiring

**Files:**
- Modify: `src/config.rs` (`default_renderer`), `src/main.rs` (`gui` log + `config --auto`), `src/app/mod.rs` (`apply_recommended_reserves`)

**Interfaces:**
- Consumes: `gpu::recommended(bool)`, `Renderer::Software`.

- [ ] **Step 1: Implement** `default_renderer()` as `gpu::recommended(false)`; `gui` logs `brain: software (CPU) renderer` for `Renderer::Software`; `config --auto` and `apply_recommended_reserves` use `gpu::recommended(hw.has_igpu)`.

- [ ] **Step 2: Verify** — `cargo fmt --check && cargo clippy --all-targets && cargo test --locked`
Expected: clean.

- [ ] **Step 3: Commit** — `git commit -m "Default the window to software rendering"`

### Task 3: Tune UI and doctor

**Files:**
- Modify: `src/app/tune.rs` (renderer chips), `src/sys.rs` (Desktop-renderer check)

**Interfaces:**
- Consumes: `gpu::Renderer::from_text`.

- [ ] **Step 1: Implement** — chips list becomes `["software", "auto", "nvidia", "intel"]` with labels Software/Auto/NVIDIA/Intel. Doctor: when `from_text(&cfg.renderer) == Renderer::Software`, report Pass with detail `Software (llvmpipe) · window renders on CPU, no VRAM` instead of the glxinfo/Intel expectation.

- [ ] **Step 2: Verify** — `cargo fmt --check && cargo clippy --all-targets && cargo test --locked`
Expected: clean.

- [ ] **Step 3: Commit** — `git commit -m "Offer software renderer in Tune and doctor"`

### Task 4: Docs and live verification

**Files:**
- Modify: `README.md`, `CHANGELOG.md`

- [ ] **Step 1: Implement** — README example `renderer = "software"` and bullet listing `software`, `intel`, `nvidia`, `auto`; CHANGELOG entry under Unreleased.

- [ ] **Step 2: Verify live** — `./install.sh`, then launch per `AGENTS.md` restart steps; confirm stderr `brain: software (CPU) renderer`, window opens, and `pgrep -ax brain` shows the client. Kill/restart once more if needed.

- [ ] **Step 3: Commit** — `git commit -m "Document software rendering default"`
