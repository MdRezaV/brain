# Software rendering for the brain window

Date: 2026-12-31

## Intent and why

Brain draws its window through Vulkan/wgpu, so the window consumes VRAM on
whatever GPU the loader picks. On this machine the Intel ICD brain expects
is not installed, so it falls back to the session renderer — still GPU
rendering. The user wants the application itself to render on the CPU, so
the NVIDIA card (and any iGPU) carries no graphics at all and all of its
VRAM stays for the model server.

## Goals

- A `software` renderer that draws the window on the CPU, using zero VRAM
  for the application.
- Software as the default when a software Vulkan driver is installed.
- GPU options (`intel`, `nvidia`, `auto`) remain selectable.
- If the software driver is absent, fall back to `auto` instead of failing
  to open the window.

## Non-goals / anti-goals

- No framework rewrite (no winit/softbuffer, no egui, no GPUI replacement).
- No change to the compositor (KWin still uses a GPU; this removes only
  brain's own rendering).
- No change to CUDA, the server, or the model.
- Not an anti-goal to keep `intel`/`nvidia`/`auto`: they stay available.

## Approaches considered

1. **Software via the llvmpipe ICD (picked).** Pin `VK_DRIVER_FILES` and
   `VK_ICD_FILENAMES` to Mesa's software Vulkan driver
   (`/usr/share/vulkan/icd.d/lvp_icd.json`, `libvulkan_lvp.so`) before
   GPUI opens the window — the same mechanism `gpu::select` already uses
   for the GPU cards. Verified on this machine: `vulkaninfo` with only
   that ICD enumerates exactly one device, `llvmpipe (LLVM 23.1.5)`,
   with `VK_KHR_wayland_surface`. GPUI accepts CPU adapters (it only
   rejects software in a path brain does not use), and with only one
   adapter visible its adapter sort has nothing else to prefer.
2. **Force wgpu's fallback adapter via environment only.** Rejected:
   GPUI sorts CPU adapters last and exposes no force-fallback switch, so
   the ICD restriction is what actually guarantees software.
3. **Rewrite the UI without GPUI.** Rejected: a whole `app/` rewrite to
   remove VRAM the ICD approach already removes.

## Design (decided)

- `src/gpu.rs`: add `Renderer::Software` (aliases `software`, `cpu`,
  `llvmpipe`) and `SOFTWARE_ICD` (`/usr/share/vulkan/icd.d/lvp_icd.json`).
  `select` pins both Vulkan env vars to it exactly as for the GPU cards,
  and returns `Auto` when the file is missing.
- `src/main.rs`: log `brain: software (CPU) renderer` for the new variant.
- `src/config.rs`: `default_renderer()` returns `"software"` when
  `SOFTWARE_ICD` exists, else `"auto"`.
- `src/app/tune.rs` and `src/app/mod.rs` (`apply_recommended_reserves`):
  offer/select `software` first; the recommended renderer is `software`
  when the ICD is installed, else `intel` on dual-GPU machines, else `auto`.
- `src/main.rs` (`brain config --auto`): same recommended-renderer rule.
- `src/sys.rs` (doctor): the "Desktop renderer" check no longer expects
  Intel when `software` is selected; it reports software rendering.
- Docs: README renderer bullet and example, CHANGELOG entry.
- Tests: `from_text` mapping for the new aliases (and existing ones).

## Left to the builder

- Exact wording of doctor detail strings and the stderr line.
- Whether the GPU-memory doctor check treats `software` as shared-desktop
  (default call: leave that logic unchanged; only the Desktop-renderer
  expectation changes).

## Verification

- `cargo fmt --check`, `cargo clippy --all-targets`, `cargo test --locked`.
- Launch the installed binary, confirm the `software (CPU) renderer`
  line and that the window opens; confirm no GPU adapter other than
  llvmpipe is in play (the loader is pinned before GPUI opens).
