# brain

[![license](https://img.shields.io/badge/license-MIT-E5A580.svg)](LICENSE)
[![rust](https://img.shields.io/badge/rust-2024%20edition-C98A00.svg)](https://www.rust-lang.org)
[![platform](https://img.shields.io/badge/platform-Linux%20%2C%20Wayland%20or%20X11-AD9590.svg)](https://www.kernel.org)

**brain** runs and monitors a local [RustingStrata](https://github.com/RustingStudio/RustingStrata)
server on Linux. Pick a context profile, start the model, and watch prompt processing
and generation speed in tokens per second. For chat, open the server at
`http://127.0.0.1:8080/` or connect OpenCode.

The bundled profiles were measured on a laptop with a 4 GB RTX 3050. By default,
Brain renders the window on Intel graphics and runs inference on NVIDIA via CUDA.

The screenshots show a local replay of server activity with sample GPU readings.

![Live prefill and decode rates on Profiles](docs/profiles.png)

[Install](#install) · [Window](#the-window) · [Live rates](#where-the-numbers-come-from) ·
[CLI](#commands) · [Configuration](#configuration) · [Profiles](#the-profiles) ·
[Hardware notes](docs/hardware.md)

## Install

Build with Rust 1.88 or later. The desktop app needs a Vulkan driver.
Install RustingStrata separately and put `rustingstrata` on your `PATH`.

```bash
git clone https://github.com/MdRezaV/brain.git
cd brain
./install.sh
```

The installer builds the release binary, copies it to `~/.local/bin/brain`, and installs
the menu entry and icon. It also adds a fish function if the functions directory exists. Run `brain` to open the app. Check
`~/.config/brain/config.toml` for the model directory and server address.

For the pixel font, install [Geist Pixel Square](https://github.com/vercel/geist-font)
in `~/.local/share/fonts/`. If your font manager groups all variants under one family,
see `assets/font/patch-geist-pixel.py`. The app falls back to the system font.

## The window

The sidebar opens **Profiles**, **Models**, **Requests**, **Logs** and **Doctor**.
The header shows server state and the start, stop and refresh controls. The footer
shows the profile, available context, live prefill and decode rates, free VRAM and PCIe generation.

### Selecting a profile

Click **Prefill** or **Decode** to rank profiles by tokens per second. Click
**Context** for the largest buffers or **Profile** to restore the saved order.
Sorting leaves the selected profile unchanged. Each column has its own heat
map, from coral for lower values through yellow to mint for higher values.
Missing measurements appear in gray. The desktop hides trailing `-P` and
`-D` suffixes, so rows with the same name can have different speeds. Use
the full names in the CLI and config file.

Click a row in **Profiles** to save the default for the next launch. The highlighted
row is the selection. A green square marks the running profile. If the server is
offline, choose **Start**. To change a running profile, choose **Switch profile**.
The app waits for the old server to exit before launching the new one.

Profile details show benchmark results, KV cache format, prefill chunk size,
reasoning effort, draft head, output limit and model. The same default applies
to `brain serve`. Starting the server also updates OpenCode's model and limits.

### The Models page

![GPU memory and model options](docs/models.png)

The GPU memory bar breaks down model, adapter, driver and other allocations.
Free VRAM excludes driver reservations and memory used by other processes.

Select a base model and enable the adapters you want. Use **−** and **+** to adjust
LoRA strength. **Model options** controls MTP and the vision projector. Changes take
effect on the next start. To apply changes to a running server, open **Profiles**
and choose **Restart** or **Switch profile**.

### Requests, logs and diagnostics

**Requests** lists the latest completed requests, newest first. The counts at the
top are session totals. The rate columns show tokens per second for each request.

![Request history](docs/requests.png)

**Logs** keeps up to 1,000 lines. Search by text or filter by severity. **Follow**
scrolls to new entries. **Clear view** hides existing entries and leaves the
server log on disk.

![Server log](docs/logs.png)

**Doctor** checks the GPU, PCIe link, CUDA tools, model files, server and OpenCode
settings. Use **Run again** to refresh the checks or run `brain doctor` in a terminal.

![System checks](docs/doctor.png)

## Where the numbers come from

The two graphs on **Profiles** cover the last 60 seconds. Each has its own scale.
The app samples `GET /api/stats` and the configured `log_file` once per second.

- **Live prefill** (blue) uses RustingStrata's progress lines, such as
  `[20:28:37] prefill: 174.8 tok/s, 6144 tok`. The rate updates when a chunk
  report arrives. A short or cached prompt can finish before the first report.
- **Live decode** (peach) measures the change in `live_tokens` over elapsed time.
  The server's decode log can supply the first reading.
- A dash means no current reading. Idle, disconnected and completed requests
  do not contribute a live rate. Log reports expire after 15 seconds.
- **Recent prefill** divides uncached input tokens by prefill time. **Recent decode**
  divides generated tokens by decode time for replies of at least 128 tokens.
  If none qualify, it tries 32 tokens, then all replies. Both use completed
  requests with valid timings.

`brain status` reports the latest active log rate separately from the last
completed request. GPU and system probes run on a separate thread.

## Commands

| Command | Action |
|---|---|
| `brain` | Open Profiles |
| `brain gui --page logs` | Open a specific page |
| `brain serve` | Start the default profile |
| `brain serve --context 32K` | Choose a context size |
| `brain serve --dry-run` | Preview the launch settings |
| `brain stop` | Stop the server |
| `brain status` | Show GPU memory, current activity and last request |
| `brain doctor` | Run the same checks as the Doctor page |
| `brain profiles` | List profiles and benchmarks |
| `brain models` | List models, adapters and draft heads |
| `brain sync` | Update OpenCode settings for the running model |

### Server options

`brain serve` starts a detached process. Closing the window or terminal leaves
the server running. `brain stop` allows 15 seconds for shutdown before sending
`SIGKILL`. Calibration and benchmark processes are excluded.

`--context` accepts a profile name, a token count, or a size such as `32K`.
Use `--dry-run` to check which settings will apply before switching profiles.

| Option | Effect |
|---|---|
| `--context <n>` | Select a profile by name or context size |
| `--effort <e>` | Default reasoning effort for requests that omit it |
| `--kv <format>` | Set the KV cache format, e.g. `q4` or `q2` |
| `--chunk <n>` | Set prefill chunk size in tokens. Use `0` for one token at a time. |
| `--model <file>` | Select a base model by name or GGUF path |
| `--lora <file>` | Add an adapter by name or path. Repeat to combine adapters. |
| `--no-lora` | Start without the configured adapters |
| `--lora-scale <f>` | Set adapter strength from 0 to 2. Default is 1. |
| `--mtp` / `--no-mtp` | Enable or disable multi-token prediction |
| `--mtp-drafts <n>` | Set the number of draft tokens per step |
| `--vision` / `--no-vision` | Enable or disable image input |
| `--save` | Write profile overrides to the chosen profile |
| `--dry-run` | Print launch settings and exit |

```bash
brain serve --context Q4-32K --chunk 256 --no-mtp --dry-run
brain serve --context Q4-32K --chunk 256 --no-mtp --save
brain status
```

## Configuration

Brain creates `~/.config/brain/config.toml` on first run. This example includes
one profile. Adjust the paths for your account and model directory.

```toml
models_dir = "/mnt/ext/Models/Qwen4-35B-A3B/base"
lora_dir = "/mnt/ext/Models/Qwen4-35B-A3B/LoRA"
model = "/mnt/ext/Models/Qwen4-35B-A3B/base/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf"
addr = "127.0.0.1:8080"
state_dir = "/home/ed/.local/state/rustingstrata"
log_file = "/home/ed/.local/state/rustingstrata/serve.log"
serve_profile = "Q4-64K"
vision = true
mtp = true
mtp_drafts = 1
lora = []
lora_off = []
lora_scale = 1.0
renderer = "software"

[[profiles]]
name = "Q4-64K"
ctx = 65536
kv = "q4"
chunk = 512
effort = "high"
mtp = true
prefill_tok_s = 465.8
decode_tok_s = 45.2
quality_pct = 100.0
works = true
note = ""
```

- `renderer` selects how the window is drawn. Choose `software` (CPU/llvmpipe, no VRAM — the default), `intel`, `nvidia` or `auto` to follow the session.
- `serve_profile` sets the default for the window and CLI.
- `log_file` must point to the running server's log for live prefill readings.
- `effort` supplies the server default. A request can override it.
- Both the global and profile `mtp` settings must be enabled to use a draft head.
- `lora` lists selected adapters. `lora_off` records disabled adapters.
- A profile can override the default `model` and `lora`. Use `lora = []` to disable adapters
  for a single profile. Set `works = false` to prevent launching an unsupported profile.

```toml
[[profiles]]
name = "Q4-32K-cyber"
ctx = 32768
kv = "q4"
chunk = 512
effort = "high"
mtp = true
model = "/mnt/ext/Models/Qwen4-35B-A3B/base/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf"
lora = ["/mnt/ext/Models/Qwen4-35B-A3B/LoRA/Qwen4-35B-A3B-Cyber-LoRA.gguf"]
prefill_tok_s = 395.3
decode_tok_s = 38.6
note = "Cyber LoRA"
```

### Models and adapters

Place the GGUF model and its matching draft head and vision projector in `models_dir`.
Store LoRA adapters in `lora_dir`. Run `brain models` to check discovery.

```
/mnt/ext/Models/Qwen4-35B-A3B/
├── base/
│   ├── Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf           33.5 GiB  the language model
│   ├── mtp-Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf       1.2 GiB   the MTP draft head
│   └── mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf      0.8 GiB   the vision projector
└── LoRA/
```

Brain groups numbered shards into one model and passes the first shard to RustingStrata.
For example, `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` uses the alias
`Qwen4-35B-A3B-Q4_K_M` in the server and OpenCode. Doctor checks both names for calibration.

The `mtp-*.gguf` file provides draft tokens during generation. The `mmproj-*.gguf` file
encodes images. Brain runs the projector on the CPU with `STRATA_VISION_CPU=1`.
Check `brain serve --dry-run` to see which files it found.

### OpenCode

On startup or `brain sync`, Brain updates the Strata model in
`~/.config/opencode/opencode.json`. It sets the model ID, context, output limit and
supported input types. Image input requires a matching projector and vision enabled.

The output limit includes reasoning and tool arguments. A request that ends with
`length` may have hit this limit. Brain defaults to a quarter of the context,
clamped to 8,192–32,768 tokens. Set `opencode_output` at the top level to override
the default. A profile's `output` setting takes priority.

| context | output | | context | output |
|---|---|---|---|---|
| 16K | 8192 | | 96K | 24576 |
| 32K | 8192 | | 128K | 32768 |
| 48K | 12288 | | 160K | 32768 |
| 64K | 16384 | | | |

## The profiles

`Q4-64K` is the default for new installs. Each K is 1,024 tokens.
`-0` disables the draft head. A final `-D` favors decode for long replies.
A final `-P` indicates a larger prefill chunk
for processing long inputs. For example, `Q4-32K-P` processed the test prompt
at 819 tokens/s and decoded at 42 tokens/s. `Q4-32K` processed it at 468
tokens/s and decoded at 49 tokens/s. Pick the latter for longer replies.

The [calibration notes](docs/profile-bench.md) and [measurements](docs/profile-bench.csv)
cover a 2,048-token prompt and 64 generated tokens on an RTX 3050 Laptop GPU.
Context is the allocated capacity. Generation speeds depend on draft acceptance
and prompt depth. Quality compares [16K perplexity against Q8](docs/hardware.md).
Existing configs retain their saved overrides.

| profile | context | KV | chunk | draft head | prefill | decode | quality |
|---|---|---|---|---|---|---|---|
| `Q2-16K` | 16384 | q2 | 512 | on | 462.1 tok/s | 50.8 tok/s | 97.4% |
| `Q2-16K-D` | 16384 | q2 | 128 | on | 187.3 tok/s | 53.8 tok/s | 97.4% |
| `Q2-16K-P` | 16384 | q2 | 2048 | on | 809.1 tok/s | 44.9 tok/s | 97.4% |
| `Q2-16K-0` | 16384 | q2 | 512 | off | 450.4 tok/s | 39.4 tok/s | 97.4% |
| `Q2-16K-0-P` | 16384 | q2 | 2048 | off | 824.6 tok/s | 35.3 tok/s | 97.4% |
| `Q2-32K` | 32768 | q2 | 512 | on | 457.4 tok/s | 50.4 tok/s | 97.4% |
| `Q2-32K-P` | 32768 | q2 | 2048 | on | 809.2 tok/s | 44.0 tok/s | 97.4% |
| `Q2-32K-0` | 32768 | q2 | 512 | off | 464.0 tok/s | 38.5 tok/s | 97.4% |
| `Q2-32K-0-P` | 32768 | q2 | 2048 | off | 803.7 tok/s | 34.2 tok/s | 97.4% |
| `Q2-48K` | 49152 | q2 | 512 | on | 460.3 tok/s | 48.3 tok/s | 97.4% |
| `Q2-48K-P` | 49152 | q2 | 1536 | on | 646.6 tok/s | 44.0 tok/s | 97.4% |
| `Q2-48K-0` | 49152 | q2 | 512 | off | 464.4 tok/s | 37.6 tok/s | 97.4% |
| `Q2-48K-0-P` | 49152 | q2 | 2048 | off | 823.3 tok/s | 33.1 tok/s | 97.4% |
| `Q2-64K` | 65536 | q2 | 512 | on | 461.3 tok/s | 47.8 tok/s | 97.4% |
| `Q2-64K-P` | 65536 | q2 | 1536 | on | 649.5 tok/s | 42.7 tok/s | 97.4% |
| `Q2-64K-0` | 65536 | q2 | 512 | off | 464.9 tok/s | 37.0 tok/s | 97.4% |
| `Q2-64K-0-P` | 65536 | q2 | 2048 | off | 823.1 tok/s | 32.3 tok/s | 97.4% |
| `Q2-96K` | 98304 | q2 | 512 | on | 450.7 tok/s | 43.3 tok/s | 97.4% |
| `Q2-96K-P` | 98304 | q2 | 1024 | on | 634.0 tok/s | 41.9 tok/s | 97.4% |
| `Q2-96K-0` | 98304 | q2 | 512 | off | 452.3 tok/s | 34.5 tok/s | 97.4% |
| `Q2-96K-0-P` | 98304 | q2 | 1536 | off | 658.3 tok/s | 31.7 tok/s | 97.4% |
| `Q2-112K` | 114688 | q2 | 512 | on | 463.0 tok/s | 44.1 tok/s | 97.4% |
| `Q2-128K` | 131072 | q2 | 256 | on | 294.7 tok/s | 41.6 tok/s | 97.4% |
| `Q2-128K-P` | 131072 | q2 | 384 | on | 355.1 tok/s | 42.5 tok/s | 97.4% |
| `Q2-128K-0` | 131072 | q2 | 512 | off | 465.7 tok/s | 34.1 tok/s | 97.4% |
| `Q2-128K-0-P` | 131072 | q2 | 1024 | off | 638.4 tok/s | 30.9 tok/s | 97.4% |
| `Q2-136K` | 139264 | q2 | 192 | on | 232.2 tok/s | 40.3 tok/s | 97.4% |
| `Q2-144K` | 147456 | q2 | 64 | on | 105.7 tok/s | 41.3 tok/s | 97.4% |
| `Q2-160K-0` | 163840 | q2 | 384 | off | 358.7 tok/s | 31.7 tok/s | 97.4% |
| `Q2-176K-0` | 180224 | q2 | 128 | off | 176.4 tok/s | 31.6 tok/s | 97.4% |
| `Q2-180K-0` | 184320 | q2 | 64 | off | 108.3 tok/s | 31.7 tok/s | 97.4% |
| `Q4-16K` | 16384 | q4 | 512 | on | 469.9 tok/s | 50.1 tok/s | 100.0% |
| `Q4-16K-D` | 16384 | q4 | 128 | on | 189.5 tok/s | 53.4 tok/s | 100.0% |
| `Q4-16K-P` | 16384 | q4 | 2048 | on | 814.3 tok/s | 44.9 tok/s | 100.0% |
| `Q4-16K-0` | 16384 | q4 | 512 | off | 476.8 tok/s | 39.5 tok/s | 100.0% |
| `Q4-16K-0-P` | 16384 | q4 | 2048 | off | 838.7 tok/s | 35.7 tok/s | 100.0% |
| `Q4-32K` | 32768 | q4 | 512 | on | 467.7 tok/s | 49.3 tok/s | 100.0% |
| `Q4-32K-P` | 32768 | q4 | 2048 | on | 819.3 tok/s | 42.2 tok/s | 100.0% |
| `Q4-32K-0` | 32768 | q4 | 512 | off | 472.9 tok/s | 38.3 tok/s | 100.0% |
| `Q4-32K-0-P` | 32768 | q4 | 2048 | off | 831.9 tok/s | 33.6 tok/s | 100.0% |
| `Q4-48K` | 49152 | q4 | 512 | on | 471.0 tok/s | 46.4 tok/s | 100.0% |
| `Q4-48K-P` | 49152 | q4 | 1536 | on | 664.5 tok/s | 43.1 tok/s | 100.0% |
| `Q4-48K-0` | 49152 | q4 | 512 | off | 472.9 tok/s | 37.3 tok/s | 100.0% |
| `Q4-48K-0-P` | 49152 | q4 | 2048 | off | 832.6 tok/s | 32.5 tok/s | 100.0% |
| `Q4-64K` | 65536 | q4 | 512 | on | 465.8 tok/s | 45.2 tok/s | 100.0% |
| `Q4-64K-D` | 65536 | q4 | 128 | on | 184.2 tok/s | 46.9 tok/s | 100.0% |
| `Q4-64K-P` | 65536 | q4 | 1024 | on | 645.0 tok/s | 43.9 tok/s | 100.0% |
| `Q4-64K-0` | 65536 | q4 | 512 | off | 471.6 tok/s | 36.5 tok/s | 100.0% |
| `Q4-64K-0-P` | 65536 | q4 | 1536 | off | 671.7 tok/s | 32.9 tok/s | 100.0% |
| `Q4-80K` | 81920 | q4 | 512 | on | 468.9 tok/s | 43.2 tok/s | 100.0% |
| `Q4-96K` | 98304 | q4 | 256 | on | 302.8 tok/s | 42.7 tok/s | 100.0% |
| `Q4-96K-0` | 98304 | q4 | 512 | off | 468.4 tok/s | 33.9 tok/s | 100.0% |
| `Q4-96K-0-P` | 98304 | q4 | 768 | off | 544.5 tok/s | 32.3 tok/s | 100.0% |
| `Q4-100K` | 102400 | q4 | 128 | on | 179.5 tok/s | 42.3 tok/s | 100.0% |
| `Q4-104K` | 106496 | q4 | 64 | on | 106.5 tok/s | 42.0 tok/s | 100.0% |
| `Q4-112K-0` | 114688 | q4 | 512 | off | 472.1 tok/s | 31.7 tok/s | 100.0% |
| `Q4-120K-0` | 122880 | q4 | 256 | off | 303.7 tok/s | 32.0 tok/s | 100.0% |
| `Q4-128K-0` | 131072 | q4 | 128 | off | 177.4 tok/s | 30.5 tok/s | 100.0% |
| `Q4-128K-0-P` | 131072 | q4 | 160 | off | 206.6 tok/s | 30.0 tok/s | 100.0% |
| `Q4-132K-0` | 135168 | q4 | 64 | off | 109.0 tok/s | 31.6 tok/s | 100.0% |

## Build

Run these commands from the repository root to test and launch the development build.

```bash
cargo test --locked
cargo run --locked
```

Use `cargo build --release` for a standalone binary at `target/release/brain`.
The installer also accepts `./install.sh --no-build` and `./install.sh --uninstall`.

## Window dimensions

The window opens at 940 × 620 pixels and resizes down to 720 × 480. GPUI Kit
provides the window, buttons and inputs. The pixel icons, switches and rate graphs
use GPUI drawing primitives.

## Source layout

| File | Responsibility |
|---|---|
| `src/main.rs` | Commands and window initialization |
| `src/app/mod.rs` | Navigation, actions and shared state |
| `src/app/widgets.rs`, `src/theme.rs` | Controls, charts, colours and type |
| `src/app/poller.rs`, `src/app/live.rs` | Background workers, live rates and history |
| `src/app/{profiles,models,requests,logs,doctor}.rs` | Page views |
| `src/config.rs`, `src/models.rs` | Profiles and file discovery |
| `src/stats.rs`, `src/sys.rs` | API stats, request timings and system checks |
| `src/server.rs`, `src/server/log.rs` | Process management and incremental log reading |
| `src/opencode.rs` | OpenCode configuration sync |
