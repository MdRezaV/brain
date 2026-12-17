# brain

[![license](https://img.shields.io/badge/license-MIT-E5A580.svg)](LICENSE)
[![rust](https://img.shields.io/badge/rust-2024%20edition-C98A00.svg)](https://www.rust-lang.org)
[![platform](https://img.shields.io/badge/platform-Linux%20%2C%20Wayland%20or%20X11-AD9590.svg)](https://www.kernel.org)

A desktop monitor and switch for the local [RustingStrata](https://github.com/) LLM server
that runs on this laptop's NVIDIA RTX 3050 (CUDA), while the desktop renders on the Intel
Iris Xe iGPU.

It does two things: **it watches** the model and the machine, and **it starts and stops**
the server. There is no chat in it - RustingStrata has its own web page for that (it is at
`http://127.0.0.1:8080/` when the server runs), and opencode talks to the same server.

The window is built with [GPUI](https://gpui.rs) and the
[GPUI Kit](https://gpui-kit.com) components, and it renders with Vulkan, so it is the same
on every machine that has a Vulkan driver.

![the profiles page](docs/profiles.png)

<p align="center">
  <img src="docs/models.png" alt="the models page" width="49%">
  <img src="docs/logs.png" alt="the logs page" width="49%">
</p>

The window is small on purpose: a rail of icons on the left, the page itself in the
middle, and a line at the bottom with the numbers that are live right now.

- the **rail** has the five pages, and a light at the bottom that says whether the server is up
- the **top bar** has the name of the page, what it is for, and the button that starts or stops the server
- the **pages** are the Profiles, the Models, the Requests, the Logs and the Doctor
- the **bottom line** has the live numbers: the state, the profile, the context, the speed, what is left of the card for the model, the link to it, the address

## Install

Linux only, and the machine needs a Vulkan driver for the card the window draws itself on.

```bash
git clone https://github.com/MdRezaV/brain.git
cd brain
./install.sh
```

That builds the release, puts the binary in `~/.local/bin/brain`, installs the icon and
the entry in the menu, and writes a fish function. `brain` then opens the window.

To build it by hand, or to work on it, the only thing needed is Rust 1.88 or newer:

```bash
cargo build --release
```

The window is set in [Geist Pixel](https://github.com/vercel/geist-font), which is not
installed by the app - the Square variant from the release page goes into
`~/.local/share/fonts/`, and `assets/font/patch-geist-pixel.py` gives it the family name
the window asks for. Without the font the window still opens, in the face of the system.

## The commands

| command | what it does |
|---|---|
| `brain` | opens the window |
| `brain gui --page logs` | opens the window on that page |
| `brain serve` | starts the server on the remembered profile |
| `brain serve --context 32K` | starts it with another context |
| `brain stop` | stops the server |
| `brain status` | what the server is doing right now |
| `brain profiles` | the context profiles and their measured speeds |
| `brain models` | the models, the adapters and the draft head |
| `brain sync` | writes the running context into the opencode config |

## Contents

- [The two cards](#the-two-cards) - the Intel card draws the desktop, the NVIDIA card
  draws the model and this window
- [The profiles](#the-profiles) - the context sizes, and how fast each one runs
- [The models, the adapters and the draft head](#the-models-the-adapters-and-the-draft-head)
- [Build](#build) - how it is built and put in place
- [The window](#the-window) - every part of it, and what it does
- [The profile it remembers](#the-profile-it-remembers) - the one profile that counts
- [The pages](#the-pages) - the five pages, one by one
- [Where the numbers come from](#where-the-numbers-come-from)
- [Configuration](#configuration) - the file, and what is in it
- [The profiles](#the-profiles-1) - the table of the profiles, and opencode
- [Two things that will bite you](#two-things-that-will-bite-you)
- [Outside the window](#outside-the-window) - the terminal commands
- [The window and its size](#the-window-and-its-size)
- [The look of the window](#the-look-of-the-window) - the pixels, the corners, the colours
- [How it is put together](#how-it-is-put-together) - the files and what is in them

## The two cards

This laptop has two of them: an Intel Iris Xe iGPU and an NVIDIA RTX 3050. The desktop is
drawn by the Intel one, and the model is computed by the NVIDIA one. The card is not shared:
nothing is drawn on the NVIDIA one, so every MiB of it is the model's.

| what | who | how |
|---|---|---|
| the desktop | Intel Iris Xe | KWin is told to use `/dev/dri/card1` |
| every other app | Intel Iris Xe | the session pins the Vulkan loader and glvnd to Mesa |
| **this window** | **Intel Iris Xe** | it asks the loader for the Intel ICD |
| the model | NVIDIA RTX 3050 | CUDA, over `/dev/nvidiactl` |

The NVIDIA card has no DRM device at all: `nvidia-drm` is not loaded, so there is no
`/dev/dri/card0` and no `/dev/dri/renderD129`. The card cannot drive a display and nothing can
draw on it - the model reaches it over CUDA, which does not need `nvidia-drm`.

The session-wide pin is in `/etc/environment` and `~/.config/environment.d/50-kwin-igpu.conf`:

```
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/intel_icd.json
__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
__GLX_VENDOR_LIBRARY_NAME=mesa
KWIN_DRM_DEVICES=/dev/dri/card1
KWIN_RENDER_NODES=/dev/dri/renderD128
```

**Both** Vulkan variables have to be set to move the loader. `VK_DRIVER_FILES` is read first
and `VK_ICD_FILENAMES` second, so a wrapper that only sets `VK_ICD_FILENAMES` leaves the
window on the Intel card and says nothing about it. That is the trap the old
`rustingstrata-nvidia` wrapper fell into.

This window sets both of them for itself before the window is opened - the loader reads the
environment when it loads the driver, and that happens when GPUI opens the window. The
choice is the `renderer` line in the config, and `brain` says which card it took when it
starts:

```
$ brain
brain: the window is drawn by the Intel iGPU
```

To check it for yourself, ask the loader:

```
$ VK_LOADER_DEBUG=info brain 2>&1 | grep 'NVIDIA GeForce\|Intel(R) Iris'
```

### The card must not go to sleep

An idle NVIDIA card drops its PCIe link to gen 1, and the driver does not always train it
back up when the card wakes. A card that is *working* on gen 1 is a card that is three
times slower than it should be, and the doctor fails it ("PCIe link").

Two things keep it awake, and both of them are on:

```
$ systemctl is-enabled nvidia-persistenced.service nvidia-rtpm.service
enabled
enabled
```

- `nvidia-persistenced` keeps the driver loaded, so the card does not go to sleep in the
  first place.
- `nvidia-rtpm.service` (this machine, `/etc/systemd/system/nvidia-rtpm.service`) sets
  `power/control=on` on the NVIDIA PCI device, which stops the kernel from putting it into
  runtime suspend. A card that comes back from a suspend sits on gen 1 until it is reset.

If the link is down anyway, the card resets itself:

```
sudo nvidia-smi -r
```

```
 brain                     open the window
 brain gui --page logs     open the window on that page
 brain serve               start the server (the remembered profile by default)
 brain serve --context 32K start it with another context
 brain stop                stop the server
 brain status              what the server is doing right now
 brain profiles            the context profiles and their measured speeds
 brain models              the models, the adapters and the draft head
 brain sync                write the running context and output limit into the opencode config
```

`brain serve` starts the server in the background (it survives the shell), prints the
address and the profile it used, and leaves the model to load in about a minute.

`brain stop` asks the server to go, waits for it to finish the request in flight and
free the card, and kills it if it takes too long. Only the servers are stopped: a
calibration or a benchmark of `rustingstrata` that is running is left alone. The
server is a child of the window that started it, and it is waited for, so nothing is
left behind as a corpse when it goes.

The context is written the way you would say it: `16K`, `32K`, `48K`, `64K`. The plain
numbers work too (`--context 49152`), and a number that no profile has takes the closest
profile with that context. `131K` is understood as well: it is close enough to the 128K
profile that it would land on it - there is no 128K profile here, so it takes the closest
one that fits.

| flag | what it does |
|---|---|
| `--context <n>` | the context length |
| `--effort <e>` | the reasoning effort: none, off, minimal, low, medium, high, xhigh, max |
| `--kv <f>` | the KV cache format: f16, q8, q4, q2 |
| `--chunk <n>` | the prefill chunk in tokens |
| `--model <m>` | the model to run: a name or a path to a `.gguf` file |
| `--lora <a>` | load an adapter (a name or a path); may be given twice |
| `--no-lora` | load no adapter at all |
| `--lora-scale <f>` | how strong the adapters are (1 is the full strength) |
| `--mtp` | use the MTP draft head |
| `--no-mtp` | leave out the MTP draft head (frees about 135 MB of VRAM) |
| `--mtp-drafts <n>` | how many tokens the draft head writes ahead |
| `--vision` / `--no-vision` | load the vision projector, so the server can read a picture (it stays in the RAM, it costs no VRAM) |
| `--save` | make this profile the one `brain serve` uses from now on |
| `--dry-run` | print what would be started and stop |

## The profiles

The card is the limit. The model takes about 2.9 GB of VRAM and the KV cache of a
long context takes the rest, so every context length is a different trade: how many
tokens the model sees, how fast it answers, and how good the answer is.

The table is measured on this machine, not guessed. Every profile carries the context,
the KV format, the prefill chunk and whether the draft head is on, and the measured
prefill speed, decode speed and quality.

```
Q4-64K-38tps-100.0%
│   │    │ └── the measured quality against the best format that runs here
│   │    └────── the measured decode speed, tokens per second
│   └─────────── the context length (65536 tokens = 64K)
└─────────────── the KV format
```

The plain name is the profile **with** the draft head; a name that ends in `-0` is the
same profile **without** it. The draft head makes the answers come out about 25% faster
and it takes about 135 MB of VRAM, which is the difference between 128K and 160K of
context on this card.

| profile | context | KV | chunk | draft head | prefill | decode | quality |
|---|---|---|---|---|---|---|---|
| `Q2-16K` | 16384 | q2 | 512 | on | 383 tok/s | 38.2 tok/s | 97.4% |
| `Q2-16K-0` | 16384 | q2 | 512 | off | 386 tok/s | 30.3 tok/s | 97.4% |
| `Q2-32K` | 32768 | q2 | 512 | on | 383 tok/s | 38.3 tok/s | 97.4% |
| `Q2-32K-0` | 32768 | q2 | 512 | off | 386 tok/s | 30.2 tok/s | 97.4% |
| `Q2-48K` | 49152 | q2 | 512 | on | 380 tok/s | 38.2 tok/s | 97.4% |
| `Q2-48K-0` | 49152 | q2 | 512 | off | 386 tok/s | 30.0 tok/s | 97.4% |
| `Q2-64K` | 65536 | q2 | 512 | on | 380 tok/s | 37.6 tok/s | 97.4% |
| `Q2-64K-0` | 65536 | q2 | 512 | off | 385 tok/s | 30.0 tok/s | 97.4% |
| `Q2-96K` | 98304 | q2 | 512 | on | 380 tok/s | 37.4 tok/s | 97.4% |
| `Q2-96K-0` | 98304 | q2 | 512 | off | 386 tok/s | 29.5 tok/s | 97.4% |
| `Q2-128K` | 131072 | q2 | 256 | on | 246 tok/s | 37.2 tok/s | 97.4% |
| `Q2-128K-0` | 131072 | q2 | 512 | off | 382 tok/s | 29.2 tok/s | 97.4% |
| `Q2-160K-0` | 163840 | q2 | 512 | off | 384 tok/s | 29.1 tok/s | 97.4% |
| `Q4-16K` | 16384 | q4 | 512 | on | 397 tok/s | 39.1 tok/s | 100.0% |
| `Q4-16K-0` | 16384 | q4 | 512 | off | 400 tok/s | 30.9 tok/s | 100.0% |
| `Q4-32K` | 32768 | q4 | 512 | on | 395 tok/s | 38.6 tok/s | 100.0% |
| `Q4-32K-0` | 32768 | q4 | 512 | off | 401 tok/s | 30.5 tok/s | 100.0% |
| `Q4-48K` | 49152 | q4 | 512 | on | 395 tok/s | 37.9 tok/s | 100.0% |
| `Q4-48K-0` | 49152 | q4 | 512 | off | 398 tok/s | 30.2 tok/s | 100.0% |
| `Q4-64K` | 65536 | q4 | 512 | on | 393 tok/s | 37.5 tok/s | 100.0% |
| `Q4-64K-0` | 65536 | q4 | 512 | off | 398 tok/s | 30.2 tok/s | 100.0% |
| `Q4-96K` | 98304 | q4 | 256 | on | 259 tok/s | 37.5 tok/s | 100.0% |
| `Q4-96K-0` | 98304 | q4 | 512 | off | 397 tok/s | 29.1 tok/s | 100.0% |
| `Q4-128K-0` | 131072 | q4 | 256 | off | 259 tok/s | 29.1 tok/s | 100.0% |

The default is `Q4-64K`: the 4-bit cache is as quick as the 2-bit one here and it keeps
the whole quality. The 2-bit cache is the one that buys the long contexts, up to 160K.

**Only the formats that run on this card are in the table.** The TurboQuant formats and
the 3-bit mix do not compile their CUDA kernels here, so they are left out instead of
being listed as profiles that do not work. `works = false` still exists in the config for
a profile you add yourself that the card cannot run.

## The models, the adapters and the draft head

Three things are chosen now, not one:

| what | where it comes from | how it is chosen |
|---|---|---|
| the base model | the `.gguf` files in `models_dir` | the **Models** page, or `--model` |
| the LoRA adapters | the `.gguf` files in `lora_dir` | the **Models** page, or `--lora` |
| the MTP draft head | the `mtp-*.gguf` next to the model | the **Models** page, or `--mtp` / `--no-mtp` |

The folders are found on the machine, not written down:

```toml
models_dir = "/mnt/ext/Models/Qwen4-35B-A3B/base"    # the base models
lora_dir   = "/mnt/ext/Models/Qwen4-35B-A3B/LoRA"   # the adapters
model      = "/mnt/ext/Models/Qwen4-35B-A3B/base/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf"
```

### The base models

The model on this machine is one file:

```
Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf    33.5 GiB
```

A model can also be split over several files:

```
Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf    10.4 MiB   the first shard
Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf    26.1 GiB
Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf     4.6 GiB
```

A split model is put together as one model, and the server is given the **first
shard**: it finds the other two itself. The name of the model is the name of the whole
model (`Qwen4-35B-A3B-Q4_K_M`), not the name of the shard, and that is the name the server
answers to (`--alias`) and the name in the opencode config.

The calibration file is named after the file the server was given, so for a split model it
ends in `-00001-of-00003`: `~/.cache/rusting_strata/strata-Qwen4-35B-A3B-Q4_K_M-00001-of-00003.json`.
The doctor looks for both names.

The files that are not models are told apart: `mtp-*.gguf` is the draft head and
`mmproj-*.gguf` is the vision projector. They are found for the model that runs - the head
that carries the family of the model (`mtp-Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf` for
`Qwen4-35B-A3B-Uncensored-Q4_K_M`) is the one that belongs to it.

Before a model is used it is worth a look. `gguf-peek` (in `~/.local/bin`) reads only the
head of a `.gguf` file - the metadata and the table of tensors, which is a few megabytes
at the front of the file - and prints how the model is quantised:

```
$ gguf-peek https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf
 QUANTISATION MIX
   Q4_K         283 tensors  15234.19 MiB   44.4%
   Q5_0           1 tensors  13428.04 MiB   39.1%
   Q6_K          61 tensors   4894.80 MiB   14.3%
   BF16         213 tensors    685.56 MiB    2.0%
   F32          324 tensors     86.74 MiB    0.3%

 THE TENSORS THAT SETTLE THE VRAM BILL
   per_layer_token_embd.weight                    Q5_0       13428.0 MiB
   output.weight                                  Q6_K         397.9 MiB
   token_embd.weight                              Q4_K         272.8 MiB
```

It works on a URL (it asks only for the first 16 MB), on a file that is still downloading
and on a file that is finished. It never loads the model and never touches the card.

### The adapters

Every adapter in `lora_dir` is loaded when the server starts. An adapter that is put in
the folder later is loaded from then on as well - the app looks for new files every
second and a half. The ones that were turned off on purpose stay out.

The server is given them like this:

```
--lora /mnt/ext/Models/Qwen4-35B-A3B/LoRA/Qwen4-35B-A3B-Cyber-LoRA.gguf:1
```

The strength after the colon is the scale of the adapter. `+` and `-` in the **Models** page
change it (0 to 2), and `--lora-scale` sets it from the command line.

### The draft head

The MTP head is the part that writes the next tokens ahead of time. It is about 135 MB of
VRAM and it makes the answers come out faster.

The switch in the **Models** page is the master: it turns the head off for every profile.
A profile can also say no on its own, and then the head stays out whatever the master
says. The server is told `--mtp 0` when the head is off, because it finds the head next
to the model on its own and would load it anyway.

### The Models page

![the models](docs/models.png)

The page is in three parts: the **base models** that are on disk, the **adapters** that can
be loaded on top of them, and the **draft head and the projector**.

| what | how it is chosen |
|---|---|
| the base model | click the card of the model you want - it is remembered |
| the LoRA adapters | the switch on the right of each adapter loads it, or leaves it out |
| the draft head | the switch under "Draft head and projector" |
| the vision projector | the switch under "Draft head and projector" |
| how strong the adapters are | the `-` and `+` next to the strength |

The model lives in the server, so a new model needs a new server: the page says so, and the
**Run this profile** button on the Profiles page restarts the server on the model that was
chosen.

### It does not always fit

The card is 4 GB, but not all of it is there for the model: the driver holds a piece of
it for itself, and that memory is taken out of the pool before CUDA gets it. On this
machine that is 306 MiB, so the card has **3.7 GiB** for the model - and the server says the
same thing about itself:

```
GPU memory: 2574 MB for weights and state (KV 60 MB for 16384 tokens, prefill 226 MB)
```

The bottom line of the window shows what is **free for the model**, and the doctor has a
check ("reserved memory") for the piece the driver holds.

That piece is not a framebuffer for a display. The card has no display attached to it, and the
306 MiB are still there with the whole graphics stack taken away. The measurement was made with
`nvidia` alone - `nvidia-drm` and `nvidia-modeset` unloaded, nothing running on the card - and
CUDA says the same thing: it sees 3790 MiB of the 4096 MiB, which is exactly the card minus
the 306 MiB:

```
$ nvidia-smi -q -d MEMORY | grep -A3 'FB Memory Usage'
    FB Memory Usage
        Total                                          : 4096 MiB
        Reserved                                       : 306 MiB
        Used                                           : 1 MiB
        Free                                           : 3790 MiB
```

Nothing about the graphics moves it. It was measured with `nvidia-drm.modeset=0`, with
`nvidia-drm.fbdev=0`, with both, with the GSP firmware off (`NVreg_EnableGpuFirmware=0`), with
Resizable BAR on, with the driver's own buffers relocated from the card to the RAM
(`NVreg_RegistryDwords` with `RMInstLoc` and its followers, field by field), and with the
memory accounting forced to another mode. All of them leave it at 306 MiB.

**Where the 306 MiB are.** NVIDIA ships the memory manager as source, so this is not a guess.
In `mem_mgr_gm107.c` the driver splits the reservation into a *heap* it keeps for itself and
a set of regions, and it takes the heap from a registry key that is in the public header:

```
// Overrides the size of the RM internal heap. The heap is
// reserved for driver's use and is not available to applications. Its default
// size is dynamically computed to support worst-case resource allocation
// patterns, but targeted workloads can use these keys to reduce or increase it.
//
// Values are absolute sizes in megabytes. A value of 0 keeps the computed size.
#define NV_REG_STR_RM_RSVD_HEAP_SIZE_GSP_MB   "RmRsvdHeapSizeGspMB"
#define NV_REG_STR_RM_RSVD_HEAP_SIZE_KERNEL_MB "RmRsvdHeapSizeKernelMB"
```

Measured on this card, with the key and nothing else changed:

| configuration | FB Reserved | CUDA sees |
|---|---|---|
| the default | 306 MiB | 3790 MiB |
| `RmRsvdHeapSizeGspMB=32` | 291 MiB | 3805 MiB |
| `NVreg_EnableGpuFirmware=0` and `RmRsvdHeapSizeKernelMB=8` | 263 MiB | 3834 MiB |

The number is exactly linear - the reservation is 259 MiB plus the heap that was asked for -
and the default heap is 47 MiB of the 306. **The other 259 MiB are not the heap.** They are
the driver's context reserve and its regions: the max CUDA context (100 MiB for the GSP-RM,
32 MiB of PMA page tables, 7 MiB of CeUtils), the USERD space (2 MiB), the runlist entries,
the fault buffer, 1 MiB of circular buffer and a 512 KB access map. The 100 MiB GSP context
term is behind `gpuIsClientRmAllocatedCtxBufferEnabled()`, and the keys that look like they
should open it - `RMSetClientRMAllocatedCtxBuffer` and `RMSplitVasMgmtServerClientRm` - are
read inside the closed part of the driver and change nothing here.

So the whole of the 306 MiB is the driver's own overhead, 43 MiB of it can be pushed back with
a key NVIDIA documents but does not support, and the rest cannot be moved by anything that is
documented. The card has **3.7 GiB** for the model.

The card is left on the default heap. The 43 MiB would not change what fits on it - the
model and the adapter need 4380 MB between them and the card has 3790 MiB either way - and
NVIDIA's own header says that a bug seen with these keys set has to be reproduced with the
defaults. The keys also break the driver outright when the heap is asked for too small: at
16 MiB and below the card does not come up at all.

The graphics stack is gone anyway, because nothing should be drawn on that card:

```
# /etc/mkinitcpio.conf
MODULES=(i915 nvidia nvidia_uvm)

# /etc/modprobe.d/nvidia.conf
blacklist nvidia_drm
blacklist nvidia_modeset
```

with `nvidia-drm.modeset=1 nvidia-drm.fbdev=1` taken off the kernel command line in
`/etc/default/grub`, then `sudo mkinitcpio -P` and `sudo grub-mkconfig -o
/boot/grub/grub.cfg` and a reboot. The card has no DRM device then: no `/dev/dri/card0`,
no `/dev/dri/renderD129`, nothing to draw on it and nothing to drive a display with. The
model does not miss it - CUDA talks to the card over `/dev/nvidiactl`.

`nvidia-modeset` comes back on its own: the driver's own soft dependency
(`softdep nvidia post: nvidia-uvm nvidia-drm`) pulls it in when `nvidia` is loaded. It costs
nothing - 0 MiB of VRAM and no client on the card - and it is not the display stack:
`nvidia-drm` is what makes a DRM device, and that one stays out.

The model takes about 2950 MB of what is left: the weights, the CUDA context
and the expert cache. What is left has to hold the KV cache, the prefill scratch and the
512 MB the server keeps free.

An adapter takes a lot of that. The one that was on this machine asked for 1008 MB:

```
lora: applying to 56 tensors (1008 MB as F32)
```

so the model and the adapter do not fit together on this card, and the server says so:

```
error: loading the model onto the GPU failed: prefill buffer: DriverError(CUDA_ERROR_OUT_OF_MEMORY)
```

`brain` does not hide that. The doctor has a check for it ("the model and the adapter did
not fit on this card - leave the adapter out, or use a smaller context"), and the **Models**
page says it under the list.

### When it is slower than it should be

Only a small part of the model fits on this card. The server says what it kept:

```
GPU memory: 3139 MB for weights and state (KV 540 MB for 98304 tokens, prefill 160 MB)
```

so the rest of the weights are read from the system RAM and pushed over the PCIe link on every
single token. That link is normally gen 4, and the model answers at the speed in the table.

A card that comes back from sleep sometimes stays on gen 1 and never recovers. The model still
answers, but it answers at a third of the speed. The bottom line shows the link next to the VRAM
as `gen1`, and the doctor has two checks for it:

- **PCIe link** - the link the card is on now, against what the card and the host say they could
  do
- **decode speed** - the speed of the last answer, against the speed that profile was measured at

Putting the card back is a job for the root of the machine:

```bash
sudo nvidia-smi -r                                          # reset the card, the link trains again
```

or a reboot does it. Nothing in `brain` can do that part.

The usual reason the card comes back on gen 1 is that it went to **runtime suspend** while
it was idle and the driver did not train the link back up. `nvidia-rtpm.service` and
`nvidia-persistenced.service` stop that from happening - see
[the two cards](#the-two-cards). The card is on a root port that is x8 wide and cannot do
more than gen 4 x8, so gen 4 x8 is the ceiling on this machine.

### When the link of the card is the reason

The link and the clocks can both look right and the model can still crawl. On this machine
that happened on 2026-12-17, and the reason was not the driver or the kernel - it was
**ROG Control Center**.

Only a small part of the model fits in the card. The rest is read from the RAM, over the
PCIe link of the card. When that link sits at 2.5 GT/s (gen 1) instead of 16 GT/s (gen 4),
every token of the model crosses a link that is eight times slower than it should be, and
the answers crawl:

```
$ cat /sys/bus/pci/devices/0000:01:00.0/current_link_speed
2.5 GT/s PCIe          <- while the card is working at 100 %
```

The link trains up by itself when there is traffic on it - but only if nothing holds it
down. With ROG Control Center and `asusctl` on the machine it never did:

| what was on the machine | link during the decode | Q4-96K decode |
|---|---|---|
| ROG Control Center + `asusctl` | 2.5 GT/s (gen 1) | 10.9 tok/s |
| the same, without them | **16 GT/s (gen 4)** | **40 tok/s** |

Everything else was the same in both rows: the same driver, the same kernel, the same
profile, the same VRAM split, and the same `nvidia-smi` numbers. `asusd` sets the platform
profile and the energy preference of the machine, and with it on the card stayed in the
low power state of the link.

The other half of the story is the bandwidth, which shows the link and not the card:

```
$ ./measure/pcie-bandwidth
H2D pageable: 12.51 GB/s
H2D pinned  : 13.12 GB/s
D2D         : 91.71 GB/s
```

13 GB/s is what a gen 4 x8 link can do. On gen 1 the same test cannot pass 2 GB/s.

**How to see it yourself:**

```bash
# the link, while the model is answering
nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current --format=csv,noheader
cat /sys/bus/pci/devices/0000:01:00.0/current_link_speed

# the card, the way it should be
./measure/link-check.sh
```

ROG Control Center and `asusctl` are **not** on this machine any more, and `asusd` is
masked:

```bash
pacman -Rns rog-control-center asusctl
systemctl mask asusd.service
```

The kernel driver of the laptop (`asus-nb-wmi`) stays in place: it is what reads the fan,
the keys and the lid of this machine.

### The driver and the kernel have to match

Two things have to match for the driver to work at all, and both are the same version:

- the kernel module (`nvidia-open`)
- the userspace, including `libcuda.so` (`nvidia-utils`)

The package ships a module for the kernel it was built against and nothing else, so
changing one means changing the other:

```bash
# what is running now
pacman -Q linux nvidia-open nvidia-utils

# the modules the driver has for the running kernel
ls /usr/lib/modules/$(uname -r)/extramodules/nvidia.ko.zst
```

This machine runs `nvidia-open` 620.73.04 with linux 7.3.5, because that is the pair that
was measured fast. The newer 620.85.02 with linux 7.3.8 was measured at 10.9 tok/s with the
same profile, the same VRAM split and the same `nvidia-smi` numbers.

### The server needs a home directory and no proxy

Two things in the environment of the server decide how fast it is, and neither of them has
anything to do with the card.

**The home directory.** The server keeps three things in the cache of the home directory:
the calibration file, the expert profile and the compiled CUDA kernels. Without a home
directory it looks for them *next to the working directory*, does not find them, and runs
about a third slower - and it says so in the log:

```
[16:37:20] note: not calibrated on this machine, the defaults are used. ...
[16:37:22] expert profile: .cache/rusting_strata/profile-qwen4exp-40x256-882.f32 (none yet: written when the run ends)
```

A server that is started by a system service has no home directory unless it is given one,
and the paths in the log become relative (`.cache/...` instead of `/home/ed/.cache/...`).
`brain` gives the server the home directory of the session it was started from, and the
after-reboot service sets `HOME=/home/ed`.

**The proxy.** A shell that has `LD_PRELOAD=/usr/lib/libproxychains4.so` in it passes it on
to everything it starts, and the proxy library sits in the middle of every call the server
makes - including every call the CUDA compiler makes. `brain` takes the proxy out of the
environment of the server before it starts it, so the server never runs under one.

### The table is measured, not guessed

The table of profiles is the measured truth of this machine. Every row was a real server
that was really started: the ones that load are in the table with the speeds they gave,
and the ones the card refuses are not in the table at all.

`rustingstrata calibrate --model <the model>` and `rustingstrata bench` give the raw
numbers for a model; the table is what this machine does with them.

## Build

```bash
cd ~/projects/brain
cargo build --release
install -m755 target/release/brain ~/.local/bin/brain
```

`brain` is also a fish function (`~/.config/fish/functions/brain.fish`) that runs the binary
and falls back to the build output, so a fresh `cargo build` is picked up immediately.

## The window

Everything is a click. The window has no keyboard shortcuts of its own, and it needs none:

| where | what it does |
|---|---|
| the rail | the five pages; the light at the bottom says whether the server is up |
| the top bar | the start and stop button, and the refresh button that looks at the machine again |
| the bottom line | the live numbers, and what happened last |
| the Profiles page | a click picks a profile and remembers it; **Run this profile** starts the server on it |
| the Models page | a click picks the model; the switches load an adapter, the draft head and the projector |
| the Logs page | the box at the top filters the lines; the switches filter by level |

The server is started with `setsid`, so it survives the window closing. It is never started
as a systemd service - it only runs when you ask for it.

## The profile it remembers

There is one profile that counts as "the" one, and it is the same one everywhere:

- clicking a profile in the Profiles page saves it to `~/.config/brain/config.toml`
- the window opens with that profile picked
- **Run this profile** and `brain serve` start that profile
- a server that was started on it keeps it as the remembered one

The Profiles page shows two marks, so it is always clear which is which:

| mark | what it means |
|---|---|
| `running` | the server runs this profile right now |
| the picked one | this is the profile that starts next - it is the remembered one |

### Switching

The context lives in the server, so it cannot be changed while it runs. When the server runs
another profile than the one you want, **Run this profile** (or `brain serve --context ...`)
stops the old server, waits for it to give the card back, and starts the new one on the
profile you chose. The line at the bottom of the window says so while it happens:

```
 switching to Q4-48K - the old server is unloading the model
```

The graceful stop can take a while, because the server unloads the model first. If it takes
more than 20 seconds it is killed, which frees the VRAM just as well - the driver does that
when the process goes.

opencode follows along: the new context is written into the opencode config as soon as the
server is started, so a prompt is never cut short by an old limit.

## The pages

- **Profiles** - the context profiles with their measured speeds. Clicking one picks it and
  remembers it. The panel on the right has the context, the KV format, the chunk, the
  reasoning effort, the draft head, the reply limit and the model, and two buttons: **Run
  this profile** and **Make the default**.
- **Models** - the base models that are on disk, the LoRA adapters and the MTP draft head.
  Clicking a model makes it the one that runs, the switches load an adapter or leave it out,
  the `-` and `+` change how strong the adapters are, and the switches at the bottom turn the
  draft head and the vision projector on or off.
- **Requests** - every request the server has answered since it started: the time, the prompt
  and cached tokens, the reply length, the prefill and decode speeds and how it finished.

![the requests](docs/requests.png)

The speed above the table is the speed of the server, measured over the long
answers. The rate of a single answer carries the setup of the request in it -
the prompt, the first token, the bookkeeping - so a short answer reads slow
even when the server is quick, and the plain average of those rates says half
of what the server is really doing. That is the number the doctor compares
with the measured one, and it is the number to trust.

- **Logs** - the tail of the server log, with a box that filters the lines and a switch that
  filters them by level.

![the logs](docs/logs.png)
- **Doctor** - the checks: the desktop renders on the Intel iGPU, the dGPU has no desktop
  client, the memory the driver holds for itself, the PCIe link to the card, the speed of
  the last answer, CUDA and NVRTC, the model files, the adapters, the draft head, the server,
  opencode points at this server, the calibration file and the VRAM headroom.

![the doctor](docs/doctor.png)

## Where the numbers come from

The window reads the server's own state on `GET /api/stats` (the model, the context, the
VRAM it holds, the expert split, the live token counter and the last requests) and
`GET /v1/models` (the model id, the context sizes and the efforts the server accepts). The
machine numbers come from `nvidia-smi` and `free`.

The live speed is measured in the window: the server reports how many tokens the reply in
flight has, and the app divides the growth by the time between two polls (every second).

The window never waits for the server. A thread of its own does the http calls, the shell
commands that look at the card and the reading of the log file, and hands the numbers over
through a channel, so the window keeps painting while the machine is busy.

## Configuration

`~/.config/brain/config.toml` (created on first run):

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
renderer = "intel"

[[profiles]]
name = "Q4-64K"
ctx = 65536
kv = "q4"
chunk = 512
effort = "high"
mtp = true
prefill_tok_s = 392.6
decode_tok_s = 37.5
quality_pct = 100.0
works = true
note = "with the draft head"
```

`effort` is passed to the server as `--reasoning-effort`, so it is the effort a request gets
when it does not name one of its own. opencode sends its own per request, so it wins there.

`renderer` says which card draws this window: `intel` (the default), `nvidia` or `auto`.
The desktop is on the Intel iGPU and the NVIDIA card is kept for the model, so the session
pins the Vulkan loader to the Intel card, and this window goes with the rest of the desktop.
It still asks the loader for its card by name before the window is opened - see
[the two cards](#the-two-cards).

`mtp` says whether the draft head is loaded for that profile. The head makes the answers
about 25% faster and takes 135 MB of VRAM, so the long profiles leave it out - that is the
difference between 64K and 96K of context. The `mtp` in the config is the master switch:
it turns the head off for every profile at once.

`serve_profile` is the profile that is remembered. `brain` writes it whenever the server is
started on a profile, so the file and the server never disagree.

`lora` is the adapters that are loaded and `lora_off` the ones that were turned off, so an
adapter that is put in the folder later is loaded from then on but one that was left out on
purpose stays out. `lora_scale` is how strong they are.

A profile can name its own model and its own adapters:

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
note = "the plain model with the Cyber adapter on top"
```

A profile without `model` runs the model the config names, and a profile without `lora` runs
the adapters the config names.

The name of a profile carries its context in the binary way: 16384 tokens is called
**16K**, 49152 is **48K**, 65536 is **64K**. `--context` takes both ways of writing it
(65K finds the 64K profile), but the names are always the binary ones.

## The profiles

Every profile is one way to run the server: a KV format, a context length and a prefill
chunk. The name carries everything that matters:

```
Q4-64K-38tps-100.0%
│   │    │ └── the measured quality against the best format that runs here
│   │    └────── the measured decode speed, tokens per second
│   └─────────── the context length (65536 tokens = 64K)
└─────────────── the KV format
```

| family | what it is |
|---|---|
| **Q2** | the 2-bit affine KV - the smallest, and so the longest context |
| **Q4** | the 4-bit KV - the middle, and it keeps the whole quality here |

The name of a profile with a `-0` at the end is the same profile **without** the draft head:
`Q2-64K` runs the head, `Q2-64K-0` runs without it. The head makes the answers about 25%
faster and takes 135 MB of VRAM, which on this card is the difference between 128K and 160K
of context.

The TurboQuant formats and the 3-bit mix are not in the table: their CUDA kernels never
finish compiling on this card, so there is nothing honest to write about them.

The model is Q4_K_M, so the weights are already 4-bit: an 8-bit KV cache would not buy
anything worth having, which is why there is no Q8 family.

`brain profiles` prints the whole table, `brain serve --context 32K` starts one of them.

### opencode follows the context and the output limit

opencode cuts a prompt that is longer than the context its model allows, so the limit in
`~/.config/opencode/opencode.json` has to follow the server. `brain` does that by itself:
starting a server writes the new context into the opencode config, and `brain sync` does it
on demand for the server that is running now. Only that number changes - the rest of
the file is left exactly as it was.

The **output limit** is the other half of the same thing, and it is the one that bites.
opencode sends it as `max_tokens`, so it is the ceiling on a reply. The reasoning tokens
come out of the same budget, and the arguments of a tool call are part of it as well: a cap
that is too small cuts the call in the middle of its arguments, the server ends with
`length`, and opencode throws the call away with

```
The tool call was not executed because the output token limit (stop reason: length)
was reached before you could complete the arguments.
```

So the limit follows the profile too. It is a quarter of the context, at least 8K and at
most 32K:

| context | output | | context | output |
|---|---|---|---|---|
| 16K | 8192 | | 96K | 24576 |
| 32K | 8192 | | 128K | 32768 |
| 48K | 12288 | | 160K | 32768 |
| 64K | 16384 | | | |

A profile can name its own, and the config can name one for every profile:

```toml
# ~/.config/brain/config.toml
opencode_output = 24576   # the ceiling for every profile

[[profiles]]
name = "Q4-96K"
ctx = 98304
output = 32768            # this profile alone
```

The profile wins over the config, and the config wins over the number that follows the
context. The doctor's "opencode output" check says which one opencode has.

### Pictures

Qwen4-35B-A3B can see, but the picture does not live in the model file. The vision tower
(the Qwen3-VL style merger) is a **separate projector file** next to the model:

```
/mnt/ext/Models/Qwen4-35B-A3B/
├── base/
│   ├── Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf           33.5 GiB  the language model
│   ├── mtp-Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf       1.2 GiB   the MTP draft head
│   └── mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf      0.8 GiB   the vision projector
└── LoRA/
```

The model is one file, so the server is given that file and the whole of it.

The model file itself has no vision tensors - reading its 882 tensors shows only the
transformer blocks, the MoE experts and the PLE table. The **MTP** file is something else:
MTP is *multi-token prediction*, the draft head that guesses the next tokens ahead of time
(it is what makes the decoding faster). Its 32 tensors are the `nextn.*` head. It cannot
read a picture either.

So without the projector the server ends a request that carries an image with:

```
Error: image input needs --mmproj
```

`brain` handles both sides of that:

- it looks for `mmproj*.gguf` next to the model and passes `--mmproj` to the server;
- it tells opencode what the model can take. With the projector there, opencode sends
  pictures; without it, opencode knows the model is text-only and describes the picture in
  words instead of failing the request.

`brain serve --dry-run` says which of the two is the case, and the doctor has a check for
it. The switch in the **Models** page turns the projector on and off, and `brain serve
--vision` / `--no-vision` do it from the command line.

#### It costs no VRAM

The card has no room for the encoder, so `brain` keeps it in the **system RAM** with
`STRATA_VISION_CPU=1`. The VRAM is then exactly the same as without it - the same line in
the log, to the byte:

```
without: GPU memory: 3132 MB for weights and state (KV 120 MB for 32768 tokens, prefill 147 MB)
with:    GPU memory: 3132 MB for weights and state (KV 120 MB for 32768 tokens, prefill 147 MB)
```

So the context window does not shrink, the decode speed does not change, and a text request
is not touched at all. What it costs:

| what | how much |
|---|---|
| VRAM | **0 MiB** - the encoder stays in the RAM |
| system RAM | 861 MiB for the BF16 projector |
| the context of one picture | 768 tokens for a 1024x768 image, 64 for a 256x256 one |
| the time to encode one picture | ~4 s for 256x256, ~30 s for 1024x768 (CPU) |
| a text request | not affected |

The picture is the only thing that is slow, and only when there is one. The upstream numbers
agree: a 1024x768 image takes 4-5 s on the GPU and about 24 s on the CPU.

Measured on this machine, with the projector loaded and the uncensored model:

```
256x256    →  "a yellow triangle on a blue background"   104 prompt tokens,  2.4 s
```

and through opencode, the same way a person would use it:

```
opencode run --file archlinux-logo.png "what is in this picture?"
→ A blue triangular logo with a dark arch-shaped cutout at its base,
  set against a black background.
```

Leave the projector on: it is free in VRAM and free in speed. `--no-vision` is there for the
day the RAM matters more than the pictures.

The full table of profiles is in [The profiles](#the-profiles). The short version:

| | the 2-bit cache | the 4-bit cache |
|---|---|---|
| the most context the card takes | 160K (no draft head) | 128K (no draft head) |
| the decode speed | 38 tok/s | 39 tok/s |
| the quality | 97.4% | 100% |

The decode speed falls a little with the depth of the context, so a long context is a
little slower to answer - and a much slower to fill, because the biggest context needs
the smallest prefill chunk.

The draft head is worth about 25% of the decode speed (38.3 against 30.2 tokens/s at the
same context), and it takes 135 MB of VRAM - which is the difference between 128K and 160K
of context. The long profiles leave it out.

### How the numbers were measured

| number | how |
|---|---|
| the context | starting the server and letting its own load-time check decide - it says how much VRAM is left, and refuses below 512 MiB |
| the decode speed | a real request against the real server: a prompt of about 7.6k tokens and 80 tokens of answer, with the draft head on or off as the profile says |
| the prefill speed | the same request; it falls with the depth of the prompt and with the size of the chunk |
| the quality | `rustingstrata perplexity` over the same 1.2 MB of text for every format, and the perplexity of q8 as the 100% |

The scripts that did it are in [`measure/`](measure/README.md), so the table can be measured
again when the model or the GPU profile changes.

The quality is the perplexity of the format against the perplexity of q8, which was the
exact-KV reference for the measurement (the f16 KV does not compile on this card, so q8 was
the best there was). It was measured at a 16k context; a longer context loses more, so treat
it as the good case. On this model the numbers are:

| format | perplexity | the quality |
|---|---|---|
| q8 | 7.1104 | 100% |
| q4 | 7.0932 | 100% (the same as q8, the difference is noise) |
| q2 | 7.3003 | 97.4% |

**The speeds depend on the GPU profile.** The card is set to the *performance* profile
(persistence mode on, the clocks at their highest), and the numbers above are what it gave.
On the normal profile the same runs gave about 24 tok/s instead of 30 and about 262 tok/s of
prefill instead of 385 - so if the card profile is changed, the table has to be measured
again.

**The turbo formats do not run on this card.** Their CUDA kernels never finish compiling
here (the NVRTC compile spins for ten minutes and the process never gets past it), so they
are not in the table at all. The same goes for the 3-bit mix of q4 K and q2 V. The
`f16` KV does not compile here either.

### What the card really has

| what | how much |
|---|---|
| the card | 4096 MiB |
| held by the driver for the display | 306 MiB - not available to the model |
| **there for the model** | **3790 MiB** |
| the weights and the state | 2967 MB (at 64K with the 4-bit cache) |
| the CUDA context and the rest | ~356 MiB |
| the draft head, when it is on | ~135 MiB |
| the margin the server keeps free | 512 MiB |
| **left for the KV cache and the prefill scratch** | **~265 MiB** (without the head: ~400 MiB) |

The prefill scratch is 226 MiB at chunk 512, 160 at 256 and 127 at 128. The rest goes to the
KV cache, which is why the longest context comes with the smallest chunk: the bigger the
context, the smaller the chunk has to be, and the slower the prompt is filled. That is why
`Q2-128K` fills a prompt at 246 tok/s while every other profile fills at about 385.

### How much context the card really takes

The server's own load-time check decides, and it says how much VRAM was left. All 120
combinations of the 2-bit and the 4-bit cache, ten context lengths, three chunk sizes and
the draft head on and off were tried; this is what came out of it:

| ctx | q2, no head | q2, head | q4, no head | q4, head |
|---|---|---|---|---|
| 16K | loads | loads | loads | loads |
| 32K | loads | loads | loads | loads |
| 48K | loads | loads | loads | loads |
| 64K | loads | loads | loads | loads |
| 96K | loads | loads | loads | loads (chunk 256) |
| 128K | loads | loads (chunk 256) | loads (chunk 256) | refused |
| 160K | loads | refused | refused | refused |
| 192K and more | refused | refused | refused | refused |

**The most the card takes is 160K**, with the 2-bit cache and no draft head. With the draft
head on it is 128K. The draft head takes 135 MB, and that is the whole difference between
128K and 160K.

### The quantisation is what the card feels

The file that runs now is the uncensored one, and it is the lean one for this card:

| | the uncensored file (runs now) | the censored file |
|---|---|---|
| the weights and the state | 2967 MB | 3154 MB |
| the file on the disk | 33.5 GiB | 30.6 GiB |
| the output head | Q6_K | Q8_0 |
| the big PLE table | Q5_0 | IQ4_NL |
| the most context | **160K** | 64K |

The file is 3 GB *bigger* on the disk and still needs 187 MB *less* of the card, because
the quantiser moved the pieces around: the output head is in Q8_0 there (fatter than
Q6_K), and the big table is in IQ4_NL (leaner than Q5_0, but it is the part that lives in
the host memory). `gguf-peek` prints that table of the file without loading anything. The
engine's own report is the fact the profile table is built on.

## Two things that will bite you

1. **Never start the server with `--vram-margin`.** On a 4 GB card an explicit margin becomes
   a floor that every later allocation must respect, so the engine refuses a 1-2 MiB
   allocation with *"1 MiB requested with 511 MiB of VRAM free would cut into the 512 MiB
   --vram-margin"* and every request fails. `--vram-margin 0` is worse: the expert cache eats
   all the VRAM and a long prompt dies with `CUDA_ERROR_OUT_OF_MEMORY`. The default (no flag)
   keeps only the built-in 512 MB load-time check, which is the one that protects the card.
   `brain` never passes the flag.
2. **A chat and a server cannot share the card.** Each holds ~3.4 GB of the 4 GB of VRAM.

## Outside the window

```bash
brain gui --page doctor        # open the window on that page
brain serve --context 32K --dry-run   # what would be started
brain status                   # the same numbers, in a terminal
```

`brain status` prints what the bottom line of the window shows, for the scripts that cannot
open a window.

## The window and its size

The window opens at 940x620 and can be made smaller (it will not go below 720x480). It is a
toolkit, not a wall of tiles: the rail keeps its width, the page takes what is left, and the
parts that do not fit scroll instead of overflowing. The numbers on the bottom line are
shortened rather than pushed out of the window.

## The look of the window

The window is drawn in pixels, the way a machine from 1986 would have drawn it:

- the words are set in [Geist Pixel](https://github.com/vercel/geist-font) (the Square
  variant), and the figures are set in the same face
- nothing has a rounded corner: the panels, the rows, the buttons, the boxes and the lights
  are all square
- the marks are drawn square by square - the tick of a check, the bar of a warning, the
  cross of a failure and the mark in the title bar
- the one chart of the window, the live speed, steps from one column of pixels to the next
  instead of cutting across them

The mark in the title bar is the icon of the app as well: the same grid of sixteen squares
is drawn in the window, in `assets/brain.svg` and in the menu entry. The window carries the
name `brain.desktop`, so the desktop bar looks it up in the entry and shows that same
drawing in the task bar and in the switcher.

The colours are the palette of Dark Mocha: a warm, sophisticated dark theme with earthy
brown surfaces, peach accents and creamy typography. Six colours carry the app - the brown of
the page (`#20191B`), the brown of the panels (`#35292C`), the peach of the things that matter
(`#E5A580`), the gold of the second action (`#D9C18F`), the cream of the words (`#F5E6D8`) and
the espresso of the shadows (`#100C0D`) - and four more only ever carry a meaning: green for
all is well, a pale yellow for look at it, red for it does not work, and a soft blue for what
is only being said.

Nothing is rounded, and the things that stand off the page stand off it hard: a card and a
button sit on a block of espresso four pixels down and to the right, with no blur at all.

The font is not installed by the app. It comes from the
[Geist Pixel](https://github.com/vercel/geist-font) release, and it wants its name table
fixed before it will be found: the fonts ship every variant under the same typographic
family, so `assets/font/patch-geist-pixel.py` gives each variant its own family name.

## How it is put together

```
src/main.rs        the commands (serve, stop, status, profiles), and the window
src/app/mod.rs     the state, the rail, the top bar, the bottom line
src/app/widgets.rs the panels, the figures, the table cells and the little graph
src/app/profiles.rs  src/app/models.rs    src/app/requests.rs
src/app/logs.rs      src/app/doctor.rs
src/app/poller.rs  the thread that watches the server
src/config.rs      the config file and the profile table
src/models.rs      the model files on disk: the models, the head, the adapters
src/stats.rs       what the server says about itself (/api/stats, /v1/models)
src/sys.rs         probes: server, VRAM, RAM, page cache, the doctor checks
src/server.rs      starting and stopping rustingstrata
src/opencode.rs    the context and output limits in the opencode config
src/theme.rs       the colours and the palette the kit is given
```

Built with [GPUI](https://gpui.rs) and the [GPUI Kit](https://gpui-kit.com) components.
The kit draws the buttons, the inputs and the icons; everything else - the rail, the
panels, the rows, the switches and the graph - is drawn here, out of plain `div`s and one
canvas for the graph.

The window is built as a single entity: the state lives in it, the pages read it, and the
poller hands it the numbers through a channel. There is no async runtime in the window
itself - the http calls are made from a thread of its own, so the window never blocks.
