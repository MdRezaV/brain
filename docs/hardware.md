# RTX 3050 laptop benchmarks

See the [December 22 calibration](profile-bench.md) for the current profiles.
This page preserves the earlier server benchmarks, driver comparisons and
perplexity tests on the same laptop.
Driver reservations, power profiles and model quantization affect how much context
fits and how fast a request runs. The settings below describe the test machine.
Brain leaves system drivers, power services and desktop configuration alone.

## Method

The earlier measurement scripts started a server for each combination
of KV format, context, prefill chunk size and MTP setting. A run used a prompt of
about 7,600 tokens and a reply of 80 tokens. The original profile table recorded the throughput
of that request. Actual prefill speed varies with prompt depth, chunk size and cache hits.

Quality compares `rustingstrata perplexity` on the same 1.2 MB text at 16K context,
using Q8 as the reference. Q4 and Q8 were within measurement noise. Longer
contexts may give different results.

| format | perplexity | relative quality |
|---|---|---|
| q8 | 7.1104 | 100% |
| q4 | 7.0932 | 100% |
| q2 | 7.3003 | 97.4% |

The performance power profile gave about 385 tok/s prefill and 30 tok/s decode
in a comparison run. The normal profile gave 262 and 24 tok/s respectively.
The F16, TurboQuant and mixed Q4 K / Q2 V kernels failed to finish compiling on
this setup, so the table omits them.

## Context and VRAM limits

The load test covered 120 combinations of two KV formats, ten context sizes,
three chunk sizes and two MTP states. The server checked for 512 MiB of
headroom at load time.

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

Prefill buffers used 226 MiB for a chunk of 512, 160 MiB for 256 and 127 MiB for 128.
Reducing the chunk leaves room for more context. With Q2-128K and MTP, the smaller
chunk reduced prefill throughput to 246 tok/s.

At Q4-64K the server reported 2,967 MB for weights and state. CUDA context and
other allocations accounted for about 356 MiB. MTP added about 135 MiB.
A standalone chat process and the server each needed about 3.4 GB, too much
to run together on this GPU.

Brain leaves `--vram-margin` unset. An explicit 512 MiB margin blocked small
allocations after loading. A zero margin allowed the expert cache to use
enough memory for a long prompt to fail. The LoRA tested here also exceeded
available memory. It needed 1,008 MB as F32 across 56 tensors.

```
lora: applying to 56 tensors (1008 MB as F32)
```

```
error: loading the model onto the GPU failed: prefill buffer: DriverError(CUDA_ERROR_OUT_OF_MEMORY)
```

### Driver reservation

In the original run CUDA saw 3,790 MiB out of 4,096 MiB. The driver reserved
306 MiB even with no attached display and `nvidia-drm` unloaded. Doctor
reads the current reservation from `nvidia-smi`.

```
$ nvidia-smi -q -d MEMORY | grep -A3 'FB Memory Usage'
    FB Memory Usage
        Total                                          : 4096 MiB
        Reserved                                       : 306 MiB
        Used                                           : 1 MiB
        Free                                           : 3790 MiB
```

Changing DRM modesetting, fbdev, GSP firmware, Resizable BAR, buffer placement
or memory accounting individually left the reservation unchanged. The NVIDIA
memory manager in `mem_mgr_gm107.c` separates its heap from other reserved regions.
The original tests recorded these heap settings.

| configuration | FB Reserved | CUDA sees |
|---|---|---|
| the default | 306 MiB | 3790 MiB |
| `RmRsvdHeapSizeGspMB=32` | 291 MiB | 3805 MiB |
| `NVreg_EnableGpuFirmware=0` and `RmRsvdHeapSizeKernelMB=8` | 263 MiB | 3834 MiB |

The default heap accounted for about 47 MiB. The remaining reservation included
CUDA context buffers, page tables, runlists, USERD, fault buffers and access maps.
Changing `RMSetClientRMAllocatedCtxBuffer` and `RMSplitVasMgmtServerClientRm`
had no measurable effect. The smallest working heap recovered too little memory
to fit the adapter. Some small heap settings prevented the GPU from initializing,
so the machine kept the defaults.

### Quantization

The larger file used 187 MB less GPU memory. The output head sits on the GPU
while the large PLE tensor stays in system RAM.

| | Uncensored Q4_K_M | Base Q4_K_M |
|---|---|---|
| the weights and the state | 2967 MB | 3154 MB |
| the file on the disk | 33.5 GiB | 30.6 GiB |
| the output head | Q6_K | Q8_0 |
| the big PLE table | Q5_0 | IQ4_NL |
| the most context | **160K** | 64K |

The local `gguf-peek` utility read the model header and tensor metadata
without loading the weights. This excerpt shows the quantization mix.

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

### Image input

With `STRATA_VISION_CPU=1` the BF16 projector used 861 MiB of system RAM.
The server reported the same GPU allocation with and without the projector.

```
without: GPU memory: 3132 MB for weights and state (KV 120 MB for 32768 tokens, prefill 147 MB)
with:    GPU memory: 3132 MB for weights and state (KV 120 MB for 32768 tokens, prefill 147 MB)
```

A 256 × 256 image used 64 context tokens and took about four seconds to encode.
A 1024 × 768 image used 768 tokens and took about 30 seconds. One test gave the
following responses directly and through OpenCode.

```
256x256    →  "a yellow triangle on a blue background"   104 prompt tokens,  2.4 s
```

```
opencode run --file archlinux-logo.png "what is in this picture?"
→ A blue triangular logo with a dark arch-shaped cutout at its base,
  set against a black background.
```

## Desktop and server setup

The Intel Iris Xe rendered KWin and the desktop apps. RustingStrata used CUDA on
the RTX 3050 via `/dev/nvidiactl`. On this machine `nvidia-drm` was disabled,
and the NVIDIA card had no display or render node. The session set these variables
in `/etc/environment` and `~/.config/environment.d/50-kwin-igpu.conf`.

```
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/intel_icd.json
__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
__GLX_VENDOR_LIBRARY_NAME=mesa
KWIN_DRM_DEVICES=/dev/dri/card1
KWIN_RENDER_NODES=/dev/dri/renderD128
```

Brain sets `VK_DRIVER_FILES` and `VK_ICD_FILENAMES` before opening a window
because the loader checks the former first. Set `renderer = "auto"` to inherit
the session settings. The following command shows the selected driver.

```
$ VK_LOADER_DEBUG=info brain 2>&1 | grep 'NVIDIA GeForce\|Intel(R) Iris'
```

The benchmark machine ran Arch Linux with `nvidia-open` 620.73.04 and Linux
7.3.5. A separate run with 620.85.02 and 7.3.8 measured 10.9 tok/s. Check
the active PCIe link under load before attributing a slowdown to a driver version.

```bash
# what is running now
pacman -Q linux nvidia-open nvidia-utils

# the modules the driver has for the running kernel
ls /usr/lib/modules/$(uname -r)/extramodules/nvidia.ko.zst
```

### PCIe link and power management

The model streams weights from RAM over a Gen 4 ×8 link. Idle downshifts to Gen 1
are normal. A link stuck at Gen 1 under load reduced throughput substantially.
Doctor checks link speed during GPU activity and compares recent decode speed
with the selected benchmark.

On December 17, 2026, two runs with the same driver, kernel, profile and VRAM split
gave the following results.

| what was on the machine | link during the decode | Q4-96K decode |
|---|---|---|
| ROG Control Center + `asusctl` | 2.5 GT/s (gen 1) | 10.9 tok/s |
| the same, without them | **16 GT/s (gen 4)** | **40 tok/s** |

The machine kept `asus-nb-wmi` and disabled `asusd`. It ran `nvidia-persistenced`
and a local `nvidia-rtpm.service` that set PCI power control to `on`. After runtime
suspend, a GPU reset or reboot restored the link in tests. Brain only monitors it.

The bandwidth test reached about 13 GB/s on Gen 4 ×8 and under 2 GB/s on Gen 1.

```
$ ./measure/pcie-bandwidth
H2D pageable: 12.51 GB/s
H2D pinned  : 13.12 GB/s
D2D         : 91.71 GB/s
```

Check during generation, substituting the PCI address of the GPU.

```bash
# the link, while the model is answering
nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current --format=csv,noheader
cat /sys/bus/pci/devices/0000:01:00.0/current_link_speed

# the card, the way it should be
./measure/link-check.sh
```

### Server environment

RustingStrata looks under `$HOME/.cache/rusting_strata` for calibration, expert
profiles and compiled kernels. A system service with no `HOME` used relative paths
and ran roughly a third slower. The log showed a missing calibration.

```
[16:37:20] note: not calibrated on this machine, the defaults are used. ...
[16:37:22] expert profile: .cache/rusting_strata/profile-qwen4exp-40x256-882.f32 (none yet: written when the run ends)
```

Brain passes the session home directory to the server and removes `LD_PRELOAD`
and proxychains variables from the child process. Preloading
`libproxychains4.so` slowed CUDA compilation in the original tests.
