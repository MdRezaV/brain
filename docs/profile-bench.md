# December 22, 2026 calibration

[Results](profile-bench.csv) cover the Qwen4-35B-A3B Uncensored Q4_K_M model
on the 4 GiB RTX 3050 Laptop GPU with driver 580.196.11, 328 MiB reserved,
RustingStrata 1.8.2 and the performance power profile. Stop the local server
before benchmarking. Keep the default VRAM margin.

To reproduce a row, set `MODEL` to the GGUF path, then use its context,
cache type, chunk and draft count. For example, to test Q4-128K-0 run

```bash
rustingstrata bench --gpu --backend cuda --model "$MODEL" \
  --ctx 131072 --kv q4 --chunk 128 --mtp 0 \
  --pp 2048 --tg 64 --reps 1 --json-out result.json
```

For MTP rows, use `--mtp 1 --mtp-model "$MTP_MODEL"` with the companion GGUF.
Each successful row is a single greedy run. The context column records the
allocated cache size. The prompt used 2,048 tokens throughout, so these numbers
cannot predict speed or accuracy at the end of a full cache.

## Choosing a profile

We tested the saved chunks and looked for faster prefill using larger chunks
up to 2,048 tokens. For several smaller contexts we also tested chunks larger
than the prompt. They did not beat the 2,048-token results. Extra trials used
smaller chunks where VRAM limited context. The CSV lists completed Q2 and Q4
runs and the profile name for each included result.

The default draft count was one. On Q4-16K with a 512-token chunk, two drafts
reached 49.6 decode tokens/s and three reached 41.5, compared with 50.1 for one.
Draft acceptance depends on the text. The built-in greedy sample is especially
predictable, so chat and coding workloads can decode substantially slower.
The quality percentages come from earlier 16K perplexity tests.

## Checking the HTTP server

On Q4-128K-0 with a 512-token chunk, the bench command reported 439.9 prefill
and 35.6 decode tokens/s with `--vram-margin 0`. The chat endpoint returned
HTTP 500 on a 5,070-token request. The model consumed the remaining memory
during prefill. Explicit margins of 128 and 256 MiB also failed when an
additional 2 MiB allocation would have crossed the specified floor. Disabling
the conversation cache and using fixed experts did not resolve this.
Bundled profiles leave the margin unset so the server can use the space it
holds back from the expert cache.

The following spot checks used the companion CPU vision projector, high default
reasoning effort and a greedy text request with reasoning disabled. They test
launch and generation with a 5,070-token prompt. Replies were limited to 64 tokens.

| Profile | Prompt tok/s | Reply tok/s | Reply tokens |
|---|---:|---:|---:|
| Q2-136K | 240.7 | 31.6 | 29 |
| Q2-16K-D | 209.9 | 37.3 | 37 |
| Q2-176K-0 | 187.6 | 29.5 | 29 |
| Q4-100K | 187.8 | 28.5 | 29 |
| Q4-128K-0-P | 241.9 | 30.7 | 29 |
| Q4-16K-0-P | 824.8 | 30.3 | 12 |
| Q4-32K-P | 767.0 | 28.1 | 29 |
| Q4-48K-0-P | 780.8 | 29.0 | 21 |
| Q2-180K-0 | 78.4 | 30.8 | 29 |
| Q4-132K-0 | 135.7 | 30.3 | 29 |

The 180K server check overlapped a release build, so its timing includes
CPU contention. Use the separate bench measurements for profile comparisons.
