# Mistral 5 Flash (422B) on 4x NVIDIA DGX Spark with Flare

Reproducible recipe, flags, and benchmarks for running **`mistralai/NemoChonk-Flash-422B-A24B-Preview`** in [Flare](https://github.com/NVIDIA/hyperflare-inference) across **4 NVIDIA DGX Sparks (GB10 / SM121)** connected in a **switchless 200GbE ConnectX-7 RoCE ring** (TP4, no switch required), using **zero custom kernels**.

![Mistral 5 Flash 4x DGX Spark Benchmarks](assets/benchmarks.png)

## Headline Results (4x DGX Spark, Switchless RoCE Ring)

All Flare runs used the same cold 512-token benchmark protocol (prefix cache reset per concurrency level, zero cached tokens, `seed=1234`, `temperature=1.0`, `min_p=0.005`, `top_k=-1`, `reasoning_effort="low"`, verified SM clocks >= 2,366 MHz on all four Sparks).

| Setup | 1s tok/s | 2s tok/s | 4s tok/s | 8s tok/s | 1s GPU ms/round | p95 TTFT ms (1 / 2 / 4 / 8) | 32K Cold Prefill | Model VRAM / Spark |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| vLLM (matched settings) | 26.0 | 40.0 | 67.0 | 107.0 | n/a | n/a | ~2,000 tok/s | 63.2 GiB |
| Base Flare (40 SMs, DCP=4) | 35.6 | 60.5 | 95.3 | 151.4 | 66.26 ms | 294 / 444 / 528 / 856 | 2,245 tok/s | 66.6 GiB |
| **Flare Lossless Flags + 48 SMs (5 sweeps)** | **38.5** | **60.9** | **100.3** | **161.1** | **60.73 ms** | **281 / 418 / 470 / 749** | **2,773 tok/s** | 66.8 GiB |
| Flare + `--gdp-quantization mxfp8` (initial 5 sweeps*) | 42.3 | 69.8 | 109.5 | 160.1 | 53.37 ms | 593 / 544 / 789 / 1131* | 2,922 tok/s | **65.2 GiB** |
| **Flare + `--gdp-quantization mxfp8` (clean restart, 3 sweeps)** | **44.6** | **69.2** | **111.4** | **169.5** | **53.10 ms** | **277 / 415 / 448 / 749** | **2,922 tok/s** | **65.2 GiB** |
| DGPP (same 4 Sparks, for reference) | 41.4 | 66.1 | 104.2 | 147.7 | 57.88 ms | 280 / 306 / 358 / 512 | ~2,080 tok/s | n/a |

*\*Note on initial post-export TTFT: Immediately after the 21-minute MXFP8 export, GPU prefill replay was already faster than the lossless build (`986-1,018 ms` vs `1,028-1,033 ms`), but host-side queue wait spiked transiently (`0.87-2.61 s`). After a clean restart of the four ranks, host queue wait normalized (`0.53-0.78 s`), p95 TTFT dropped to `277 / 415 / 448 / 749 ms`, and 8-stream throughput rose to `169.5 tok/s` (peak sweep `175.9 tok/s`).*

## Key Finding for DGX Spark Owners on Driver R580

On NVIDIA driver **R580** (`580.196.07`, CUDA 13.0), `smCoscheduledAlignment = 8`. By default, Flare's Ignition build reserves an 8-SM CUDA Green Context for the GPU KV-cache codec, leaving only **40 of GB10's 48 SMs** available for compute.

Passing **`--no-gpu-kv-codec`** from [NVIDIA/hyperflare-inference#1302](https://github.com/NVIDIA/hyperflare-inference/pull/1302) reclaims all **48 SMs (+20% compute SMs)** across every compiled graph. Verified directly via `flare inspect --graphs --json` across all four ranks:

- **Before (`40 SMs`):** `min_compute_sms` histogram `{1: 120, 6: 20, 8: 40, 28: 8, 36: 152, 40: 56}`
- **After (`48 SMs`):** `min_compute_sms` histogram `{1: 120, 6: 20, 8: 40, 36: 8, 44: 136, 48: 72}`

Combined with `--no-context-parallel` (dropping unnecessary ring gathers on TP4 where KV is only ~8.6 KB/tok/rank), this drove a **+23.5% to +30.2% jump in 32K cold prefill** (from 14.61 s down to 11.22 s, and `3,013 tok/s` on the 32,888-token needle check) alongside a **-5.5 ms/round** lossless decode gain.

## Exact Software Stack (Zero Custom Code)

Everything here uses upstream Flare repositories plus four open upstream pull requests and existing CLI flags:

- **Hardware:** 4x NVIDIA DGX Spark (GB10, SM121, 48 SMs, 128 GB unified LPDDR5X per node), switchless 4-node ConnectX-7 RoCE ring, driver `580.196.07` (CUDA 13.0)
- **Model checkpoint:** `mistralai/NemoChonk-Flash-422B-A24B-Preview` at revision `418b84aa0a1f4c912fe220f544f515a44b259389`
- **Flare Engine ([NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference)):**
  - Base: `459fef26`
  - PR [#1302](https://github.com/NVIDIA/hyperflare-inference/pull/1302) (`aaa88ef1`, by `abliter8-ai`): `--no-gpu-kv-codec` (pure Python `ignition/` change, no Rust rebuild needed)
- **Flare Recipes ([local-inference-lab/hyperflare-blackwell-recipes](https://github.com/local-inference-lab/hyperflare-blackwell-recipes)):**
  - Base: `main` at `92d9f7f3` (includes `#609` `--packed-prefill`, `#610`, `#614`, `#616`, `#617`, `#618`)
  - PR [#552](https://github.com/local-inference-lab/hyperflare-blackwell-recipes/pull/552) (`d8fdafdc`, by `aliasocracy`): `--lm-head-quantization bf12` (includes the TP4 per-rank `exp_lut` `compilation_variant` fix)
  - PR [#630](https://github.com/local-inference-lab/hyperflare-blackwell-recipes/pull/630) (`3c70eea0`, by `WynnD`): fresh-row conv rollback fix, shared h0 snapshot, MTP overlap
  - PR [#631](https://github.com/local-inference-lab/hyperflare-blackwell-recipes/pull/631) (`d27f6413`, by `WynnD`): bound-graph Blackwell PDL, exact IEEE-754 `_gated_rms_norm_mxfp8` precision fix, routed norm upgrade
  - *Compatibility note:* If pairing recipes `92d9f7f3` with pinned engine `459fef26`, revert unrelated Qwen3.8 video commit `9a2b6b55` (`#613`), which imports `VideoInputSpec` added in engine `#1316`. If you build engine `main` instead, no revert is needed.

## Reproducible Commands

### 1. Stage the repositories

```bash
# Engine (or use latest main once #1302 merges)
git clone https://github.com/NVIDIA/hyperflare-inference.git
cd hyperflare-inference
git checkout 459fef26
gh pr checkout 1302   # or cherry-pick / apply PR #1302 diff

# Recipes
git clone https://github.com/local-inference-lab/hyperflare-blackwell-recipes.git
cd hyperflare-blackwell-recipes
git checkout 92d9f7f3
# Apply PRs #552, #630, #631 (and revert 9a2b6b55 if staying on engine 459fef26)
```

Sync the staged checkouts to all four Sparks (`node0` through `node3` in ring order).

### 2. Export the 4-Spark core

**Fastest verified (`--gdp-quantization mxfp8`):**

Rank 0 (`node0`):
```bash
ignition export nemochonk-flash \
  --ranks 4 \
  --rendezvous <RANK0_IP>:29630 \
  --gpus 0 \
  --roce-ring \
  --packed-prefill \
  --lm-head-quantization bf12 \
  --draft-head-quantization nvfp4 \
  --no-context-parallel \
  --no-gpu-kv-codec \
  --gdp-quantization mxfp8 \
  --include-no-mtp \
  --autotune-effort default \
  --compile-workers 3 \
  --checkpoint-token-file /path/to/shared-token
```

Workers (ranks 1, 2, 3 on `node1`, `node2`, `node3`):
```bash
ignition join <RANK0_IP>:29630 \
  --rank <1|2|3> \
  --ranks 4 \
  --checkpoint-token-file /path/to/shared-token
```

**100% lossless target weights:** run the exact same command without `--gdp-quantization mxfp8`.

See [scripts/export_ring.sh](scripts/export_ring.sh) for a parameterized 4-node launcher using systemd memory guards (`MemoryMax=110G`, `MemorySwapMax=1G`).

### 3. Serve across the 4-Spark ring

Rank 0 (`node0`):
```bash
flare run <EXPORTED_CORE_PATH> \
  --roce-ring \
  --roce-proxy \
  --host 127.0.0.1 \
  --port 8889 \
  --embedding-table-storage ram \
  --rank 0 \
  --rendezvous <RANK0_IP>:29800 \
  --memory-limit=-12G \
  --kv-cache-limit 1048576
```

Workers (ranks 1, 2, 3):
```bash
flare run \
  --embedding-table-storage ram \
  --rank <1|2|3> \
  --rendezvous <RANK0_IP>:29800 \
  --memory-limit=-12G \
  --kv-cache-limit 1048576
```

See [scripts/serve_ring.sh](scripts/serve_ring.sh) for a parameterized launcher.

## Quality & Vision Verification

We gated both builds on text benchmarks, functional checks, and a balanced-order 640-pair solid-color vision test (5 colors x 2 resolutions `64x64` and `512x512` x 64 seeds, concurrency 8) specifically designed to catch subtle quantization regressions in the vision/GDP path.

### Text & Functional Benchmarks

| Check | Control (40 SMs) | Lossless Flags + 48 SMs | + `--gdp-quantization mxfp8` |
|---|---:|---:|---:|
| GSM8K (50) | 48/50 | 49/50 | **50/50** |
| Sandboxed HumanEval (40) | 38/40 | **39/40** | 38/40 |
| MATH-500 normalized (30) | 27/30 | **28/30** | 27/30 |
| Vision suite (15 real images) | 15/15 | 14/15 | **15/15** |
| 32K Needle retrieval (`32,888` tok) | PASS | PASS | **PASS** (`3,013 tok/s`) |
| Prefix cache restore (`19,381` tok) | PASS | PASS | **PASS** |
| Parallel tool calls & strict JSON schema | PASS | PASS | **PASS** |

### Balanced 640-Pair Solid-Color Vision Parity

| Build (N = 640 matched pairs) | Invented-Detail Flag | Color Synonym Miss | `64x64` Miss | `512x512` Miss | Exact Paired McNemar p vs Control |
|---|---:|---:|---:|---:|---|
| Fresh Control (40 SMs, BF16 GDP) | 172/640 (26.9%) | 89/640 (13.9%) | 45/320 (14.1%) | 44/320 (13.8%) | baseline |
| Lossless Flags + 48 SMs | 177/640 (27.7%) | 91/640 (14.2%) | 54/320 (16.9%) | 37/320 (11.6%) | `p = 0.775` (flag), `p = 0.928` (miss) |
| **+ `--gdp-quantization mxfp8`** | **181/640 (28.3%)** | **94/640 (14.7%)** | **58/320 (18.1%)** | **36/320 (11.2%)** | **`p = 0.575` (flag), `p = 0.723` (miss)** |

Direct Lossless vs MXFP8 comparison: `p = 0.825` (flag) and `p = 0.848` (color miss). No polarity flip on neutral gray (`gray=75` vs `blue=69`). Paired with `#631`'s exact IEEE-754 `_gated_rms_norm_mxfp8` precision fix, `--gdp-quantization mxfp8` passed both text and vision parity cleanly while saving 1.6 GiB VRAM per Spark.

## Cold Prefill Scaling (Zero Cached Tokens, 3 Cold Reps)

| Setup | 2K Prompt | 8K Prompt | 32K Prompt |
|---|---:|---:|---:|
| Base Flare (40 SMs, DCP=4) | 2,245 tok/s | 2,199 tok/s | 2,245 tok/s |
| Lossless Flags + 48 SMs | 2,583 tok/s (+15.0%) | 2,746 tok/s (+24.9%) | 2,773 tok/s (+23.5%) |
| **+ `--gdp-quantization mxfp8`** | **2,574 tok/s (+14.7%)** | **2,884 tok/s (+31.1%)** | **2,922 tok/s (+30.2%)** |

*Why prefill tops out near ~3K tok/s on a 4-Spark ring:* Mistral 5 Flash executes 128 BF16 TP4 AllReduces per token (1.72 MB/token per rank across the 4-node ring), which creates a network-bound ceiling around 2.5K to 3.0K tok/s regardless of trunk weight precision.

## Credits

- **NVIDIA Flare / Hyperflare** ([NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference)) and **Local Inference Lab** ([local-inference-lab/hyperflare-blackwell-recipes](https://github.com/local-inference-lab/hyperflare-blackwell-recipes))
- **`abliter8-ai`** for Engine PR [#1302](https://github.com/NVIDIA/hyperflare-inference/pull/1302) (`--no-gpu-kv-codec`)
- **`aliasocracy`** (Jeremy Blankenship) for Recipes PR [#552](https://github.com/local-inference-lab/hyperflare-blackwell-recipes/pull/552) (`--lm-head-quantization bf12` + TP4 `exp_lut` fix)
- **`WynnD`** (Wynn Drahorad) for Recipes PRs [#630](https://github.com/local-inference-lab/hyperflare-blackwell-recipes/pull/630) and [#631](https://github.com/local-inference-lab/hyperflare-blackwell-recipes/pull/631)
- **Mistral AI** for `NemoChonk-Flash-422B-A24B-Preview`

## License

MIT. Benchmarks and orchestration scripts were assembled and verified with Hestia (for Chris Swenor).
