# RFC: `ggml-xla`, Stock `llama.cpp` on TPU (Part 1 of 2: The Translator)

Every number below is measured on Cloud TPU v5e and v6e and is reproducible through
[notebooks/ggml_xla_tpu_quickstart.ipynb](../notebooks/ggml_xla_tpu_quickstart.ipynb). Anything not yet measured is
marked "pending". Part 2, the C++ kernel emitter, is in [02_kernels_rfc.md](02_kernels_rfc.md).

## Summary

`ggml-xla` is a `ggml` backend that runs `llama.cpp`'s compute graph on a TPU through XLA. It builds as one loadable
library (`GGML_BACKEND_PATH=libggml-xla.so`) for unmodified `llama.cpp`. There is no fork, no JAX or Python at run
time, and no per-model port. The backend translates the graph `llama.cpp` hands it into StableHLO, compiles it once per
graph structure through the PJRT C API on `libtpu`, and keeps weights and KV cache on the device.

On `Qwen3-1.7B` (256 streams, 128 prompt and 128 generated tokens per stream, warm rows, both stacks on the same Google
Cloud TPU VM, `vLLM-TPU 0.34.0`), `vLLM-TPU` samples on the chip. It compares directly with the token-only rows (an
optional `llama.cpp` change, ready and not yet posted). Unmodified `llama.cpp`, which returns every sequence's logits
to the host, is shown in brackets. Tokens per second:

| Hardware | `ggml-xla` decode | `vLLM-TPU` decode | `ggml-xla` prefill | `vLLM-TPU` prefill |
|---|---:|---:|---:|---:|
| v5e, 1 chip | 10,433 (7,341) | 5,166 | 35,115 | 45,327 |
| v5e, 4 chips | 16,016 (8,551) | 12,561 | 45,232 | pending |
| v6e, 1 chip | 16,273 (12,570) | 6,532 | 60,053 | 127,230 |
| v6e, 4 chips | 20,014 (11,176) | 19,626 | 62,742 | 207,938 |

Decode leads on one chip (2.0x on v5e and 2.5x on v6e). On four chips it leads on v5e (1.28x) and ties on v6e. Prefill
trails by 1.3x to 3.3x. End to end for this shape, one v6e chip finishes in half `vLLM-TPU`'s time (2.56 s versus
5.24 s). On four v6e chips, `vLLM-TPU` finishes first (1.83 s versus 2.16 s). Prefill profiling explains the gap:
prefill is device bound, the cache write is 17% of a call on one chip, and on four chips neither the cache write nor
the matmuls shrink as expected (see "Where the ceiling is").

Correctness: `test-backend-ops` passes on the chip as upstream runs it with 5,155 OK, 0 FAIL, and 19,802 unsupported.
Added ops (`SILU`, `SOFTPLUS`, `LOG`, `REPEAT`, `L2_NORM`, masked `SOFT_MAX`, multi-section `ROPE`) also pass with
0 FAIL. Greedy text matches `llama.cpp`'s CPU backend at 1, 2, and 4 chips on v5e and v6e across every tested model,
diverging only at near ties in 2-bit weights (`Q2_0`, 6,080 of 6,267 characters on Qwen3).

Startup from process start to first token is 9.9 s warm and 20.8 s cold without `llama.cpp`'s unified cache (`-kvu`),
compared to `vLLM-TPU`'s 91.1 s warm and 236.6 s cold. With `-kvu` and monolithic compilation, a cold compile cache
takes 20 minutes at 64 streams and 35 minutes at 256 streams (see below). With layer template sharing (`BY_LAYER=1`,
default on TPU), large models load in 0.09 to 0.38 s warm.

**What is optional.** The backend runs every model without TPU kernels (`GGML_XLA_DECODE_ONCE=off`): weights upload as
`bf16` and attention runs as plain XLA. On TPU (`libtpu`), packed quantized matmul kernels (part 2) are enabled by
default, while paged attention remains opt-in. Multi-chip sharding and on-chip sampling are configurable flags.
Hardened user flags are documented in [README.md](../README.md).

## Why

- `llama.cpp` runs nearly every open model and quantization the day it lands on CPUs, CUDA, Metal, Vulkan, SYCL, and
  OpenVINO, but has no TPU backend in tree. TPU serving today requires vLLM, SGLang (`tpu-inference`), JetStream, or
  MaxText, each with a per-model port (`vllm-project/tpu-inference` currently ships 16 JAX model files across 8
  families and cannot load GGUF).
- A backend at the graph level covers all 191 architectures in `llama.cpp`'s `src/llama-arch.h` for the price of their
  ops. Models verified against CPU text include Qwen3 (0.6B, 1.7B), Qwen2.5 1.5B, LFM3 (ShortConv), Gemma 4 (E2B, E4B,
  and 26B-A4B with GELU, softcap, per-layer embeddings, and MoE), Bonsai 2.5 27B (`Q2_0`), Qwen4 35B-A3B (Gated Delta
  Net + MoE), Inkling 2 Mini (SWA + MoE), Qwen3.8-Flash-Next (176B: 125B MoE + 51B Engram, `Q2_0`), and an 8B model in
  NVFP4.
- Any model that runs correctly in `llama.cpp` is checked node by node against the CPU reference. For example, a manual
  LFM3 port to `vLLM-TPU` ran at 11,918 tok/s while producing garbage output, whereas the same model through
  `llama.cpp` matches CPU text.
- Weight formats land with upstream `llama.cpp`: `Q2_0` and `NVFP4` ran immediately after syncing to upstream master
  (`767a4df`) with a single `supports_op` update.

## Prior Art

Two other out-of-tree `llama.cpp` TPU backends use the same path (ggml graph to StableHLO through PJRT C API on
`libtpu`):

- **ggml-tpu** (github.com/xbill9/ggml-tpu, 2026-11-19): Gemma 4 E2B `Q4_0`, single request. Measured beside `ggml-xla`
  on one VM, both match CPU text. `ggml-tpu` requires flash attention off and recompiles per prompt length. Neither
  entry reports multi-stream throughput for it.
- **ggml-cloudtpu** (freesilicon/freetpu #16, #18, 2026-11-22): `test-backend-ops` 454/454 including K-quant `MUL_MAT`
  and `FLASH_ATTN_EXT`, Llama-3.1-8B `Q4_K_M` at 4,685 pp512 and 33.25 tg64, with multi-chip (`v6e-8`) in progress.

`ggml-cloudtpu`'s op coverage is the closest and also targets multi-chip execution. Reviewers should weigh both designs.

What `ggml-xla` adds: a direct comparison against `vLLM-TPU` at 1 to 256 streams on v5e and v6e, pure C++ Mosaic VMEM
kernels for packed quantized weights (part 2), device-side flash attention, 9x faster startup than `vLLM-TPU` without
`-kvu`, multi-chip execution with CPU text parity, 0 FAIL on upstream `test-backend-ops`, large-model validation up to
176B, and XSpace trace analysis behind each optimization.

What `ggml-xla` lacks: multi-chip scaling parity with `vLLM-TPU` (1.54x on 4 chips versus 2.5x). Under the internal
`GGML_XLA_TEST_WEIGHTS=1` mode, quantized `MUL_MAT` passes on every type and path, and `MUL_MAT_ID` passes skipped-slot
cases except one `q8_0` case at 65,536 tokens. `GET_ROWS` and `CPY` miss a `1e-7` tolerance because of `bf16` storage
(102 FAIL in that mode, 0 FAIL in upstream mode).

## Design

```
llama.cpp (unmodified, 767a4df)
 -> ggml backend API: supports_op, graph_compute, device buffers
   ggml-xla.cpp (1,815 lines)    device buffers, module cache, PJRT calls, profiling
   ggml_stablehlo.h (2,800 lines) ggml graph to StableHLO text, one op at a time
   mosaic_*.h, rpa_struct.h     TPU kernels emitted as Mosaic text in C++ (part 2)
 -> PJRT C API -> libtpu.so
```

- **Placement:** Registers as a GPU-type device with its own buffers. Offloaded weights and KV cache stay on the TPU.
  Each call updates its output tensors in place on the device, returning only logits (or sampled tokens) to the host.
- **Compilation and caching:** Executables are keyed on graph structure without source locations, so graphs differing
  only in tensor names share one compiled binary. Attention windows are bucketed by KV length for decode reuse. A
  persistent disk cache (`GGML_XLA_CACHE`) turns 201 s of cold compile into 3.7 s, and layer template sharing
  (`GGML_XLA_BY_LAYER=1`, default on TPU) brings warm load times down to 0.09 to 0.38 s on 26B to 27B models.
- **Precision:** Uses one `bf16` pass per matmul by default (KL divergence from CPU `f16` logits is 0.00014 versus
  0.000094 for three passes and 0.0025 for `Q8_0` weights, lifting prefill by 25 to 60%). `GGML_XLA_PRECISION=HIGH`
  selects three passes.
- **Quantized weights:** On TPU (`libtpu`), `GGML_XLA_DECODE_ONCE=pallas` and `GGML_XLA_Q4A=1` are enabled by default
  so `Q2_0`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, and `NVFP4` stay packed in HBM and unpack in VMEM (part 2).
  `GGML_XLA_DECODE_ONCE=bf16` or `off` remains a pure StableHLO fallback (and is the default on CPU-PJRT).
- **Cache layout and writes:** KV caches are stored in `[cells, kv heads, head dim]` with 2D row-aligned writes,
  eliminating `dynamic-update-slice` overhead (cutting Bonsai `B=32` write overhead from 12.31 ms to 0.00 ms).
- **Unified cache (`-kvu`):** `llama.cpp` passes per-stream cells as a `kv_rows` table. When the host detects the
  standard decode stride (shared prompt followed by one cell per stream per step), attention reads the cache in place
  as a strided grid (`GGML_XLA_KVU_STRIDE=2`, default). Otherwise it falls back to the row copy (`=0`).
  `GGML_XLA_KV_HEADMAJOR=1` (single chip, opt-in) stores the cache head major to avoid relayouts.
- **Multi-chip (`TP>1`):** `GGML_XLA_TP=N` shards by heads with two all-reduces per layer, K and V split across the
  cache, and vocabulary-sharded logits with per-chip greedy argmax. Slicing `[Tp, N]` to `[Tc, N]` before all-reduce
  cuts `B=1` ICI traffic by 16x and avoids XLA SPMD `all-reduce-scatter` failures on Qwen4. Validated on 1, 2, and 4
  chips of GCP v5e and v6e. `attn_k` and `attn_v` projections are not yet split by heads.
- **Host table offload:** Large embedding tables such as Qwen3.8-Flash-Next's 51B Engram table stay in host RAM
  (`HOST_TABLES=1`, default), keeping HBM available for active MoE weights and KV cache.
- **Sampling:** `llama.cpp` backend samplers (`-bs`, greedy and top-k) run on the TPU and pass `test-backend-ops`.
  Stock `llama.cpp` still copies full logits rows back to the host (155.6 MB per step at 256 streams). A small optional
  `llama.cpp` patch (30 to 60 lines plus test) returns only the sampled token ID.
- **Correctness and profiling tools:** `GGML_XLA_RECORD` dumps subgraphs with CPU reference outputs for local CPU-PJRT
  verification before running on a TPU. `GGML_XLA_PROFILE` writes host phase timings and XSpace traces.

## Results

### 1. Large-Model Validation (26B to 176B, No Per-Model Code)

All runs use unmodified `llama.cpp` with `-ngl 99 -dev XLA -fa on --no-repack -ctk bf16 -ctv bf16` and default TPU
flags:

| Model (Arch / Quant) | Hardware | `B=1` (`pp / tg`) | `B=32` (`pp / tg`) | Peak Batch (`pp / tg`) | Warm Load | Parity |
|---|---|---:|---:|---:|---:|---|
| **Gemma 4 26B-A4B** (`UD-Q4_K_M`, `q4a1024`) | **`v6e-1`** | `823.9 / 57.25` | `2,286.0 / 541.24` | `B=64`: `2,315.7 / 749.74` | `0.22 to 0.28 s` | Matches ref |
| **Gemma 4 26B-A4B** (`UD-Q4_K_M`, `q4a1024`) | `v5e-4` | `937.3 / 45.47` | `3,643.7 / 1,025.05` | `B=64`: `3,781.4 / 1,373.19` | `0.29 to 0.38 s` | Matches CPU |
| **Gemma 4 26B-A4B** (`UD-Q4_K_M`) | `v6e-4` | `1,133.2 / 64.50` (`84.7` mono) | `3,550+ / 1,180.4` | `B=256`: **`4,660.8 / 2,794.25`** | `0.18 to 0.23 s` | Matches CPU |
| **Bonsai 2.5 27B** (`Q2_0` 2-bit ternary `q2p`) | **`v6e-1`** | `866.2 / 33.48` | `2,108.2 / 258.98` | `B=64`: **`1,761.8 / 296.34`** | `0.09 to 0.11 s` | **6,151/6,151 bit exact** |
| **Bonsai 2.5 27B** (`Q2_0` `q2p`/`q4p`) | `v5e-4` | `970.5 / 32.84` | `1,135.2 / 171.22` | `B=8`: `1,248.8 / 193.60` | `0.13 to 0.16 s` | **6,151/6,151 bit exact** |
| **Qwen4 35B-A3B** (GDN+MoE, `UD-Q4_K_M`) | `v5e-4` | `149.8 / 29.87` | N/A | `B=8`: **`486.9 / 149.96`** | `1.69 to 3.39 s` | 6,343/6,345 CPU match |
| **Inkling 2 Mini** (SWA+MoE, `UD-Q4_K_M`) | `v6e-4` | Verified | Verified | Verified | `~0.2 s` | 6,303/6,305 CPU match |
| **Qwen3.8-Flash-Next** (176B: 125B MoE+GDN + 51B Engram, `Q2_0`, 66.4 GB) | `v6e-4` | **`100.3 / 26.47`** | *(HBM ceiling at `B=32`)* | `B=8`: **`273.8 / 109.97`** (`xspace`: 2.4% fmt) | `2.55 to 5.34 s` | Coherent `<think>` parity |

**Serving economics (Spot):** Gemma 4 26B-A4B on `v6e-1` ($0.81/hr) runs at **$0.097/1M input** and **$0.300/1M
output** (`3.55x` better tok/s per dollar than `v6e-4` at `B=1`). Bonsai 2.5 27B on `v6e-1` outperforms 4-chip `v5e-4`
at peak batch (`296.3` vs `193.6 tok/s`) at **$0.128/1M input** and **$0.759/1M output**.

### 2. Single-Chip Stream Scaling vs `vLLM-TPU 0.34.0` (`Qwen3-1.7B`, `v5e-1`)

Like-for-like warm comparison on the same `v5e-1` chip (before token-only sampling and the 4,096-token prompt batch),
showing `ggml-xla` over `vLLM-TPU` tok/s:

| streams | decode, bf16 weights | decode, Q8_0 weights | prefill, bf16 weights | prefill, Q8_0 weights |
|---|---|---|---|---|
| 1 | 172.5 / 193.8 (0.89) | 210.5 (1.09) | 18,252 / 13,836 (1.32) | 18,983 (1.37) |
| 8 | 1,172 / 1,278 (0.92) | 1,427 (1.12) | 34,500 / 29,775 (1.16) | 30,916 (1.04) |
| 64 | 4,804 / 4,046 (1.19) | 4,927 (1.22) | 32,650 / 34,387 (0.95) | 31,540 (0.92) |
| 256 | 6,577 / 5,197 (1.27) | 6,634 (1.28) | 33,583 / 42,744 (0.79) | 31,509 (0.74) |

At 1 and 8 streams, `bf16` decode trails slightly (0.89 and 0.92) because of fixed per-step host costs, while packed
`Q8_0` weights already lead (1.09 and 1.12).

## Where the Ceiling Is

- **Decode at 1 and 8 streams:** Short steps expose fixed host overhead: logits copied back to the host every step and
  `llama.cpp` loop overhead between calls. Packed weights already lead at these batch sizes, showing that weight
  bandwidth dominates.
- **Prefill (trails 1.3x to 3.3x on small dense models):** A 4,096-token microbatch lifts 256-stream prefill 21% on one
  chip and 32% on four, but `vLLM-TPU` still leads across chip counts. A warm 4,096-token prefill trace shows:
  - One v5e chip: 111.65 ms device time per call versus about 90 ms for `vLLM-TPU`. Matmuls take 74.4 ms (67%), the
    cache write takes 19.3 ms (17%, a row-by-row scatter), and flash attention takes 13.5 ms (12%). Host work is a few
    percent.
  - Four chips: 78.6 ms per chip (1.42x speedup over one chip). The cache write does not shrink (18.9 ms because
    `attn_k` and `attn_v` stay whole on every chip) and matmuls scale 1.36x rather than 4x. `ffn_out` takes 0.81 ms
    per chip versus 0.70 ms on one chip, indicating about 0.64 ms per layer in `f32` all-reduce overhead.
  - Next targets: test `bf16` all-reduces with parity checks, compute contiguous cache write runs on the host (device
    side branching lost 5x because XLA copied the cache), and profile the v6e prefill gap.
- **Host overhead per step:** At 256 streams with `-kvu`, about 14 ms of a 46 ms step is host time (6.3 ms logits
  download, 4.9 ms `llama.cpp` between calls, 2.4 ms input prep). On four chips with token-only sampling, a 14.9 ms
  step spends about 8.5 ms in execute (including 1.5 ms in `f32` all-reduces), 3.1 ms in download, and 2.4 ms in
  `llama.cpp`. That 5.5 ms host floor does not shrink as chips are added.
- **Monolithic `-kvu` cold compile:** Monolithic compilation builds 28 modules at 256 streams (about 74 s each, 2,089 s
  total on an empty cache) versus `vLLM-TPU`'s 236.6 s. Layer template sharing (`BY_LAYER=1`, default) avoids this on
  large models. Parallel compilation is not implemented yet.
- **Streams:** `llama.cpp` caps sequences at 256 (`LLAMA_MAX_SEQ`). Contiguous-cache attention scales with stream count,
  making paged or ragged KV cache important at high concurrency.
- **Single-chip memory:** An 8B `bf16` model does not fit on a 16 GB v5e chip (15.77 GB required versus 15.75 GB
  available). Packed quantized weights fit and serve on one chip.

## Decision Points

- **Upstream or out of tree:** Keep out of tree as a dynamic backend until multi-chip and `test-backend-ops` pass, then
  propose upstream following the `ggml-openvino` pattern (graph lowering to a compiler IR). Both prerequisites are now
  met.
- **Token-only greedy sampling:** An optional `llama.cpp` change is built and verified on CPU and TPU and would remove
  logits transfer overhead if accepted upstream.
- **Paged KV:** `llama.cpp` supports continuous batching but has no backend paged-attention interface. Recommendation:
  mature ragged attention inside `ggml-xla` first, then propose a `llama.cpp` interface backed by measured requirements.
- **Benchmark claims:** Report like-for-like rows (`bf16` against `bf16`) alongside clearly labeled quantized rows, with
  all throughput rows measured warm and compile times reported separately.
- **Defaults:** Single-pass `bf16` matmuls (`HIGH` as a flag) and strided `-kvu` attention reads (`=0` row copy as a
  flag).

## Proposal: What Comes Next

1. **Decode at 1 and 8 streams:** Profile single-stream host and device phases and remove the largest fixed costs.
2. **Prefill:** Implement host-computed cache write runs, shard `attn_k` and `attn_v` by heads on multi-chip, and
   profile v6e prefill.
3. **Op tests:** Upstream mode passes with 0 FAIL. Remaining items under test-weights mode are `bf16` tolerance checks
   and the 65,536-token `MUL_MAT_ID` case.
4. **Multi-chip:** Reduce 4-chip host time, evaluate `bf16` all-reduces, shard `attn_k`/`attn_v`, and validate 8-chip
   (`v5e-8` / `v6e-8`) execution.
5. **Large-model comparisons:** Run direct same-VM comparisons against `vLLM-TPU` on overlapping architectures such as
   Gemma 4.
6. **Quantization and KV extensions:** Add `q8_0` KV cache (`SET_ROWS` quantize on write, dequant on read) and a
   general LUT VMEM kernel for odd codebook quants (`iq3_s` and `iq4_xs`).
7. **Code structure:** Formatted with `llama.cpp`'s `.clang-format`. Remaining cleanup is splitting large translator
   dispatch functions into smaller tables.

## Questions for Reviewers

- **Google:** `ggml-xla` loads the `libtpu` installed by each user (`pip install libtpu` or the TPU VM image), matching
  `jax[tpu]`, and never redistributes it. Is that the intended distribution model for an open-source `llama.cpp`
  backend, and may a `llama.cpp` container image install `libtpu` at build time? How stable is the PJRT C API across
  `libtpu` releases? Is `v5e-8` or `v6e-8` access available for 8-chip validation?
- **`llama.cpp`:** Should this live in tree like `ggml-openvino` or out of tree as a dynamic backend? What should a
  paged-KV interface between `llama.cpp` and a backend look like?
- **Both:** Is the benchmark methodology (same chip, same model, warm rows, startup reported separately) appropriate?

## Risks and Limits

- **`libtpu` terms:** `libtpu`'s LICENSE defines it as "Software" under each user's Google Cloud agreement. General
  Software Terms 3(a) is non-sublicensable and non-transferable for use on the customer's own systems, so `ggml-xla`
  never bundles or redistributes `libtpu`. Each user installs it under their own terms (read 2026-12-13). The backend
  calls `libtpu` strictly through the public PJRT C API (ToS 3.3(b)).
- **Precision:** Single-pass `bf16` by default. Near ties can diverge in 2-bit weights.
- **Scope:** Text LLMs only.
- **Hardware coverage:** Measured on GCP v5e (1 and 4 chips) and v6e (1 and 4 chips). `Qwen3-1.7B` carries the direct
  `vLLM-TPU` comparison so far. No v7 or 8-chip runs yet.

## Reproduce

A self-contained Colab and Cloud TPU quickstart using public HuggingFace GGUFs is in
[notebooks/ggml_xla_tpu_quickstart.ipynb](../notebooks/ggml_xla_tpu_quickstart.ipynb).
