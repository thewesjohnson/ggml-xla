# RFC: `ggml-xla`, TPU Kernels Written in C++ (Part 2 of 2)

Every number below is measured on Cloud TPU v5e and v6e and is reproducible through
[notebooks/ggml_xla_tpu_quickstart.ipynb](../notebooks/ggml_xla_tpu_quickstart.ipynb). Anything not yet measured is
marked "pending". Part 1, the translator, is in [01_translator_rfc.md](01_translator_rfc.md).

## Summary

The translator (part 1) lowers `llama.cpp`'s graph to StableHLO, and XLA's own fusions execute it. Two operations need
custom TPU kernels to perform well: multiplying by weights kept packed in HBM (2-bit, 4-bit, and 8-bit blocks unpacked
in on-chip VMEM rather than stored as `bf16`) and attention over a paged, per-stream cache. On TPUs, a custom kernel is
a Mosaic body, normally written in Python with JAX Pallas and lowered by JAX.

The kernels are optional. Without them (`GGML_XLA_DECODE_ONCE=off`), the backend runs every model with `bf16` weights
and plain XLA attention. The headline `vLLM-TPU` comparison in part 1 (decode 2.0x to 2.5x `vLLM-TPU` on one chip) uses
no custom kernel. Packed quantized matmul kernels are enabled by default when `libtpu` is loaded (and off on CPU-PJRT),
while paged attention remains opt-in. The pure StableHLO fallback stays intact pending the Mosaic stability question
below.

`ggml-xla` emits these Mosaic bodies directly in C++ as text accepted by `libtpu`, with no JAX or Python at build or
run time. Each C++ emitter is verified byte for byte against JAX's lowering of the matching Pallas kernel, then
validated on TPU hardware for parity and throughput.

| kernel | weights or job | check against JAX | on the chip |
|---|---|---|---|
| `q2p` | `Q2_0` (2-bit ternary) | 0.0 bit-exact error across 131,072 weights | Bonsai 2.5 27B fits 1x `v6e-1` (~10.5 GB), 296.3 tok/s at `B=64`, 6,151/6,151 bit exact |
| `q4p` | `Q4_0` | 78 of 78 files byte equal | text 6,148 / 6,148, speed matches JAX files |
| `i8p32`, `i8p16` | `Q8_0`, `Q6_K`, `Q5_K`, `NVFP4` (int8 + `bf16` scales) | 30 of 30 files byte equal | `Q8_0` decode 1.09 to 1.28x `vLLM-TPU` `bf16`, `NVFP4` 8B 58.5 tok/s at 1 stream |
| `q4a`, `q4a1024` | `Q4_K` | 30 of 30 files byte equal | Gemma 4 26B-A4B fits 1x `v6e-1` (749.7 tok/s at `B=64`), decode 1.01 to 1.21x `bf16` |
| `rpa2`, `rpa2d` | prefill and decode paged attention (opt-in) | 113 of 113 bodies, held-out group sizes 3, 5, 6, 7 | text matches JAX files, same speed |

## Why C++, Not Pallas at Run Time

- **One library, no Python:** The translator's goal is a single `.so` loaded by `llama.cpp`. Lowering kernels with JAX
  at run time would bring JAX, a Python interpreter, and its version churn into every deployment.
- **Ahead-of-time kernel tables do not cover every shape:** A kernel body depends on rows, tiles, heads, and pages. Real
  models and batch mixes request shapes outside any prebuilt table. Emitting in C++ covers every shape encountered.
- **JAX lowering changes across releases:** JAX 0.11.2 switched output from text to bytecode and stopped emitting
  identity casts. Owning the C++ emitter decouples inference from JAX release changes, while byte checks flag when JAX
  itself shifts.

## Design

- **`mosaic_emit.h` (123 lines):** Minimal builder for Mosaic's generic MLIR form. Emits ops in program order with
  inline constants and MLIR value numbering so output can be compared byte for byte.
- **`mosaic_qmatmul.h` (351 lines):** Packed quantized matmul emitters. One body per kernel family, parameterized by
  rows, tiles (`tk`, `tn`), packed rows, and grid. Weights are packed once on the host in parallel at load time
  (reducing Gemma 4 E2B upload time from 14.3 s to 2.7 s).
  - **`q2p` (native 2-bit ternary):** Packs 4 ternary `Q2_0` weights per byte (`0.375 B/wt`, 5.3x smaller than `bf16`
    and 3.0x smaller than `i8p`). Wired for both 2D `MUL_MAT` and 3D MoE `MUL_MAT_ID`.
  - **`q4a1024` (K-padded `Q4_K`):** Odd multiples of 256 (such as Gemma 4 `K=2816`) previously fell back to `tk=256`,
    where 32-row VMEM alignment padded 8 scale rows to 32 across 8 planes (`1.50 B/wt`, 75% zeros). Padding 3D `q4a` to
    `tk=1024` (`2816` to `3072`) cuts `ffn_gate_up_exps` from 726 to 396 MiB per layer, saving 9.9 GB of HBM and 45.5%
    of HBM bandwidth.
  - **Unified `i8p16` with `bf16` scales:** Maps `Q5_K`, `Q6_K`, `Q8_0`, and `NVFP4` onto `i8p16` for `UD-*` layer
    template sharing, using 2-byte `bf16` scale planes instead of 4-byte `f32` (`1.25` to `1.125 B/wt`, halving VPU
    scale-unpack ops and saving about 3.2 GB on Qwen4 35B-A3B).
- **`rpa_struct.h` (535 lines), `mosaic_rpa.h`:** Structured emitter for ragged paged attention covering page loops,
  KV-head pair blocks, and odd-group widening as code rather than a fitted template. Matches earlier templates across
  all 1,080 in-range files and extends decode past 8 sequences.
- **Graph splice and multi-chip sharding:** The translator emits a `tpu_custom_call` carrying the Mosaic body in
  `backend_config` wherever a matching `MUL_MAT`, `MUL_MAT_ID`, or flash attention pattern appears. For `TP>1`, per-chip
  Mosaic calls are wrapped in `sdy.manual_computation`, slicing `[Tp, N]` to `[Tc, N]` before `all-reduce` (cutting
  `B=1` ICI bytes by 16x). Any unmatched op stays on XLA fusions, so each kernel family can be toggled independently.

## Results

- **Fitting 26B to 27B models on a single 32 GB `v6e-1` chip:** `q2p` fits Bonsai 2.5 27B (`Q2_0`) in about 10.5 GB
  (296.3 tok/s at `B=64`, 6,151/6,151 bit-exact CPU parity, 0.09 to 0.11 s warm load). `q4a1024` fits Gemma 4 26B-A4B
  (`UD-Q4_K_M`) on one `v6e-1` chip (749.7 tok/s at `B=64`, under 1% formatting overhead in `xspace`).
- **Scaling to 176B on `v6e-4`:** 3D MoE `q2p` combined with host-offloaded Engram tables runs Qwen3.8-Flash-Next
  (125B MoE + 51B Engram, `Q2_0`, 66.4 GB) on 4 chips at 100.3 pp / 26.47 tg (`B=1`) and 273.8 pp / 109.97 tg (`B=8`).
- **Lower memory bandwidth on small models:** Block-quantized weights unpacked in VMEM read 2.0x faster than `bf16`
  weights. Single-stream cold decode improves from 124.1 to 164.3 tok/s on Gemma 4 E2B `Q4_0` and from 68.3 to
  79.8 tok/s on E4B `Q6_K`.
- **Comparison against `vLLM-TPU` (`Qwen3-1.7B`, warm rows):** `Q8_0` through `i8p` decodes at 1.09, 1.12, 1.22, and
  1.28x `vLLM-TPU`'s `bf16` at 1, 8, 64, and 256 streams (compared to 0.89 to 1.27x for `ggml-xla`'s `bf16` path).
  Prefill is 1.37, 1.04, 0.92, and 0.74x.
- **Prefill compute:** `i8p`'s matmul reaches about 164 TFLOPS versus 89 TFLOPS for XLA's three-pass fusion. With
  single-pass `bf16` (default), the two are close.
- **Serving models that do not fit in `bf16`:** An 8B `NVFP4` model serves on one `v5e` chip at 58.5, 437.8, and
  2,302 tok/s decode at 1, 8, and 64 streams. `bf16` requires 15.77 GB on a 15.75 GB chip and fails to compile.

## What Did Not Work

- **Double-buffered unpack:** Unpacking tile `s` while the MXU multiplies tile `s - 1` across two VMEM buffers ran 6 to
  46% slower at every size. Writing unpacked `bf16` tiles to VMEM and reading them back cost more than any overlap
  gained. Inspecting compiled bundles is needed to see whether VPU and MXU overlap at all.
- **Split `q4a` weights:** Keeping one weight copy for prefill and a separate copy for decode was rejected because it
  doubles HBM usage.

## Costs

- **Compile time:** Custom kernels compile more slowly than plain XLA. Cold compile for `Qwen3` `Q8_0` through `i8p`
  takes 104.2 s versus 12.9 s for `bf16`, and attention kernels add minutes (494 s versus 46 s to first token). A
  persistent compile cache reduces warm start to 8.1 s monolithic (and 0.09 to 0.38 s with layer template sharing),
  compared to `vLLM-TPU`'s 91.1 s warm start. Compile time is reported separately from throughput in every measurement.
- **Upkeep:** Each emitter must track Mosaic's dialect across `libtpu` releases. One kernel build ran cleanly across
  `libtpu` 0.0.50, 0.0.53.1, and 0.0.54, and byte checks against JAX's lowering catch dialect drift.

## Decision Points

- **Default promotion:** Packed matmul kernels (`GGML_XLA_DECODE_ONCE=pallas` and `GGML_XLA_Q4A=1`) are default on when
  `libtpu` is loaded because they are required to fit 26B to 176B quantized models on 1 to 4 chips, while
  `GGML_XLA_DECODE_ONCE=off` preserves a clean pure StableHLO fallback. Paged attention (`GGML_XLA_RPA_EMIT=1`) remains
  opt-in: warm runs tie plain XLA at 1 and 8 streams without a win yet, and text diverges from CPU at 6,139 of 6,322
  characters.
- **Single kernel for prefill and decode (Marlin style):** Decode is faster with fewer weight bytes, while prefill is
  compute bound and pays the unpack cost. Recommendation: iterate on single-kernel designs guided by compiled bundle
  inspection rather than duplicating weights in HBM.
- **Type-aware loader:** Keep each tensor packed where a kernel exists, otherwise load it in the cheapest form the chip
  executes (`int8` before `bf16`).
- **JAX as a test reference:** Keep JAX strictly in the offline test path, never at run time. Where JAX cannot lower a
  shape (such as head dim 256 prefill), the kernel stays disabled for that shape.

## Questions for Reviewers

- **Google (Mosaic, `libtpu`):** Is the `stable_mosaic` text form a supported input for `libtpu`, or an implementation
  detail of current releases? Is there a versioned contract for it?
- **`llama.cpp`:** Do C++ kernel emitters belong in a backend's source tree, or should kernels ship as external data
  files that a backend loads?
- **Both:** Is byte equality to JAX's lowering the right verification bar for an emitter given that JAX's own output
  changes across releases?

## Reproduce

See [notebooks/ggml_xla_tpu_quickstart.ipynb](../notebooks/ggml_xla_tpu_quickstart.ipynb) and
[README.md](../README.md) for end-to-end TPU reproduction steps.
