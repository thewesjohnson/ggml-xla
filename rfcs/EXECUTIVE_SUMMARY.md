# `llama.cpp` on Cloud TPU (Executive Summary)

Every number below is measured on Cloud TPU v5e and v6e and is reproducible through the [quickstart notebook](../notebooks/ggml_xla_tpu_quickstart.ipynb). Technical details live in two RFCs: the translator ([01_translator_rfc.md](01_translator_rfc.md)) and the pure C++ TPU Mosaic kernels ([02_kernels_rfc.md](02_kernels_rfc.md)).

## The Problem

Serving a model on Cloud TPU today requires a Python serving stack such as vLLM-TPU (`tpu-inference`), JetStream, or MaxText. `vllm-project/tpu-inference` currently ships **16 JAX model files across 8 model families** (`llama3`, `llama4`, `qwen2`, `qwen3`, `gemma4`, `deepseek_v3`, `gpt_oss`, `dflash`). It has no native `qwen4`, no `Q2_0` ternary support, and cannot load GGUF because vLLM's GGUF path requires CUDA or ROCm.

The largest open model ecosystem runs on `llama.cpp` and GGUF (Ollama, LM Studio, and downstream tooling). It covers **191 architectures** in `src/llama-arch.h` and lands Day-0 with new quantizations on CPUs and major GPUs, with no upstream path onto Cloud TPU. When those workloads move to the cloud, they default to GPUs.

## The Solution

`ggml-xla` is a single dynamically loadable C++ backend (`GGML_BACKEND_PATH=libggml-xla.so`) for unmodified `llama.cpp` (`-DGGML_BACKEND_DL=ON`):

- **No fork, no core changes, no Python or JAX at inference time, and no per-model code.**
- Translates `llama.cpp`'s compute graph to StableHLO and Shardy SPMD (`TP=1` to `8`) and executes through the public **PJRT C API** on user-installed `libtpu.so`.
- Emits **pure C++ TPU Mosaic VMEM kernels** (`q2p` 2-bit ternary, `q4p` `Q4_0`, `q4a1024` `Q4_K`, `i8p16`/`i8p32` with `bf16` scales, and ragged paged attention). Quantized weights stay packed in HBM and unpack in VMEM.
- Persistent AOT caching (`GGML_XLA_CACHE`) and layer template sharing (`BY_LAYER=1`) deliver **0.09 to 0.38 s warm loads** and **20 to 30 s cold compiles**.

## Headline Proof Points

### 1. Comparison Against `vLLM-TPU 0.34.0` (`Qwen3-1.7B`, 256 streams, 128 in / 128 out, same VM)

`vLLM-TPU` samples on the chip, so it compares with the token-only rows (prepared as a small optional `llama.cpp` change). Stock unmodified `llama.cpp` rows appear in parentheses:

| Hardware | `ggml-xla` decode | `vLLM-TPU` decode | `ggml-xla` prefill | `vLLM-TPU` prefill |
|---|---:|---:|---:|---:|
| `v5e-1` (1 chip) | **10,433** (7,341) | 5,166 | 35,115 | 45,327 |
| `v5e-4` (4 chips) | **16,016** (8,551) | 12,561 | 45,232 | N/A |
| `v6e-1` (1 chip) | **16,273** (12,570) | 6,532 | 60,053 | 127,230 |
| `v6e-4` (4 chips) | **20,014** (11,176) | 19,626 | 62,742 | 207,938 |

- **Decode:** leads **2.0x on `v5e-1`**, **2.5x on `v6e-1`**, **1.28x on `v5e-4`**, and ties on `v6e-4`.
- **Startup (process start to first token):** **9.9 s warm / 20.8 s cold** versus `vLLM-TPU`'s **91.1 s / 236.6 s** (**9 to 11x faster**).
- **Correctness:** `test-backend-ops` passes on chip with **0 FAIL** (5,155 OK plus added ops). CPU-PJRT runs the same op and model parity checks in standard CPU CI with no TPU required.

### 2. Leading Open Weights 26B to 176B GGUF Models (`--no-repack -ctk bf16 -ctv bf16`)

| Model (Arch / Quant) | Hardware | `B=1` (`pp / tg`) | `B=32` (`pp / tg`) | Peak batch (`pp / tg`) | Warm load | Parity |
|---|---|---:|---:|---:|---:|---|
| **Gemma 4 26B-A4B** (`UD-Q4_K_M`, `q4a1024`) | **`v6e-1`** (1 chip) | `823.9 / 57.25` | `2,286.0 / 541.24` | `B=64`: `2,315.7 / 749.74` | `0.22 to 0.28 s` | Coherent / matches ref |
| **Gemma 4 26B-A4B** (`UD-Q4_K_M`, `q4a1024`) | `v5e-4` (4 chips) | `937.3 / 45.47` | `3,643.7 / 1,025.05` | `B=64`: `3,781.4 / 1,373.19` | `0.29 to 0.38 s` | Matches CPU |
| **Gemma 4 26B-A4B** (`UD-Q4_K_M`) | `v6e-4` (4 chips) | `1,133.2 / 64.50` (`84.7` mono) | `3,550+ / 1,180.4` | `B=256`: **`4,660.8 / 2,794.25`** | `0.18 to 0.23 s` | Matches CPU |
| **Bonsai 2.5 27B** (`Q2_0` 2-bit ternary `q2p`) | **`v6e-1`** (1 chip) | `866.2 / 33.48` | `2,108.2 / 258.98` | `B=64`: **`1,761.8 / 296.34`** | `0.09 to 0.11 s` | **6,151/6,151 bit exact** |
| **Bonsai 2.5 27B** (`Q2_0` `q2p`/`q4p`) | `v5e-4` (4 chips) | `970.5 / 32.84` | `1,135.2 / 171.22` | `B=8`: `1,248.8 / 193.60` | `0.13 to 0.16 s` | **6,151/6,151 bit exact** |
| **Qwen4 35B-A3B** (GDN+MoE, `UD-Q4_K_M`) | `v5e-4` (4 chips) | `149.8 / 29.87` | N/A | `B=8`: **`486.9 / 149.96`** | `1.69 to 3.39 s` | 6,343/6,345 CPU match |
| **Inkling 2 Mini** (hybrid SWA+MoE, `UD-Q4_K_M`) | `v6e-4` (4 chips) | Verified | Verified | Verified | `~0.2 s` | 6,303/6,305 CPU match |
| **Qwen3.8-Flash-Next** (176B: 125B MoE+GDN + 51B Engram, `Q2_0`, 66.4 GB) | `v6e-4` (4 chips) | **`100.3 / 26.47`** | *(HBM ceiling at `B=32`)* | `B=8`: **`273.8 / 109.97`** (`xspace`: 2.4% fmt) | `2.55 to 5.34 s` | Coherent `<think>` parity |

- **Single chip economics:** On **Gemma 4 26B-A4B**, 1x `v6e-1` delivers **89% of 4-chip `v6e-4` `B=1` speed at a quarter of the hardware cost (3.55x tok/s per dollar)**. On **Bonsai 2.5 27B**, 1x `v6e-1` **outperforms 4-chip `v5e-4` at peak batch (296.3 vs 193.6 tok/s)** at a lower hourly rate because `q2p` eliminates ICI and keeps all 27B weights in about 10.5 GB.
- **`xspace` profiling (`v6e-1` Gemma 4 and Bonsai):** Zero `dynamic-update-slice`, zero ICI, and under 1% data formatting overhead.

### 3. Serving Economics ($/1M tokens on GCP Cloud TPU Spot and On-Demand)

| Model and Hardware | Prefill (`tok/hr`) | **Spot $/1M in** | Decode (`tok/hr`) | **Spot $/1M out** | On-demand $/1M out |
|---|---:|---:|---:|---:|---:|
| **Gemma 4 26B-A4B** (`v6e-1`, `B=64`, $0.81/hr Spot) | `8.34M` | **$0.097** | `2.70M` | **$0.300** | $1.00 |
| **Gemma 4 26B-A4B** (`v5e-4`, `B=64`, $1.44/hr Spot) | `13.61M` | **$0.106** | `4.94M` | **$0.291** | $0.97 |
| **Gemma 4 26B-A4B** (`v6e-4`, `B=256`, $3.24/hr Spot) | `16.78M` | **$0.193** | `10.06M` | **$0.322** | $1.07 |
| **Bonsai 2.5 27B** (`v6e-1`, `B=64`, $0.81/hr Spot) | `6.34M` | **$0.128** | `1.07M` | **$0.759** | $2.53 |

## Honest Boundaries and Future Work

- **Complementary to `vLLM-TPU`:** `vLLM-TPU` serves curated high-throughput families with continuous batching and multi-host pods. `ggml-xla` brings **Day-0, 191-architecture GGUF coverage** and **0.1 to 0.3 s warm starts** to single-host TPUs (`TP <= 8`).
- **Known gaps:** Prefill trails `vLLM-TPU` on small dense models (`1.3 to 3.3x`). Odd codebook quants (`iq3_s` and `iq4_xs`) currently fall back out of VMEM kernels, motivating a general LUT VMEM kernel. `q8_0` KV cache is future work (all runs above use lossless `bf16` KV cache).

## Support Requested from Google

1. Confirmation that user-installed `libtpu` with the public `PJRT_C_API` is a supported path for a third-party C++ runtime.
2. Guidance on `stable_mosaic` and `tpu_custom_call` stability across `libtpu` releases (the pure StableHLO fallback runs without it).
3. Optional chip access for `v6e-8` or next-generation TPU validation.

## Links

- Translator RFC: [01_translator_rfc.md](01_translator_rfc.md)
- TPU Mosaic Kernels RFC: [02_kernels_rfc.md](02_kernels_rfc.md)
- Colab and Cloud TPU Quickstart: [notebooks/ggml_xla_tpu_quickstart.ipynb](../notebooks/ggml_xla_tpu_quickstart.ipynb)
