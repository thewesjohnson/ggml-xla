# `ggml-xla`: Stock `llama.cpp` on Cloud TPU via PJRT and StableHLO

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/thewesjohnson/ggml-xla/blob/main/notebooks/ggml_xla_tpu_quickstart.ipynb)
[![CI](https://github.com/thewesjohnson/ggml-xla/actions/workflows/ci.yml/badge.svg)](https://github.com/thewesjohnson/ggml-xla/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

`ggml-xla` is a pure C++, dynamically loaded `ggml` backend (`GGML_BACKEND_PATH=libggml-xla.so`) that runs **unmodified `llama.cpp`** on Google Cloud TPU (`v5e` and `v6e`, 1 to 8 chips) through the public **PJRT C API** and user-installed `libtpu.so`.

- **No core `llama.cpp` changes** (`-DGGML_BACKEND_DL=ON`)
- **No Python or JAX at inference time**
- **No per-model code:** Day-0 coverage across `llama.cpp`'s **191 architectures** (`src/llama-arch.h`) and native GGUF quantizations (`Q2_0` 2-bit ternary, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `UD-*` mixed quants)
- **Pure C++ Mosaic VMEM kernels** (`q2p`, `q4p`, `q4a1024`, `i8p` with `bf16` scales, ragged paged attention) keep quantized weights packed in HBM and unpack them in VMEM
- **Persistent AOT cache** (`GGML_XLA_CACHE`) and layer template sharing (`BY_LAYER=1`) deliver **0.09 to 0.38 s warm loads**

---

## Headline Results

### 1. Leading Open Weights 26B to 176B GGUF Models (No Per-Model Code)

All runs use stock `llama.cpp` with `-ngl 99 -dev XLA -fa on --no-repack -ctk bf16 -ctv bf16`:

| Model (Arch / Quant) | Hardware | `B=1` (`pp / tg`) | `B=32` (`pp / tg`) | Peak Batch (`pp / tg`) | Warm Load | Parity |
|---|---|---:|---:|---:|---:|---|
| **Gemma 4 26B-A4B** (`UD-Q4_K_M`, `q4a1024`) | **`v6e-1`** (1 chip) | `823.9 / 57.25` | `2,286.0 / 541.24` | `B=64`: `2,315.7 / 749.74` | `0.22 to 0.28 s` | Matches ref |
| **Gemma 4 26B-A4B** (`UD-Q4_K_M`, `q4a1024`) | `v5e-4` (4 chips) | `937.3 / 45.47` | `3,643.7 / 1,025.05` | `B=64`: `3,781.4 / 1,373.19` | `0.29 to 0.38 s` | Matches CPU |
| **Gemma 4 26B-A4B** (`UD-Q4_K_M`) | `v6e-4` (4 chips) | `1,133.2 / 64.50` (`84.7` mono) | `3,550+ / 1,180.4` | `B=256`: **`4,660.8 / 2,794.25`** | `0.18 to 0.23 s` | Matches CPU |
| **Bonsai 2.5 27B** (`Q2_0` 2-bit ternary `q2p`) | **`v6e-1`** (1 chip) | `866.2 / 33.48` | `2,108.2 / 258.98` | `B=64`: **`1,761.8 / 296.34`** | `0.09 to 0.11 s` | **6,151/6,151 bit exact** |
| **Bonsai 2.5 27B** (`Q2_0` `q2p`/`q4p`) | `v5e-4` (4 chips) | `970.5 / 32.84` | `1,135.2 / 171.22` | `B=8`: `1,248.8 / 193.60` | `0.13 to 0.16 s` | **6,151/6,151 bit exact** |
| **Qwen4 35B-A3B** (GDN+MoE, `UD-Q4_K_M`) | `v5e-4` (4 chips) | `149.8 / 29.87` | N/A | `B=8`: **`486.9 / 149.96`** | `1.69 to 3.39 s` | 6,343/6,345 CPU match |
| **Inkling 2 Mini** (SWA+MoE, `UD-Q4_K_M`) | `v6e-4` (4 chips) | Verified | Verified | Verified | `~0.2 s` | 6,303/6,305 CPU match |
| **Qwen3.8-Flash-Next** (176B: 125B MoE+GDN + 51B Engram, `Q2_0`, 66.4 GB) | `v6e-4` (4 chips) | **`100.3 / 26.47`** | *(HBM ceiling at `B=32`)* | `B=8`: **`273.8 / 109.97`** (`xspace`: 2.4% fmt) | `2.55 to 5.34 s` | Coherent `<think>` parity |

### 2. Cloud TPU Serving Economics ($/1M Tokens)

| Model and Hardware | Prefill (`tok/hr`) | **Spot $/1M in** | Decode (`tok/hr`) | **Spot $/1M out** | On-Demand $/1M out |
|---|---:|---:|---:|---:|---:|
| **Gemma 4 26B-A4B** (`v6e-1`, `B=64`, $0.81/hr Spot) | `8.34M` | **$0.097** | `2.70M` | **$0.300** | $1.00 |
| **Gemma 4 26B-A4B** (`v5e-4`, `B=64`, $1.44/hr Spot) | `13.61M` | **$0.106** | `4.94M` | **$0.291** | $0.97 |
| **Gemma 4 26B-A4B** (`v6e-4`, `B=256`, $3.24/hr Spot) | `16.78M` | **$0.193** | `10.06M` | **$0.322** | $1.07 |
| **Bonsai 2.5 27B** (`v6e-1`, `B=64`, $0.81/hr Spot) | `6.34M` | **$0.128** | `1.07M` | **$0.759** | $2.53 |

### 3. Comparison Against `vLLM-TPU 0.34.0` (`Qwen3-1.7B`, `B=256`, 128 in / 128 out, Same VM)

| Hardware | `ggml-xla` Decode | `vLLM-TPU` Decode | `ggml-xla` Prefill | `vLLM-TPU` Prefill |
|---|---:|---:|---:|---:|
| `v5e-1` (1 chip) | **10,433** (7,341 stock) | 5,166 | 35,115 | 45,327 |
| `v5e-4` (4 chips) | **16,016** (8,551 stock) | 12,561 | 45,232 | N/A |
| `v6e-1` (1 chip) | **16,273** (12,570 stock) | 6,532 | 60,053 | 127,230 |
| `v6e-4` (4 chips) | **20,014** (11,176 stock) | 19,626 | 62,742 | 207,938 |

---

## Quickstart (3 Commands on Any Cloud TPU VM)

```bash
# 1. Install user-side libtpu (Only libtpu.so is loaded. Inference is pure C++)
pip install -q libtpu

# 2. Fetch the public PJRT C API header and build libggml-xla.so against stock llama.cpp (-DGGML_BACKEND_DL=ON)
mkdir -p /tmp/pjrt
curl -fsSL -o /tmp/pjrt/pjrt_c_api.h \
  https://raw.githubusercontent.com/openxla/xla/main/xla/pjrt/c/pjrt_c_api.h
g++ -O2 -std=c++17 -DGGML_BACKEND_DL -shared -fPIC \
  -I /path/to/llama.cpp/ggml/include -I /path/to/llama.cpp/ggml/src -I src -I /tmp/pjrt \
  src/ggml-xla.cpp -L /path/to/llama.cpp/build/bin -lggml-base -ldl \
  -Wl,-rpath,/path/to/llama.cpp/build/bin -o libggml-xla.so

# 3. Run any GGUF directly on TPU (no experimental flags needed)
GGML_BACKEND_PATH=./libggml-xla.so \
GGML_XLA_PLUGIN=$(python3 -c "import glob,sys,os; print(glob.glob(sys.path[-1]+'/../**/libtpu.so',recursive=True)[0])") \
GGML_XLA_CACHE=./xla_cache \
/path/to/llama.cpp/build/bin/llama-completion -m model.gguf \
  -p "The history of computing is a history of abstraction." -n 64 \
  -ngl 99 -dev XLA -fa on --no-repack -ctk bf16 -ctv bf16 -no-cnv </dev/null
```

See [notebooks/ggml_xla_tpu_quickstart.ipynb](notebooks/ggml_xla_tpu_quickstart.ipynb) for an interactive Colab and Cloud TPU walkthrough.

---

## Configuration (Hardened User Flags)

| Env Var | Default | Description |
|---|---|---|
| `GGML_XLA_PLUGIN` | *(required)* | Path to `libtpu.so` or `pjrt_c_api_cpu_plugin.so` |
| `GGML_XLA_CACHE` | *(unset)* | Directory for persistent AOT compiled `.pjrt` executables |
| `GGML_XLA_TP` | `1` | Tensor parallel chip count (`1`, `2`, `4`, `8`) |
| `GGML_XLA_BY_LAYER` | `1` on TPU | Layer template sharing (`0` for monolithic graph) |
| `GGML_XLA_DECODE_ONCE` | `pallas` on TPU | `pallas` (Mosaic VMEM kernels), `bf16`, or `off` (pure StableHLO) |
| `GGML_XLA_STATS` | `0` | Print translate, compile, upload, and execute timings |
| `GGML_XLA_PROFILE` | *(unset)* | Directory for `xspace` TPU trace capture (`GGML_XLA_PROFILE_CALLS=a:b`) |

---

## Architecture and RFCs

- [rfcs/EXECUTIVE_SUMMARY.md](rfcs/EXECUTIVE_SUMMARY.md): 1-page overview and numbers
- [rfcs/01_translator_rfc.md](rfcs/01_translator_rfc.md): Part 1, StableHLO, Shardy SPMD, and PJRT C API translator
- [rfcs/02_kernels_rfc.md](rfcs/02_kernels_rfc.md): Part 2, pure C++ Mosaic VMEM quantized matmul and RPA kernels
- [NOTICE](NOTICE): Third-party attributions (JAX `ragged_paged_attention`, Apache-2.0)

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
