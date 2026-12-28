<div align="center">

# ⚡ pascal-mt-sm61

**Ultra-Fast Pascal (`sm_61`) Translation Inference Engines & OpenAI-Compatible Server for `Hy-MT3-1.8B` & `Index-Translate-2B`**

[![CUDA sm_61](https://img.shields.io/badge/CUDA-Pascal%20sm__61%20DP4A-76B900?style=flat-square&logo=nvidia&logoColor=white)](#supported-pascal-sm_61-gpus)
[![Hy-MT3-1.8B](https://img.shields.io/badge/Hy--MT3--1.8B-7%2C313%20tok%2Fs-059669?style=flat-square)](#1-headline-benchmarks)
[![Index-Translate-2B](https://img.shields.io/badge/Index--Translate--2B-7%2C097%20tok%2Fs-0284C7?style=flat-square)](#1-headline-benchmarks)
[![OpenAI API](https://img.shields.io/badge/OpenAI%20API-Compatible-412991?style=flat-square&logo=openai&logoColor=white)](#3-live-openai-http-server-end-to-end-performance)
[![Zero Spill](https://img.shields.io/badge/Register%20Spill-0%20Bytes-10B981?style=flat-square)](#4-under-the-hood-roofline--stage-breakdown)
[![License: MIT-NC](https://img.shields.io/badge/License-MIT--NC%20(Non--Commercial)-EF4444?style=flat-square)](LICENSE)

[**Benchmarks**](#-1-headline-benchmarks) ·
[**Architecture**](#-2-serving-architecture) ·
[**Live HTTP Server**](#-3-live-openai-http-server-end-to-end-performance) ·
[**Under the Hood**](#-4-under-the-hood-roofline--stage-breakdown) ·
[**Quality**](#-5-translation-quality-verification) ·
[**Supported GPUs**](#-6-supported-pascal-sm_61-gpus) ·
[**Quick Start**](#-7-quick-start)

**Built by [OmniDoc](https://omnidoc.top)** ·
[omnidocai/omnidoc](https://github.com/omnidocai/omnidoc) ·
[PP-DocLayoutV4](https://github.com/omnidocai/PP-DocLayoutV4) ·
[OmniDocStructBench](https://github.com/omnidocai/OmniDocStructBench) ·
[omnidoc-mcp](https://github.com/lamg-Chen/omnidoc-mcp)

</div>

---

让十年前的百元矿卡 **NVIDIA P102-100（`sm_61`, Pascal, ZERO Tensor Cores, PCIe Gen1 x4）** 在翻译小模型上跑出 **`7,313 tok/s`（`Hy-MT3-1.8B` 安全中文词表）/ `6,929 tok/s`（100% 全词表）** 与 **`6,019 – 7,097 tok/s`（`Index-Translate-2B` / Qwen3.5 Gated DeltaNet）**：

- **对比 `llama.cpp sm_61`（MMQ 峰值）**：`Hy-MT3-1.8B` 快 **`6.64× – 7.01×`**，`Index-Translate-2B` 快 **`10.01× – 11.80×`**
- **对比 `Tesla V100` `F16`（`llama.cpp` 实测）**：反超 **`1.57× – 3.19×`**
- **对比 `MTranServer` 官方基准（Blackwell `RTX 5060 sm_120` FP8 KV `7,077 tok/s`）**：百元矿卡 `P102-100` 以 **`7,313 tok/s`** 实现反超（100% 无损全词表 `6,929 tok/s` 亦逼平至 `97.9%`）
- **开箱即用 OpenAI 兼容服务端**（[`server/pascal_mt_server.py`](server/pascal_mt_server.py)）：内置**连续动态批处理 + 分桶 CUDA Graph + GPU 共享前缀 KV/DeltaNet 状态克隆**，实测 `c=128` 真实 HTTP 吞吐 **`5,927 tok/s`**，直接对接**沉浸式翻译 (Immersive Translate)**、**Zotero** 与 OpenAI SDK
- **极致电费成本**：单张 ¥100（~$15）矿卡满载 `250 W` 每小时可吞吐 **~2,100–2,600 万总 tokens**，折合每 **100 万 tokens 电费仅 ¥0.005（半分钱）**

> **Hardware & License Notice**: The precompiled CUDA engines under `bin/` and `lib/` are compiled exclusively as **native Pascal `sm_61` SASS (zero PTX)** and locked at runtime to **NVIDIA Pascal `sm_61` GPUs** (`P102-100`, `P104-100`, `P106-100`, `Tesla P40`, `Tesla P4`, `GTX 1050 Ti / 1060 / 1070 / 1070 Ti / 1080 / 1080 Ti`, `Titan Xp`) and strictly to **`Hy-MT3-1.8B`** and **`Index-Translate-2B`**. This repository is licensed under **MIT-NC (Non-Commercial)** — see [LICENSE](LICENSE).

---

## 📊 1. Headline Benchmarks

<p align="center">
  <img src="docs/hero_benchmark.svg" alt="pascal-mt-sm61 Cross-Hardware Decode Showdown on P102-100 vs RTX 5060, NVIDIA Thor, Tesla V100, Jetson Orin, and llama.cpp" width="100%" />
</p>

All `pascal-mt-sm61` & `llama.cpp` numbers below were measured on a single **`NVIDIA P102-100`** (`25` SMs, `sm_61`, `10 GB` GDDR5X, `250 W` stock power limit, PCIe Gen1 x4, CUDA 12.4, Driver `550.163.01`, `ctx=150, gen=128`).

### A. `Hy-MT3-1.8B` Cross-Hardware Showdown

| Engine / Hardware | Architecture / Precision | Peak Decode Throughput | vs `llama.cpp sm_61` |
|---|---|---:|---:|
| `llama.cpp` (`P102-100 sm_61`, `Q8_0`) | MMQ (`B=128`) | `1,043.7 tok/s` | `1.00×` |
| `MTranServer` (`Jetson Orin sm_87`)* | TensorRT/CUDA (`B=128`) | `2,265.2 decTok/s` | `2.17×` |
| `llama.cpp` (`Tesla V100`, `F16` ref) | FP16 Tensor Core (`B=256`) | `4,415.3 tok/s` | `4.23×` |
| `MTranServer` (`NVIDIA Thor sm_110`)* | Blackwell Edge (`B=128`) | `4,432.8 decTok/s` | `4.25×` |
| `MTranServer` (`RTX 5060 sm_120`, FP8 KV)* | Blackwell Desktop (`B=128`) | `7,077.0 decTok/s` | `6.78×` |
| **`pascal-mt-sm61` (`P102-100`, Full 120k Vocab)** | **SQ W8A8 + INT8-KV (`B=384`)** | **`6,928.7 tok/s`** | **`6.64×`** |
| **`pascal-mt-sm61` (`P102-100`, Safe 55k `zh`)** | **SQ W8A8 + INT8-KV (`B=384`)** | **`7,313.0 tok/s`** | **`7.01×`** |

*\* `MTranServer` reference figures are taken from its public benchmark report (`docs/benchmarks/hy-mt3-performance-2026-12-01.md`).*

### B. `Index-Translate-2B` (`Qwen3.5-2B` Hybrid: 18L Gated DeltaNet + 6L Gated Full-Attn)

| Engine / Hardware | State / Vocab Mode | Peak Decode Throughput | vs `llama.cpp sm_61` | vs V100 `F16` |
|---|---|---:|---:|---:|
| `llama.cpp` (`P102-100 sm_61`, `Q8_0`) | MMQ (`B=128`) | `601.3 tok/s` | `1.00×` | `0.27×` |
| `llama.cpp` (`Tesla V100`, `F16` ref) | FP16 (`B=64`) | `2,225.4 tok/s` | `3.70×` | `1.00×` |
| **`pascal-mt-sm61` (`P102-100`, Full 248k Vocab)** | **`G=32` INT8 DeltaNet (`B=384`)** | **`6,019.2 tok/s`** | **`10.01×`** | **`2.70×`** |
| **`pascal-mt-sm61` (`P102-100`, Optional 68k Shortlist)** | **`G=32` INT8 DeltaNet (`B=384`)** | **`7,096.7 tok/s`** | **`11.80×`** | **`3.19×`** |

---

## 🏗️ 2. Serving Architecture

```mermaid
flowchart LR
    C["Immersive Translate / Zotero / OpenAI SDK / curl"] -->|"POST /v1/chat/completions (HTTP / SSE)"| S["pascal_mt_server.py\n(Continuous Dynamic Batching)"]
    S -->|"BPE-Safe Prefix Detection"| P["LRU GPU Prefix Cache\n(Reserved Prefix Slots)"]
    P -->|"GPU-to-GPU Clone (<0.05 ms)\nKV / 18L DeltaNet + 6L FA"| G["Bucketed Padded CUDA Graphs\n(Zero Dynamic Recapture)"]
    S -->|"Active Suffix Prefill + Decode\n(Skip LM-Head during Prefill)"| G
    G -->|"ctypes C ABI (6–7 symbols)"| L["libhy18_sm61.so / libit2_sm61.so\n(Zero-PTX Native sm_61 SASS)"]
    L --> H["NVIDIA Pascal sm_61 GPU\n(P102 / P40 / GTX 1060–1080 Ti)"]
```

---

## 📈 3. Live OpenAI HTTP Server & Batch Scaling

<p align="center">
  <img src="docs/batch_scaling.svg" alt="Batch Scaling B=1 to 512 and Real-World OpenAI HTTP Server Throughput on P102-100" width="100%" />
</p>

### A. Live OpenAI HTTP Server End-to-End (`/v1/chat/completions`, Full 120k Vocab)

Measured end-to-end over real HTTP on `P102-100 @ 250 W` using [`server/pascal_mt_server.py`](server/pascal_mt_server.py) + `lib/libhy18_sm61.so` (including JSON parsing, HuggingFace BPE tokenization, GPU prefix-cache cloning, suffix prefill, and greedy decode):

| Concurrency `c` | Wall Time | **E2E Input tok/s** | **E2E Output tok/s** | **E2E Total tok/s** | p50 / p95 Latency | Prefix Cache Hit |
|---:|---:|---:|---:|---:|---:|---|
| **1 (SSE stream)** | `436 ms` | `119 tok/s` | `101 tok/s` | `220 tok/s` | `TTFT 193 ms` | Exact match vs non-stream |
| **16** | `782 ms` | `1,013 tok/s` | `731 tok/s` | **`1,744 tok/s`** | `493 / 773 ms` | `100%` (`208/792` prompt tok) |
| **32** | `840 ms` | `1,886 tok/s` | `1,362 tok/s` | **`3,248 tok/s`** | `505 / 824 ms` | `100%` (`416/1,584` prompt tok) |
| **64** | `1,297 ms` | `2,444 tok/s` | `1,765 tok/s` | **`4,208 tok/s`** | `910 / 1,262 ms` | `100%` (`832/3,168` prompt tok) |
| **128** | `1,841 ms` | **`3,442 tok/s`** | **`2,486 tok/s`** | **`5,927 tok/s`** | `1,293 / 1,787 ms` | `100%` (`1,664/6,336` prompt tok) |

- **482/482** HTTP requests completed with **0 errors**, **99.8% prefix cache hit rate** (`481/482`), and **`128/128` intra-batch exact match**.
- `lib/libit2_sm61.so` batched GPU DeltaNet + Full-Attn prefix cloning (`B=32`, 22-token shared prefix) verified **`32/32` (`2,386/2,386 = 100.0%` token-exact)** against single-request uncached `B=1`.

<details>
<summary><b>Click to expand full multi-batch tables (B = 1 → 512) for both models</b></summary>

#### `bin/hy18_sm61` (`Hy-MT3-1.8B`, `ctx=150, gen=128`, `250 W`)

| Batch `B` | `llama.cpp Q8_0` | **Full Vocab (`120,818`)** | Per-Seq (`Full`) | **Safe `zh` Shortlist (`55,321`)** | Tick ms (`55k`) |
|---:|---:|---:|---:|---:|---:|
| **1** | 105.8 | **181.3 tok/s** | 181.3 tok/s | **193.2 tok/s** | 5.18 ms |
| **4** | 336.2 | **581.0 tok/s** | 145.3 tok/s | **625.5 tok/s** | 6.40 ms |
| **8** | 453.4 | **1,072.8 tok/s** | 133.7 tok/s | **1,123.5 tok/s** | 7.12 ms |
| **16** | 636.6 | **1,995.6 tok/s** | 124.7 tok/s | **2,085.1 tok/s** | 7.67 ms |
| **32** | 809.4 | **3,787.0 tok/s** | 118.3 tok/s | **3,960.2 tok/s** | 8.08 ms |
| **64** | 950.2 | **4,233.0 tok/s** | 66.1 tok/s | **4,441.6 tok/s** | 14.41 ms |
| **96** | 953.2 | **4,929.7 tok/s** | 51.3 tok/s | **5,130.2 tok/s** | 18.77 ms |
| **128** | 1,043.7 | **5,733.3 tok/s** | 44.8 tok/s | **5,865.6 tok/s** | 21.89 ms |
| **192** | — | **5,187.2 tok/s** | 27.0 tok/s | **5,432.0 tok/s** | 35.45 ms |
| **256** | — | **6,342.2 tok/s** | 24.8 tok/s | **6,640.3 tok/s** | 38.55 ms |
| **384** | — | **6,928.7 tok/s** | 18.0 tok/s | **7,313.0 tok/s** | 52.52 ms |
| **512** | — | **6,605.9 tok/s** | 12.9 tok/s | **6,981.8 tok/s** | 73.40 ms |

#### `bin/it2_sm61` (`Index-Translate-2B`, `G=32` INT8 DeltaNet, `ctx=150, gen=128`, `250 W`)

| Batch `B` | `llama.cpp Q8_0` | **Full Vocab (`248,320`)** | Per-Seq (`Full`) | **Optional `68k` Shortlist** | VRAM (`Full`) |
|---:|---:|---:|---:|---:|---:|
| **1** | 98.0 | **170.8 tok/s** | 170.8 tok/s | **204.7 tok/s** | ~2.1 GB |
| **4** | 277.2 | **561.3 tok/s** | 140.3 tok/s | — | ~2.1 GB |
| **8** | 354.7 | **1,012.3 tok/s** | 126.5 tok/s | — | ~2.2 GB |
| **32** | 519.2 | **3,549.9 tok/s** | 110.9 tok/s | **4,152.1 tok/s** | ~2.5 GB |
| **64** | 572.7 | **3,850.7 tok/s** | 60.2 tok/s | — | ~2.9 GB |
| **128** | 601.3 | **5,092.3 tok/s** | 39.7 tok/s | **5,853.6 tok/s** | ~3.5 GB |
| **256** | — | **5,574.7 tok/s** | 21.8 tok/s | **6,518.2 tok/s** | ~4.6 GB |
| **384** | — | **6,019.2 tok/s** | 15.7 tok/s | **7,096.7 tok/s** | ~5.5 GB |
| **512** | — | **5,754.6 tok/s** | 11.2 tok/s | — | `6.38 GB` |

</details>

---

## 🔬 4. Under the Hood: Roofline & Stage Breakdown

<p align="center">
  <img src="docs/stage_breakdown.svg" alt="P102-100 Compute Roofline and Per-Stage Decode Tick Breakdown at B=384" width="100%" />
</p>

Why generic engines crawl on Pascal `sm_61` — and how `pascal-mt-sm61` hits **86%–94% of hardware copy roofline** with **0 bytes register spill**:

1. **46× Compute Gap (`FP16 0.75T` → `INT8 DP4A 34.69T`)**: SmoothQuant-folded per-channel `W8` + per-token `A8` unlocks unbroken `cuBLAS sm_61 IGEMM` K-loops (`CUBLAS_GEMM_ALGO0..23` auto-tuned per batch bucket), plus automatic Split `Q(2048)+KV(1024)` dispatch to eliminate 25-SM wave-quantization cliffs.
2. **9-Shuffle Exact Butterfly + SoA Transposed V-Cache + `dp4a.u32.s32` P@V (`Hy-MT3-1.8B`)**: Cuts warp shuffles `4.44×` and eliminates shared-memory bank conflicts (`39` regs, `0 B` spill, **`327 GB/s = 86%`** of raw 382 GB/s copy roofline), paired with 1-warp-per-head zero-`__syncthreads()` RoPE+QKNorm and L2-resident FP16 residual stream (`1.5 MiB ≤ 2.5 MiB` GP102 L2).
3. **512-Thread Zero-Spill `G=32` Dynamic INT8 DeltaNet (`Index-Translate-2B`)**: Fuses 14 separate Qwen3.5 ops into 1 IGEMM + 1 single-pass kernel where each thread owns exactly one 32-element state group (`64` regs, `0 B` spill), cutting state VRAM & traffic `1.78×` (**`360 GB/s = 94%`** of hardware copy roofline) while matching or exceeding FP16 state accuracy.

---

## ✅ 5. Translation Quality Verification

| Engine & Mode | Eval Set & Reference | `mean_chrF` | `median_chrF` | Notes |
|---|---|---:|---:|---|
| **`hy18_sm61` (Full 120,818 vocab, default)** | 20 multilingual Wiki vs HF `FP32` | **`86.35`** | **`89.97`** | Practically lossless; placeholders (`{var}`, `%d`, `<b>`) preserved |
| `hy18_sm61` (`55k` Safe `zh` Shortlist) | Chinese-target subset (`n=8`) | `79.75` vs `81.86` full | — | Optional `+5.5%` speedup (`92.8`–`95.8` consistency vs full) |
| **`it2_sm61` (Full 248,320 vocab, default)** | 60 real academic/LaTeX prompts vs `F16` | **`90.37 – 91.37`** | **`96.43 – 97.94`** | `G=32` INT8 DeltaNet matches or slightly exceeds FP16 state (`90.25`) |

> **Recommendation**: Keep **Full Vocabulary** (no `--shortlist`) as the default for zero quality loss across all languages and technical/LaTeX terms. Use `--shortlist` only when translating exclusively into a fixed target language and you want the extra `+6%` to `+18%` LM-head speedup.

---

## 🖥️ 6. Supported Pascal `sm_61` GPUs

All NVIDIA GPUs with Compute Capability **`sm_61`** (hardware `DP4A`) are supported out of the box:

| GPU Family | VRAM | Support | Notes |
|---|---:|---|---|
| **GTX 1080 Ti / Titan Xp** | 11–12 GB | ✅ Full Speed | 28–30 SMs & 484–547 GB/s — expected **+10–20% faster** than P102-100 (~8,000+ tok/s) |
| **Tesla P40** | 24 GB | ✅ Full Speed | 30 SMs + 24 GB VRAM — runs `B=384–512` + long context effortlessly |
| **P102-100** | 10 GB | ✅ Verified | Reference benchmark card (`7,313 tok/s` `Hy-MT3-1.8B`, `7,097 tok/s` `IT2`) |
| **GTX 1080 / 1070 Ti / 1070 / P104-100 / Tesla P4** | 8 GB | ✅ Full Speed | Runs full `B=1..512` benchmarks and high-concurrency server |
| **GTX 1060 6GB / P106-100 6GB** | 6 GB | ✅ Supported | Weights use only `1.80–1.95 GB`; run server with `--max-batch 64` or `128` |
| **GTX 1050 Ti / 1050 4GB** | 4 GB | ✅ Small Batch | Run server with `--max-batch 16..32 --max-seq 512` |
| *Tesla P100 (`sm_60`) / Turing+ (`sm_70+`)* | — | ❌ Excluded | `sm_60` lacks `DP4A`; `sm_70+` blocked by zero-PTX `sm_61` hardware lock |

---

## 🚀 7. Quick Start

### Requirements
- **OS**: Linux `x86_64`, `glibc >= 2.35` (Ubuntu 22.04+, Debian 12+, etc.)
- **CUDA Runtime**: NVIDIA Driver `>= 535` + **CUDA 12.x** (`libcublas.so.12` on `LD_LIBRARY_PATH` or `/usr/local/cuda/lib64`)
- **Python**: `3.10+` (`pip install -r server/requirements.txt` for serving; PyTorch only needed once for `export_hy18_sq.py`)

### Step 1: Export Weights (One-Time)

```bash
# Option A — Hy-MT3-1.8B (from HuggingFace tencent/Hy-MT3-1.8B)
python scripts/export_hy18_sq.py \
    --model /path/to/Hy-MT3-1.8B \
    --out   hy18_sq_w8pt.bin \
    --alpha 0.5

# Option B — Index-Translate-2B (from Index-Translate-2B.f16.gguf)
pip install gguf numpy
python scripts/export_it2_gguf.py \
    --gguf /path/to/Index-Translate-2B.f16.gguf \
    --out  it2_w8pt.bin

# (Optional) Build a target-language shortlist for extra LM-head speedup
python scripts/build_shortlist.py \
    --tokenizer /path/to/Hy-MT3-1.8B \
    --preset zh-safe \
    --out hy18_sl_zh.bin
```

### Step 2: Launch the OpenAI-Compatible Translation Server

```bash
chmod +x bin/hy18_sm61 bin/it2_sm61
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

python server/pascal_mt_server.py \
    --engine hy18 \
    --lib lib/libhy18_sm61.so \
    --weights hy18_sq_w8pt.bin \
    --tokenizer /path/to/Hy-MT3-1.8B \
    --host 0.0.0.0 --port 8080 --max-batch 128
    # Optional: --shortlist hy18_sl_zh.bin --api-key sk-local
```

For `Index-Translate-2B`, use `--engine it2 --lib lib/libit2_sm61.so --weights it2_w8pt.bin --tokenizer /path/to/Index-Translate-2B`.

### Step 3: Connect Immersive Translate (沉浸式翻译) / `curl` / OpenAI SDK

- **Immersive Translate**: Translation Service → `OpenAI (Custom)` → API URL: `http://<your-ip>:8080/v1/chat/completions`, Model: `Hy-MT3-1.8B` (or `Index-Translate-2B`).
- **`curl` test**:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Hy-MT3-1.8B",
    "messages": [{"role": "user", "content": "Translate the following segment into Chinese, without additional explanation.\n\nMemory bandwidth dominates autoregressive decoding at small batch sizes."}],
    "max_tokens": 256,
    "stream": false
  }'
```

### Step 4: Standalone CLI Benchmarks & Profiling

```bash
./bin/hy18_sm61 bench   hy18_sq_w8pt.bin
./bin/hy18_sm61 bench   hy18_sq_w8pt.bin --shortlist hy18_sl_zh.bin
./bin/hy18_sm61 profile hy18_sq_w8pt.bin 384

./bin/it2_sm61 bench    it2_w8pt.bin
./bin/it2_sm61 profile  it2_w8pt.bin 384
```

---

## 📁 8. Repository Layout

```text
pascal-mt-sm61/
├── bin/
│   ├── hy18_sm61             # Stripped sm_61-only (0-PTX) CLI for Hy-MT3-1.8B
│   └── it2_sm61              # Stripped sm_61-only (0-PTX) CLI for Index-Translate-2B
├── lib/
│   ├── libhy18_sm61.so       # Stripped sm_61-only (0-PTX) C ABI shared library
│   └── libit2_sm61.so        # Stripped sm_61-only (0-PTX) C ABI shared library
├── server/
│   ├── pascal_mt_server.py   # OpenAI-compatible HTTP server (dynamic batching + prefix cache)
│   └── requirements.txt
├── scripts/
│   ├── export_hy18_sq.py     # SmoothQuant W8A8 exporter for Hy-MT3-1.8B
│   ├── export_it2_gguf.py    # GGUF -> W8A8 exporter for Index-Translate-2B
│   └── build_shortlist.py    # Optional target-language LM-head shortlist builder
├── docs/
│   ├── hero_benchmark.svg    # Cross-hardware decode showdown chart
│   ├── batch_scaling.svg     # Multi-batch & OpenAI HTTP scaling chart
│   └── stage_breakdown.svg   # Pascal sm_61 roofline & per-stage latency breakdown
├── SHA256SUMS.txt
├── LICENSE
└── README.md
```

---

## 📄 9. License

**MIT Non-Commercial License (MIT-NC)** — Copyright (c) 2026 [OmniDoc](https://omnidoc.top). See [LICENSE](LICENSE) for full terms.

- Free for **personal, academic, research, and non-commercial** use on NVIDIA Pascal (`sm_61`) GPUs.
- **Commercial use** (paid APIs, commercial SaaS, commercial production deployment, or resale) requires a separate commercial license from [OmniDoc](https://omnidoc.top).
- Precompiled binaries (`bin/`, `lib/`) may not be reverse engineered, decompiled, or patched to bypass `sm_61` hardware or model locks.
