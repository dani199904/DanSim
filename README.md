# DanSim Studio

[![Release](https://img.shields.io/github/v/release/dani199904/DanSim?label=Release&color=58a6ff)](https://github.com/dani199904/DanSim/releases)
[![C++20](https://img.shields.io/badge/Core-C%2B%2B20-00599C.svg)](#architecture)
[![Apple MLX](https://img.shields.io/badge/macOS-Apple%20MLX%20Metal-black.svg)](#hardware-backends)
[![PyTorch CUDA](https://img.shields.io/badge/Linux%20%2F%20Win-PyTorch%20CUDA-76B900.svg)](#hardware-backends)

**Training-Free Neural Architecture Simulator & Explainable Debugger.**

Paste any PyTorch `nn.Module` and get exact symbolic telemetry (Params, FLOPs, Peak Activation Memory, Estimated Training VRAM, Hardware Roofline AI), deterministic forward/backward diagnostics in **FP32 / BF16 / FP16**, an **Interactive SVG Architecture Graph**, **Side-by-Side Diff Mode**, a **0–100 Health Score**, and layer-level **Cause → Effect → Fix** root-cause explanations in milliseconds — before spending a single GPU hour on training.

---

## Architecture

```text
PyTorch nn.Module (Python)
   │
   ▼  python/dansim_bridge.py (Runtime Autograd-Lineage Tracer)
DanSim JSON IR  (with DType + Hardware Roofline Target)
   │
   ▼  src/symbolic_engine.cpp (C++20 Symbolic Profiler)
Exact Shapes · Params · FLOPs · Peak Act Mem · Est AdamW Train VRAM · Roofline AI
   │
   ├──► Apple Metal GPU  (src/mlx_engine.cpp — Native C++ + MLX value_and_grad)
   ├──► NVIDIA CUDA GPU  (python/cuda_engine.py — PyTorch CUDA loss.backward())
   └──► Universal CPU    (src/cpu_engine.cpp — Fast 1–10 ms C++20 heuristic)
   │
   ▼  src/explainer_engine.cpp + ui/index.html
Health Score (0–100) · Interactive SVG DAG · Side-by-Side Diff · MD/JSON Export
```

---

## What's New in `v0.7.0`

* **True Multi-Head, GQA, Causal & Windowed Attention:** Real `(B, H, T, head_dim)` head splitting, Grouped-Query Attention (`num_kv_heads`), causal-calibrated Attention Entropy (`is_causal`), and true $M \times M$ local Swin window partitioning (`window_size`).
* **First-Layer Leaf Residual Capture + Expanded Vision/LLM Ops:** Captures root skip connections (`x = x + block(x)`), trailing residual adds, and adds native `GroupNorm`, `MaxPool2D`, `AvgPool2D`, `Upsample` (nearest/bilinear), `Mul` (SE/gating), and `Embedding`.
* **Interactive SVG DAG & Side-by-Side Diff Tab:** Visualize health-colored nodes, skip edges, and failure cascades directly in Studio; compare Baseline vs. Modified architectures side-by-side with Health Score delta and Fixed vs. New findings; export reports as **Markdown** or **JSON**.
* **Precision (`FP32` / `BF16` / `FP16`), Training VRAM & Hardware Roofline Presets:** Catch **FP16 Overflow** (`> 65504`) before training, estimate AdamW Training VRAM (Weights + Grads + Optimizer States + Activations), and classify layers as Mem-Bound vs. Compute-Bound against `Apple M5 Pro`, `Apple M4 Pro`, `RTX 4090`, `A100`, `H100`, or `CPU`.

---

## Hardware Backends

| Backend | Target Platform | Execution Mode | Dependencies |
| :--- | :--- | :--- | :--- |
| **Apple Metal GPU** | macOS (Apple Silicon `arm64`) | Native C++ + Apple MLX true autodiff (`value_and_grad`) in FP32/BF16/FP16 | Built into macOS `.pkg` (`mlx.metallib`) |
| **NVIDIA CUDA** | Linux / Windows (NVIDIA GPU) | PyTorch CUDA true autodiff (`loss.backward()`) overlaid on C++ symbolic telemetry | User's existing PyTorch CUDA env (zero LibTorch bloat) |
| **Universal CPU** | macOS / Linux / Windows | Ultra-fast (`1–10 ms`) C++20 forward diagnostic engine with FP16/BF16 emulation | Zero external runtime deps |

---

## Supported Native Operators (`v0.7.0`)

| Category | Native IR Operators |
| :--- | :--- |
| **Vision, CNN & Diffusion** | `Conv2D` (standard, depthwise & grouped, dilation), `ConvTranspose2D`, `GroupNorm`, `BatchNorm`, `MaxPool2D`, `AvgPool2D`, `GlobalAvgPool`, `Upsample` (nearest/bilinear), `SiLU`, `ReLU`, `GELU` |
| **Swin & Vision Transformers** | `WindowAttention` / `MultiHeadAttention` (local `window_size`, cyclic `shift_size`, Relative Position Bias `use_rpb`), `CyclicShift` (`torch.roll`), `PatchMerging`, `LayerNorm`, `FlattenToTokens`, `TokenSelect` |
| **Modern LLMs (LLaMA-3 / Qwen)** | `Embedding`, `RMSNorm`, `SwiGLU`, `RoPE` (standalone & fused), `WindowAttention` (`num_kv_heads` GQA + `is_causal`), `Linear`, `Softmax` |
| **Graph & Residual Wiring** | `Add` (residual skip + leaf input capture + norm ratio), `Mul` (SE channel gating), `Concat` (multi-branch fusion) |

---

## Explainable Diagnostics & Thresholds

| Diagnostic Check | Trigger Condition | Severity |
| :--- | :--- | :--- |
| **FP16 Overflow / Dynamic Range** | `max_abs > 65504` / `Inf` (`CRITICAL`) or `> 16384` (`WARNING`) in FP16 mode | `CRITICAL` / `WARNING` |
| **Activation Variance Explosion** | `act_var > 10.0` (`> 25.0` on `Add`) or `NaN/Inf` | `CRITICAL` |
| **Signal Attenuation (Vanishing)** | `act_var < 0.05` (excluding `ReLU` & post-pooling) | `WARNING` |
| **Gradient Vanishing** | `grad_norm < 1e-4` or `> 10x` drop within same op type | `CRITICAL` |
| **Gradient Explosion** | `grad_norm > 100.0` (`WARNING`) or `NaN/Inf` (`CRITICAL`) | `WARNING` / `CRITICAL` |
| **Attention Collapse / Diffuse** | Normalized entropy `< 0.25` (`CRITICAL`) or `> 0.98` (`WARNING`) | `CRITICAL` / `WARNING` |
| **Token Rank Collapse** | Average pairwise token cosine similarity `> 0.85` | `WARNING` |
| **Bypassed Residual Branch** | Main / skip L2 norm ratio `< 0.05` | `WARNING` |

---

## Download & Install (GitHub Releases)

Grab the pre-built installer for your OS from **[Releases](https://github.com/dani199904/DanSim/releases)**:

| Platform | Installer | Launch |
| :--- | :--- | :--- |
| **macOS (Apple Silicon)** | `DanSim-v0.7.1-macOS-arm64.pkg` | Run installer → open **DanSim** from `/Applications` (auto-opens Studio in browser) |
| **Windows (64-bit)** | `DanSim-v0.7.1-Windows-Setup.exe` | Run setup → launch **DanSim Studio** from Desktop or Start Menu |
| **Linux (Ubuntu/Debian)** | `DanSim-v0.7.1-Linux-amd64.deb` | `sudo dpkg -i DanSim-v0.7.1-Linux-amd64.deb` → run `dansim-studio` or launch from App Menu |

---

## Quick Start

### 1. Local Web Studio
```bash
python3 ui/server.py
```

### 2. CLI Analysis, Precision, Roofline & Diff Mode
```bash
# Simulate a LLaMA-3 GQA block in BF16 targeting NVIDIA RTX 4090 Roofline
./build/dansim --backend=auto --dtype=bf16 --hardware=rtx_4090 examples/llama3_gqa_v070.json

# Check for FP16 overflow risks in JSON mode
./build/dansim --backend=auto --dtype=fp16 --json examples/fp16_overflow_v070.json

# Compare baseline vs. modified architecture (human table or structured JSON)
./build/dansim --diff examples/swin_block_broken.json examples/swin_block_healthy.json
./build/dansim --diff --json examples/swin_block_broken.json examples/swin_block_healthy.json
```

### 3. Cross-Backend Parity Verification
```bash
# Full Metal + CPU + PyTorch parity suite (requires compiled binary)
python3 tests/verify_v070_parity.py

# Tracer + PyTorch autodiff check only (no C++ build required)
python3 tests/verify_v070_parity.py --python-only
```

---

## Build From Source

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

*(On macOS without full Xcode / Metal compiler installed, pass `-DDANSIM_ENABLE_MLX=OFF` to build the Universal C++20 CPU engine.)*

---

## Automated Cross-Platform Releases

```bash
git tag v0.7.1
git push origin v0.7.1
```
