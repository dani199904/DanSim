# DanSim Studio

[![Release](https://img.shields.io/github/v/release/dani199904/DanSim?label=Release&color=58a6ff)](https://github.com/dani199904/DanSim/releases)
[![C++20](https://img.shields.io/badge/Core-C%2B%2B20-00599C.svg)](#architecture)
[![Apple MLX](https://img.shields.io/badge/macOS-Apple%20MLX%20Metal-black.svg)](#hardware-backends)
[![PyTorch CUDA](https://img.shields.io/badge/Linux%20%2F%20Win-PyTorch%20CUDA-76B900.svg)](#hardware-backends)

**Training-Free Neural Architecture Simulator & Explainable Debugger.**

Paste any PyTorch `nn.Module` and get exact symbolic telemetry (Params, FLOPs, Peak Activation Memory, Roofline Arithmetic Intensity), deterministic forward/backward signal diagnostics, a **0–100 Health Score**, and layer-level **Cause → Effect → Fix** root-cause explanations in milliseconds — before spending a single GPU hour on training.

---

## Architecture

```text
PyTorch nn.Module (Python)
   │
   ▼  python/dansim_bridge.py (Runtime Autograd-Lineage Tracer)
DanSim JSON IR
   │
   ▼  src/symbolic_engine.cpp (C++20 Symbolic Profiler)
Exact Shapes · Params · FLOPs · Peak Activation Memory · Roofline AI
   │
   ├──► Apple Metal GPU  (src/mlx_engine.cpp — Native C++ + MLX value_and_grad)
   ├──► NVIDIA CUDA GPU  (python/cuda_engine.py — PyTorch CUDA loss.backward())
   └──► Universal CPU    (src/cpu_engine.cpp — Fast 1–10 ms C++20 heuristic)
   │
   ▼  src/explainer_engine.cpp + ui/index.html
Health Score (0–100) · Root-Cause Findings (Cause → Effect → Fix) · Cascade Tracking
```

---

## Hardware Backends

| Backend | Target Platform | Execution Mode | Dependencies |
| :--- | :--- | :--- | :--- |
| **Apple Metal GPU** | macOS (Apple Silicon `arm64`) | Native C++ + Apple MLX true autodiff (`value_and_grad`) | Built into macOS `.pkg` (`mlx.metallib`) |
| **NVIDIA CUDA** | Linux / Windows (NVIDIA GPU) | PyTorch CUDA true autodiff (`loss.backward()`) overlaid on C++ symbolic telemetry | User's existing PyTorch CUDA env (zero LibTorch bloat) |
| **Universal CPU** | macOS / Linux / Windows | Ultra-fast (`1–10 ms`) C++20 forward diagnostic engine | Zero external runtime deps |

---

## Supported Native Operators (`v0.6.0`)

| Category | Native IR Operators |
| :--- | :--- |
| **Vision & Modern CNN** | `Conv2D` (standard, depthwise & grouped, dilation), `ConvTranspose2D` (U-Net decoders), `BatchNorm`, `SiLU`, `ReLU`, `GELU`, `GlobalAvgPool` |
| **Swin & Vision Transformers** | `WindowAttention` / `MultiHeadAttention` (cyclic `shift_size`, Relative Position Bias `use_rpb`), `CyclicShift` (`torch.roll`), `PatchMerging`, `LayerNorm`, `FlattenToTokens`, `TokenSelect` |
| **Modern LLMs** | `RMSNorm`, `SwiGLU`, `RoPE` (standalone & fused inside attention), `Linear`, `Softmax` |
| **Graph & Residual Wiring** | `Add` (residual skip + norm ratio tracking), `Concat` (multi-branch channel/sequence fusion) |

---

## Explainable Diagnostics & Thresholds

DanSim pinpoints the first failing layer, tracks downstream cascades, and computes a **Health Score (0–100)**:

| Diagnostic Check | Trigger Condition | Severity |
| :--- | :--- | :--- |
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
| **macOS (Apple Silicon)** | `DanSim-v0.6.0-macOS-arm64.pkg` | Run installer → open **DanSim** from `/Applications` (auto-opens Studio in browser) |
| **Windows (64-bit)** | `DanSim-v0.6.0-Windows-Setup.exe` | Run setup → launch **DanSim Studio** from Desktop or Start Menu |
| **Linux (Ubuntu/Debian)** | `DanSim-v0.6.0-Linux-amd64.deb` | `sudo dpkg -i DanSim-v0.6.0-Linux-amd64.deb` → run `dansim-studio` or launch from App Menu |

---

## Quick Start

### 1. Local Web Studio (Auto-detects Conda / venv PyTorch environments)
```bash
python3 ui/server.py
```

### 2. CLI Analysis & Architecture Diff Mode
```bash
# Analyze an IR graph (Metal on macOS, or CPU fallback)
./build/dansim --backend=auto examples/swin_stage_v060.json

# Output machine-readable JSON telemetry
./build/dansim --backend=cpu --json examples/mini_llama_v060.json

# Compare baseline vs. modified architecture side-by-side
./build/dansim --diff examples/swin_block_broken.json examples/swin_block_healthy.json
```

### 3. Python Bridge API
```python
import torch.nn as nn
from python import dansim_bridge

class TinyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.act = nn.SiLU()
    def forward(self, x):
        return self.act(self.conv(x))

dansim_bridge.analyze(TinyBlock(), input_shape=(1, 3, 64, 64))
```

---

## Cross-Backend Parity Verification

Run the stress-test suite (ConvNeXt + U-Net decoder, Swin Stage with Shift/RPB/PatchMerging, Mini-LLaMA with RMSNorm/RoPE/SwiGLU):

```bash
# Full Metal + CPU + PyTorch dry-run parity check (requires compiled binary)
python3 tests/verify_v060_parity.py

# Tracer + PyTorch autodiff check only (no C++ build required)
python3 tests/verify_v060_parity.py --python-only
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

Pushing a version tag (`v*`) triggers GitHub Actions to compile, smoke-test all `v0.6.0` architectures, and publish macOS `.pkg`, Linux `.deb`/`.tar.gz`, and Windows `Setup.exe` installers automatically:

```bash
git tag v0.6.0
git push origin v0.6.0
```
