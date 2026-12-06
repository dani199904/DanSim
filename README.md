# DanSim Studio

**Training-Free Neural Architecture Simulator & Explainable Debugger.**

Stop wasting hours of GPU time only to discover at Epoch 20 that your architecture has exploding activations, vanishing gradients, or collapsing attention. **DanSim Studio** lets you paste any PyTorch `nn.Module` and mathematically simulate its forward/backward signal flow in milliseconds — before you ever load a dataset or start training.

---

## Why DanSim?

When designing custom neural networks (CNNs, Vision Transformers, U-Nets, or Hybrid architectures), subtle structural bugs — like a missing Pre-LN, unscaled residual additions, or bad projection scaling — silently break training.

Instead of running trial-and-error training loops, DanSim analyzes your architecture at initialization using **symbolic graph analysis** and **hardware-accelerated autodiff**, giving you:

* **An Instant Health Score (0–100):** Know immediately if your model is `Ready to Train` or `Needs Tuning`.
* **Root-Cause Diagnosis (Cause → Effect → Fix):** Pinpoints the exact layer where instability starts, tracks which downstream layers it cascades into, and tells you how to fix it.
* **Layer-by-Layer Telemetry:** Inspect Signal Variance, Gradient Norm, Attention Entropy, Token Cosine Similarity, FLOPs, Parameters, and Peak Activation Memory for every node.

---

## What DanSim Catches (Before Training)

| Failure Mode | What DanSim Measures | Why It Matters |
| :--- | :--- | :--- |
| **Activation Variance Explosion** | Layer-wise signal variance (`act_var`) | Prevents `NaN` loss and saturated GELU/Softmax layers caused by unnormalized residuals or bad init scales. |
| **Signal Collapse / Dying Activations** | Near-zero activation variance | Catches over-attenuated pathways and dying ReLUs before features vanish. |
| **Gradient Vanishing / Explosion** | True backpropagation L2 `grad_norm` | Identifies broken gradient highways or aggressive scaling that would require extreme gradient clipping. |
| **Attention Collapse & Diffusion** | Normalized Attention Entropy | Detects over-sharp (saturated) or near-uniform (average-pooling) attention maps in Transformers. |
| **Token Rank Collapse** | Average Token Cosine Similarity | Flags when repeated self-attention layers push all tokens to become identical, killing expressivity. |
| **Imbalanced Residual Streams** | Branch norm ratio at `Add` nodes | Catches skip connections that completely overpower (or get drowned out by) the residual block. |

---

## How It Works

1. **Zero-Boilerplate PyTorch Tracing:** Paste your `nn.Module` directly into DanSim Studio. A runtime autograd tracer converts your Python model (including multi-branch skips, `F.relu`/`F.gelu`, flatten/transpose, and `nn.TransformerEncoder`) into a clean Intermediate Representation (IR).
2. **Symbolic Profiling (C++20):** Calculates exact Parameter counts, FLOPs, Peak Activation Memory, and Roofline Arithmetic Intensity (`FLOPs/Byte`).
3. **Hardware-Accelerated Simulation:** Runs a deterministic forward + backward diagnostic pass on your local hardware (**Apple Metal GPU**, **NVIDIA CUDA**, or **Universal CPU**).
4. **Explainable Root-Cause Engine:** Correlates anomalies across the graph, groups cascading errors, and outputs concrete architectural fixes.

---

## Download & Install (`v0.5.1`)

Download the installer for your operating system from the **GitHub Releases** page:

| Platform | Installer File | How to Launch |
| :--- | :--- | :--- |
| **macOS (Apple Silicon)** | `DanSim-v0.5.1-macOS-arm64.pkg` | Double-click installer → open **DanSim** from `/Applications` (auto-opens browser) |
| **Windows (64-bit)** | `DanSim-v0.5.1-Windows-Setup.exe` | Run setup → click **DanSim Studio** on Desktop or Start Menu |
| **Linux (Ubuntu/Debian)** | `DanSim-v0.5.1-Linux-amd64.deb` | `sudo dpkg -i DanSim-v0.5.1-Linux-amd64.deb` → launch from App Menu or run `dansim-studio` |

---

## Hardware Backends

DanSim automatically detects your system hardware and selects the fastest available backend:

* **macOS (Apple Silicon):** Native C++ + **Apple MLX (Metal GPU)** for true backpropagation (`value_and_grad`), with **Universal C++20 CPU** fallback.
* **Linux & Windows:** **NVIDIA CUDA (PyTorch)** for true backpropagation (`loss.backward()`) when a CUDA GPU is present in your selected Python/Conda environment, with **Universal C++20 CPU** fallback.
* **Universal C++20 CPU:** Ultra-fast (`1–10 ms`) zero-dependency forward heuristic engine that works on any laptop or headless server without a GPU.

---

## Quick Start

1. **Launch DanSim Studio** — the local web interface opens automatically in your browser.
2. **Select Python / Conda Environment** — DanSim auto-discovers your local Conda and venv installations with PyTorch.
3. **Paste Your PyTorch Model** and enter an input shape (e.g., `1, 3, 224, 224`):

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SampleHybridModel(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        self.stem = nn.Conv2d(3, dim, kernel_size=16, stride=16)
        self.bn = nn.BatchNorm2d(dim)
        self.norm = nn.LayerNorm(dim)
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=4, dim_feedforward=512, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Linear(dim, 10)

    def forward(self, x):
        x = F.gelu(self.bn(self.stem(x)))
        tokens = self.norm(x.flatten(2).transpose(1, 2))
        out = self.encoder(tokens)
        return self.head(out[:, 0])
```

4. Click **Run Architecture Simulation** to view your Health Score, root-cause findings, and full layer-by-layer telemetry.

---

## Supported Architectures & Operators

* **Architectures:** CNNs, ResNets, U-Nets, Vision Transformers (ViT), Hybrid CNN-Transformers, and custom multi-branch networks.
* **Operators:** `Conv2d`, `Linear`, `BatchNorm2d`, `LayerNorm`, `ReLU`, `GELU`, `MultiHeadAttention` / `WindowAttention`, `Add` (residuals), `Concat`, `FlattenToTokens`, `TokenSelect`, and `GlobalAvgPool`.

---

*Built by **Danial Ahmed**.*
