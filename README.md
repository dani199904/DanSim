# DanSim Studio

**by Danson Marketing** — Training-Free Neural Architecture Simulator & Explainable Debugger.

Paste any PyTorch `nn.Module` architecture and get instant, pre-training diagnostics in milliseconds — before spending a single minute of GPU training time.

---

## Download & Install (GitHub Releases)

Download the installer for your platform from the **Releases** page:

| Platform | Installer File | How to Launch |
| :--- | :--- | :--- |
| **macOS (Apple Silicon)** | `DanSim-v0.5.1-macOS-arm64.pkg` | Double-click installer → open **DanSim** from `/Applications` (auto-opens browser) |
| **Windows (64-bit)** | `DanSim-v0.5.1-Windows-Setup.exe` | Run setup → click **DanSim Studio** shortcut on Desktop or Start Menu |
| **Linux (Ubuntu/Debian)** | `DanSim-v0.5.1-Linux-amd64.deb` | `sudo dpkg -i DanSim-v0.5.1-Linux-amd64.deb` → open **DanSim Studio** from App Menu or run `dansim-studio` |

### Hardware Auto-Detection & Backends
* **macOS (Apple Silicon):** Automatically runs true backpropagation on **Apple MLX (Metal GPU)** with **Universal C++20 CPU** fallback.
* **Linux & Windows:** Automatically runs true backpropagation on **NVIDIA CUDA (PyTorch)** when a CUDA GPU is detected in your selected Python/Conda environment, with **Universal C++20 CPU** fallback.

---

## Key Features

* **Direct PyTorch Code Tracing:** Paste multi-branch CNNs, U-Nets, ResNets, Vision Transformers, or Hybrid CNN-Transformers directly in the UI — no manual JSON required.
* **Symbolic Telemetry:** Exact Parameter count, FLOPs, Peak Activation Memory, and Roofline Arithmetic Intensity.
* **Pre-Training Health Diagnostics:** Detects Activation Variance Explosion, Signal Attenuation, Gradient Vanishing/Explosion, Attention Collapse (Entropy), and Token Rank Collapse.
* **Explainable Insights (Cause → Effect → Fix):** Pinpoints exact problematic layers, tracks downstream cascades, and suggests concrete architectural fixes.

---

## Build From Source

```bash
mkdir -p build && cd build
cmake -DCMAKE_BUILD_TYPE=Release ..
cmake --build . -j
cd ..
python3 ui/server.py
```

*(On macOS without full Xcode installed, pass `-DDANSIM_ENABLE_MLX=OFF` to build the Universal C++20 CPU engine.)*

---

## Automated Cross-Platform Releases (Maintainers)

Push a version tag to automatically compile and publish macOS `.pkg`, Linux `.deb`/`.tar.gz`, and Windows `Setup.exe` installers via GitHub Actions:

```bash
git tag v0.5.1
git push origin v0.5.1
```
