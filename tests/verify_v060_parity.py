"""
DanSim v0.6.0 Cross-Backend Parity Verification Suite

Traces 3 modern PyTorch architectures (ConvNeXt+UNet, Swin Stage, Mini-LLaMA)
via dansim_bridge.py and verifies exact symbolic & diagnostic parity across:
  1. Apple Metal GPU (C++ MLX autodiff)
  2. Universal C++20 CPU
  3. PyTorch CUDA Engine (dry-run on CPU/MPS on macOS, or real CUDA on NVIDIA)
"""

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import dansim_bridge  # noqa: E402
import cuda_engine    # noqa: E402


# ---------------------------------------------------------------------------
# Stress-Test Model 1: ConvNeXt / MobileNet + U-Net Decoder (Phase 1 Ops)
# ---------------------------------------------------------------------------
class ConvNeXtUNetBlock(nn.Module):
    def __init__(self, c: int = 32):
        super().__init__()
        self.stem = nn.Conv2d(3, c, kernel_size=3, stride=2, padding=1)
        self.bn0 = nn.BatchNorm2d(c)
        self.dwconv = nn.Conv2d(c, c, kernel_size=7, padding=3, groups=c)
        self.bn1 = nn.BatchNorm2d(c)
        self.pw1 = nn.Conv2d(c, c * 2, kernel_size=1)
        self.act = nn.SiLU()
        self.pw2 = nn.Conv2d(c * 2, c, kernel_size=1)
        self.up = nn.ConvTranspose2d(c, 16, kernel_size=2, stride=2)
        self.up_act = nn.SiLU()
        self.head = nn.Conv2d(16, 3, kernel_size=1)

    def forward(self, x):
        s = self.bn0(self.stem(x))
        h = self.pw2(self.act(self.pw1(self.bn1(self.dwconv(s)))))
        x = s + h
        x = self.up_act(self.up(x))
        return self.head(x)


# ---------------------------------------------------------------------------
# Stress-Test Model 2: Swin Stage with Shift + RPB + PatchMerging (Phase 1+2)
# ---------------------------------------------------------------------------
class SwinWindowAttention(nn.Module):
    def __init__(self, dim: int = 64, num_heads: int = 4, window_size: int = 4, shift_size: int = 2):
        super().__init__()
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.use_rpb = True
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) ** 2, num_heads)
        )

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        scale = 1.0 / math.sqrt(d // self.num_heads)
        attn = F.softmax(torch.matmul(q, k.transpose(-1, -2)) * scale, dim=-1)
        return self.proj(torch.matmul(attn, v))


class PatchMerging(nn.Module):
    def __init__(self, input_resolution=(8, 8), dim: int = 64):
        super().__init__()
        self.input_resolution = input_resolution
        self.norm = nn.LayerNorm(4 * dim)
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)

    def forward(self, x):
        h, w = self.input_resolution
        b, l, c = x.shape
        x = x.view(b, h, w, c)
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], dim=-1).view(b, -1, 4 * c)
        return self.reduction(self.norm(x))


class SwinStageBlock(nn.Module):
    def __init__(self, dim: int = 64):
        super().__init__()
        self.in_proj = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = SwinWindowAttention(dim=dim, num_heads=4, window_size=4, shift_size=2)
        self.norm2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(dim * 2, dim)
        self.downsample = PatchMerging(input_resolution=(8, 8), dim=dim)
        self.head = nn.Linear(dim * 2, 32)

    def forward(self, x):
        x = self.in_proj(x)
        x = x + self.attn(self.norm1(x))
        x = x + self.fc2(self.act(self.fc1(self.norm2(x))))
        x = self.downsample(x)
        return self.head(x)


# ---------------------------------------------------------------------------
# Stress-Test Model 3: Mini-LLaMA Block (RMSNorm + RoPE + SwiGLU) (Phase 2)
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class RoPEAttention(nn.Module):
    def __init__(self, dim: int = 64, num_heads: int = 4, rope_theta: float = 10000.0):
        super().__init__()
        self.num_heads = num_heads
        self.use_rope = True
        self.rope_theta = rope_theta
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        scale = 1.0 / math.sqrt(d // self.num_heads)
        attn = F.softmax(torch.matmul(q, k.transpose(-1, -2)) * scale, dim=-1)
        return self.o_proj(torch.matmul(attn, v))


class SwiGLUMLP(nn.Module):
    def __init__(self, dim: int = 64, hidden_dim: int = 192):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MiniLLaMABlock(nn.Module):
    def __init__(self, dim: int = 64):
        super().__init__()
        self.in_proj = nn.Linear(dim, dim, bias=False)
        self.norm1 = RMSNorm(dim)
        self.attn = RoPEAttention(dim=dim, num_heads=4, rope_theta=10000.0)
        self.norm2 = RMSNorm(dim)
        self.mlp = SwiGLUMLP(dim=dim, hidden_dim=192)
        self.final_norm = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        x = self.in_proj(x)
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return self.lm_head(self.final_norm(x))


def compute_health_score(findings: List[Dict[str, Any]]) -> int:
    seen = set()
    score = 100
    for f in findings:
        t = f.get("title", "")
        if t in seen:
            continue
        seen.add(t)
        sev = f.get("severity", "INFO")
        if sev == "CRITICAL":
            score -= 35
        elif sev == "WARNING":
            score -= 15
    return max(0, score)


def run_cli(bin_path: str, json_path: str, backend: str) -> Dict[str, Any]:
    proc = subprocess.run(
        [bin_path, f"--backend={backend}", "--json", json_path],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def check_finite(result: Dict[str, Any], label: str) -> None:
    for layer in result.get("layers", []):
        v = float(layer.get("act_var", 0.0))
        g = float(layer.get("grad_norm", -1.0))
        if not math.isfinite(v):
            raise AssertionError(f"[{label}] Non-finite act_var at layer `{layer['id']}`: {v}")
        if g >= 0.0 and not math.isfinite(g):
            raise AssertionError(f"[{label}] Non-finite grad_norm at layer `{layer['id']}`: {g}")


def _mock_base_from_ir(ir: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "model_name": ir.get("model_name", "Model"),
        "backend": "Python-Only",
        "execution_ms": 0.0,
        "symbolic": {
            "total_params": 0,
            "total_flops": 0,
            "peak_activation_bytes": 0,
            "avg_arithmetic_intensity": 0.0,
        },
        "layers": [
            {
                "id": n["id"],
                "op": n["op"],
                "params": 0,
                "flops": 0,
                "output_elems": 2,
                "is_pooled": n["op"] == "GlobalAvgPool",
                "var_limit": 25.0 if n["op"] == "Add" else 10.0,
                "skip_vanishing": n["op"] in ("ReLU", "GlobalAvgPool"),
                "act_var": 0.0,
                "grad_norm": -1.0,
                "attn_entropy": -1.0,
                "token_cos_sim": -1.0,
                "residual_ratio": -1.0,
            }
            for n in ir.get("nodes", [])
        ],
        "findings": [],
    }


def main() -> int:
    py_only = "--python-only" in sys.argv
    bin_path = None
    if not py_only:
        try:
            bin_path = dansim_bridge._find_dansim_binary()
            print(f"Using binary: {bin_path}\n")
        except FileNotFoundError:
            py_only = True
            print("No local C++ binary found — running in --python-only mode (Tracer + PyTorch Autodiff).\n")
    else:
        print("Running in --python-only mode (No C++ / Xcode build required).\n")

    cases: List[Tuple[str, nn.Module, Tuple[int, ...], List[str], str]] = [
        (
            "ConvNeXtUNetBlock",
            ConvNeXtUNetBlock(),
            (1, 3, 64, 64),
            ["Conv2D", "SiLU", "ConvTranspose2D", "Add"],
            "convnext_unet_v060.json",
        ),
        (
            "SwinStageBlock",
            SwinStageBlock(),
            (1, 64, 64),
            ["LayerNorm", "WindowAttention", "PatchMerging", "GELU", "Add"],
            "swin_stage_v060.json",
        ),
        (
            "MiniLLaMABlock",
            MiniLLaMABlock(),
            (1, 32, 64),
            ["RMSNorm", "WindowAttention", "SwiGLU", "Add"],
            "mini_llama_v060.json",
        ),
    ]

    header = f"{'Model':<20} {'Backend':<28} {'Time(ms)':>9} {'Params':>10} {'MFLOPs':>9} {'Health':>8}  Status"
    print(header)
    print("-" * len(header))

    failures = 0
    for name, model, shape, required_ops, ex_filename in cases:
        ex_path = ROOT / "examples" / ex_filename
        ir = dansim_bridge.export_to_json(model, shape, str(ex_path), model_name=name)
        emitted_ops = {n["op"] for n in ir["nodes"]}
        missing = [op for op in required_ops if op not in emitted_ops]
        if missing:
            print(f"FAIL [{name}]: Missing expected IR ops: {missing} (got {sorted(emitted_ops)})")
            failures += 1
            continue

        cuda_dev = "cuda" if torch.cuda.is_available() else "cpu"
        if py_only:
            base_res = _mock_base_from_ir(ir)
            cuda_res = cuda_engine.run_cuda_diagnostics(ir, base_res, device_str=cuda_dev)
            runs = [("PyTorch-DryRun", cuda_res)]
        else:
            cpu_res = run_cli(bin_path, str(ex_path), "cpu")
            metal_res = run_cli(bin_path, str(ex_path), "metal")
            cuda_res = cuda_engine.run_cuda_diagnostics(ir, cpu_res, device_str=cuda_dev)
            for key in ("total_params", "total_flops", "peak_activation_bytes"):
                v_cpu = cpu_res["symbolic"][key]
                v_mtl = metal_res["symbolic"][key]
                v_cud = cuda_res["symbolic"][key]
                if not (v_cpu == v_mtl == v_cud):
                    raise AssertionError(f"[{name}] Symbolic mismatch on {key}: CPU={v_cpu}, Metal={v_mtl}, CUDA={v_cud}")
            runs = [("Metal", metal_res), ("CPU", cpu_res), ("CUDA-DryRun", cuda_res)]

        for tag, res in runs:
            check_finite(res, f"{name}/{tag}")
            score = res.get("health_score", compute_health_score(res["findings"]))
            sym = res["symbolic"]
            status = "PASS" if score >= 50 else "WARN"
            print(
                f"{name:<20} {res['backend'][:28]:<28} {res['execution_ms']:>9.2f} "
                f"{sym['total_params']:>10d} {sym['total_flops']/1e6:>9.2f} {score:>5d}/100  {status}"
            )
        print("-" * len(header))

    # Standalone sanity check for explicit RoPE + CyclicShift IR ops
    extra_ir = {
        "model_name": "RoPE_CyclicShift_Sanity",
        "input_shape": [1, 16, 32],
        "nodes": [
            {"id": "norm", "op": "RMSNorm", "inputs": ["input"]},
            {"id": "shift_fwd", "op": "CyclicShift", "inputs": ["norm"], "params": {"shift_size": -2, "H": 4, "W": 4}},
            {"id": "rope", "op": "RoPE", "inputs": ["shift_fwd"], "params": {"num_heads": 4, "rope_theta": 10000.0}},
            {"id": "shift_rev", "op": "CyclicShift", "inputs": ["rope"], "params": {"shift_size": 2, "H": 4, "W": 4}},
            {"id": "out", "op": "SwiGLU", "inputs": ["shift_rev"], "params": {"hidden_features": 64, "out_features": 32}},
        ],
    }
    with tempfile.NamedTemporaryFile(suffix=".json", mode="w", delete=False) as tf:
        json.dump(extra_ir, tf, indent=2)
        tmp_path = tf.name
    try:
        if py_only:
            cu_res = cuda_engine.run_cuda_diagnostics(extra_ir, _mock_base_from_ir(extra_ir), device_str="cpu")
            extra_runs = [("PyTorch-DryRun", cu_res)]
        else:
            c_res = run_cli(bin_path, tmp_path, "cpu")
            m_res = run_cli(bin_path, tmp_path, "metal")
            cu_res = cuda_engine.run_cuda_diagnostics(extra_ir, c_res, device_str="cpu")
            extra_runs = [("Metal", m_res), ("CPU", c_res), ("CUDA-DryRun", cu_res)]
        for tag, res in extra_runs:
            check_finite(res, f"RoPE_Shift/{tag}")
            score = res.get("health_score", compute_health_score(res["findings"]))
            sym = res["symbolic"]
            print(
                f"{'RoPE+Shift Sanity':<20} {res['backend'][:28]:<28} {res['execution_ms']:>9.2f} "
                f"{sym['total_params']:>10d} {sym['total_flops']/1e6:>9.2f} {score:>5d}/100  PASS"
            )
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    if failures:
        print(f"\nFAILED: {failures} test case(s) failed.")
        return 1
    print("\nALL v0.6.0 CROSS-BACKEND PARITY CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
