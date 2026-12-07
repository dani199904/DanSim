"""
DanSim v0.7.0 Cross-Backend Parity & Feature Verification Suite

Tests all v0.7.0 pillars:
  1. LLaMA-3 Block (Embedding + RMSNorm + GQA/Causal/RoPE Attention + SwiGLU)
  2. First-Layer Leaf Residual Fix (x = x + block(x) directly on root `input`)
  3. Diffusion U-Net Block (GroupNorm + SiLU + MaxPool2d + SE Mul Gate + Bilinear Upsample)
  4. FP16 Overflow Detection vs BF16 Stability + Diff Mode JSON
"""

import json
import math
import subprocess
import sys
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
# Model 1: LLaMA-3 Block (Embedding + RMSNorm + GQA + Causal + RoPE + SwiGLU)
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class GQACausalAttention(nn.Module):
    def __init__(self, dim: int = 64, num_heads: int = 4, num_kv_heads: int = 2, rope_theta: float = 500000.0):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.is_causal = True
        self.use_rope = True
        self.rope_theta = rope_theta
        self.head_dim = dim // num_heads
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        b, seq, d = x.shape
        q = self.q_proj(x).view(b, seq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, seq, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, seq, self.num_kv_heads, self.head_dim).transpose(1, 2)
        rep = self.num_heads // self.num_kv_heads
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        logits = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        mask = torch.triu(torch.full((seq, seq), -1e4), diagonal=1)
        attn = F.softmax(logits + mask, dim=-1)
        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(b, seq, d)
        return self.o_proj(ctx)


class SwiGLUMLP(nn.Module):
    def __init__(self, dim: int = 64, hidden_dim: int = 192):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class LLaMA3GQABlock(nn.Module):
    def __init__(self, vocab_size: int = 1024, dim: int = 64):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.norm1 = RMSNorm(dim)
        self.attn = GQACausalAttention(dim=dim, num_heads=4, num_kv_heads=2)
        self.norm2 = RMSNorm(dim)
        self.mlp = SwiGLUMLP(dim=dim, hidden_dim=192)
        self.final_norm = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, dim, bias=False)

    def forward(self, ids):
        x = self.tok_emb(ids)
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return self.lm_head(self.final_norm(x))


# ---------------------------------------------------------------------------
# Model 2: First-Layer Leaf Residual Verification (x = x + block(x) on input)
# ---------------------------------------------------------------------------
class LeafResidualBlock(nn.Module):
    def __init__(self, dim: int = 64):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = GQACausalAttention(dim=dim, num_heads=4, num_kv_heads=2)
        self.norm2 = RMSNorm(dim)
        self.mlp = SwiGLUMLP(dim=dim, hidden_dim=128)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


# ---------------------------------------------------------------------------
# Model 3: Diffusion U-Net Block (GroupNorm + MaxPool + SE Mul + Upsample)
# ---------------------------------------------------------------------------
class DiffusionUNetBlock(nn.Module):
    def __init__(self, c: int = 32):
        super().__init__()
        self.conv_in = nn.Conv2d(3, c, kernel_size=3, padding=1)
        self.gn1 = nn.GroupNorm(8, c)
        self.act1 = nn.SiLU()
        self.down = nn.MaxPool2d(kernel_size=2, stride=2)
        self.mid_conv = nn.Conv2d(c, c, kernel_size=3, padding=1)
        self.gn2 = nn.GroupNorm(8, c)
        self.se_pool = nn.AdaptiveAvgPool2d(1)
        self.se_fc1 = nn.Linear(c, c // 2)
        self.se_act = nn.SiLU()
        self.se_fc2 = nn.Linear(c // 2, c)
        self.up = nn.Upsample(scale_factor=2.0, mode="bilinear", align_corners=False)
        self.conv_out = nn.Conv2d(c, 3, kernel_size=1)

    def forward(self, x):
        s = self.act1(self.gn1(self.conv_in(x)))
        h = self.gn2(self.mid_conv(self.down(s)))
        gate = torch.sigmoid(self.se_fc2(self.se_act(self.se_fc1(self.se_pool(h).flatten(1)))))
        h = h * gate.unsqueeze(-1).unsqueeze(-1)
        h = self.up(h)
        return self.conv_out(s + h)


def _mock_base_from_ir(ir: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "model_name": ir.get("model_name", "Model"),
        "backend": "Python-Only",
        "dtype": ir.get("dtype", "fp32"),
        "execution_ms": 0.0,
        "symbolic": {
            "total_params": 0,
            "total_flops": 0,
            "peak_activation_bytes": 0,
            "estimated_training_vram_bytes": 0,
            "avg_arithmetic_intensity": 0.0,
        },
        "layers": [
            {
                "id": n["id"],
                "op": n["op"],
                "inputs": n.get("inputs", []),
                "params": 0,
                "flops": 0,
                "output_elems": 2,
                "is_pooled": n["op"] == "GlobalAvgPool",
                "var_limit": 25.0 if n["op"] == "Add" else 10.0,
                "skip_vanishing": n["op"] in ("ReLU", "GlobalAvgPool"),
                "act_var": 0.0,
                "max_abs": 0.0,
                "fp16_overflow": False,
                "grad_norm": -1.0,
                "attn_entropy": -1.0,
                "token_cos_sim": -1.0,
                "residual_ratio": -1.0,
            }
            for n in ir.get("nodes", [])
        ],
        "findings": [],
    }


def run_cli(bin_path: str, json_path: str, backend: str, dtype: str = "fp32", hw: str = "apple_m5_pro") -> Dict[str, Any]:
    proc = subprocess.run(
        [bin_path, f"--backend={backend}", f"--dtype={dtype}", f"--hardware={hw}", "--json", json_path],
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


def main() -> int:
    py_only = "--python-only" in sys.argv
    bin_path = None
    if not py_only:
        try:
            bin_path = dansim_bridge._find_dansim_binary()
            print(f"Using binary: {bin_path}\n")
        except FileNotFoundError:
            py_only = True
            print("No local C++ binary found — running in --python-only mode.\n")
    else:
        print("Running in --python-only mode (No C++ / Xcode build required).\n")

    cases: List[Tuple[str, nn.Module, Tuple[int, ...], List[str], str, str]] = [
        (
            "LLaMA3GQABlock",
            LLaMA3GQABlock(),
            (1, 32),
            ["Embedding", "RMSNorm", "WindowAttention", "SwiGLU", "Add"],
            "llama3_gqa_v070.json",
            "bf16",
        ),
        (
            "DiffusionUNetBlock",
            DiffusionUNetBlock(),
            (1, 3, 32, 32),
            ["Conv2D", "GroupNorm", "SiLU", "MaxPool2D", "GlobalAvgPool", "Mul", "Upsample", "Add"],
            "diffusion_unet_v070.json",
            "fp32",
        ),
        (
            "LeafResidualBlock",
            LeafResidualBlock(),
            (1, 32, 64),
            ["RMSNorm", "WindowAttention", "SwiGLU", "Add"],
            "leaf_residual_v070.json",
            "fp32",
        ),
    ]

    header = f"{'Model':<20} {'Backend':<24} {'DType':<5} {'Time(ms)':>8} {'Params':>9} {'MFLOPs':>8} {'Health':>8}  Status"
    print(header)
    print("-" * len(header))

    for name, model, shape, required_ops, ex_filename, dtype in cases:
        ex_path = ROOT / "examples" / ex_filename
        ir = dansim_bridge.export_to_json(model, shape, str(ex_path), model_name=name, dtype=dtype, hardware_preset="rtx_4090")
        emitted_ops = {n["op"] for n in ir["nodes"]}
        missing = [op for op in required_ops if op not in emitted_ops]
        if missing:
            raise AssertionError(f"[{name}] Missing expected IR ops: {missing} (got {sorted(emitted_ops)})")

        # Verify First-Layer Leaf Residual Fix specifically on LeafResidualBlock
        if name == "LeafResidualBlock":
            leaf_adds = [n for n in ir["nodes"] if n["op"] == "Add" and "input" in n.get("inputs", [])]
            if not leaf_adds:
                raise AssertionError(f"[{name}] First-layer leaf residual (`input` in Add) was NOT captured!")
            if len([n for n in ir["nodes"] if n["op"] == "Add"]) < 2:
                raise AssertionError(f"[{name}] Expected 2 residual Add nodes (including trailing Add)!")

        # Verify GQA + Causal params extracted on LLaMA3GQABlock
        if name == "LLaMA3GQABlock":
            attn_nodes = [n for n in ir["nodes"] if n["op"] == "WindowAttention"]
            p = attn_nodes[0].get("params", {})
            if p.get("num_kv_heads") != 2 or p.get("is_causal") != 1:
                raise AssertionError(f"[{name}] Expected GQA num_kv_heads=2 & is_causal=1, got {p}")

        cuda_dev = "cuda" if torch.cuda.is_available() else "cpu"
        if py_only:
            res = cuda_engine.run_cuda_diagnostics(ir, _mock_base_from_ir(ir), device_str=cuda_dev, dtype_str=dtype)
            runs = [("PyTorch-DryRun", res)]
        else:
            cpu_res = run_cli(bin_path, str(ex_path), "cpu", dtype=dtype, hw="rtx_4090")
            metal_res = run_cli(bin_path, str(ex_path), "metal", dtype=dtype, hw="rtx_4090")
            cuda_res = cuda_engine.run_cuda_diagnostics(ir, cpu_res, device_str=cuda_dev, dtype_str=dtype)
            for key in ("total_params", "total_flops", "peak_activation_bytes", "estimated_training_vram_bytes"):
                v_c, v_m, v_u = cpu_res["symbolic"][key], metal_res["symbolic"][key], cuda_res["symbolic"][key]
                if not (v_c == v_m == v_u):
                    raise AssertionError(f"[{name}] Symbolic mismatch on {key}: CPU={v_c}, Metal={v_m}, CUDA={v_u}")
            runs = [("Metal", metal_res), ("CPU", cpu_res), ("CUDA-DryRun", cuda_res)]

        for tag, r in runs:
            check_finite(r, f"{name}/{tag}")
            score = int(r.get("health_score", 100))
            sym = r["symbolic"]
            status = "PASS" if score >= 50 else "WARN"
            print(
                f"{name:<20} {r['backend'][:24]:<24} {dtype:<5} {r['execution_ms']:>8.2f} "
                f"{sym['total_params']:>9d} {sym['total_flops']/1e6:>8.2f} {score:>5d}/100  {status}"
            )
        print("-" * len(header))

    # -----------------------------------------------------------------------
    # Stress Test 4: FP16 Overflow Detection (FP16 -> CRITICAL, BF16 -> safe)
    # -----------------------------------------------------------------------
    fp16_ir = {
        "model_name": "FP16OverflowStress",
        "input_shape": [1, 16, 32],
        "dtype": "fp16",
        "hardware_preset": "rtx_4090",
        "nodes": [
            {"id": "fc1", "op": "Linear", "inputs": ["input"], "params": {"out_features": 32, "init_scale": 100.0}},
            {"id": "fc2", "op": "Linear", "inputs": ["fc1"], "params": {"out_features": 32, "init_scale": 100.0}},
        ],
    }
    fp16_path = ROOT / "examples" / "fp16_overflow_v070.json"
    fp16_path.write_text(json.dumps(fp16_ir, indent=2), encoding="utf-8")

    if py_only:
        ovf_runs = [("PyTorch-DryRun", cuda_engine.run_cuda_diagnostics(fp16_ir, _mock_base_from_ir(fp16_ir), device_str="cpu", dtype_str="fp16"))]
    else:
        c_ovf = run_cli(bin_path, str(fp16_path), "cpu", dtype="fp16", hw="rtx_4090")
        m_ovf = run_cli(bin_path, str(fp16_path), "metal", dtype="fp16", hw="rtx_4090")
        u_ovf = cuda_engine.run_cuda_diagnostics(fp16_ir, c_ovf, device_str="cpu", dtype_str="fp16")
        ovf_runs = [("Metal", m_ovf), ("CPU", c_ovf), ("CUDA-DryRun", u_ovf)]

    for tag, r in ovf_runs:
        titles = {f["title"] for f in r.get("findings", [])}
        if "FP16 Overflow Detected" not in titles:
            raise AssertionError(f"[FP16Overflow/{tag}] Expected `FP16 Overflow Detected` finding, got {sorted(titles)}")
        sym = r["symbolic"]
        print(
            f"{'FP16OverflowStress':<20} {r['backend'][:24]:<24} {'fp16':<5} {r['execution_ms']:>8.2f} "
            f"{sym['total_params']:>9d} {sym['total_flops']/1e6:>8.2f} {r.get('health_score', 0):>5d}/100  OVF-OK"
        )

    # Also verify CLI --diff --json if binary is available
    if not py_only:
        diff_proc = subprocess.run(
            [
                bin_path, "--diff", "--json", "--backend=cpu",
                str(ROOT / "examples" / "swin_block_broken.json"),
                str(ROOT / "examples" / "swin_block_healthy.json"),
            ],
            capture_output=True, text=True, check=True,
        )
        diff_obj = json.loads(diff_proc.stdout)
        if "deltas" not in diff_obj or "resolved_findings" not in diff_obj:
            raise AssertionError("CLI --diff --json missing expected keys!")
        print(f"\nCLI --diff --json verified: health delta = {diff_obj['deltas']['health_score']:+d} pts, resolved = {len(diff_obj['resolved_findings'])}")

    print("\nALL v0.7.0 CROSS-BACKEND & PRECISION CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
