"""
DanSim PyTorch CUDA Backend (NVIDIA GPU True Autodiff Engine)

Runs DanSim IR graphs on NVIDIA GPUs via PyTorch CUDA with true backpropagation
(loss.backward()), producing telemetry and findings aligned with Apple MLX Metal.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn.functional as F


def _get_param(node: Dict[str, Any], key: str, default: Any) -> Any:
    params = node.get("params") or {}
    return params.get(key, default)


def _compute_findings(layers: List[Dict[str, Any]]) -> Dict[str, Any]:
    findings: List[Dict[str, Any]] = []
    prev_grad_by_op: Dict[str, float] = {}

    for layer in layers:
        lid = layer["id"]
        op = layer.get("op", "")
        var = float(layer.get("act_var", 1.0))
        gnorm = float(layer.get("grad_norm", -1.0))
        ent = float(layer.get("attn_entropy", -1.0))
        cos_sim = float(layer.get("token_cos_sim", -1.0))
        res_ratio = float(layer.get("residual_ratio", -1.0))
        out_elems = int(layer.get("output_elems", 0))
        is_pooled = bool(layer.get("is_pooled", False))

        if out_elems > 1 and not is_pooled:
            if var > 10.0:
                findings.append({
                    "severity": "CRITICAL",
                    "layer_id": lid,
                    "title": "Activation Variance Explosion",
                    "what": f"Activation variance spiked to {var:.2f}.",
                    "cause": "Missing LayerNorm/BatchNorm before projection or overly large weight initialization.",
                    "effect": "Downstream Softmax/GELU will saturate and training will likely diverge (NaN loss).",
                    "fix": "Insert Pre-LN (LayerNorm) before this block or reduce init_scale to 1/sqrt(fan_in).",
                })
            elif var < 1e-3:
                findings.append({
                    "severity": "WARNING",
                    "layer_id": lid,
                    "title": "Signal Collapse / Vanishing Activations",
                    "what": f"Activation variance collapsed to {var:.6f}.",
                    "cause": "Over-attenuated weights, dying ReLU, or aggressive residual scaling.",
                    "effect": "Downstream layers receive near-constant features, stalling representation learning.",
                    "fix": "Use Kaiming/He initialization or replace ReLU with GELU/SiLU.",
                })

        if gnorm >= 0.0:
            prev_g = prev_grad_by_op.get(op, -1.0)
            if gnorm < 1e-4 or (prev_g > 0.0 and gnorm < prev_g * 0.1):
                findings.append({
                    "severity": "CRITICAL",
                    "layer_id": lid,
                    "title": "Gradient Vanishing Detected",
                    "what": f"Gradient norm collapsed to {gnorm:.6f}.",
                    "cause": "Saturated attention/activation or broken gradient highway through residual stream.",
                    "effect": "Weights in this layer will barely update during backpropagation.",
                    "fix": "Check Pre-LN placement, attention temperature scaling (1/sqrt(d_k)), or add a skip connection.",
                })
            elif gnorm > 100.0:
                findings.append({
                    "severity": "WARNING",
                    "layer_id": lid,
                    "title": "Gradient Explosion Risk",
                    "what": f"Gradient norm reached {gnorm:.2f}.",
                    "cause": "Unnormalized residual accumulation or aggressive projection scaling.",
                    "effect": "Requires heavy gradient clipping or very small learning rate to stay stable.",
                    "fix": "Apply LayerNorm before QKV/MLP or use LayerScale (e.g. 1e-4) on residual branch.",
                })
            prev_grad_by_op[op] = gnorm

        if op in ("WindowAttention", "MultiHeadAttention") and ent >= 0.0:
            if ent < 0.25:
                findings.append({
                    "severity": "CRITICAL",
                    "layer_id": lid,
                    "title": "Attention Collapse (Over-Sharp Distribution)",
                    "what": f"Normalized Attention Entropy is very low ({ent:.3f}).",
                    "cause": "Q/K dot-product logits are too large (missing 1/sqrt(d_k) scaling or unnormalized input).",
                    "effect": "Softmax saturates onto 1-2 tokens, starving other tokens of gradients.",
                    "fix": "Ensure QK^T is scaled by 1/sqrt(d_head) and apply LayerNorm before WindowAttention.",
                })
            elif ent > 0.98:
                findings.append({
                    "severity": "WARNING",
                    "layer_id": lid,
                    "title": "Diffuse Attention (Near-Uniform Weights)",
                    "what": f"Normalized Attention Entropy is {ent:.3f} (almost uniform).",
                    "cause": "Q/K variance is too small, making attention behave like simple average pooling.",
                    "effect": "Attention loses token-level selectivity.",
                    "fix": "Check Q/K projection initialization scale.",
                })
            if cos_sim > 0.85:
                findings.append({
                    "severity": "WARNING",
                    "layer_id": lid,
                    "title": "Token Rank Collapse Risk",
                    "what": f"Average token cosine similarity is {cos_sim:.3f}.",
                    "cause": "Repeated self-attention without sufficient MLP/residual diversity pushes tokens to be identical.",
                    "effect": "Expressivity drops sharply; deeper blocks become redundant.",
                    "fix": "Ensure strong residual skip connection around WindowAttention and follow with a GELU MLP.",
                })

        if op == "Add" and res_ratio >= 0.0:
            if res_ratio > 10.0 or res_ratio < 0.1:
                findings.append({
                    "severity": "WARNING",
                    "layer_id": lid,
                    "title": "Imbalanced Residual Stream",
                    "what": f"Residual branch norm ratio is {res_ratio:.2f}.",
                    "cause": "One branch dominates the residual addition.",
                    "effect": "Either the skip connection or the new block contributes negligibly.",
                    "fix": "Apply LayerNorm before the residual branch or use LayerScale.",
                })

    if not findings:
        findings.append({
            "severity": "INFO",
            "layer_id": "global",
            "title": "Healthy Architecture Flow",
            "what": "All activations, gradients, and attention distributions are within stable bounds.",
            "cause": "Balanced normalization, initialization, and residual pathways.",
            "effect": "Architecture is well-conditioned for stable and fast training.",
            "fix": "No structural fixes required. Ready for training.",
        })
        return {"findings": findings, "health_score": 100}

    # Deduplicate/group cascades by title
    grouped: List[Dict[str, Any]] = []
    by_title: Dict[str, Dict[str, Any]] = {}
    for f in findings:
        t = f["title"]
        if t not in by_title:
            item = dict(f)
            item["cascaded_layers"] = []
            by_title[t] = item
            grouped.append(item)
        else:
            by_title[t]["cascaded_layers"].append(f["layer_id"])

    score = 100
    for f in grouped:
        if f["severity"] == "CRITICAL":
            score -= 35
        elif f["severity"] == "WARNING":
            score -= 15
    score = max(0, score)
    return {"findings": grouped, "health_score": score}


def run_cuda_diagnostics(graph_data: Dict[str, Any], base_result: Dict[str, Any], device_str: str = "cuda") -> Dict[str, Any]:
    if device_str == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("NVIDIA CUDA GPU is not available in the selected PyTorch environment.")
        device = torch.device("cuda")
        backend_label = f"NVIDIA CUDA ({torch.cuda.get_device_name(0)})"
    elif device_str == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        backend_label = "PyTorch MPS (Test Mode)"
    else:
        device = torch.device("cpu")
        backend_label = "PyTorch CPU (Test Mode)"

    torch.manual_seed(42)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(42)
        torch.cuda.synchronize()

    t0 = time.perf_counter()

    input_shape = graph_data.get("input_shape", [1, 3, 224, 224])
    x0 = torch.randn(*input_shape, device=device, dtype=torch.float32)

    acts: Dict[str, torch.Tensor] = {"input": x0}
    weights: Dict[str, torch.Tensor] = {}
    layer_metrics: Dict[str, Dict[str, float]] = {}

    nodes = graph_data.get("nodes", [])
    last_out = x0

    for node in nodes:
        nid = node["id"]
        op = node["op"]
        op_l = op.lower()
        inputs = node.get("inputs") or ["input"]
        cur = acts.get(inputs[0], last_out)
        metrics: Dict[str, float] = {
            "act_var": 0.0,
            "grad_norm": -1.0,
            "attn_entropy": -1.0,
            "token_cos_sim": -1.0,
            "residual_ratio": -1.0,
        }

        if op_l in ("conv2d", "conv"):
            c_in = cur.shape[1]
            c_out = int(_get_param(node, "out_channels", c_in))
            k = int(_get_param(node, "kernel_size", 3))
            s = int(_get_param(node, "stride", 1))
            p = int(_get_param(node, "padding", 0))
            init_scale = float(_get_param(node, "init_scale", math.sqrt(2.0 / max(1, c_in * k * k))))
            w = (torch.randn(c_out, c_in, k, k, device=device) * init_scale).detach().requires_grad_(True)
            weights[nid] = w
            out = F.conv2d(cur, w, stride=s, padding=p)

        elif op_l in ("linear", "dense", "matmul"):
            in_f = cur.shape[-1]
            out_f = int(_get_param(node, "out_features", in_f))
            init_scale = float(_get_param(node, "init_scale", math.sqrt(2.0 / max(1, in_f))))
            w = (torch.randn(in_f, out_f, device=device) * init_scale).detach().requires_grad_(True)
            weights[nid] = w
            out = torch.matmul(cur, w)

        elif op_l in ("batchnorm", "batchnorm2d"):
            mean = cur.mean(dim=(0, 2, 3), keepdim=True)
            var = cur.var(dim=(0, 2, 3), unbiased=False, keepdim=True)
            out = (cur - mean) / torch.sqrt(var + 1e-5)

        elif op_l == "layernorm":
            mean = cur.mean(dim=-1, keepdim=True)
            var = cur.var(dim=-1, unbiased=False, keepdim=True)
            out = (cur - mean) / torch.sqrt(var + 1e-5)

        elif op_l == "relu":
            out = F.relu(cur)

        elif op_l == "gelu":
            out = F.gelu(cur, approximate="tanh")

        elif op_l == "concat":
            parts = [acts[inp] for inp in inputs if inp in acts]
            out = torch.cat(parts, dim=1) if parts else cur

        elif op_l == "flattentotokens":
            if cur.ndim == 4:
                n, c, h, w_dim = cur.shape
                out = cur.reshape(n, c, h * w_dim).transpose(1, 2)
            else:
                out = cur

        elif op_l == "globalavgpool":
            out = cur.mean(dim=(2, 3)) if cur.ndim == 4 else cur

        elif op_l == "tokenselect":
            out = cur[:, 0, :] if cur.ndim == 3 else cur

        elif op_l == "add":
            out = cur
            for k_idx in range(1, len(inputs)):
                if inputs[k_idx] in acts:
                    out = out + acts[inputs[k_idx]]
            scale = float(_get_param(node, "scale", 1.0))
            if scale != 1.0:
                out = out * scale
            if len(inputs) >= 2 and inputs[1] in acts:
                with torch.no_grad():
                    na = torch.linalg.vector_norm(cur).item()
                    nb = torch.linalg.vector_norm(acts[inputs[1]]).item()
                    metrics["residual_ratio"] = na / (nb + 1e-6)

        elif op_l in ("windowattention", "multiheadattention"):
            seq = cur.shape[1]
            d_model = cur.shape[-1]
            heads = int(_get_param(node, "num_heads", 4))
            init_scale = float(_get_param(node, "init_scale", math.sqrt(1.0 / max(1, d_model))))
            attn_scale = float(_get_param(node, "attn_scale", 1.0 / math.sqrt(max(1, d_model // max(1, heads)))))
            w = (torch.randn(d_model, 3 * d_model, device=device) * init_scale).detach().requires_grad_(True)
            weights[nid] = w
            qkv = torch.matmul(cur, w)
            q, k_t, v = torch.chunk(qkv, 3, dim=-1)
            logits = torch.matmul(q, k_t.transpose(-1, -2)) * attn_scale
            attn = F.softmax(logits, dim=-1)
            out = torch.matmul(attn, v)

            with torch.no_grad():
                ent = -(attn * torch.log(attn + 1e-9)).sum(dim=-1)
                mean_ent = (ent.mean() / math.log(max(2, seq))).item()
                tok = out[0]
                norms = torch.linalg.vector_norm(tok, dim=-1, keepdim=True) + 1e-6
                ntok = tok / norms
                avg_cos = torch.matmul(ntok, ntok.transpose(0, 1)).mean().item()
                metrics["attn_entropy"] = mean_ent
                metrics["token_cos_sim"] = avg_cos
        else:
            out = cur

        with torch.no_grad():
            metrics["act_var"] = float(out.var(unbiased=False).item()) if out.numel() > 1 else 0.0

        acts[nid] = out
        last_out = out
        layer_metrics[nid] = metrics

    if weights:
        loss = last_out.sum() / math.sqrt(max(1, last_out.numel()))
        loss.backward()
        for nid, w in weights.items():
            if w.grad is not None:
                layer_metrics[nid]["grad_norm"] = float(torch.linalg.vector_norm(w.grad).item())

    if device.type == "cuda":
        torch.cuda.synchronize()
    exec_ms = (time.perf_counter() - t0) * 1000.0

    # Merge CUDA telemetry into symbolic C++ base_result
    out_res = dict(base_result)
    out_res["backend"] = backend_label
    out_res["execution_ms"] = exec_ms

    layers = out_res.get("layers", [])
    for layer in layers:
        m = layer_metrics.get(layer["id"])
        if m:
            layer["act_var"] = m["act_var"]
            layer["grad_norm"] = m["grad_norm"]
            layer["attn_entropy"] = m["attn_entropy"]
            layer["token_cos_sim"] = m["token_cos_sim"]
            layer["residual_ratio"] = m["residual_ratio"]

    diag = _compute_findings(layers)
    out_res["findings"] = diag["findings"]
    out_res["health_score"] = diag["health_score"]
    return out_res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph-json", required=True)
    parser.add_argument("--base-json", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    graph_data = json.loads(Path(args.graph_json).read_text(encoding="utf-8"))
    base_result = json.loads(Path(args.base_json).read_text(encoding="utf-8"))
    result = run_cuda_diagnostics(graph_data, base_result, device_str=args.device)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
