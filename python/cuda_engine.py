"""
DanSim PyTorch CUDA Backend (NVIDIA GPU True Autodiff Engine)

Runs DanSim IR graphs on NVIDIA GPUs via PyTorch CUDA with true backpropagation
(loss.backward()), producing telemetry and findings aligned with Apple MLX Metal.
"""

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn.functional as F


def _get_param(node: Dict[str, Any], key: str, default: Any) -> Any:
    params = node.get("params") or {}
    return params.get(key, default)


def _apply_rope(x: torch.Tensor, num_heads: int, theta: float) -> torch.Tensor:
    if x.ndim != 3:
        return x
    b, seq, d = x.shape
    h = num_heads if (num_heads > 1 and d % num_heads == 0) else 1
    head_dim = d // h
    half = head_dim // 2
    if half <= 0:
        return x
    pos = torch.arange(seq, device=x.device, dtype=x.dtype)
    idx = torch.arange(half, device=x.device, dtype=x.dtype)
    inv_freq = theta ** (-2.0 * idx / float(head_dim))
    angles = torch.outer(pos, inv_freq).view(1, seq, 1, half)
    cos_a = torch.cos(angles)
    sin_a = torch.sin(angles)

    xh = x.reshape(b, seq, h, head_dim)
    x1 = xh[..., :half]
    x2 = xh[..., half : 2 * half]
    o1 = x1 * cos_a - x2 * sin_a
    o2 = x1 * sin_a + x2 * cos_a
    if 2 * half < head_dim:
        rot = torch.cat([o1, o2, xh[..., 2 * half :]], dim=-1)
    else:
        rot = torch.cat([o1, o2], dim=-1)
    return rot.reshape(b, seq, d)


def _apply_cyclic_shift(x: torch.Tensor, shift: int, h_hint: int = 0, w_hint: int = 0) -> torch.Tensor:
    if shift == 0:
        return x
    if x.ndim == 4:
        return torch.roll(x, shifts=(shift, shift), dims=(2, 3))
    if x.ndim == 3:
        b, seq, c = x.shape
        h, w = h_hint, w_hint
        if h <= 0 or w <= 0 or h * w != seq:
            s = int(math.isqrt(seq))
            if s * s == seq:
                h, w = s, s
        if h > 1 and w > 1 and h * w == seq:
            x4 = x.reshape(b, h, w, c)
            x4 = torch.roll(x4, shifts=(shift, shift), dims=(1, 2))
            return x4.reshape(b, seq, c)
        return torch.roll(x, shifts=shift, dims=1)
    return x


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
        var_limit = float(layer.get("var_limit", 25.0 if op == "Add" else 10.0))
        skip_vanishing = bool(layer.get("skip_vanishing", op in ("ReLU", "GlobalAvgPool")))

        # 1. Activation Variance (synced with C++ explainer_engine.cpp)
        if math.isnan(var) or math.isinf(var) or var > var_limit:
            findings.append({
                "severity": "CRITICAL",
                "layer_id": lid,
                "title": "Activation Variance Explosion",
                "what": f"Activation variance spiked to {var:.2f}.",
                "cause": "Missing LayerNorm/BatchNorm before projection or overly large weight initialization.",
                "effect": "Downstream Softmax/GELU will saturate and training will likely diverge (NaN loss).",
                "fix": "Insert Pre-LN (LayerNorm) before this block or reduce init_scale to 1/sqrt(fan_in).",
            })
        elif out_elems > 1 and not is_pooled and not skip_vanishing and var < 0.05:
            findings.append({
                "severity": "WARNING",
                "layer_id": lid,
                "title": "Signal Attenuation (Vanishing Activations)",
                "what": f"Activation variance dropped to {var:.6f}.",
                "cause": "Under-scaled weights or repeated contractions without residual skip connections.",
                "effect": "Deep layers will receive near-zero signal, slowing down early convergence.",
                "fix": "Add a residual skip connection (Add) or use Kaiming/Xavier initialization.",
            })

        # 2. Gradient Flow (synced with C++ explainer_engine.cpp: > 100 WARNING, NaN/Inf CRITICAL)
        if math.isnan(gnorm) or math.isinf(gnorm):
            findings.append({
                "severity": "CRITICAL",
                "layer_id": lid,
                "title": "Gradient Explosion (NaN/Inf)",
                "what": "Gradient norm became non-finite (NaN/Inf).",
                "cause": "Unbounded activation variance, division by zero, or unstable residual scaling.",
                "effect": "Backpropagation has numerically diverged; weights will corrupt immediately.",
                "fix": "Insert Pre-LN before projections, reduce init_scale, or clamp attention logits.",
            })
        elif gnorm >= 0.0:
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

        # 3. Attention Health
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
                    "effect": "Model will struggle to focus on salient spatial/window features early in training.",
                    "fix": "Check QKV initialization variance or remove excessive down-scaling on attention logits.",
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

        # 4. Residual Stream Dominance (synced with C++ < 0.05)
        if op == "Add" and res_ratio >= 0.0 and res_ratio < 0.05:
            findings.append({
                "severity": "WARNING",
                "layer_id": lid,
                "title": "Bypassed Residual Branch",
                "what": f"Main branch / Skip branch norm ratio is {res_ratio:.3f}.",
                "cause": "Main branch output is negligible compared to the skip connection.",
                "effect": "Block acts mostly as an identity function and wastes compute.",
                "fix": "Check initialization scale of the main branch output projection.",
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
    weights: Dict[str, List[torch.Tensor]] = {}
    layer_metrics: Dict[str, Dict[str, float]] = {}

    nodes = graph_data.get("nodes", [])
    node_ops = {n["id"]: n["op"] for n in nodes}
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
            g = max(1, int(_get_param(node, "groups", 1)))
            d = max(1, int(_get_param(node, "dilation", 1)))
            c_in_g = max(1, c_in // g)
            init_scale = float(_get_param(node, "init_scale", math.sqrt(2.0 / max(1, c_in_g * k * k))))
            w = (torch.randn(c_out, c_in_g, k, k, device=device) * init_scale).detach().requires_grad_(True)
            weights[nid] = [w]
            out = F.conv2d(cur, w, stride=s, padding=p, dilation=d, groups=g)

        elif op_l == "convtranspose2d":
            c_in = cur.shape[1]
            c_out = int(_get_param(node, "out_channels", c_in))
            k = int(_get_param(node, "kernel_size", 2))
            s = int(_get_param(node, "stride", 2))
            p = int(_get_param(node, "padding", 0))
            op_pad = int(_get_param(node, "output_padding", 0))
            g = max(1, int(_get_param(node, "groups", 1)))
            d = max(1, int(_get_param(node, "dilation", 1)))
            c_in_g = max(1, c_in // g)
            c_out_g = max(1, c_out // g)
            init_scale = float(_get_param(node, "init_scale", math.sqrt(2.0 / max(1, c_in_g * k * k))))
            w = (torch.randn(c_in, c_out_g, k, k, device=device) * init_scale).detach().requires_grad_(True)
            weights[nid] = [w]
            out = F.conv_transpose2d(cur, w, stride=s, padding=p, output_padding=op_pad, groups=g, dilation=d)

        elif op_l == "patchmerging":
            layout = str(_get_param(node, "layout", "NCHW"))
            was_3d = cur.ndim == 3
            was_nchw = cur.ndim == 4 and layout == "NCHW"
            if was_3d:
                b, seq, c = cur.shape
                h = int(_get_param(node, "H", 0))
                w_sp = int(_get_param(node, "W", 0))
                if h <= 0 or w_sp <= 0 or h * w_sp != seq:
                    side = int(math.isqrt(seq))
                    h, w_sp = (side, side) if side * side == seq else (1, seq)
                x4 = cur.reshape(b, h, w_sp, c)
            elif was_nchw:
                x4 = cur.permute(0, 2, 3, 1)
            else:
                x4 = cur

            b, h, w_sp, c = x4.shape
            pad_h, pad_w = h % 2, w_sp % 2
            if pad_h or pad_w:
                x4 = F.pad(x4, (0, 0, 0, pad_w, 0, pad_h))
            x0_p = x4[:, 0::2, 0::2, :]
            x1_p = x4[:, 1::2, 0::2, :]
            x2_p = x4[:, 0::2, 1::2, :]
            x3_p = x4[:, 1::2, 1::2, :]
            merged = torch.cat([x0_p, x1_p, x2_p, x3_p], dim=-1)
            mean = merged.mean(dim=-1, keepdim=True)
            var = merged.var(dim=-1, unbiased=False, keepdim=True)
            normed = (merged - mean) / torch.sqrt(var + 1e-5)

            out_c = int(_get_param(node, "out_features", 2 * c))
            init_scale = float(_get_param(node, "init_scale", math.sqrt(2.0 / max(1, 4 * c))))
            w = (torch.randn(4 * c, out_c, device=device) * init_scale).detach().requires_grad_(True)
            weights[nid] = [w]
            proj = torch.matmul(normed, w)
            if was_3d:
                out = proj.reshape(b, -1, out_c)
            elif was_nchw:
                out = proj.permute(0, 3, 1, 2)
            else:
                out = proj

        elif op_l in ("linear", "dense", "matmul"):
            in_f = cur.shape[-1]
            out_f = int(_get_param(node, "out_features", in_f))
            init_scale = float(_get_param(node, "init_scale", math.sqrt(2.0 / max(1, in_f))))
            w = (torch.randn(in_f, out_f, device=device) * init_scale).detach().requires_grad_(True)
            weights[nid] = [w]
            out = torch.matmul(cur, w)

        elif op_l == "swiglu":
            in_f = cur.shape[-1]
            hid_f = int(_get_param(node, "hidden_features", in_f * 4))
            out_f = int(_get_param(node, "out_features", in_f))
            s1 = float(_get_param(node, "init_scale", math.sqrt(2.0 / max(1, in_f))))
            s2 = float(_get_param(node, "init_scale", math.sqrt(2.0 / max(1, hid_f))))
            w_gu = (torch.randn(in_f, 2 * hid_f, device=device) * s1).detach().requires_grad_(True)
            w_down = (torch.randn(hid_f, out_f, device=device) * s2).detach().requires_grad_(True)
            weights[nid] = [w_gu, w_down]
            gate, up = torch.chunk(torch.matmul(cur, w_gu), 2, dim=-1)
            out = torch.matmul(F.silu(gate) * up, w_down)

        elif op_l in ("batchnorm", "batchnorm2d"):
            dims = (0, 2, 3) if cur.ndim == 4 else (0,)
            mean = cur.mean(dim=dims, keepdim=True)
            var = cur.var(dim=dims, unbiased=False, keepdim=True)
            out = (cur - mean) / torch.sqrt(var + 1e-5)

        elif op_l == "layernorm":
            mean = cur.mean(dim=-1, keepdim=True)
            var = cur.var(dim=-1, unbiased=False, keepdim=True)
            out = (cur - mean) / torch.sqrt(var + 1e-5)

        elif op_l == "rmsnorm":
            eps = float(_get_param(node, "eps", 1e-6))
            out = cur / torch.sqrt(cur.pow(2).mean(dim=-1, keepdim=True) + eps)

        elif op_l == "relu":
            out = F.relu(cur)

        elif op_l == "gelu":
            out = F.gelu(cur, approximate="tanh")

        elif op_l == "silu":
            out = F.silu(cur)

        elif op_l == "rope":
            heads = int(_get_param(node, "num_heads", 1))
            theta = float(_get_param(node, "rope_theta", 10000.0))
            out = _apply_rope(cur, heads, theta)

        elif op_l in ("cyclicshift", "roll"):
            shift = int(_get_param(node, "shift_size", 0))
            h_h = int(_get_param(node, "H", 0))
            w_h = int(_get_param(node, "W", 0))
            out = _apply_cyclic_shift(cur, shift, h_h, w_h)

        elif op_l == "softmax":
            out = F.softmax(cur, dim=-1)

        elif op_l == "concat":
            axis = int(_get_param(node, "axis", 1))
            parts = [acts[inp] for inp in inputs if inp in acts]
            out = torch.cat(parts, dim=axis) if parts else cur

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
            shift = int(_get_param(node, "shift_size", 0))
            use_rpb = int(_get_param(node, "use_rpb", 0))
            use_rope = int(_get_param(node, "use_rope", 0))
            theta = float(_get_param(node, "rope_theta", 10000.0))
            init_scale = float(_get_param(node, "init_scale", math.sqrt(1.0 / max(1, d_model))))
            attn_scale = float(_get_param(node, "attn_scale", 1.0 / math.sqrt(max(1, d_model // max(1, heads)))))

            x_attn = _apply_cyclic_shift(cur, shift) if shift != 0 else cur
            w = (torch.randn(d_model, 3 * d_model, device=device) * init_scale).detach().requires_grad_(True)
            w_list = [w]
            qkv = torch.matmul(x_attn, w)
            q, k_t, v = torch.chunk(qkv, 3, dim=-1)
            if use_rope != 0:
                q = _apply_rope(q, heads, theta)
                k_t = _apply_rope(k_t, heads, theta)
            logits = torch.matmul(q, k_t.transpose(-1, -2)) * attn_scale
            if use_rpb != 0:
                rpb = (torch.randn(1, seq, seq, device=device) * 0.02).detach().requires_grad_(True)
                w_list.append(rpb)
                logits = logits + rpb
            weights[nid] = w_list

            attn = F.softmax(logits, dim=-1)
            out = torch.matmul(attn, v)
            if shift != 0:
                out = _apply_cyclic_shift(out, -shift)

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
        for nid, w_list in weights.items():
            g2 = 0.0
            has_grad = False
            for w in w_list:
                if w.grad is not None:
                    has_grad = True
                    gn = float(torch.linalg.vector_norm(w.grad).item())
                    g2 += gn * gn
            if has_grad:
                layer_metrics[nid]["grad_norm"] = math.sqrt(g2)

    if device.type == "cuda":
        torch.cuda.synchronize()
    exec_ms = (time.perf_counter() - t0) * 1000.0

    out_res = dict(base_result)
    out_res["backend"] = backend_label
    out_res["execution_ms"] = exec_ms

    layers = out_res.get("layers", [])
    for layer in layers:
        layer["op"] = node_ops.get(layer["id"], "")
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
