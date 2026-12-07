"""
DanSim Python Bridge (PyTorch -> DanSim C++/MLX Metal / CUDA Engine)

Supports ANY PyTorch nn.Module (CNNs, ConvNeXt, U-Nets, Diffusion, Swin,
LLaMA/GQA LLMs, SE-Blocks, Multi-Branch Fusion, and residual streams)
using a runtime autograd-lineage tracer.
"""

import json
import math
import os
import shutil
import subprocess
import tempfile
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn


def detect_pytorch_hardware() -> Dict[str, str]:
    """Auto-detect available PyTorch accelerator (CUDA -> Apple MPS -> CPU)."""
    try:
        if torch.cuda.is_available():
            return {"accelerator": "CUDA", "device_name": torch.cuda.get_device_name(0)}
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return {"accelerator": "MPS", "device_name": "Apple Silicon GPU (MPS)"}
    except Exception:
        pass
    return {"accelerator": "CPU", "device_name": "Universal CPU"}


def _find_dansim_binary(explicit_path: Optional[str] = None) -> str:
    if explicit_path and os.path.isfile(explicit_path):
        return explicit_path
    exe = "dansim.exe" if os.name == "nt" else "dansim"
    root = Path(__file__).resolve().parent.parent
    candidates = [
        root / exe,
        root / "bin" / exe,
        root / "build" / exe,
        root / "build" / "Release" / exe,
        root / "build_release" / exe,
        root / "build_linux" / exe,
        Path("/usr/local/bin/dansim"),
        Path("/opt/homebrew/bin/dansim"),
    ]
    for c in candidates:
        if c.is_file():
            return str(c)
    which_bin = shutil.which("dansim")
    if which_bin:
        return which_bin
    raise FileNotFoundError(
        "Compiled `dansim` binary not found. Build it first with CMake."
    )


def _sanitize_id(name: str) -> str:
    return name.replace(".", "_") if name else "layer"


def _is_rmsnorm(mod: nn.Module) -> bool:
    rms_cls = getattr(nn, "RMSNorm", None)
    if rms_cls is not None and isinstance(mod, rms_cls):
        return True
    return "RMSNorm" in mod.__class__.__name__


def _is_swiglu(mod: nn.Module) -> bool:
    cname = mod.__class__.__name__
    if "SwiGLU" in cname:
        return True
    if hasattr(mod, "gate_proj") and hasattr(mod, "up_proj") and hasattr(mod, "down_proj"):
        return True
    if hasattr(mod, "w1") and hasattr(mod, "w2") and hasattr(mod, "w3"):
        if any(k in cname for k in ("MLP", "FFN", "FeedForward", "SwiGLU")):
            return True
    return False


def _is_rope(mod: nn.Module) -> bool:
    cname = mod.__class__.__name__
    return ("RoPE" in cname or "Rotary" in cname) and ("Attention" not in cname)


def _is_patch_merging(mod: nn.Module) -> bool:
    return "PatchMerging" in mod.__class__.__name__


def _is_cyclic_shift(mod: nn.Module) -> bool:
    cname = mod.__class__.__name__
    return "CyclicShift" in cname or cname == "Roll"


def _is_leaf_for_dansim(mod: nn.Module) -> bool:
    return (
        isinstance(
            mod,
            (
                nn.Conv2d,
                nn.ConvTranspose2d,
                nn.Linear,
                nn.ReLU,
                nn.GELU,
                nn.SiLU,
                nn.LayerNorm,
                nn.BatchNorm2d,
                nn.BatchNorm1d,
                nn.GroupNorm,
                nn.MaxPool2d,
                nn.AvgPool2d,
                nn.AdaptiveAvgPool2d,
                nn.Upsample,
                nn.Embedding,
                nn.Softmax,
                nn.MultiheadAttention,
                nn.TransformerEncoderLayer,
            ),
        )
        or _is_rmsnorm(mod)
        or _is_swiglu(mod)
        or _is_rope(mod)
        or _is_patch_merging(mod)
        or _is_cyclic_shift(mod)
        or ("Attention" in mod.__class__.__name__ and len(list(mod.children())) <= 8)
    )


def _find_upstream_nodes(
    tensor: torch.Tensor,
    grad_fn_to_node: Dict[Any, str],
    input_tensor: Optional[torch.Tensor] = None,
) -> Tuple[List[str], Optional[str], bool, bool, bool]:
    if not isinstance(tensor, torch.Tensor) or tensor.grad_fn is None:
        return ["input"], None, False, False, False

    found_nodes: List[str] = []
    seen_fns = set()
    q = deque([tensor.grad_fn])
    detected_act: Optional[str] = None
    has_div = False
    has_roll = False
    has_mul = False

    while q:
        fn = q.popleft()
        if fn is None or fn in seen_fns:
            continue
        seen_fns.add(fn)

        if fn in grad_fn_to_node:
            nid = grad_fn_to_node[fn]
            if nid not in found_nodes:
                found_nodes.append(nid)
            continue

        fn_name = type(fn).__name__
        if "AccumulateGrad" in fn_name:
            # Capture direct skip connection from the root input tensor (x = x + block(x))
            if input_tensor is not None and getattr(fn, "variable", None) is input_tensor:
                if "input" not in found_nodes:
                    found_nodes.append("input")
            continue

        if "ReluBackward" in fn_name and detected_act is None:
            detected_act = "ReLU"
        elif "GeluBackward" in fn_name and detected_act is None:
            detected_act = "GELU"
        elif "SiluBackward" in fn_name and detected_act is None:
            detected_act = "SiLU"
        if "DivBackward" in fn_name:
            has_div = True
        if "RollBackward" in fn_name:
            has_roll = True
        if "MulBackward" in fn_name:
            has_mul = True

        for next_fn, _ in getattr(fn, "next_functions", ()):
            if next_fn is None:
                continue
            q.append(next_fn)

    # Keep non-input branch first so Add residual_ratio = norm(main) / norm(skip)
    if len(found_nodes) > 1 and "input" in found_nodes:
        found_nodes = [u for u in found_nodes if u != "input"] + ["input"]

    return (found_nodes if found_nodes else ["input"]), detected_act, has_div, has_roll, has_mul


def export_to_json(
    model: nn.Module,
    input_shape: Tuple[int, ...],
    output_path: str,
    model_name: Optional[str] = None,
    dtype: str = "fp32",
    hardware_preset: str = "apple_m5_pro",
) -> Dict[str, Any]:
    model = model.cpu()
    model.eval()
    name = model_name or model.__class__.__name__

    leaf_modules: List[Tuple[str, nn.Module]] = []
    skip_prefixes: List[str] = []

    for mod_name, mod in model.named_modules():
        if not mod_name:
            continue
        if any(mod_name.startswith(p + ".") for p in skip_prefixes):
            continue
        if _is_leaf_for_dansim(mod):
            leaf_modules.append((mod_name, mod))
            if (
                isinstance(mod, (nn.TransformerEncoderLayer, nn.MultiheadAttention))
                or "Attention" in mod.__class__.__name__
                or _is_rmsnorm(mod)
                or _is_swiglu(mod)
                or _is_rope(mod)
                or _is_patch_merging(mod)
                or _is_cyclic_shift(mod)
            ):
                skip_prefixes.append(mod_name)

    nodes_ir: List[Dict[str, Any]] = []
    node_shapes: Dict[str, Tuple[int, ...]] = {"input": tuple(input_shape)}
    grad_fn_to_node: Dict[Any, str] = {}
    helper_counter = {"idx": 0}
    input_ref: Dict[str, Optional[torch.Tensor]] = {"tensor": None}

    def next_helper(prefix: str) -> str:
        helper_counter["idx"] += 1
        return f"{prefix}_{helper_counter['idx']}"

    def ensure_shape_compat(src_id: str, expected_ndim: int) -> str:
        src_shape = node_shapes.get(src_id, ())
        if len(src_shape) == 4 and expected_ndim == 3:
            fid = next_helper("flatten_tokens")
            nodes_ir.append({"id": fid, "op": "FlattenToTokens", "inputs": [src_id]})
            node_shapes[fid] = (src_shape[0], src_shape[2] * src_shape[3], src_shape[1])
            return fid
        if len(src_shape) == 4 and expected_ndim == 2:
            gid = next_helper("global_avg_pool")
            nodes_ir.append({"id": gid, "op": "GlobalAvgPool", "inputs": [src_id]})
            node_shapes[gid] = (src_shape[0], src_shape[1])
            return gid
        if len(src_shape) == 3 and expected_ndim == 2:
            sid = next_helper("cls_select")
            nodes_ir.append({"id": sid, "op": "TokenSelect", "inputs": [src_id]})
            node_shapes[sid] = (src_shape[0], src_shape[2])
            return sid
        return src_id

    def resolve_multi_input(
        upstream: List[str],
        in_shape: Tuple[int, ...],
        has_div: bool,
        has_mul: bool,
    ) -> str:
        if len(upstream) <= 1:
            return upstream[0]

        same_ndim = [u for u in upstream if len(node_shapes.get(u, ())) == len(in_shape)]

        # Elementwise Multiplicative Gating (e.g. Squeeze-and-Excitation x * gate)
        if has_mul and len(upstream) >= 2:
            if len(in_shape) == 4:
                spatial_4d = [u for u in upstream if len(node_shapes.get(u, ())) == 4 and node_shapes[u][1] == in_shape[1]]
                gate_2d = [u for u in upstream if len(node_shapes.get(u, ())) == 2 and node_shapes[u][1] == in_shape[1]]
                if spatial_4d and gate_2d:
                    mid = next_helper("gate_mul")
                    nodes_ir.append({"id": mid, "op": "Mul", "inputs": [spatial_4d[0], gate_2d[0]]})
                    node_shapes[mid] = in_shape
                    return mid
                if len(spatial_4d) >= 2:
                    mid = next_helper("gate_mul")
                    nodes_ir.append({"id": mid, "op": "Mul", "inputs": spatial_4d[:2]})
                    node_shapes[mid] = in_shape
                    return mid
            elif len(same_ndim) >= 2:
                matching = [u for u in same_ndim if node_shapes[u][-1] == in_shape[-1]]
                if len(matching) >= 2:
                    mid = next_helper("gate_mul")
                    nodes_ir.append({"id": mid, "op": "Mul", "inputs": matching[:2]})
                    node_shapes[mid] = in_shape
                    return mid

        # Case A: 4D channel Concat vs residual Add
        if len(in_shape) == 4 and len(same_ndim) >= 2:
            ch_sum = sum(node_shapes[u][1] for u in same_ndim)
            if ch_sum == in_shape[1]:
                cid = next_helper("concat")
                nodes_ir.append({"id": cid, "op": "Concat", "inputs": same_ndim, "params": {"axis": 1}})
                node_shapes[cid] = in_shape
                return cid

            unit_ch = node_shapes[same_ndim[0]][1]
            if unit_ch > 0 and in_shape[1] % unit_ch == 0 and in_shape[1] > unit_ch:
                n_needed = in_shape[1] // unit_ch
                picked = same_ndim[:n_needed]
                cid = next_helper("concat")
                nodes_ir.append({"id": cid, "op": "Concat", "inputs": picked, "params": {"axis": 1}})
                node_shapes[cid] = in_shape
                return cid

            matching = [u for u in same_ndim if node_shapes[u][1] == in_shape[1]]
            if len(matching) >= 2:
                aid = next_helper("fuse_add")
                nodes_ir.append({
                    "id": aid, "op": "Add", "inputs": matching,
                    "params": {"scale": float(1.0 / len(matching)) if has_div else 1.0},
                })
                node_shapes[aid] = in_shape
                return aid
            return same_ndim[0]

        # Case B: 3D token stream fusion
        if len(in_shape) == 3:
            d_target = in_shape[-1]
            compat_4d = [u for u in upstream if len(node_shapes.get(u, ())) == 4 and node_shapes[u][1] == d_target]
            compat_3d = [u for u in upstream if len(node_shapes.get(u, ())) == 3 and node_shapes[u][-1] == d_target]
            if len(compat_3d) >= 2:
                aid = next_helper("fuse_add")
                nodes_ir.append({
                    "id": aid, "op": "Add", "inputs": compat_3d,
                    "params": {"scale": float(1.0 / len(compat_3d)) if has_div else 1.0},
                })
                node_shapes[aid] = node_shapes[compat_3d[0]]
                return aid
            if len(compat_3d) == 1:
                return compat_3d[0]
            if len(compat_4d) >= 2:
                aid = next_helper("fuse_add")
                nodes_ir.append({
                    "id": aid, "op": "Add", "inputs": compat_4d,
                    "params": {"scale": float(1.0 / len(compat_4d)) if has_div else 1.0},
                })
                node_shapes[aid] = node_shapes[compat_4d[0]]
                return aid
            if len(compat_4d) == 1:
                return compat_4d[0]
            return upstream[0]

        # Case C: 2D vector residual Add
        if len(in_shape) == 2 and len(same_ndim) >= 2:
            matching = [u for u in same_ndim if node_shapes[u][-1] == in_shape[-1]]
            if len(matching) >= 2:
                aid = next_helper("fuse_add")
                nodes_ir.append({
                    "id": aid, "op": "Add", "inputs": matching,
                    "params": {"scale": float(1.0 / len(matching)) if has_div else 1.0},
                })
                node_shapes[aid] = in_shape
                return aid

        return same_ndim[0] if same_ndim else upstream[0]

    def make_hook(mod_name: str, mod: nn.Module):
        def hook(module, inp, out):
            in_tensor = inp[0] if isinstance(inp, tuple) and len(inp) > 0 else inp
            out_tensor = out[0] if isinstance(out, tuple) and len(out) > 0 else out
            if not isinstance(in_tensor, torch.Tensor) or not isinstance(out_tensor, torch.Tensor):
                return

            upstream, func_act, has_div, has_roll, has_mul = _find_upstream_nodes(
                in_tensor, grad_fn_to_node, input_tensor=input_ref["tensor"]
            )
            in_shape = tuple(in_tensor.shape)
            out_shape = tuple(out_tensor.shape)

            resolved_in = resolve_multi_input(upstream, in_shape, has_div, has_mul)

            if func_act in ("ReLU", "GELU", "SiLU"):
                act_id = next_helper(func_act.lower())
                nodes_ir.append({"id": act_id, "op": func_act, "inputs": [resolved_in]})
                node_shapes[act_id] = node_shapes.get(resolved_in, in_shape)
                resolved_in = act_id

            if has_roll and not _is_cyclic_shift(module):
                rid = next_helper("cyclic_shift")
                nodes_ir.append({"id": rid, "op": "CyclicShift", "inputs": [resolved_in], "params": {"shift_size": -3}})
                node_shapes[rid] = node_shapes.get(resolved_in, in_shape)
                resolved_in = rid

            if not isinstance(module, nn.Embedding):
                resolved_in = ensure_shape_compat(resolved_in, len(in_shape))
            nid = _sanitize_id(mod_name)

            if isinstance(module, nn.TransformerEncoderLayer):
                dim = int(in_shape[-1])
                nhead = int(getattr(module.self_attn, "num_heads", 8))
                ff_dim = int(module.linear1.out_features)
                norm_first = bool(getattr(module, "norm_first", False))

                cur = resolved_in
                if norm_first:
                    ln1 = f"{nid}_ln1"
                    nodes_ir.append({"id": ln1, "op": "LayerNorm", "inputs": [cur]})
                    node_shapes[ln1] = out_shape
                    attn_in = ln1
                else:
                    attn_in = cur

                attn_id = f"{nid}_attn"
                nodes_ir.append({"id": attn_id, "op": "WindowAttention", "inputs": [attn_in], "params": {"num_heads": nhead}})
                node_shapes[attn_id] = out_shape

                res1 = f"{nid}_res1"
                nodes_ir.append({"id": res1, "op": "Add", "inputs": [attn_id, cur]})
                node_shapes[res1] = out_shape

                if not norm_first:
                    ln1 = f"{nid}_ln1"
                    nodes_ir.append({"id": ln1, "op": "LayerNorm", "inputs": [res1]})
                    node_shapes[ln1] = out_shape
                    cur2 = ln1
                else:
                    cur2 = res1

                if norm_first:
                    ln2 = f"{nid}_ln2"
                    nodes_ir.append({"id": ln2, "op": "LayerNorm", "inputs": [cur2]})
                    node_shapes[ln2] = out_shape
                    mlp_in = ln2
                else:
                    mlp_in = cur2

                fc1 = f"{nid}_fc1"
                nodes_ir.append({"id": fc1, "op": "Linear", "inputs": [mlp_in], "params": {"out_features": ff_dim}})
                node_shapes[fc1] = out_shape[:-1] + (ff_dim,)

                act = f"{nid}_act"
                nodes_ir.append({"id": act, "op": "GELU", "inputs": [fc1]})
                node_shapes[act] = node_shapes[fc1]

                fc2 = f"{nid}_fc2"
                nodes_ir.append({"id": fc2, "op": "Linear", "inputs": [act], "params": {"out_features": dim}})
                node_shapes[fc2] = out_shape

                res2 = f"{nid}_res2"
                nodes_ir.append({"id": res2, "op": "Add", "inputs": [fc2, cur2]})
                node_shapes[res2] = out_shape

                final_id = res2
                if not norm_first:
                    ln2 = f"{nid}_ln2"
                    nodes_ir.append({"id": ln2, "op": "LayerNorm", "inputs": [res2]})
                    node_shapes[ln2] = out_shape
                    final_id = ln2

                if out_tensor.grad_fn is not None:
                    grad_fn_to_node[out_tensor.grad_fn] = final_id
                return

            ir_node = None
            if isinstance(module, nn.Conv2d):
                k = module.kernel_size[0] if isinstance(module.kernel_size, tuple) else module.kernel_size
                s = module.stride[0] if isinstance(module.stride, tuple) else module.stride
                p = module.padding[0] if isinstance(module.padding, tuple) else module.padding
                d = module.dilation[0] if isinstance(module.dilation, tuple) else module.dilation
                ir_node = {
                    "id": nid, "op": "Conv2D", "inputs": [resolved_in],
                    "params": {
                        "out_channels": int(module.out_channels),
                        "kernel_size": int(k), "stride": int(s), "padding": int(p),
                        "groups": int(module.groups), "dilation": int(d),
                    },
                }
            elif isinstance(module, nn.ConvTranspose2d):
                k = module.kernel_size[0] if isinstance(module.kernel_size, tuple) else module.kernel_size
                s = module.stride[0] if isinstance(module.stride, tuple) else module.stride
                p = module.padding[0] if isinstance(module.padding, tuple) else module.padding
                op = module.output_padding[0] if isinstance(module.output_padding, tuple) else module.output_padding
                d = module.dilation[0] if isinstance(module.dilation, tuple) else module.dilation
                ir_node = {
                    "id": nid, "op": "ConvTranspose2D", "inputs": [resolved_in],
                    "params": {
                        "out_channels": int(module.out_channels),
                        "kernel_size": int(k), "stride": int(s), "padding": int(p),
                        "output_padding": int(op), "groups": int(module.groups), "dilation": int(d),
                    },
                }
            elif isinstance(module, nn.GroupNorm):
                ir_node = {
                    "id": nid, "op": "GroupNorm", "inputs": [resolved_in],
                    "params": {"num_groups": int(module.num_groups), "eps": float(module.eps)},
                }
            elif isinstance(module, (nn.MaxPool2d, nn.AvgPool2d)):
                k = module.kernel_size[0] if isinstance(module.kernel_size, tuple) else module.kernel_size
                s = module.stride[0] if isinstance(module.stride, tuple) else module.stride
                p = module.padding[0] if isinstance(module.padding, tuple) else module.padding
                ir_node = {
                    "id": nid,
                    "op": "MaxPool2D" if isinstance(module, nn.MaxPool2d) else "AvgPool2D",
                    "inputs": [resolved_in],
                    "params": {"kernel_size": int(k), "stride": int(s), "padding": int(p)},
                }
            elif isinstance(module, nn.AdaptiveAvgPool2d):
                ir_node = {"id": nid, "op": "GlobalAvgPool", "inputs": [resolved_in]}
                out_shape = (in_shape[0], in_shape[1]) if len(in_shape) == 4 else out_shape
            elif isinstance(module, nn.Upsample):
                sf = module.scale_factor
                if isinstance(sf, (tuple, list)):
                    sf = sf[0]
                up_params: Dict[str, Any] = {"mode": str(module.mode)}
                if sf is not None:
                    up_params["scale_factor"] = float(sf)
                if len(out_shape) == 4:
                    up_params["out_h"] = int(out_shape[2])
                    up_params["out_w"] = int(out_shape[3])
                ir_node = {"id": nid, "op": "Upsample", "inputs": [resolved_in], "params": up_params}
            elif isinstance(module, nn.Embedding):
                ir_node = {
                    "id": nid, "op": "Embedding", "inputs": [resolved_in],
                    "params": {
                        "num_embeddings": int(module.num_embeddings),
                        "embedding_dim": int(module.embedding_dim),
                    },
                }
            elif _is_patch_merging(module):
                params: Dict[str, Any] = {}
                if len(in_shape) == 3:
                    params["out_features"] = int(out_shape[-1])
                    res = getattr(module, "input_resolution", None)
                    if isinstance(res, (tuple, list)) and len(res) == 2:
                        params["H"], params["W"] = int(res[0]), int(res[1])
                    else:
                        side = int(math.isqrt(in_shape[1]))
                        if side * side == in_shape[1]:
                            params["H"], params["W"] = side, side
                elif len(in_shape) == 4:
                    if out_shape[1] == max(1, (in_shape[1] + 1) // 2) and out_shape[2] == max(1, (in_shape[2] + 1) // 2):
                        params["layout"] = "NHWC"
                        params["out_features"] = int(out_shape[-1])
                    else:
                        params["layout"] = "NCHW"
                        params["out_features"] = int(out_shape[1])
                ir_node = {"id": nid, "op": "PatchMerging", "inputs": [resolved_in], "params": params}
            elif _is_swiglu(module):
                hid = None
                for attr in ("gate_proj", "w1", "fc1"):
                    sub = getattr(module, attr, None)
                    if isinstance(sub, nn.Linear):
                        hid = int(sub.out_features)
                        break
                if hid is None:
                    hid = int(getattr(module, "hidden_features", getattr(module, "hidden_dim", in_shape[-1] * 4)))
                ir_node = {
                    "id": nid, "op": "SwiGLU", "inputs": [resolved_in],
                    "params": {"hidden_features": int(hid), "out_features": int(out_shape[-1])},
                }
            elif _is_rmsnorm(module):
                eps = float(getattr(module, "eps", 1e-6))
                ir_node = {"id": nid, "op": "RMSNorm", "inputs": [resolved_in], "params": {"eps": eps}}
            elif _is_rope(module):
                nhead = int(getattr(module, "num_heads", 1))
                theta = float(getattr(module, "rope_theta", getattr(module, "theta", getattr(module, "base", 10000.0))))
                ir_node = {
                    "id": nid, "op": "RoPE", "inputs": [resolved_in],
                    "params": {"num_heads": nhead, "rope_theta": theta},
                }
            elif _is_cyclic_shift(module):
                sh = getattr(module, "shift_size", getattr(module, "shifts", -3))
                if isinstance(sh, (tuple, list)):
                    sh = sh[0]
                ir_node = {"id": nid, "op": "CyclicShift", "inputs": [resolved_in], "params": {"shift_size": int(sh)}}
            elif isinstance(module, nn.Linear):
                ir_node = {"id": nid, "op": "Linear", "inputs": [resolved_in], "params": {"out_features": int(module.out_features)}}
            elif isinstance(module, nn.ReLU):
                ir_node = {"id": nid, "op": "ReLU", "inputs": [resolved_in]}
            elif isinstance(module, nn.GELU):
                ir_node = {"id": nid, "op": "GELU", "inputs": [resolved_in]}
            elif isinstance(module, nn.SiLU):
                ir_node = {"id": nid, "op": "SiLU", "inputs": [resolved_in]}
            elif isinstance(module, nn.LayerNorm):
                ir_node = {"id": nid, "op": "LayerNorm", "inputs": [resolved_in]}
            elif isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
                ir_node = {"id": nid, "op": "BatchNorm", "inputs": [resolved_in]}
            elif isinstance(module, nn.Softmax):
                ir_node = {"id": nid, "op": "Softmax", "inputs": [resolved_in]}
            elif isinstance(module, nn.MultiheadAttention) or "Attention" in module.__class__.__name__:
                nhead = int(getattr(module, "num_heads", 4))
                params = {"num_heads": nhead}
                nkv = getattr(module, "num_kv_heads", getattr(module, "num_key_value_heads", None))
                if nkv is not None:
                    params["num_kv_heads"] = int(nkv)
                if bool(getattr(module, "is_causal", getattr(module, "causal", False))):
                    params["is_causal"] = 1
                if hasattr(module, "attn_scale"):
                    params["attn_scale"] = float(module.attn_scale)
                ws = getattr(module, "window_size", None)
                if ws is not None:
                    params["window_size"] = int(ws[0] if isinstance(ws, (tuple, list)) else ws)
                sh = getattr(module, "shift_size", 0)
                if isinstance(sh, (tuple, list)):
                    sh = sh[0]
                if sh:
                    params["shift_size"] = int(sh)
                if hasattr(module, "relative_position_bias_table") or bool(getattr(module, "use_rpb", False)):
                    params["use_rpb"] = 1
                if bool(getattr(module, "use_rope", False)) or hasattr(module, "rotary_emb"):
                    params["use_rope"] = 1
                    params["rope_theta"] = float(getattr(module, "rope_theta", 10000.0))
                ir_node = {"id": nid, "op": "WindowAttention", "inputs": [resolved_in], "params": params}

            if ir_node is not None:
                nodes_ir.append(ir_node)
                node_shapes[nid] = out_shape
                if out_tensor.grad_fn is not None:
                    grad_fn_to_node[out_tensor.grad_fn] = nid

        return hook

    first_emb = next((m for _, m in leaf_modules if isinstance(m, nn.Embedding)), None)
    handles = [mod.register_forward_hook(make_hook(mname, mod)) for mname, mod in leaf_modules]
    final_out = None
    try:
        if first_emb is not None and len(input_shape) <= 2:
            dummy_x = torch.randint(0, max(1, int(first_emb.num_embeddings)), input_shape, dtype=torch.long)
            input_ref["tensor"] = None
        else:
            dummy_x = torch.randn(*input_shape, requires_grad=True)
            input_ref["tensor"] = dummy_x
        final_out = model(dummy_x)
    finally:
        for h in handles:
            h.remove()

    # Capture trailing Add/Mul/Activation after the final module (e.g. `return x + mlp(x)`)
    out_t = final_out[0] if isinstance(final_out, tuple) and len(final_out) > 0 else final_out
    if isinstance(out_t, torch.Tensor) and out_t.grad_fn is not None and out_t.grad_fn not in grad_fn_to_node:
        up, f_act, f_div, _, f_mul = _find_upstream_nodes(
            out_t, grad_fn_to_node, input_tensor=input_ref["tensor"]
        )
        out_sh = tuple(out_t.shape)
        res_tail = resolve_multi_input(up, out_sh, f_div, f_mul)
        if f_act in ("ReLU", "GELU", "SiLU"):
            aid = next_helper(f_act.lower())
            nodes_ir.append({"id": aid, "op": f_act, "inputs": [res_tail]})
            node_shapes[aid] = out_sh

    payload = {
        "model_name": name,
        "input_shape": list(input_shape),
        "dtype": dtype,
        "hardware_preset": hardware_preset,
        "nodes": nodes_ir,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def load_model_from_python_code(
    code: str, model_class: Optional[str] = None
) -> Tuple[nn.Module, str]:
    namespace: Dict[str, Any] = {}
    exec(compile(code, "<dansim_user_model>", "exec"), namespace)

    candidates = []
    for k, v in namespace.items():
        if isinstance(v, type) and issubclass(v, nn.Module) and v is not nn.Module:
            if getattr(v, "__module__", None) in (None, "__main__", "builtins") or k in code:
                candidates.append((k, v))

    if not candidates:
        raise ValueError("No PyTorch nn.Module subclass found in the provided Python code.")

    target_name, target_cls = None, None
    if model_class and model_class.strip():
        for k, v in candidates:
            if k == model_class.strip():
                target_name, target_cls = k, v
                break
        if target_cls is None:
            avail = ", ".join(k for k, _ in candidates)
            raise ValueError(f"Class '{model_class}' not found. Available nn.Module classes: {avail}")
    else:
        target_name, target_cls = candidates[-1]

    try:
        instance = target_cls()
    except TypeError as e:
        raise TypeError(
            f"Could not instantiate `{target_name}()` with default arguments: {e}. "
            f"Ensure its __init__ has default values for all parameters."
        ) from e

    return instance, target_name


def analyze(
    model: nn.Module,
    input_shape: Tuple[int, ...],
    model_name: Optional[str] = None,
    binary_path: Optional[str] = None,
    dtype: str = "fp32",
    hardware: str = "apple_m5_pro",
) -> str:
    bin_path = _find_dansim_binary(binary_path)
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        export_to_json(model, input_shape, tmp_path, model_name=model_name, dtype=dtype, hardware_preset=hardware)
        proc = subprocess.run(
            [bin_path, f"--dtype={dtype}", f"--hardware={hardware}", tmp_path],
            capture_output=True, text=True, check=True,
        )
        print(proc.stdout)
        return proc.stdout
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def diff(
    baseline_model: nn.Module,
    modified_model: nn.Module,
    input_shape: Tuple[int, ...],
    binary_path: Optional[str] = None,
    dtype: str = "fp32",
    hardware: str = "apple_m5_pro",
) -> str:
    bin_path = _find_dansim_binary(binary_path)
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f1, \
         tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f2:
        p1, p2 = f1.name, f2.name
    try:
        export_to_json(baseline_model, input_shape, p1, model_name=f"{baseline_model.__class__.__name__}_Base", dtype=dtype, hardware_preset=hardware)
        export_to_json(modified_model, input_shape, p2, model_name=f"{modified_model.__class__.__name__}_Mod", dtype=dtype, hardware_preset=hardware)
        proc = subprocess.run(
            [bin_path, "--diff", f"--dtype={dtype}", f"--hardware={hardware}", p1, p2],
            capture_output=True, text=True, check=True,
        )
        print(proc.stdout)
        return proc.stdout
    finally:
        for p in (p1, p2):
            if os.path.exists(p):
                os.remove(p)


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="DanSim PyTorch Bridge CLI")
    parser.add_argument("--probe", action="store_true", help="Probe PyTorch and accelerator availability")
    parser.add_argument("--trace", action="store_true", help="Trace a PyTorch model file to DanSim IR JSON")
    parser.add_argument("--code-file", type=str, default="", help="Path to Python file containing nn.Module")
    parser.add_argument("--input-shape", type=str, default="1,3,224,224", help="Comma-separated input shape")
    parser.add_argument("--model-class", type=str, default="", help="Optional nn.Module class name")
    parser.add_argument("--out-json", type=str, default="", help="Output path for DanSim IR JSON")
    parser.add_argument("--dtype", type=str, default="fp32", help="Precision dtype: fp32|fp16|bf16")
    parser.add_argument("--hardware", type=str, default="apple_m5_pro", help="Hardware roofline preset")
    args = parser.parse_args()

    if args.probe:
        hw = detect_pytorch_hardware()
        print(json.dumps({
            "pytorch_available": True,
            "torch_version": getattr(torch, "__version__", "unknown"),
            "accelerator": hw["accelerator"],
            "device_name": hw["device_name"],
        }))
        sys.exit(0)

    if args.trace:
        try:
            with open(args.code_file, "r", encoding="utf-8") as cf:
                py_code = cf.read()
            parts = [p.strip() for p in args.input_shape.replace("[", "").replace("]", "").replace("(", "").replace(")", "").split(",") if p.strip()]
            dims = tuple(int(p) for p in parts)
            if not dims:
                raise ValueError("Input shape cannot be empty.")
            model, cls_name = load_model_from_python_code(py_code, model_class=args.model_class)
            ir_payload = export_to_json(
                model, dims, args.out_json, model_name=cls_name,
                dtype=args.dtype, hardware_preset=args.hardware,
            )
            hw = detect_pytorch_hardware()
            print(json.dumps({
                "ok": True,
                "traced_class": cls_name,
                "traced_nodes": len(ir_payload["nodes"]),
                "pytorch_hw": hw["accelerator"],
            }))
        except Exception as e:
            print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}))
            sys.exit(1)
