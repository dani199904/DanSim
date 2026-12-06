#!/usr/bin/env python3
"""
DanSim Cross-Platform Local Dashboard Server (macOS + Linux + Windows)
- Runs on standard Python 3 (zero external dependencies required for the UI server)
- Auto-discovers Conda, Miniforge, Anaconda, venv, and System Python environments
- Traces PyTorch models inside the user-selected Python environment via subprocess
"""

import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT_DIR = Path(__file__).resolve().parent.parent
UI_DIR = Path(__file__).resolve().parent
EXAMPLES_DIR = ROOT_DIR / "examples"
BRIDGE_SCRIPT = ROOT_DIR / "python" / "dansim_bridge.py"
CUDA_ENGINE_SCRIPT = ROOT_DIR / "python" / "cuda_engine.py"
CONFIG_PATH = Path.home() / ".dansim_config.json"

_ENV_CACHE = {
    "envs": [],
    "selected": "",
    "initialized": False,
}


def find_dansim_binary() -> str:
    exe = "dansim.exe" if os.name == "nt" else "dansim"
    candidates = [
        ROOT_DIR / exe,
        ROOT_DIR / "bin" / exe,
        ROOT_DIR / "build" / exe,
        ROOT_DIR / "build" / "Release" / exe,
        ROOT_DIR / "build_release" / exe,
        ROOT_DIR / "build_linux" / exe,
        Path("/usr/local/bin/dansim"),
        Path("/opt/homebrew/bin/dansim"),
    ]
    for c in candidates:
        if c.is_file():
            return str(c)
    which_bin = shutil.which("dansim") or shutil.which("dansim.exe")
    if which_bin:
        return which_bin
    raise FileNotFoundError("Compiled `dansim` binary not found. Build or install DanSim first.")


def load_config() -> dict:
    if CONFIG_PATH.is_file():
        try:
            return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def save_config(cfg: dict):
    try:
        CONFIG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    except Exception:
        pass


def probe_python_env(py_path: str, label: str = "") -> dict:
    """Check if a Python executable has PyTorch and what accelerator it supports."""
    info = {
        "path": py_path,
        "label": label or py_path,
        "pytorch_available": False,
        "torch_version": "",
        "accelerator": "None",
        "device_name": "No PyTorch",
    }
    if not py_path or not os.path.isfile(py_path):
        return info
    try:
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        proc = subprocess.run(
            [py_path, str(BRIDGE_SCRIPT), "--probe"],
            capture_output=True,
            text=True,
            timeout=10,
            creationflags=creationflags,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            # Parse last JSON line in case of warnings
            lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
            data = json.loads(lines[-1])
            info["pytorch_available"] = bool(data.get("pytorch_available", False))
            info["torch_version"] = data.get("torch_version", "")
            info["accelerator"] = data.get("accelerator", "CPU")
            info["device_name"] = data.get("device_name", "Universal CPU")
    except Exception:
        pass
    return info


def discover_python_environments(force_refresh: bool = False) -> dict:
    if _ENV_CACHE["initialized"] and not force_refresh:
        return {"envs": _ENV_CACHE["envs"], "selected": _ENV_CACHE["selected"]}

    home = Path.home()
    is_win = (os.name == "nt")
    py_sub = Path("python.exe") if is_win else Path("bin/python")
    candidates = []  # list of (label, path_str)
    seen_real = set()

    def add_cand(label: str, path_obj: Path):
        try:
            if not path_obj.is_file():
                return
            real = str(path_obj.resolve())
            if real in seen_real:
                return
            seen_real.add(real)
            candidates.append((label, str(path_obj)))
        except Exception:
            pass

    # 1. Saved custom/preferred Python from config
    cfg = load_config()
    saved_py = cfg.get("python_path", "")
    if saved_py and os.path.isfile(saved_py):
        add_cand("Saved Environment", Path(saved_py))

    # 2. Scan Conda / Miniforge / Anaconda / Mambaforge roots
    conda_roots = [
        home / "miniconda3",
        home / "miniforge3",
        home / "anaconda3",
        home / "mambaforge",
        home / "opt" / "anaconda3",
        home / "opt" / "miniconda3",
        Path("/opt/homebrew/Caskroom/miniconda/base"),
        Path("/opt/homebrew/Caskroom/miniforge/base"),
        Path("/opt/anaconda3"),
        Path("/opt/miniconda3"),
    ]
    if is_win:
        local_app = Path(os.environ.get("LOCALAPPDATA", ""))
        conda_roots.extend([
            local_app / "miniconda3",
            local_app / "anaconda3",
            Path("C:/ProgramData/miniconda3"),
            Path("C:/ProgramData/anaconda3"),
        ])

    for root in conda_roots:
        if not root.is_dir():
            continue
        envs_dir = root / "envs"
        if envs_dir.is_dir():
            for env_d in sorted(envs_dir.iterdir()):
                if env_d.is_dir():
                    add_cand(f"conda: {env_d.name}", env_d / py_sub)
        add_cand(f"conda: base ({root.name})", root / py_sub)

    # 3. Also check ~/.conda/environments.txt if present
    conda_env_txt = home / ".conda" / "environments.txt"
    if conda_env_txt.is_file():
        try:
            for line in conda_env_txt.read_text(encoding="utf-8").splitlines():
                p = Path(line.strip())
                if p.is_dir():
                    add_cand(f"conda: {p.name}", p / py_sub)
        except Exception:
            pass

    # 4. Current Python + Homebrew / System Pythons
    add_cand("Current Python", Path(sys.executable))
    for sys_cand in [
        Path("/opt/homebrew/bin/python3"),
        Path("/usr/local/bin/python3"),
        Path("/usr/bin/python3"),
    ]:
        add_cand(f"System ({sys_cand})", sys_cand)

    probed = [probe_python_env(p, lbl) for lbl, p in candidates]

    # Sort: PyTorch-available first, then GPU (CUDA/MPS) over CPU
    def sort_key(item):
        has_pt = 0 if item["pytorch_available"] else 1
        acc_rank = 0 if item["accelerator"] in ("CUDA", "MPS") else (1 if item["accelerator"] == "CPU" else 2)
        return (has_pt, acc_rank, item["label"].lower())

    probed.sort(key=sort_key)

    # Pick selected environment
    selected = ""
    if saved_py and any(e["path"] == saved_py for e in probed):
        selected = saved_py
    else:
        for e in probed:
            if e["pytorch_available"]:
                selected = e["path"]
                break
        if not selected and probed:
            selected = probed[0]["path"]

    _ENV_CACHE["envs"] = probed
    _ENV_CACHE["selected"] = selected
    _ENV_CACHE["initialized"] = True
    return {"envs": probed, "selected": selected}


def get_selected_env_info() -> dict:
    data = discover_python_environments()
    sel = data["selected"]
    for e in data["envs"]:
        if e["path"] == sel:
            return e
    return {
        "path": sel,
        "label": "None",
        "pytorch_available": False,
        "accelerator": "CPU",
        "device_name": "Universal CPU",
    }


class DanSimHandler(BaseHTTPRequestHandler):
    def _send_json(self, data, status=200):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/" or parsed.path == "/index.html":
            html = (UI_DIR / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
            self.send_header("Pragma", "no-cache")
            self.send_header("Expires", "0")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
        elif parsed.path == "/api/status":
            env = get_selected_env_info()
            self._send_json({
                "os": platform.system(),
                "arch": platform.machine(),
                "selected_env": env["label"],
                "python_path": env["path"],
                "pytorch_available": env["pytorch_available"],
                "accelerator": env["accelerator"],
                "device_name": env["device_name"],
            })
        elif parsed.path == "/api/envs":
            qs = parse_qs(parsed.query)
            refresh = qs.get("refresh", ["0"])[0] == "1"
            self._send_json(discover_python_environments(force_refresh=refresh))
        elif parsed.path == "/api/examples":
            examples = sorted([p.name for p in EXAMPLES_DIR.glob("*.json")]) if EXAMPLES_DIR.is_dir() else []
            self._send_json({"examples": examples})
        elif parsed.path == "/api/example":
            qs = parse_qs(parsed.query)
            name = qs.get("name", [""])[0]
            target = (EXAMPLES_DIR / Path(name).name)
            if target.is_file():
                self._send_json({"name": target.name, "content": target.read_text(encoding="utf-8")})
            else:
                self._send_json({"error": "Example not found"}, status=404)
        else:
            self.send_error(404)

    def _run_dansim_on_json(self, graph_json: str, backend: str):
        bin_path = find_dansim_binary()
        env = get_selected_env_info()
        is_mac = (sys.platform == "darwin")
        if is_mac and backend == "cuda":
            return None, "NVIDIA CUDA is not supported on macOS. Use Apple Metal or CPU.", 400
        if not is_mac and backend == "metal":
            return None, "Apple Metal is only supported on macOS. Use NVIDIA CUDA or CPU.", 400
        use_cuda = (not is_mac) and ((backend == "cuda") or (backend == "auto" and env.get("accelerator") == "CUDA"))
        cpp_backend = "cpu" if use_cuda else backend

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as tmp:
            tmp.write(graph_json)
            tmp_path = tmp.name
        base_tmp = None
        try:
            cmd = [bin_path, f"--backend={cpp_backend}", "--json", tmp_path]
            creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            proc = subprocess.run(cmd, capture_output=True, text=True, creationflags=creationflags)
            if proc.returncode != 0:
                return None, (proc.stderr.strip() or "DanSim execution failed"), 400
            base_res = json.loads(proc.stdout)

            if not use_cuda:
                return base_res, None, 200

            py_exec = env.get("path", "")
            if not py_exec or not os.path.isfile(py_exec) or not env.get("pytorch_available"):
                return None, "NVIDIA CUDA backend requires a selected Python environment with PyTorch CUDA installed.", 400

            with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as bf:
                json.dump(base_res, bf)
                base_tmp = bf.name

            cuda_cmd = [
                py_exec, str(CUDA_ENGINE_SCRIPT),
                "--graph-json", tmp_path,
                "--base-json", base_tmp,
                "--device", "cuda",
            ]
            cproc = subprocess.run(cuda_cmd, capture_output=True, text=True, timeout=60, creationflags=creationflags)
            if cproc.returncode != 0:
                return None, (cproc.stderr.strip() or "PyTorch CUDA execution failed"), 400
            return json.loads(cproc.stdout), None, 200
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            if base_tmp and os.path.exists(base_tmp):
                os.remove(base_tmp)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        backend = payload.get("backend", "auto")

        if self.path == "/api/shutdown":
            self._send_json({"ok": True, "message": "Stopping DanSim Studio..."})
            import threading
            threading.Thread(target=lambda: (self.server.shutdown(), os._exit(0)), daemon=True).start()
            return

        if self.path == "/api/set_env":
            py_path = payload.get("python_path", "").strip()
            if not py_path or not os.path.isfile(py_path):
                self._send_json({"error": f"Python executable not found: {py_path}"}, status=400)
                return
            cfg = load_config()
            cfg["python_path"] = py_path
            save_config(cfg)
            data = discover_python_environments(force_refresh=True)
            _ENV_CACHE["selected"] = py_path
            self._send_json({"ok": True, "selected": py_path, "envs": data["envs"], "env_info": get_selected_env_info()})
            return

        if self.path == "/api/analyze":
            graph_json = payload.get("graph_json", "")
            try:
                res, err, status = self._run_dansim_on_json(graph_json, backend)
                if err:
                    self._send_json({"error": err}, status=status)
                else:
                    self._send_json(res)
            except Exception as e:
                self._send_json({"error": str(e)}, status=500)

        elif self.path == "/api/analyze_python":
            py_code = payload.get("python_code", "")
            shape_str = payload.get("input_shape", "1, 3, 224, 224")
            model_class = payload.get("model_class", "")
            env = get_selected_env_info()
            py_exec = env["path"]

            if not py_exec or not os.path.isfile(py_exec):
                self._send_json({"error": "No valid Python environment selected. Choose a Conda/venv environment above."}, status=400)
                return

            if not env["pytorch_available"]:
                self._send_json({
                    "error": f"Selected environment ({env['label']}) does not have PyTorch installed. "
                             f"Please select a Conda/venv environment with PyTorch from the dropdown above."
                }, status=400)
                return

            code_tmp = None
            ir_tmp = None
            try:
                with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, encoding="utf-8") as cf:
                    cf.write(py_code)
                    code_tmp = cf.name
                with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as jf:
                    ir_tmp = jf.name

                cmd = [
                    py_exec, str(BRIDGE_SCRIPT), "--trace",
                    "--code-file", code_tmp,
                    "--input-shape", shape_str,
                    "--model-class", model_class,
                    "--out-json", ir_tmp,
                ]
                creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, creationflags=creationflags)

                out_lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
                trace_meta = {}
                if out_lines:
                    try:
                        trace_meta = json.loads(out_lines[-1])
                    except Exception:
                        pass

                if proc.returncode != 0 or not trace_meta.get("ok"):
                    err_msg = trace_meta.get("error") or proc.stderr.strip() or "PyTorch tracing failed"
                    self._send_json({"error": err_msg}, status=400)
                    return

                graph_json = Path(ir_tmp).read_text(encoding="utf-8")
                res, err, status = self._run_dansim_on_json(graph_json, backend)
                if err:
                    self._send_json({"error": err}, status=status)
                else:
                    res["traced_class"] = trace_meta.get("traced_class", "")
                    res["traced_nodes"] = trace_meta.get("traced_nodes", 0)
                    res["pytorch_hw"] = trace_meta.get("pytorch_hw", env["accelerator"])
                    self._send_json(res)
            except subprocess.TimeoutExpired:
                self._send_json({"error": "PyTorch tracing timed out (60s)."}, status=400)
            except Exception as e:
                self._send_json({"error": f"{type(e).__name__}: {e}"}, status=400)
            finally:
                for p in (code_tmp, ir_tmp):
                    if p and os.path.exists(p):
                        os.remove(p)
        else:
            self.send_error(404)

    def log_message(self, format, *args):
        return


def main():
    host, port = "127.0.0.1", 8765
    url = f"http://{host}:{port}"

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex((host, port)) == 0:
            try:
                webbrowser.open(url)
            except Exception:
                pass
            return

    server = HTTPServer((host, port), DanSimHandler)
    print(f"DanSim Studio running at {url} (Press Ctrl+C to stop)")
    try:
        webbrowser.open(url)
    except Exception:
        pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping DanSim Studio.")
        server.server_close()


if __name__ == "__main__":
    main()
