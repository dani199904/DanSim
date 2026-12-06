#!/usr/bin/env python3
"""
DanSim Cross-Platform Local Dashboard Server (macOS + Linux + Windows)
Supports both direct PyTorch Python code AND DanSim Graph JSON.
Run: python3 ui/server.py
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
sys.path.insert(0, str(ROOT_DIR / "python"))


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


def detect_hardware_info() -> dict:
    info = {
        "os": platform.system(),
        "arch": platform.machine(),
        "pytorch_available": False,
        "accelerator": "CPU",
        "device_name": "Universal CPU",
    }
    try:
        import dansim_bridge as bridge
        hw = bridge.detect_pytorch_hardware()
        info["pytorch_available"] = True
        info["accelerator"] = hw["accelerator"]
        info["device_name"] = hw["device_name"]
    except Exception:
        pass
    return info


def parse_shape_str(shape_str: str):
    parts = [p.strip() for p in shape_str.replace("[", "").replace("]", "").replace("(", "").replace(")", "").split(",") if p.strip()]
    dims = tuple(int(p) for p in parts)
    if not dims:
        raise ValueError("Input shape cannot be empty. Example: 1, 3, 224, 224")
    return dims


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
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
        elif parsed.path == "/api/status":
            self._send_json(detect_hardware_info())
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
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as tmp:
            tmp.write(graph_json)
            tmp_path = tmp.name
        try:
            cmd = [bin_path, f"--backend={backend}", "--json", tmp_path]
            creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            proc = subprocess.run(cmd, capture_output=True, text=True, creationflags=creationflags)
            if proc.returncode != 0:
                return None, (proc.stderr.strip() or "DanSim execution failed"), 400
            return json.loads(proc.stdout), None, 200
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        backend = payload.get("backend", "auto")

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
            try:
                import dansim_bridge as bridge
                input_shape = parse_shape_str(shape_str)
                model, cls_name = bridge.load_model_from_python_code(py_code, model_class=model_class)

                with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as tmp:
                    tmp_path = tmp.name
                try:
                    ir_payload = bridge.export_to_json(model, input_shape, tmp_path, model_name=cls_name)
                    graph_json = json.dumps(ir_payload)
                finally:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)

                res, err, status = self._run_dansim_on_json(graph_json, backend)
                if err:
                    self._send_json({"error": err}, status=status)
                else:
                    res["traced_class"] = cls_name
                    res["traced_nodes"] = len(ir_payload["nodes"])
                    res["pytorch_hw"] = bridge.detect_pytorch_hardware()["accelerator"]
                    self._send_json(res)
            except ModuleNotFoundError as e:
                if "torch" in str(e):
                    self._send_json({
                        "error": "PyTorch is not installed in this Python environment. Install it with: pip install torch"
                    }, status=400)
                else:
                    self._send_json({"error": f"{type(e).__name__}: {e}"}, status=400)
            except Exception as e:
                self._send_json({"error": f"{type(e).__name__}: {e}"}, status=400)
        else:
            self.send_error(404)

    def log_message(self, format, *args):
        return


def main():
    host, port = "127.0.0.1", 8765
    url = f"http://{host}:{port}"

    # If DanSim Studio is already running, just open the browser tab and exit cleanly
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
