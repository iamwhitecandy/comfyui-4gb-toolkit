import base64
import io
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Optional

from PIL import Image, ImageOps


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LLAMA_SERVER_CANDIDATES = [
    os.path.join(BASE_DIR, "bin", "llama-vulkan", "llama-server.exe"),
    os.path.join(BASE_DIR, "bin", "llama-cuda", "llama-server.exe"),
    os.path.join(BASE_DIR, "bin", "llama-server.exe"),
]

_CACHED_NVIDIA_DEVICE: Optional[str] = None
_DEVICE_PROBED = False


def find_llama_server() -> str:
    for path in LLAMA_SERVER_CANDIDATES:
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(
        "llama-server.exe not found inside ComfyUI_LocalVLM/bin/. "
        "Expected: " + LLAMA_SERVER_CANDIDATES[0]
    )


def detect_nvidia_device(server_exe: str) -> Optional[str]:
    global _CACHED_NVIDIA_DEVICE, _DEVICE_PROBED
    if _DEVICE_PROBED:
        return _CACHED_NVIDIA_DEVICE
    _DEVICE_PROBED = True
    try:
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        out = subprocess.check_output(
            [server_exe, "--list-devices"],
            stderr=subprocess.STDOUT,
            timeout=15,
            creationflags=flags,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        # Prefer discrete NVIDIA GPU over integrated GPU
        for line in out.splitlines():
            m = re.match(r"^\s*([A-Za-z0-9_]+):\s*(.+)$", line)
            if m and "nvidia" in m.group(2).lower():
                _CACHED_NVIDIA_DEVICE = m.group(1).strip()
                return _CACHED_NVIDIA_DEVICE
        for line in out.splitlines():
            m = re.match(r"^\s*((?:CUDA|Vulkan)\d+):\s*(.+)$", line)
            if m:
                _CACHED_NVIDIA_DEVICE = m.group(1).strip()
                return _CACHED_NVIDIA_DEVICE
    except Exception:
        pass
    return None


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def list_gguf_files(gguf_dir: str):
    models = []
    mmprojs = []
    if not os.path.isdir(gguf_dir):
        return models, mmprojs
    for fname in sorted(os.listdir(gguf_dir)):
        if not fname.lower().endswith(".gguf"):
            continue
        if "mmproj" in fname.lower():
            mmprojs.append(fname)
        else:
            models.append(fname)
    return models, mmprojs


def auto_match_mmproj(model_name: str, gguf_dir: str) -> Optional[str]:
    _, mmprojs = list_gguf_files(gguf_dir)
    if not mmprojs:
        return None
    low_model = model_name.lower()

    for keyword in ("qwen3-vl", "qwen3vl", "qwen2.5-vl", "qwen2-vl", "joycaption", "llava", "minicpm", "gemma"):
        if keyword in low_model:
            for mp in mmprojs:
                if keyword in mp.lower():
                    return mp

    best_mp = None
    best_score = -1
    for mp in mmprojs:
        low_mp = mp.lower()
        score = 0
        for a, b in zip(low_model, low_mp):
            if a == b:
                score += 1
            else:
                break
        if score > best_score:
            best_score = score
            best_mp = mp
    return best_mp


def clean_caption_output(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        text = text.strip()
    text = re.sub(
        r"^(?:here(?:'s| is)\s+(?:a|the)?\s*(?:detailed\s+)?(?:sdxl\s+)?(?:prompt|caption|description)\s*:?\s*|prompt\s*:\s*|caption\s*:\s*)",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()
    if len(text) >= 2 and ((text[0] == '"' and text[-1] == '"') or (text[0] == "'" and text[-1] == "'")):
        text = text[1:-1].strip()
    text = re.sub(r"\s*\r?\n\s*", " ", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


def encode_pil_to_data_url(pil_img: Image.Image, max_side: int = 768) -> str:
    img = ImageOps.exif_transpose(pil_img)
    if img.mode != "RGB":
        img = img.convert("RGB")
    if max_side and max_side > 0:
        w, h = img.size
        longest = max(w, h)
        if longest > max_side:
            scale = max_side / float(longest)
            nw = max(64, int(round(w * scale)))
            nh = max(64, int(round(h * scale)))
            img = img.resize((nw, nh), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


class LlamaVisionServer:
    """Ephemeral local llama-server.exe wrapper with strict 4GB VRAM cleanup."""

    def __init__(
        self,
        model_path: str,
        mmproj_path: str,
        vram_mode: str = "auto_4gb",
        ctx_size: int = 2048,
    ):
        self.server_exe = find_llama_server()
        self.model_path = model_path
        self.mmproj_path = mmproj_path
        self.vram_mode = vram_mode
        self.ctx_size = ctx_size
        self.port = find_free_port()
        self.proc: Optional[subprocess.Popen] = None
        self._stderr_path = os.path.join(BASE_DIR, "_last_llama_server.log")

    def _build_command(self):
        model_size_gb = os.path.getsize(self.model_path) / (1024.0 ** 3)
        cmd = [
            self.server_exe,
            "-m", self.model_path,
            "--mmproj", self.mmproj_path,
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--ctx-size", str(self.ctx_size),
            "--parallel", "1",
            "--flash-attn", "auto",
            "--reasoning", "off",
            "--no-webui",
        ]

        nvidia_dev = detect_nvidia_device(self.server_exe)

        if self.vram_mode == "cpu_only" or not nvidia_dev:
            cmd += ["--device", "none", "--n-gpu-layers", "0", "--no-mmproj-offload"]
        elif self.vram_mode == "gpu_full":
            cmd += ["--device", nvidia_dev, "--n-gpu-layers", "99"]
        elif self.vram_mode == "gpu_half":
            cmd += ["--device", nvidia_dev, "--n-gpu-layers", "10"]
        else:
            # auto_4gb: fits 3B-4B Q4_K_M models fully on 4GB VRAM;
            # splits larger 8B models by keeping mmproj + 10 layers on GPU (~2.6GB VRAM).
            if model_size_gb <= 3.0:
                cmd += ["--device", nvidia_dev, "--n-gpu-layers", "99"]
            else:
                cmd += ["--device", nvidia_dev, "--n-gpu-layers", "10"]

        return cmd

    def start(self, startup_timeout: float = 120.0):
        cmd = self._build_command()
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        self._log_file = open(self._stderr_path, "wb")
        self.proc = subprocess.Popen(
            cmd,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            creationflags=flags,
            cwd=os.path.dirname(self.server_exe),
        )

        health_url = f"http://127.0.0.1:{self.port}/health"
        deadline = time.time() + startup_timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                log_tail = self._read_log_tail()
                raise RuntimeError(
                    f"llama-server exited prematurely (code {self.proc.returncode}).\n{log_tail}"
                )
            try:
                req = urllib.request.Request(health_url, method="GET")
                with urllib.request.urlopen(req, timeout=2.0) as resp:
                    if resp.status == 200:
                        return
            except urllib.error.HTTPError as e:
                # 503 means model is still loading
                if e.code != 503:
                    pass
            except Exception:
                pass
            time.sleep(0.35)

        self.stop()
        raise TimeoutError(
            f"llama-server failed to become ready within {startup_timeout}s.\n{self._read_log_tail()}"
        )

    def _read_log_tail(self, max_chars: int = 1800) -> str:
        try:
            with open(self._stderr_path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()
            return content[-max_chars:]
        except Exception:
            return ""

    def caption_pil(
        self,
        pil_img: Image.Image,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 220,
        temperature: float = 0.35,
        seed: int = 42,
        max_image_side: int = 768,
        timeout: float = 300.0,
    ) -> str:
        data_url = encode_pil_to_data_url(pil_img, max_side=max_image_side)
        messages = []
        if system_prompt and system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": user_prompt.strip()},
                ],
            }
        )

        payload = {
            "model": "local-vlm",
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": 0.9,
            "repeat_penalty": 1.08,
            "seed": int(seed),
            "stream": False,
        }

        body = json.dumps(payload).encode("utf-8")
        url = f"http://127.0.0.1:{self.port}/v1/chat/completions"
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = json.loads(resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            raise RuntimeError(f"llama-server HTTP {e.code}: {err_body}\n{self._read_log_tail(800)}")

        choices = raw.get("choices") or []
        if not choices:
            return ""
        msg = choices[0].get("message") or {}
        content = msg.get("content") or ""
        return clean_caption_output(content)

    def stop(self):
        if self.proc is not None:
            try:
                if self.proc.poll() is None:
                    self.proc.terminate()
                    try:
                        self.proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        self.proc.kill()
                        self.proc.wait(timeout=3.0)
            except Exception:
                pass
            self.proc = None
        if hasattr(self, "_log_file") and self._log_file:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
        return False
