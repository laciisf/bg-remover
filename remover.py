"""
Fast, accurate local ONNX background removal engine.
Supports GPU acceleration via DirectML (Windows AMD/NVIDIA/Intel), CUDA, CoreML,
and automatic fallback to multi-threaded CPU execution.
"""

from __future__ import annotations

import io
import os
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps


MODELS_DIR = Path(os.environ.get("BG_REMOVER_MODELS_DIR", Path(__file__).parent / "models"))


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    description: str
    filename: str
    url: str
    size_mb: int
    input_size: tuple[int, int]
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    postprocess: str  # "sigmoid" | "minmax"
    avoid_dml: bool = False


MODELS: dict[str, ModelSpec] = {
    "rmbg-1.4": ModelSpec(
        id="rmbg-1.4",
        name="RMBG 1.4",
        description="Fast & accurate (recommended)",
        filename="rmbg-1.4.onnx",
        url="https://huggingface.co/briaai/RMBG-1.4/resolve/main/onnx/model.onnx",
        size_mb=176,
        input_size=(1024, 1024),
        mean=(0.5, 0.5, 0.5),
        std=(1.0, 1.0, 1.0),
        postprocess="minmax",
    ),
    "isnet-general": ModelSpec(
        id="isnet-general",
        name="IS-Net",
        description="Sharp edges for products & illustrations",
        filename="isnet-general-use.onnx",
        url="https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx",
        size_mb=176,
        input_size=(1024, 1024),
        mean=(0.5, 0.5, 0.5),
        std=(1.0, 1.0, 1.0),
        postprocess="minmax",
    ),
    "birefnet-lite": ModelSpec(
        id="birefnet-lite",
        name="BiRefNet Lite",
        description="Ultra precision for hair & fine detail",
        filename="birefnet-general-lite.onnx",
        url="https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx",
        size_mb=214,
        input_size=(1024, 1024),
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        postprocess="sigmoid",
        avoid_dml=True,  # Swin fused ops hit DirectML memory bug; CPU/CUDA works reliably
    ),
    "silueta": ModelSpec(
        id="silueta",
        name="Silueta",
        description="Lightweight (~43 MB), instant on any CPU",
        filename="silueta.onnx",
        url="https://github.com/danielgatis/rembg/releases/download/v0.0.0/silueta.onnx",
        size_mb=43,
        input_size=(320, 320),
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        postprocess="minmax",
    ),
}

DEFAULT_MODEL_ID = "rmbg-1.4"


class BackgroundRemover:
    """Thread-safe ONNX background removal engine with automatic model caching."""

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._sessions: dict[str, tuple[ort.InferenceSession, str]] = {}
        self._status: dict[str, object] = {
            "state": "idle",  # idle | downloading | loading | ready | error
            "model": DEFAULT_MODEL_ID,
            "provider": None,
            "progress": 0.0,
            "message": "Starting...",
        }

    @property
    def status(self) -> dict[str, object]:
        return dict(self._status)

    def _get_preferred_providers(self) -> list[str]:
        available = set(ort.get_available_providers())
        ordered: list[str] = []
        if sys.platform == "win32":
            for p in ("DmlExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"):
                if p in available:
                    ordered.append(p)
        elif sys.platform == "darwin":
            for p in ("CoreMLExecutionProvider", "CPUExecutionProvider"):
                if p in available:
                    ordered.append(p)
        else:
            for p in ("CUDAExecutionProvider", "CPUExecutionProvider"):
                if p in available:
                    ordered.append(p)
        return ordered or ["CPUExecutionProvider"]

    def _download_model(self, spec: ModelSpec) -> Path:
        target = self.models_dir / spec.filename
        if target.exists() and target.stat().st_size > 1_000_000:
            return target

        part = self.models_dir / f"{spec.filename}.part"
        self._status = {
            "state": "downloading",
            "model": spec.id,
            "provider": None,
            "progress": 0.0,
            "message": f"Downloading {spec.name} (~{spec.size_mb} MB)...",
        }

        req = urllib.request.Request(
            spec.url,
            headers={"User-Agent": "SnapCut-BGRemover/1.0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                total = int(resp.headers.get("Content-Length") or 0)
                downloaded = 0
                chunk_size = 256 * 1024
                with open(part, "wb") as f:
                    while True:
                        chunk = resp.read(chunk_size)
                        if not chunk:
                            break
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total > 0:
                            pct = min(99.9, (downloaded / total) * 100.0)
                            self._status["progress"] = round(pct, 1)
                            self._status["message"] = (
                                f"Downloading {spec.name}: "
                                f"{downloaded / (1024 * 1024):.1f} / {total / (1024 * 1024):.0f} MB"
                            )
            part.replace(target)
        except Exception as exc:
            if part.exists():
                try:
                    part.unlink()
                except OSError:
                    pass
            self._status = {
                "state": "error",
                "model": spec.id,
                "provider": None,
                "progress": 0.0,
                "message": f"Download failed: {exc}",
            }
            raise

        return target

    def _create_session(
        self,
        model_path: Path,
        spec: ModelSpec,
        force_cpu: bool = False,
    ) -> tuple[ort.InferenceSession, str]:
        self._status = {
            "state": "loading",
            "model": spec.id,
            "provider": None,
            "progress": 100.0,
            "message": f"Loading {spec.name}...",
        }

        if force_cpu:
            providers = ["CPUExecutionProvider"]
        else:
            providers = self._get_preferred_providers()
            if spec.avoid_dml and "DmlExecutionProvider" in providers:
                providers = [p for p in providers if p != "DmlExecutionProvider"] or ["CPUExecutionProvider"]
        last_err: Optional[Exception] = None

        for provider in providers:
            try:
                opts = ort.SessionOptions()
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                if provider == "DmlExecutionProvider":
                    # Official DirectML best-practice settings for stability & speed
                    opts.enable_mem_pattern = False
                    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                else:
                    opts.intra_op_num_threads = max(1, (os.cpu_count() or 4) // 2)

                session = ort.InferenceSession(
                    str(model_path),
                    sess_options=opts,
                    providers=[provider],
                )
                active_providers = session.get_providers()
                active = active_providers[0] if active_providers else provider
                return session, active
            except Exception as exc:
                last_err = exc
                continue

        raise RuntimeError(f"Failed to load ONNX model {model_path}: {last_err}")

    def ensure_loaded(self, model_id: str = DEFAULT_MODEL_ID) -> tuple[ort.InferenceSession, ModelSpec, str]:
        if model_id not in MODELS:
            model_id = DEFAULT_MODEL_ID
        spec = MODELS[model_id]

        with self._lock:
            if model_id in self._sessions:
                session, provider = self._sessions[model_id]
                self._status = {
                    "state": "ready",
                    "model": model_id,
                    "provider": provider,
                    "progress": 100.0,
                    "message": "Ready",
                }
                return session, spec, provider

            model_path = self._download_model(spec)
            session, provider = self._create_session(model_path, spec)
            self._sessions[model_id] = (session, provider)
            self._status = {
                "state": "ready",
                "model": model_id,
                "provider": provider,
                "progress": 100.0,
                "message": "Ready",
            }
            return session, spec, provider

    def warmup_async(self, model_id: str = DEFAULT_MODEL_ID) -> None:
        def _worker() -> None:
            try:
                self.ensure_loaded(model_id)
            except Exception as exc:
                self._status = {
                    "state": "error",
                    "model": model_id,
                    "provider": None,
                    "progress": 0.0,
                    "message": str(exc),
                }

        threading.Thread(target=_worker, daemon=True).start()

    @staticmethod
    def _preprocess(img_rgb: Image.Image, spec: ModelSpec) -> np.ndarray:
        resized = img_rgb.resize(spec.input_size, Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        mean = np.array(spec.mean, dtype=np.float32)
        std = np.array(spec.std, dtype=np.float32)
        arr = (arr - mean) / std
        arr = np.transpose(arr, (2, 0, 1))
        return np.expand_dims(arr, axis=0)

    @staticmethod
    def _postprocess(raw: np.ndarray, orig_size: tuple[int, int], spec: ModelSpec) -> Image.Image:
        pred = np.squeeze(raw).astype(np.float32)
        if pred.ndim == 3:
            pred = pred[0]

        if spec.postprocess == "sigmoid":
            # Only apply sigmoid if model outputs raw logits outside [0, 1]
            if float(pred.min()) < -0.01 or float(pred.max()) > 1.01:
                pred = 1.0 / (1.0 + np.exp(-np.clip(pred, -20.0, 20.0)))
            pred = np.clip(pred, 0.0, 1.0)
        else:
            mi = float(pred.min())
            ma = float(pred.max())
            if ma - mi > 1e-6:
                pred = (pred - mi) / (ma - mi)
            else:
                pred = np.zeros_like(pred)

        mask_u8 = (pred * 255.0).round().astype(np.uint8)
        mask_img = Image.fromarray(mask_u8, mode="L")
        if mask_img.size != orig_size:
            mask_img = mask_img.resize(orig_size, Image.Resampling.LANCZOS)
        return mask_img

    def remove_background(
        self,
        image_bytes: bytes,
        model_id: str = DEFAULT_MODEL_ID,
        bg_color: Optional[str] = None,
    ) -> tuple[bytes, dict[str, object]]:
        """
        Remove background from image_bytes and return (png_bytes, metadata).
        If bg_color is provided (e.g. '#ffffff'), composites cutout over that solid color.
        """
        t0 = time.perf_counter()
        session, spec, provider = self.ensure_loaded(model_id)

        img = Image.open(io.BytesIO(image_bytes))
        img = ImageOps.exif_transpose(img)
        orig_w, orig_h = img.size
        img_rgb = img.convert("RGB")

        inp = self._preprocess(img_rgb, spec)
        input_name = session.get_inputs()[0].name

        t_inf0 = time.perf_counter()
        try:
            outputs = session.run(None, {input_name: inp})
        except Exception:
            if provider == "CPUExecutionProvider":
                raise
            # Graceful GPU -> CPU fallback if a driver/provider fails at runtime
            with self._lock:
                model_path = self.models_dir / spec.filename
                session, provider = self._create_session(model_path, spec, force_cpu=True)
                self._sessions[spec.id] = (session, provider)
                self._status = {
                    "state": "ready",
                    "model": spec.id,
                    "provider": provider,
                    "progress": 100.0,
                    "message": "Ready",
                }
            t_inf0 = time.perf_counter()
            outputs = session.run(None, {input_name: inp})
        t_inf = (time.perf_counter() - t_inf0) * 1000.0

        # Some models return multiple side outputs; take the primary prediction
        raw = outputs[0] if spec.postprocess == "minmax" else outputs[-1]
        mask = self._postprocess(raw, (orig_w, orig_h), spec)

        # Apply clean alpha channel to original RGB
        out_rgba = img_rgb.convert("RGBA")
        out_rgba.putalpha(mask)

        if bg_color and bg_color.lower() != "transparent":
            bg = Image.new("RGBA", (orig_w, orig_h), bg_color)
            bg.alpha_composite(out_rgba)
            final_img = bg.convert("RGB")
        else:
            final_img = out_rgba

        buf = io.BytesIO()
        # compress_level=1 makes PNG encoding 5x faster with almost identical size!
        final_img.save(buf, format="PNG", compress_level=1)
        total_ms = (time.perf_counter() - t0) * 1000.0

        meta = {
            "width": orig_w,
            "height": orig_h,
            "model": spec.id,
            "model_name": spec.name,
            "provider": provider,
            "inference_ms": round(t_inf),
            "total_ms": round(total_ms),
        }
        return buf.getvalue(), meta
