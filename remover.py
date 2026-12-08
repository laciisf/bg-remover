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

    def _infer_mask(
        self,
        img_rgb: Image.Image,
        model_id: str = DEFAULT_MODEL_ID,
    ) -> tuple[Image.Image, ModelSpec, str, float]:
        """Run ONNX inference on an RGB image and return (mask_L, spec, provider, inference_ms)."""
        session, spec, provider = self.ensure_loaded(model_id)
        orig_w, orig_h = img_rgb.size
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

        raw = outputs[0] if spec.postprocess == "minmax" else outputs[-1]
        mask = self._postprocess(raw, (orig_w, orig_h), spec)
        return mask, spec, provider, t_inf

    @staticmethod
    def _edge_aware_propagate(
        rgb_small: np.ndarray,
        seed_mask: np.ndarray,
        iterations: int = 96,
        sigma_color: float = 20.0,
        decay: float = 0.992,
    ) -> np.ndarray:
        """
        Fast vectorized edge-aware geodesic propagation from user strokes.
        Spreads selection across similarly-colored regions while stopping sharply at edges.
        """
        if not np.any(seed_mask > 0.05):
            return np.zeros_like(seed_mask, dtype=np.float32)

        img = rgb_small.astype(np.float32)
        inv_2s2 = 1.0 / (2.0 * sigma_color * sigma_color)

        # Precompute 4-neighbor color affinities (strong edge-stopping weights)
        diff_x = np.sum((img[:, 1:, :] - img[:, :-1, :]) ** 2, axis=2)
        diff_y = np.sum((img[1:, :, :] - img[:-1, :, :]) ** 2, axis=2)
        wx = np.exp(-diff_x * inv_2s2) * decay
        wy = np.exp(-diff_y * inv_2s2) * decay

        # Color similarity prior to representative stroke pixels
        seed_pixels = img[seed_mask > 0.35]
        if seed_pixels.shape[0] > 0:
            step = max(1, seed_pixels.shape[0] // 48)
            samples = seed_pixels[::step]
            flat = img.reshape(-1, 3)
            min_d2 = np.full(flat.shape[0], np.inf, dtype=np.float32)
            for s in samples:
                d2 = np.sum((flat - s) ** 2, axis=1)
                np.minimum(min_d2, d2, out=min_d2)
            color_prior = np.exp(-min_d2.reshape(img.shape[:2]) / (2.0 * (sigma_color * 2.2) ** 2))
        else:
            color_prior = np.ones(img.shape[:2], dtype=np.float32)

        # Gate neighbor transitions by color_prior so propagation never leaks across unrelated regions
        wx_g = wx * np.minimum(1.0, 0.25 + 0.85 * np.minimum(color_prior[:, 1:], color_prior[:, :-1]))
        wy_g = wy * np.minimum(1.0, 0.25 + 0.85 * np.minimum(color_prior[1:, :], color_prior[:-1, :]))

        prop = seed_mask.astype(np.float32).copy()
        for _ in range(iterations):
            nxt = prop.copy()
            np.maximum(nxt[:, 1:], prop[:, :-1] * wx_g, out=nxt[:, 1:])
            np.maximum(nxt[:, :-1], prop[:, 1:] * wx_g, out=nxt[:, :-1])
            np.maximum(nxt[1:, :], prop[:-1, :] * wy_g, out=nxt[1:, :])
            np.maximum(nxt[:-1, :], prop[1:, :] * wy_g, out=nxt[:-1, :])
            prop = nxt

        # Crisp S-curve confidence while preserving soft anti-aliased boundaries
        prop = np.clip((prop - 0.22) / 0.35, 0.0, 1.0)
        return np.maximum(prop, seed_mask)

    @staticmethod
    def _box_mean(arr: np.ndarray, r: int) -> np.ndarray:
        """O(1)-per-pixel box mean via float64 2D integral image (exact, no cancellation)."""
        h, w = arr.shape
        r = max(1, min(r, min(h, w) // 2))
        padded = np.pad(arr.astype(np.float64, copy=False), ((r, r), (r, r)), mode="edge")
        cs = np.zeros((padded.shape[0] + 1, padded.shape[1] + 1), dtype=np.float64)
        np.cumsum(padded, axis=0, out=cs[1:, 1:])
        np.cumsum(cs[1:, 1:], axis=1, out=cs[1:, 1:])
        win = 2 * r + 1
        out = cs[win:, win:] - cs[:-win, win:] - cs[win:, :-win] + cs[:-win, :-win]
        return (out * (1.0 / float(win * win))).astype(np.float32)

    @classmethod
    def _fast_rgb_guided_filter(
        cls,
        img_rgb: np.ndarray,
        alpha: np.ndarray,
        radius: int = 12,
        eps: float = 1e-4,
    ) -> np.ndarray:
        """
        Fast 3-channel RGB Guided Filter (He & Sun 2015).
        Snaps soft alpha boundaries onto exact color & luminance edges of `img_rgb`,
        eliminating blurry halos and jagged artifacts around restored objects.
        """
        h, w = alpha.shape
        scale = min(1.0, 480.0 / max(h, w))
        sh = max(32, int(round(h * scale)))
        sw = max(32, int(round(w * scale)))
        r = max(3, int(round(radius * scale)))

        if scale < 0.99:
            I_s = np.asarray(
                Image.fromarray(img_rgb, mode="RGB").resize((sw, sh), Image.Resampling.BILINEAR),
                dtype=np.float32,
            ) * (1.0 / 255.0)
            p_s = np.asarray(
                Image.fromarray((np.clip(alpha, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L").resize(
                    (sw, sh), Image.Resampling.BILINEAR
                ),
                dtype=np.float32,
            ) * (1.0 / 255.0)
        else:
            I_s = img_rgb.astype(np.float32) * (1.0 / 255.0)
            p_s = alpha.astype(np.float32)

        Ir, Ig, Ib = I_s[:, :, 0], I_s[:, :, 1], I_s[:, :, 2]

        mean_Ir = cls._box_mean(Ir, r)
        mean_Ig = cls._box_mean(Ig, r)
        mean_Ib = cls._box_mean(Ib, r)
        mean_p = cls._box_mean(p_s, r)

        cov_Irp = cls._box_mean(Ir * p_s, r) - mean_Ir * mean_p
        cov_Igp = cls._box_mean(Ig * p_s, r) - mean_Ig * mean_p
        cov_Ibp = cls._box_mean(Ib * p_s, r) - mean_Ib * mean_p

        var_rr = cls._box_mean(Ir * Ir, r) - mean_Ir * mean_Ir + eps
        var_rg = cls._box_mean(Ir * Ig, r) - mean_Ir * mean_Ig
        var_rb = cls._box_mean(Ir * Ib, r) - mean_Ir * mean_Ib
        var_gg = cls._box_mean(Ig * Ig, r) - mean_Ig * mean_Ig + eps
        var_gb = cls._box_mean(Ig * Ib, r) - mean_Ig * mean_Ib
        var_bb = cls._box_mean(Ib * Ib, r) - mean_Ib * mean_Ib + eps

        c_rr = var_gg * var_bb - var_gb * var_gb
        c_rg = var_gb * var_rb - var_rg * var_bb
        c_rb = var_rg * var_gb - var_gg * var_rb
        c_gg = var_rr * var_bb - var_rb * var_rb
        c_gb = var_rg * var_rb - var_rr * var_gb
        c_bb = var_rr * var_gg - var_rg * var_rg

        det = var_rr * c_rr + var_rg * c_rg + var_rb * c_rb
        inv_det = 1.0 / np.maximum(det, 1e-10)

        ar = (c_rr * cov_Irp + c_rg * cov_Igp + c_rb * cov_Ibp) * inv_det
        ag = (c_rg * cov_Irp + c_gg * cov_Igp + c_gb * cov_Ibp) * inv_det
        ab = (c_rb * cov_Irp + c_gb * cov_Igp + c_bb * cov_Ibp) * inv_det

        b = mean_p - ar * mean_Ir - ag * mean_Ig - ab * mean_Ib

        mean_ar = cls._box_mean(ar, r)
        mean_ag = cls._box_mean(ag, r)
        mean_ab = cls._box_mean(ab, r)
        mean_b = cls._box_mean(b, r)

        if scale < 0.99:
            def _up(ch: np.ndarray) -> np.ndarray:
                return np.asarray(
                    Image.fromarray(ch, mode="F").resize((w, h), Image.Resampling.BILINEAR),
                    dtype=np.float32,
                )
            mean_ar = _up(mean_ar)
            mean_ag = _up(mean_ag)
            mean_ab = _up(mean_ab)
            mean_b = _up(mean_b)

        I_full = img_rgb.astype(np.float32) * (1.0 / 255.0)
        q = (
            mean_ar * I_full[:, :, 0]
            + mean_ag * I_full[:, :, 1]
            + mean_ab * I_full[:, :, 2]
            + mean_b
        )
        return np.clip(q, 0.0, 1.0)

    @classmethod
    def _refine_alpha_edges(
        cls,
        img_rgb: Image.Image,
        alpha_f32: np.ndarray,
        radius: int = 12,
        eps: float = 1e-4,
        sharpen: float = 0.35,
    ) -> np.ndarray:
        """
        Refine cutout boundaries using RGB-guided edge snapping and halo suppression.
        Only modifies the edge transition band so solid interiors stay untouched.
        """
        h, w = alpha_f32.shape
        rgb_arr = np.asarray(img_rgb, dtype=np.uint8)
        guided = cls._fast_rgb_guided_filter(rgb_arr, alpha_f32, radius=radius, eps=eps)

        # Compute dilated edge transition band quickly on downscaled grid
        scale = min(1.0, 320.0 / max(h, w))
        sh, sw = max(32, int(round(h * scale))), max(32, int(round(w * scale)))
        edge_band = np.clip(1.0 - np.abs(alpha_f32 * 2.0 - 1.0), 0.0, 1.0)
        eb_s = np.asarray(
            Image.fromarray((edge_band * 255.0).astype(np.uint8), mode="L").resize((sw, sh), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) * (1.0 / 255.0)
        band_s = np.clip(cls._box_mean(eb_s, max(2, int(round(radius * scale * 0.7)))) * 3.0, 0.0, 1.0)
        band = np.asarray(
            Image.fromarray((band_s * 255.0).astype(np.uint8), mode="L").resize((w, h), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) * (1.0 / 255.0)

        blended = alpha_f32 * (1.0 - band) + guided * band

        # Gentle S-curve halo suppression in the edge band while keeping anti-aliased edges smooth
        if sharpen > 0.0:
            lo = 0.06 * sharpen
            hi = 1.0 - 0.06 * sharpen
            tight = np.clip((blended - lo) / max(1e-4, hi - lo), 0.0, 1.0)
            # Subtle edge contrast lift
            blended = blended * (1.0 - band * 0.6) + tight * (band * 0.6)
        return np.clip(blended, 0.0, 1.0)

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
        img = Image.open(io.BytesIO(image_bytes))
        img = ImageOps.exif_transpose(img)
        orig_w, orig_h = img.size
        img_rgb = img.convert("RGB")

        mask, spec, provider, t_inf = self._infer_mask(img_rgb, model_id=model_id)
        alpha_f = np.asarray(mask, dtype=np.float32) / 255.0
        alpha_f = self._refine_alpha_edges(img_rgb, alpha_f, radius=6, eps=3e-4, sharpen=0.2)
        mask = Image.fromarray((alpha_f * 255.0).round().astype(np.uint8), mode="L")

        out_rgba = img_rgb.convert("RGBA")
        out_rgba.putalpha(mask)

        if bg_color and bg_color.lower() != "transparent":
            bg = Image.new("RGBA", (orig_w, orig_h), bg_color)
            bg.alpha_composite(out_rgba)
            final_img = bg.convert("RGB")
        else:
            final_img = out_rgba

        buf = io.BytesIO()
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

    @staticmethod
    def _keep_intersecting_components(fg_mask: np.ndarray, seed_mask: np.ndarray) -> np.ndarray:
        """
        Keep only connected foreground components of `fg_mask` (bool HxW) that intersect `seed_mask`.
        Runs fast on a downscaled working grid via vectorized 8-neighbor flood fill (~2ms).
        """
        h, w = fg_mask.shape
        scale = min(1.0, 288.0 / max(h, w))
        sh, sw = max(16, int(round(h * scale))), max(16, int(round(w * scale)))

        if scale < 0.99:
            fg_s = (
                np.asarray(
                    Image.fromarray((fg_mask.astype(np.uint8) * 255), mode="L").resize(
                        (sw, sh), Image.Resampling.NEAREST
                    )
                )
                > 127
            )
            sd_s = (
                np.asarray(
                    Image.fromarray((seed_mask.astype(np.uint8) * 255), mode="L").resize(
                        (sw, sh), Image.Resampling.BILINEAR
                    )
                )
                > 25
            )
        else:
            fg_s = fg_mask.astype(bool)
            sd_s = seed_mask.astype(bool)

        cur = fg_s & sd_s
        if not np.any(cur):
            return np.zeros((h, w), dtype=bool)

        # Vectorized 8-neighbor conditional dilation until convergence
        max_steps = sw + sh
        for _ in range(max_steps):
            dil = cur.copy()
            dil[1:, :] |= cur[:-1, :]
            dil[:-1, :] |= cur[1:, :]
            dil[:, 1:] |= cur[:, :-1]
            dil[:, :-1] |= cur[:, 1:]
            dil[1:, 1:] |= cur[:-1, :-1]
            dil[1:, :-1] |= cur[:-1, 1:]
            dil[:-1, 1:] |= cur[1:, :-1]
            dil[:-1, :-1] |= cur[1:, 1:]
            nxt = dil & fg_s
            if np.array_equal(nxt, cur):
                break
            cur = nxt

        if scale < 0.99:
            up = (
                np.asarray(
                    Image.fromarray((cur.astype(np.uint8) * 255), mode="L").resize(
                        (w, h), Image.Resampling.BILINEAR
                    )
                )
                > 127
            )
            return up
        return cur

    def _segment_marked_object(
        self,
        img_rgb: Image.Image,
        seed_mask: np.ndarray,
        model_id: str = DEFAULT_MODEL_ID,
    ) -> tuple[np.ndarray, bool, float, ModelSpec, str]:
        """
        Re-analyze the marked region using focused AI segmentation + connected-component filtering.
        Given user brush strokes over an object (e.g., a car), crops with generous context,
        runs the ONNX model, expands the crop if the object touches crop borders, and returns
        ONLY the crisp AI mask of the object(s) touched by the user's strokes (no random blurry bleed).
        """
        from PIL import ImageFilter

        orig_w, orig_h = img_rgb.size
        ys, xs = np.where(seed_mask > 0.15)
        _, spec, provider = self.ensure_loaded(model_id)
        if ys.size == 0:
            return np.zeros((orig_h, orig_w), dtype=np.float32), False, 0.0, spec, provider

        sx0, sy0, sx1, sy1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        bw, bh = sx1 - sx0, sy1 - sy0
        total_inf_ms = 0.0

        # Try focused crop first; expand once if the segmented object hits a non-image crop border
        pad_factors = (0.85, 1.8)
        best_obj = np.zeros((orig_h, orig_w), dtype=np.float32)
        found = False

        for attempt, pf in enumerate(pad_factors):
            min_pad = max(96, int(min(orig_w, orig_h) * (0.16 if attempt == 0 else 0.34)))
            pad_x = max(min_pad, int(bw * pf))
            pad_y = max(min_pad, int(bh * pf))
            x0 = max(0, sx0 - pad_x)
            y0 = max(0, sy0 - pad_y)
            x1 = min(orig_w, sx1 + pad_x)
            y1 = min(orig_h, sy1 + pad_y)

            crop_rgb = img_rgb.crop((x0, y0, x1, y1))
            crop_mask_img, spec, provider, inf_ms = self._infer_mask(crop_rgb, model_id=model_id)
            total_inf_ms += inf_ms
            crop_alpha = np.asarray(crop_mask_img, dtype=np.float32) / 255.0

            crop_seed = seed_mask[y0:y1, x0:x1] > 0.15
            crop_fg = crop_alpha > 0.28
            comp = self._keep_intersecting_components(crop_fg, crop_seed)

            overlap_ratio = float(np.sum(comp & crop_seed)) / max(1.0, float(np.sum(crop_seed)))
            if np.any(comp) and overlap_ratio >= 0.08:
                # Softly expand selected component by ~5px so we preserve the AI's exact anti-aliased edge
                comp_img = Image.fromarray((comp.astype(np.uint8) * 255), mode="L")
                comp_gate = np.asarray(
                    comp_img.filter(ImageFilter.MaxFilter(size=7)).filter(ImageFilter.GaussianBlur(radius=2.5)),
                    dtype=np.float32,
                ) / 255.0
                obj_crop = crop_alpha * np.clip(comp_gate * 1.4, 0.0, 1.0)

                best_obj = np.zeros((orig_h, orig_w), dtype=np.float32)
                best_obj[y0:y1, x0:x1] = obj_crop
                found = True

                # Check whether the detected object got clipped by an interior crop edge
                clipped = (
                    (x0 > 0 and bool(np.any(comp[:, :2])))
                    or (x1 < orig_w and bool(np.any(comp[:, -2:])))
                    or (y0 > 0 and bool(np.any(comp[:2, :])))
                    or (y1 < orig_h and bool(np.any(comp[-2:, :])))
                )
                if not clipped or (x0 == 0 and y0 == 0 and x1 == orig_w and y1 == orig_h):
                    break
            else:
                if x0 == 0 and y0 == 0 and x1 == orig_w and y1 == orig_h:
                    break

        return best_obj, found, total_inf_ms, spec, provider

    def refine_background(
        self,
        image_bytes: bytes,
        current_mask_bytes: bytes,
        strokes_bytes: bytes,
        model_id: str = DEFAULT_MODEL_ID,
    ) -> tuple[bytes, dict[str, object]]:
        """
        Object-aware AI mask refinement guided by user strokes.
        - Red strokes in `strokes_bytes` mark unwanted areas/objects to erase.
        - Green strokes in `strokes_bytes` mark missed areas/objects to restore.
        Re-analyzes the marked regions with focused AI segmentation + connected-component
        filtering so only the actual marked object is restored/erased with crisp RGB-guided edges.
        """
        from PIL import ImageFilter

        t0 = time.perf_counter()
        img = Image.open(io.BytesIO(image_bytes))
        img = ImageOps.exif_transpose(img)
        orig_w, orig_h = img.size
        img_rgb = img.convert("RGB")

        # Load current alpha mask
        cur_img = Image.open(io.BytesIO(current_mask_bytes))
        if cur_img.mode == "RGBA":
            cur_mask_img = cur_img.getchannel("A")
        else:
            cur_mask_img = cur_img.convert("L")
        if cur_mask_img.size != (orig_w, orig_h):
            cur_mask_img = cur_mask_img.resize((orig_w, orig_h), Image.Resampling.BILINEAR)
        base_alpha = np.asarray(cur_mask_img, dtype=np.float32) / 255.0

        # Load user stroke overlay (Red = erase, Green = keep/restore)
        st_img = Image.open(io.BytesIO(strokes_bytes)).convert("RGBA")
        if st_img.size != (orig_w, orig_h):
            st_img = st_img.resize((orig_w, orig_h), Image.Resampling.BILINEAR)
        st_arr = np.asarray(st_img, dtype=np.float32)
        st_a = st_arr[:, :, 3] / 255.0
        erase_raw = np.where((st_a > 0.15) & (st_arr[:, :, 0] > st_arr[:, :, 1] + 40), st_a, 0.0).astype(np.float32)
        keep_raw = np.where((st_a > 0.15) & (st_arr[:, :, 1] > st_arr[:, :, 0] + 40), st_a, 0.0).astype(np.float32)

        has_erase = bool(np.any(erase_raw > 0.15))
        has_keep = bool(np.any(keep_raw > 0.15))

        scale = min(1.0, 288.0 / max(orig_w, orig_h))
        sw = max(32, int(round(orig_w * scale)))
        sh = max(32, int(round(orig_h * scale)))
        rgb_small = np.asarray(img_rgb.resize((sw, sh), Image.Resampling.BILINEAR), dtype=np.float32)

        def _resize_f32(arr: np.ndarray, size: tuple[int, int]) -> np.ndarray:
            im = Image.fromarray((np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")
            im = im.resize(size, Image.Resampling.BILINEAR)
            return np.asarray(im, dtype=np.float32) / 255.0

        refined = base_alpha.copy()
        total_inf_ms = 0.0
        _, spec, provider = self.ensure_loaded(model_id)

        # Stage 1: ERASE — isolate the marked object with focused AI + edge propagation,
        # neutralize it into background color, and let AI re-evaluate surrounding shadows/edges.
        if has_erase:
            erase_obj, found_e, inf_e, spec, provider = self._segment_marked_object(
                img_rgb, erase_raw, model_id=model_id
            )
            total_inf_ms += inf_e

            e_small = _resize_f32(erase_raw, (sw, sh))
            ep_small = self._edge_aware_propagate(rgb_small, e_small, iterations=96, sigma_color=20.0)
            erase_prop = _resize_f32(ep_small, (orig_w, orig_h))

            # Combine AI-isolated object mask (if found) with edge-aware propagation
            erase_region = np.maximum(erase_obj, erase_prop) if found_e else erase_prop

            rgb_arr = np.asarray(img_rgb, dtype=np.float32)
            bg_pixels = rgb_arr[base_alpha < 0.08]
            if bg_pixels.shape[0] > 50:
                bg_fill = np.median(bg_pixels[:: max(1, bg_pixels.shape[0] // 2000)], axis=0)
            else:
                border = np.concatenate([rgb_arr[0, :], rgb_arr[-1, :], rgb_arr[:, 0], rgb_arr[:, -1]], axis=0)
                bg_fill = np.median(border, axis=0)

            neutral_mask = np.clip(np.maximum(erase_region, erase_raw), 0.0, 1.0)
            nm_img = Image.fromarray((neutral_mask * 255.0).astype(np.uint8), mode="L").filter(
                ImageFilter.GaussianBlur(radius=max(1.5, min(orig_w, orig_h) * 0.004))
            )
            nm = (np.asarray(nm_img, dtype=np.float32) / 255.0)[:, :, None]

            guided_arr = rgb_arr * (1.0 - nm) + bg_fill[None, None, :] * nm
            guided_img = Image.fromarray(np.clip(guided_arr, 0, 255).astype(np.uint8), mode="RGB")

            repass_mask_img, spec, provider, inf_ms = self._infer_mask(guided_img, model_id=model_id)
            total_inf_ms += inf_ms
            repass_alpha = np.asarray(repass_mask_img, dtype=np.float32) / 255.0

            zone_small = Image.fromarray((neutral_mask * 255.0).astype(np.uint8), mode="L").resize(
                (sw, sh), Image.Resampling.BILINEAR
            ).filter(ImageFilter.MaxFilter(size=9)).filter(ImageFilter.GaussianBlur(radius=5.0))
            zone = np.asarray(zone_small.resize((orig_w, orig_h), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
            zone = np.clip(zone * 1.5, 0.0, 1.0)

            ai_erased = np.minimum(refined, repass_alpha)
            refined = refined * (1.0 - zone) + ai_erased * zone
            refined = refined * (1.0 - erase_region)
            # Ensure literal red stroke stays erased
            refined = np.minimum(refined, 1.0 - erase_raw)

        # Stage 2: RESTORE — re-analyze the marked region with focused AI segmentation so ONLY
        # the actual object (e.g., a car) is restored cleanly, NEVER a blurry random brush blob!
        if has_keep:
            keep_obj, found_k, inf_k, spec, provider = self._segment_marked_object(
                img_rgb, keep_raw, model_id=model_id
            )
            total_inf_ms += inf_k

            if found_k:
                # Use the crisp AI-segmented object mask directly — do NOT stamp blurry brush strokes
                # onto surrounding background pixels!
                refined = np.maximum(refined, keep_obj)
            else:
                # Fallback when AI finds no standalone salient object (e.g. small detail/text):
                # use crisp edge-aware color propagation instead of a raw blurry brush stamp
                k_small = _resize_f32(keep_raw, (sw, sh))
                kp_small = self._edge_aware_propagate(rgb_small, k_small, iterations=84, sigma_color=18.0)
                keep_prop = _resize_f32(kp_small, (orig_w, orig_h))
                refined = np.maximum(refined, keep_prop)

        # Final RGB-guided edge snapping to eliminate halos or soft artifacts around restored objects
        refined = self._refine_alpha_edges(img_rgb, refined, radius=10, eps=1.5e-4, sharpen=0.35)
        final_mask = Image.fromarray((np.clip(refined, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="L")
        out_rgba = img_rgb.convert("RGBA")
        out_rgba.putalpha(final_mask)

        buf = io.BytesIO()
        out_rgba.save(buf, format="PNG", compress_level=1)
        total_ms = (time.perf_counter() - t0) * 1000.0

        meta = {
            "width": orig_w,
            "height": orig_h,
            "model": spec.id,
            "model_name": spec.name,
            "provider": provider,
            "inference_ms": round(total_inf_ms),
            "total_ms": round(total_ms),
        }
        return buf.getvalue(), meta

    def select_object_at_point(
        self,
        image_bytes: bytes,
        norm_x: float,
        norm_y: float,
        model_id: str = DEFAULT_MODEL_ID,
    ) -> tuple[bytes, dict[str, object]]:
        """
        Click-to-select a single object (e.g., a car or person) at normalized coordinates (norm_x, norm_y).
        Uses multi-scale focused AI segmentation around the clicked point + connected-component
        isolation + RGB-guided edge snapping to extract only that object's exact silhouette.
        Returns an RGBA PNG where alpha is the selected object's mask.
        """
        from PIL import ImageDraw, ImageFilter

        t0 = time.perf_counter()
        img = Image.open(io.BytesIO(image_bytes))
        img = ImageOps.exif_transpose(img)
        orig_w, orig_h = img.size
        img_rgb = img.convert("RGB")

        px = max(0, min(orig_w - 1, int(round(norm_x * orig_w))))
        py = max(0, min(orig_h - 1, int(round(norm_y * orig_h))))

        seed_r = max(6, int(min(orig_w, orig_h) * 0.014))
        seed_img = Image.new("L", (orig_w, orig_h), 0)
        ImageDraw.Draw(seed_img).ellipse((px - seed_r, py - seed_r, px + seed_r, py + seed_r), fill=255)
        seed_mask = np.asarray(seed_img, dtype=np.float32) / 255.0

        total_inf_ms = 0.0
        _, spec, provider = self.ensure_loaded(model_id)
        best_obj = np.zeros((orig_h, orig_w), dtype=np.float32)
        found = False

        # Multi-scale crops centered on the clicked point: local -> medium -> full image
        for frac in (0.42, 0.78, 1.0):
            if frac >= 0.99:
                x0, y0, x1, y1 = 0, 0, orig_w, orig_h
            else:
                half_w = max(128, int(orig_w * frac * 0.5))
                half_h = max(128, int(orig_h * frac * 0.5))
                x0 = max(0, px - half_w)
                y0 = max(0, py - half_h)
                x1 = min(orig_w, px + half_w)
                y1 = min(orig_h, py + half_h)

            crop_rgb = img_rgb.crop((x0, y0, x1, y1))
            crop_mask_img, spec, provider, inf_ms = self._infer_mask(crop_rgb, model_id=model_id)
            total_inf_ms += inf_ms
            crop_alpha = np.asarray(crop_mask_img, dtype=np.float32) / 255.0

            crop_seed = seed_mask[y0:y1, x0:x1] > 0.2
            crop_fg = crop_alpha > 0.28
            comp = self._keep_intersecting_components(crop_fg, crop_seed)

            if np.any(comp):
                comp_img = Image.fromarray((comp.astype(np.uint8) * 255), mode="L")
                comp_gate = np.asarray(
                    comp_img.filter(ImageFilter.MaxFilter(size=7)).filter(ImageFilter.GaussianBlur(radius=2.5)),
                    dtype=np.float32,
                ) / 255.0
                obj_crop = crop_alpha * np.clip(comp_gate * 1.4, 0.0, 1.0)

                best_obj = np.zeros((orig_h, orig_w), dtype=np.float32)
                best_obj[y0:y1, x0:x1] = obj_crop
                found = True

                # If the detected object doesn't hit an interior crop border, we have the complete object!
                clipped = (
                    (x0 > 0 and bool(np.any(comp[:, :2])))
                    or (x1 < orig_w and bool(np.any(comp[:, -2:])))
                    or (y0 > 0 and bool(np.any(comp[:2, :])))
                    or (y1 < orig_h and bool(np.any(comp[-2:, :])))
                )
                if not clipped or frac >= 0.99:
                    break

        # Fallback to edge-aware color region segmentation if AI didn't detect a salient object
        if not found:
            scale = min(1.0, 288.0 / max(orig_w, orig_h))
            sw, sh = max(32, int(round(orig_w * scale))), max(32, int(round(orig_h * scale)))
            rgb_small = np.asarray(img_rgb.resize((sw, sh), Image.Resampling.BILINEAR), dtype=np.float32)
            sd_small = np.asarray(
                seed_img.resize((sw, sh), Image.Resampling.BILINEAR), dtype=np.float32
            ) / 255.0
            prop_s = self._edge_aware_propagate(rgb_small, sd_small, iterations=96, sigma_color=18.0)
            best_obj = np.asarray(
                Image.fromarray((np.clip(prop_s, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L").resize(
                    (orig_w, orig_h), Image.Resampling.BILINEAR
                ),
                dtype=np.float32,
            ) / 255.0
            found = bool(np.any(best_obj > 0.25))

        if found:
            best_obj = self._refine_alpha_edges(img_rgb, best_obj, radius=10, eps=1.5e-4, sharpen=0.35)

        mask_u8 = (np.clip(best_obj, 0.0, 1.0) * 255.0).round().astype(np.uint8)
        ys, xs = np.where(mask_u8 > 40)
        bbox = f"{int(xs.min())},{int(ys.min())},{int(xs.max())},{int(ys.max())}" if ys.size > 0 else "0,0,0,0"

        # Return RGBA PNG (white RGB + alpha mask) for instant GPU canvas compositing on frontend
        out_rgba = Image.new("RGBA", (orig_w, orig_h), (255, 255, 255, 0))
        out_rgba.putalpha(Image.fromarray(mask_u8, mode="L"))
        buf = io.BytesIO()
        out_rgba.save(buf, format="PNG", compress_level=1)
        total_ms = (time.perf_counter() - t0) * 1000.0

        meta = {
            "width": orig_w,
            "height": orig_h,
            "found": found,
            "bbox": bbox,
            "model": spec.id,
            "provider": provider,
            "inference_ms": round(total_inf_ms),
            "total_ms": round(total_ms),
        }
        return buf.getvalue(), meta
