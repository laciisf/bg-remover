"""
SnapCut — Ultra-fast local AI Background Remover with Windows 11 Clipboard History.
Starts a local FastAPI server and opens a clean standalone desktop app window.
"""

from __future__ import annotations

import argparse
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

import clipboard_win
from remover import BackgroundRemover, DEFAULT_MODEL_ID, MODELS

BASE_DIR = Path(__file__).parent
STATIC_DIR = BASE_DIR / "static"

remover = BackgroundRemover()
_default_model = DEFAULT_MODEL_ID


@asynccontextmanager
async def lifespan(_app: FastAPI):
    remover.warmup_async(_default_model)
    yield


app = FastAPI(title="SnapCut Background Remover", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/status")
async def get_status() -> JSONResponse:
    st = remover.status
    models = [
        {
            "id": m.id,
            "name": m.name,
            "description": m.description,
            "size_mb": m.size_mb,
            "downloaded": (remover.models_dir / m.filename).exists(),
        }
        for m in MODELS.values()
    ]
    return JSONResponse(
        {
            **st,
            "default_model": _default_model,
            "models": models,
            "is_windows": sys.platform == "win32",
        }
    )


@app.post("/api/warmup")
async def warmup(model: str = Form(DEFAULT_MODEL_ID)) -> JSONResponse:
    if model not in MODELS:
        raise HTTPException(status_code=400, detail="Unknown model")
    remover.warmup_async(model)
    return JSONResponse({"ok": True, "model": model})


@app.post("/api/remove")
async def remove_bg(
    file: UploadFile = File(...),
    model: str = Form(DEFAULT_MODEL_ID),
    bg_color: Optional[str] = Form(None),
) -> Response:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty image")
    try:
        png_bytes, meta = await asyncio_to_thread(
            remover.remove_background, raw, model, bg_color
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Background removal failed: {exc}")

    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={
            "X-Inference-Ms": str(meta["inference_ms"]),
            "X-Total-Ms": str(meta["total_ms"]),
            "X-Provider": str(meta["provider"]),
            "X-Model": str(meta["model"]),
            "X-Model-Name": str(meta["model_name"]),
            "X-Width": str(meta["width"]),
            "X-Height": str(meta["height"]),
        },
    )


@app.post("/api/refine")
async def refine_bg(
    image: UploadFile = File(...),
    current_mask: UploadFile = File(...),
    strokes: UploadFile = File(...),
    model: str = Form(DEFAULT_MODEL_ID),
) -> Response:
    img_bytes = await image.read()
    mask_bytes = await current_mask.read()
    stroke_bytes = await strokes.read()
    if not img_bytes or not mask_bytes or not stroke_bytes:
        raise HTTPException(status_code=400, detail="Missing image, mask, or stroke data")
    try:
        png_bytes, meta = await asyncio_to_thread(
            remover.refine_background, img_bytes, mask_bytes, stroke_bytes, model
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Mask refinement failed: {exc}")

    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={
            "X-Inference-Ms": str(meta["inference_ms"]),
            "X-Total-Ms": str(meta["total_ms"]),
            "X-Provider": str(meta["provider"]),
            "X-Model": str(meta["model"]),
            "X-Model-Name": str(meta["model_name"]),
            "X-Width": str(meta["width"]),
            "X-Height": str(meta["height"]),
        },
    )


@app.post("/api/select-object")
async def select_object(
    image: UploadFile = File(...),
    x: float = Form(...),
    y: float = Form(...),
    model: str = Form(DEFAULT_MODEL_ID),
) -> Response:
    img_bytes = await image.read()
    if not img_bytes:
        raise HTTPException(status_code=400, detail="Empty image")
    try:
        png_bytes, meta = await asyncio_to_thread(
            remover.select_object_at_point, img_bytes, x, y, model
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Object selection failed: {exc}")

    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={
            "X-Inference-Ms": str(meta["inference_ms"]),
            "X-Total-Ms": str(meta["total_ms"]),
            "X-Provider": str(meta["provider"]),
            "X-Object-Found": "true" if meta["found"] else "false",
            "X-BBox": str(meta["bbox"]),
            "X-Width": str(meta["width"]),
            "X-Height": str(meta["height"]),
        },
    )


@app.post("/api/clipboard/paste")
async def clipboard_paste() -> Response:
    result = await asyncio_to_thread(clipboard_win.get_current_clipboard_image)
    if result is None:
        raise HTTPException(
            status_code=404,
            detail="No image found on the clipboard. Copy an image or screenshot first.",
        )
    img_bytes, filename = result
    return Response(
        content=img_bytes,
        media_type="application/octet-stream",
        headers={"X-Filename": filename},
    )


@app.get("/api/clipboard/history")
async def clipboard_history(limit: int = 24) -> JSONResponse:
    data = await asyncio_to_thread(clipboard_win.get_clipboard_history, limit)
    return JSONResponse(data)


@app.get("/api/clipboard/history/{item_id:path}")
async def clipboard_history_item(item_id: str) -> Response:
    cached = clipboard_win.get_cached_history_image(item_id)
    if cached is None:
        # Refresh once in case cache was cold
        await asyncio_to_thread(clipboard_win.get_clipboard_history, 30)
        cached = clipboard_win.get_cached_history_image(item_id)
    if cached is None:
        raise HTTPException(status_code=404, detail="Clipboard item not found or expired.")
    img_bytes, filename = cached
    return Response(
        content=img_bytes,
        media_type="application/octet-stream",
        headers={"X-Filename": filename},
    )


@app.post("/api/clipboard/copy")
async def clipboard_copy(file: UploadFile = File(...)) -> JSONResponse:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty image")
    ok = await asyncio_to_thread(clipboard_win.copy_png_to_clipboard, raw)
    if not ok:
        raise HTTPException(status_code=500, detail="Could not write image to clipboard.")
    return JSONResponse({"ok": True})


@app.post("/api/clipboard/open-settings")
async def clipboard_open_settings() -> JSONResponse:
    ok = clipboard_win.open_clipboard_settings()
    return JSONResponse({"ok": ok})


@app.post("/api/clipboard/win-v")
async def clipboard_win_v() -> JSONResponse:
    ok = await asyncio_to_thread(clipboard_win.trigger_win_v)
    return JSONResponse({"ok": ok})


async def asyncio_to_thread(func, *args, **kwargs):
    import asyncio
    return await asyncio.to_thread(func, *args, **kwargs)


def _find_free_port(preferred: int = 7842) -> int:
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return s.getsockname()[1]
            except OSError:
                continue
    return 7842


def _find_chromium_app_browser() -> Optional[str]:
    if sys.platform == "win32":
        candidates = [
            Path(os.environ.get("PROGRAMFILES(X86)", "")) / "Microsoft/Edge/Application/msedge.exe",
            Path(os.environ.get("PROGRAMFILES", "")) / "Microsoft/Edge/Application/msedge.exe",
            Path(os.environ.get("PROGRAMFILES", "")) / "Google/Chrome/Application/chrome.exe",
            Path(os.environ.get("PROGRAMFILES(X86)", "")) / "Google/Chrome/Application/chrome.exe",
            Path(os.environ.get("LOCALAPPDATA", "")) / "Google/Chrome/Application/chrome.exe",
            Path(os.environ.get("LOCALAPPDATA", "")) / "BraveSoftware/Brave-Browser/Application/brave.exe",
        ]
        for c in candidates:
            if c.is_file():
                return str(c)
        for name in ("msedge", "chrome", "brave"):
            found = shutil.which(name)
            if found:
                return found
    elif sys.platform == "darwin":
        for app_path in (
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
            "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
        ):
            if Path(app_path).is_file():
                return app_path
    else:
        for name in ("google-chrome", "chromium", "chromium-browser", "microsoft-edge", "brave-browser"):
            found = shutil.which(name)
            if found:
                return found
    return None


def _launch_ui_when_ready(url: str, use_browser_tab: bool = False) -> None:
    def _wait_and_open() -> None:
        for _ in range(60):
            try:
                with urllib.request.urlopen(f"{url}/api/status", timeout=0.5):
                    break
            except Exception:
                time.sleep(0.08)

        if not use_browser_tab:
            browser_exe = _find_chromium_app_browser()
            if browser_exe:
                try:
                    subprocess.Popen(
                        [
                            browser_exe,
                            f"--app={url}",
                            "--window-size=1100,760",
                        ],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    return
                except Exception:
                    pass
        webbrowser.open(url)

    threading.Thread(target=_wait_and_open, daemon=True).start()


def main() -> None:
    global _default_model
    parser = argparse.ArgumentParser(description="SnapCut — Fast AI Background Remover")
    parser.add_argument("--port", type=int, default=0, help="Port to bind (default: auto 7842)")
    parser.add_argument("--model", choices=list(MODELS.keys()), default=DEFAULT_MODEL_ID, help="Default AI model")
    parser.add_argument("--no-open", action="store_true", help="Do not automatically open the UI window")
    parser.add_argument("--browser", action="store_true", help="Open in default browser tab instead of app window")
    args = parser.parse_args()

    _default_model = args.model
    port = args.port if args.port > 0 else _find_free_port(7842)
    url = f"http://127.0.0.1:{port}"

    print(f"\n  SnapCut Background Remover running at {url}")
    print("  Press Ctrl+C to quit.\n")

    if not args.no_open:
        _launch_ui_when_ready(url, use_browser_tab=args.browser)

    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
