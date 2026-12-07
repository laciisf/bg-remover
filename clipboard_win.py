"""
Native Windows 11 Clipboard & Clipboard History integration.
- Reads current clipboard images (preserving PNG alpha, bitmaps, and copied image files)
- Reads Windows 11 Clipboard History via WinRT (fast, in-process, no subprocess overhead)
- Writes transparent PNG + CF_DIB fallback back to the Windows clipboard
"""

from __future__ import annotations

import asyncio
import base64
import ctypes
import io
import os
import sys
import threading
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from PIL import Image, ImageGrab

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff", ".ico"}

_IS_WINDOWS = sys.platform == "win32"

# Small bounded LRU cache of full-resolution bytes for history items so clicking
# any thumbnail in "Recent Clipboard" loads instantaneously (0ms).
_CACHE_LOCK = threading.Lock()
_HISTORY_CACHE: OrderedDict[str, tuple[bytes, str]] = OrderedDict()
_MAX_CACHE_ITEMS = 32


def _cache_put(item_id: str, data: bytes, filename: str) -> None:
    with _CACHE_LOCK:
        _HISTORY_CACHE[item_id] = (data, filename)
        _HISTORY_CACHE.move_to_end(item_id)
        while len(_HISTORY_CACHE) > _MAX_CACHE_ITEMS:
            _HISTORY_CACHE.popitem(last=False)


def get_cached_history_image(item_id: str) -> Optional[tuple[bytes, str]]:
    with _CACHE_LOCK:
        val = _HISTORY_CACHE.get(item_id)
        if val is not None:
            _HISTORY_CACHE.move_to_end(item_id)
        return val


def _make_thumbnail_data_uri(img: Image.Image, max_dim: int = 360) -> str:
    thumb = img.copy()
    thumb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    if thumb.mode in ("RGBA", "LA", "PA"):
        thumb.save(buf, format="WEBP", quality=82)
        mime = "image/webp"
    else:
        thumb.convert("RGB").save(buf, format="JPEG", quality=82)
        mime = "image/jpeg"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _format_relative_time(dt: datetime) -> tuple[str, str]:
    now = datetime.now(timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    local_dt = dt.astimezone()
    clock_str = local_dt.strftime("%H:%M")

    delta = max(0, int((now - dt.astimezone(timezone.utc)).total_seconds()))
    if delta < 60:
        rel = "Just now"
    elif delta < 3600:
        rel = f"{delta // 60}m ago"
    elif delta < 86400:
        rel = f"{delta // 3600}h ago"
    else:
        rel = f"{delta // 86400}d ago"
    return clock_str, rel


# ---------------------------------------------------------------------------
# Win32 ctypes helpers (fast, zero extra deps)
# ---------------------------------------------------------------------------

if _IS_WINDOWS:
    _user32 = ctypes.windll.user32
    _kernel32 = ctypes.windll.kernel32

    _CF_DIB = 8
    _GMEM_MOVEABLE = 0x0002

    _user32.OpenClipboard.argtypes = [ctypes.c_void_p]
    _user32.OpenClipboard.restype = ctypes.c_bool
    _user32.CloseClipboard.argtypes = []
    _user32.CloseClipboard.restype = ctypes.c_bool
    _user32.EmptyClipboard.argtypes = []
    _user32.EmptyClipboard.restype = ctypes.c_bool
    _user32.IsClipboardFormatAvailable.argtypes = [ctypes.c_uint]
    _user32.IsClipboardFormatAvailable.restype = ctypes.c_bool
    _user32.GetClipboardData.argtypes = [ctypes.c_uint]
    _user32.GetClipboardData.restype = ctypes.c_void_p
    _user32.SetClipboardData.argtypes = [ctypes.c_uint, ctypes.c_void_p]
    _user32.SetClipboardData.restype = ctypes.c_void_p
    _user32.RegisterClipboardFormatW.argtypes = [ctypes.c_wchar_p]
    _user32.RegisterClipboardFormatW.restype = ctypes.c_uint

    _kernel32.GlobalAlloc.argtypes = [ctypes.c_uint, ctypes.c_size_t]
    _kernel32.GlobalAlloc.restype = ctypes.c_void_p
    _kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
    _kernel32.GlobalLock.restype = ctypes.c_void_p
    _kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
    _kernel32.GlobalUnlock.restype = ctypes.c_bool
    _kernel32.GlobalSize.argtypes = [ctypes.c_void_p]
    _kernel32.GlobalSize.restype = ctypes.c_size_t
    _kernel32.GlobalFree.argtypes = [ctypes.c_void_p]
    _kernel32.GlobalFree.restype = ctypes.c_void_p


def _open_clipboard_with_retry(attempts: int = 8, delay: float = 0.025) -> bool:
    for _ in range(attempts):
        if _user32.OpenClipboard(None):
            return True
        time.sleep(delay)
    return False


def _read_win32_png_clipboard() -> Optional[bytes]:
    if not _IS_WINDOWS:
        return None
    cf_png = _user32.RegisterClipboardFormatW("PNG")
    if not cf_png or not _user32.IsClipboardFormatAvailable(cf_png):
        return None
    if not _open_clipboard_with_retry():
        return None
    try:
        handle = _user32.GetClipboardData(cf_png)
        if not handle:
            return None
        size = _kernel32.GlobalSize(handle)
        if size <= 0:
            return None
        ptr = _kernel32.GlobalLock(handle)
        if not ptr:
            return None
        try:
            return ctypes.string_at(ptr, size)
        finally:
            _kernel32.GlobalUnlock(handle)
    finally:
        _user32.CloseClipboard()


def _set_clipboard_format_bytes(fmt: int, data: bytes) -> bool:
    h_mem = _kernel32.GlobalAlloc(_GMEM_MOVEABLE, len(data))
    if not h_mem:
        return False
    ptr = _kernel32.GlobalLock(h_mem)
    if not ptr:
        _kernel32.GlobalFree(h_mem)
        return False
    try:
        ctypes.memmove(ptr, data, len(data))
    finally:
        _kernel32.GlobalUnlock(h_mem)
    if not _user32.SetClipboardData(fmt, h_mem):
        _kernel32.GlobalFree(h_mem)
        return False
    return True


def copy_png_to_clipboard(png_bytes: bytes) -> bool:
    """
    Copy a transparent PNG to the Windows clipboard with both:
    - Registered 'PNG' format (keeps full alpha transparency in Figma, Discord, Photoshop, Office, etc.)
    - Standard CF_DIB format (compatibility fallback for apps like Paint)
    """
    if not _IS_WINDOWS:
        return False

    img = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
    bg.alpha_composite(img)
    bmp_buf = io.BytesIO()
    bg.convert("RGB").save(bmp_buf, format="BMP")
    dib_bytes = bmp_buf.getvalue()[14:]  # Strip 14-byte BITMAPFILEHEADER

    cf_png = _user32.RegisterClipboardFormatW("PNG")

    if not _open_clipboard_with_retry():
        return False
    try:
        _user32.EmptyClipboard()
        ok_png = _set_clipboard_format_bytes(cf_png, png_bytes) if cf_png else False
        ok_dib = _set_clipboard_format_bytes(_CF_DIB, dib_bytes)
        return ok_png or ok_dib
    finally:
        _user32.CloseClipboard()


def get_current_clipboard_image() -> Optional[tuple[bytes, str]]:
    """
    Grab the current image from the system clipboard.
    Supports raw PNG format, bitmaps/screenshots, and copied image files from Explorer.
    Returns (image_bytes, suggested_filename) or None.
    """
    # 1. Prefer raw PNG format on Windows so transparency is preserved
    if _IS_WINDOWS:
        raw_png = _read_win32_png_clipboard()
        if raw_png:
            try:
                Image.open(io.BytesIO(raw_png)).verify()
                return raw_png, "clipboard.png"
            except Exception:
                pass

    # 2. Fallback to PIL.ImageGrab (bitmaps + copied files)
    try:
        grabbed = ImageGrab.grabclipboard()
    except Exception:
        grabbed = None

    if isinstance(grabbed, Image.Image):
        buf = io.BytesIO()
        grabbed.save(buf, format="PNG", compress_level=1)
        return buf.getvalue(), "clipboard.png"

    if isinstance(grabbed, list):
        for item in grabbed:
            p = Path(item)
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                try:
                    return p.read_bytes(), p.name
                except OSError:
                    continue

    return None


# ---------------------------------------------------------------------------
# Windows 11 Clipboard History via WinRT
# ---------------------------------------------------------------------------

def _is_winrt_available() -> bool:
    if not _IS_WINDOWS:
        return False
    try:
        import winrt.windows.applicationmodel.datatransfer  # noqa: F401
        return True
    except ImportError:
        return False


async def _read_winrt_history_async(max_items: int = 24) -> dict[str, object]:
    from winrt.windows.applicationmodel.datatransfer import (
        Clipboard,
        ClipboardHistoryItemsResultStatus,
        StandardDataFormats,
    )
    from winrt.windows.storage.streams import DataReader

    enabled = bool(Clipboard.is_history_enabled())
    if not enabled:
        return {
            "supported": True,
            "enabled": False,
            "items": [],
            "message": "Windows Clipboard History is turned off.",
        }

    result = await Clipboard.get_history_items_async()
    if result.status == ClipboardHistoryItemsResultStatus.CLIPBOARD_HISTORY_DISABLED:
        return {
            "supported": True,
            "enabled": False,
            "items": [],
            "message": "Windows Clipboard History is turned off.",
        }
    if result.status == ClipboardHistoryItemsResultStatus.ACCESS_DENIED:
        return {
            "supported": True,
            "enabled": True,
            "access_denied": True,
            "items": [],
            "message": "Windows denied direct clipboard history access. Click 'Open Win + V' to pick from Windows Clipboard History.",
        }

    items_out: list[dict[str, object]] = []

    for hist_item in result.items:
        if len(items_out) >= max_items:
            break

        item_id = str(hist_item.id)
        content = hist_item.content
        raw_bytes: Optional[bytes] = None
        source = "bitmap"
        filename = "clipboard.png"

        try:
            if content.contains(StandardDataFormats.bitmap):
                stream_ref = await content.get_bitmap_async()
                stream = await stream_ref.open_read_async()
                size = int(stream.size)
                if size > 0:
                    reader = DataReader(stream)
                    await reader.load_async(size)
                    buf = bytearray(size)
                    reader.read_bytes(buf)
                    reader.close()
                    stream.close()
                    raw_bytes = bytes(buf)
                    source = "bitmap"
                    filename = f"clipboard-{len(items_out) + 1}.png"
            elif content.contains(StandardDataFormats.storage_items):
                storage_items = await content.get_storage_items_async()
                for st in storage_items:
                    path_str = getattr(st, "path", "")
                    if path_str:
                        p = Path(path_str)
                        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                            raw_bytes = p.read_bytes()
                            source = "file"
                            filename = p.name
                            break
        except Exception:
            continue

        if not raw_bytes:
            continue

        try:
            img = Image.open(io.BytesIO(raw_bytes))
            w, h = img.size
            thumb_uri = _make_thumbnail_data_uri(img)
        except Exception:
            continue

        _cache_put(item_id, raw_bytes, filename)

        ts = hist_item.timestamp
        if isinstance(ts, datetime):
            clock_str, rel_str = _format_relative_time(ts)
        else:
            clock_str, rel_str = "", "Recent"

        items_out.append(
            {
                "id": item_id,
                "width": w,
                "height": h,
                "source": source,
                "filename": filename,
                "clock": clock_str,
                "relative_time": rel_str,
                "thumb": thumb_uri,
            }
        )

    return {
        "supported": True,
        "enabled": True,
        "items": items_out,
    }


def get_clipboard_history(max_items: int = 24) -> dict[str, object]:
    """Return recent image items from Windows 11 Clipboard History."""
    if not _IS_WINDOWS:
        return {
            "supported": False,
            "enabled": False,
            "items": [],
            "message": "System clipboard history is only available on Windows 10/11.",
        }

    if not _is_winrt_available():
        return {
            "supported": False,
            "enabled": False,
            "items": [],
            "message": "WinRT clipboard packages are not installed.",
        }

    try:
        # Run in a dedicated event loop inside a worker thread if called from FastAPI's loop
        return asyncio.run(_read_winrt_history_async(max_items=max_items))
    except Exception as exc:
        return {
            "supported": True,
            "enabled": False,
            "items": [],
            "message": f"Could not read clipboard history: {exc}",
        }


def open_clipboard_settings() -> bool:
    """Open Windows 11 Clipboard settings so the user can toggle Clipboard History."""
    if not _IS_WINDOWS:
        return False
    try:
        os.startfile("ms-settings:clipboard")  # type: ignore[attr-defined]
        return True
    except Exception:
        return False


def trigger_win_v() -> bool:
    """Open the native Windows 11 Clipboard History overlay (Win + V)."""
    if not _IS_WINDOWS:
        return False
    try:
        vk_lwin = 0x5B
        vk_v = 0x56
        keyeventf_keyup = 0x0002
        _user32.keybd_event(vk_lwin, 0, 0, 0)
        _user32.keybd_event(vk_v, 0, 0, 0)
        time.sleep(0.03)
        _user32.keybd_event(vk_v, 0, keyeventf_keyup, 0)
        _user32.keybd_event(vk_lwin, 0, keyeventf_keyup, 0)
        return True
    except Exception:
        return False
