# SnapCut — Fast Local AI Background Remover

A minimal, ultra-fast desktop background remover powered by local ONNX AI models (GPU-accelerated on Windows AMD/NVIDIA/Intel via DirectML, CUDA, or Apple Silicon CoreML) with native **Windows 11 Clipboard History** support.

100% local & private — no cloud uploads, no API keys, no watermarks.

---

## Features

- **Instant & Simple UI** — Opens cleanly as a standalone desktop app window (zero browser tabs or clutter).
- **Multiple Input Methods**:
  - **`Ctrl + V`** anywhere to paste and remove background immediately.
  - **Paste from Clipboard** button — works with screenshots (`Win + Shift + S`), copied web images, and copied image files from File Explorer.
  - **View Recent Clipboard** button — reads **Windows 11 Clipboard History** directly and displays thumbnails of all your recently copied images so you can click one and remove its background in one click.
  - **Click to Browse** or **Drag & Drop** anywhere on the window.
- **Fast & Accurate AI** — Uses **RMBG 1.4** by default (~70–170 ms per image on GPU) with optional switches to **IS-Net**, **BiRefNet Lite** (extra hair/fine-edge precision), or **Silueta** (lightweight 43 MB model for fast CPU use). Models download automatically on first use.
- **True Transparent Copy** — **Copy PNG** (`Ctrl + C`) writes both transparent `PNG` and `CF_DIB` formats to the Windows clipboard, keeping full transparency when pasting into Figma, Discord, Photoshop, Canva, PowerPoint, or Slack.
- **Interactive Preview** — Before/After split slider, hold `Space` to peek at the original, and preview background swatches (checkerboard, dark, white, chroma green, custom color).

---

## Quick Start

### Requirements
- Python **3.10+** (tested on Python 3.11)
- Windows 10/11 (recommended for DirectML GPU acceleration & Recent Clipboard History), macOS, or Linux

### 1. Clone the repository

```bash
git clone https://github.com/laciisf/bg-remover.git
cd bg-remover
```

### 2. Run it

**Windows (1-click):**
Double-click **`start.bat`** (or run `.\start.bat` in terminal).
It automatically creates a `.venv`, installs dependencies, and opens the app window.

**macOS / Linux:**
```bash
chmod +x start.sh
./start.sh
```

**Or run manually:**
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
python app.py
```

> **Note:** On the very first launch, SnapCut automatically downloads the default `RMBG 1.4` ONNX model (~176 MB) into `./models/`. Every launch after that is instant.

---

## Keyboard Shortcuts

| Shortcut | Action |
| --- | --- |
| `Ctrl + V` | Paste image from clipboard & remove background |
| `Ctrl + C` | Copy transparent PNG to clipboard |
| `Ctrl + S` | Download transparent PNG |
| `Ctrl + O` | Browse for an image file |
| `H` | Open Windows 11 Recent Clipboard History |
| Hold `Space` | Peek original image |
| `Esc` | Close modal |

---

## CLI Options

```bash
python app.py --help
```

- `--port 7842` — Bind to a specific localhost port (auto-picks a free port by default)
- `--model rmbg-1.4|isnet-general|birefnet-lite|silueta` — Choose the default model at startup
- `--browser` — Open in your default browser tab instead of a standalone app window
- `--no-open` — Start the local server without automatically opening a window

---

## Windows 11 Recent Clipboard Setup

To use **View Recent Clipboard**, make sure Windows Clipboard History is enabled:
- Press **`Win + V`** and click **Turn on**, or go to **Settings → System → Clipboard → Clipboard history**.
- If it is turned off, SnapCut provides a one-click button inside the Recent Clipboard dialog to open Windows Clipboard Settings directly.

---

## License

[MIT](LICENSE)
