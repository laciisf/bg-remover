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
- **Fast & Accurate AI + Guided Edge Refinement** — Uses **RMBG 1.4** by default (~70–170 ms per image on GPU) with RGB-guided image filtering for crisp, halo-free boundaries, plus optional **IS-Net**, **BiRefNet Lite**, and **Silueta** models.
- **One-Click AI Object Selection (`S`)** — Click any object (e.g. a car or person) to automatically detect and outline its exact silhouette, then restore or erase it cleanly in one click.
- **Object-Aware AI Brush & Direct Brush (`E` / `R`)** — Brush over an unwanted or missing object and run **AI Re-analyze** (`Enter`) so the AI focuses on that region and restores/removes only the actual object without blurry bleed. Entering **Restore** or **Select** mode reveals a **faint original image underlay** with an adjustable **Opacity Slider** (`0%–100%`).
- **Draggable Resize Frame & Instant Export** — Drag any of the **4 corners or 4 edges** directly on the canvas to resize interactively (with live dimension pill), or use exact `Width × Height` inputs, scale presets (`25%`–`100%`), social presets (`512²`, `1080²`, `1080p`, `OG 1200`), **Auto-Trim**, and **PNG / WEBP / JPG** export.
- **WYSIWYG Background Styling** — Transparent, curated **Solid Colors** (with hex picker), and rotatable **Linear Gradients** with adjustable **Padding** — exported directly into downloads and clipboard copies.
- **Smooth Zoom, Pan & Before/After Slider** — Cursor-centered wheel zoom (`25%–800%`), drag panning (`View` mode, middle-click, or `Alt + drag`), interactive **Before / After** split slider (`C`) with scrub bar, and hold `Space` to peek original.
- **True Transparent Copy** — **Copy** (`Ctrl + C`) writes both transparent `PNG` and `CF_DIB` formats to the Windows clipboard, keeping full transparency when pasting into Figma, Discord, Photoshop, Canva, PowerPoint, or Slack.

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
| `Ctrl + C` | Copy exported PNG to clipboard |
| `Ctrl + S` | Download image (chosen size, background & format) |
| `Ctrl + O` | Browse for an image file |
| `H` | Open Windows 11 Recent Clipboard History |
| `S` | Toggle One-Click AI Object Selection |
| `E` / `R` | Toggle Erase / Restore brush tool |
| `C` | Toggle Before / After comparison slider |
| `[` / `]` | Decrease / increase brush size |
| `+` / `-` / `0` | Zoom in / zoom out / reset zoom & pan |
| `Enter` | Run **AI Re-analyze** on Smart AI brush markings |
| `Ctrl + Z` / `Ctrl + Y` | Undo / Redo mask edits |
| Hold `Space` | Peek original image |
| `Esc` | Cancel selection, close modal, or exit tool |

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

## Contributors

- [@laciisf](https://github.com/laciisf)
- [@PexoHUN](https://github.com/PexoHUN)

---

## License

[MIT](LICENSE)
