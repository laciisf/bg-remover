const $ = (id) => document.getElementById(id);

// Offscreen native-resolution canvases
const origCanvas = document.createElement("canvas");
const origCtx = origCanvas.getContext("2d");

const maskCanvas = document.createElement("canvas");
const maskCtx = maskCanvas.getContext("2d", { willReadFrequently: true });

const strokeCanvas = document.createElement("canvas");
const strokeCtx = strokeCanvas.getContext("2d");

const cutoutCanvas = document.createElement("canvas");
const cutoutCtx = cutoutCanvas.getContext("2d");

const displayCanvas = $("displayCanvas");
const displayCtx = displayCanvas.getContext("2d");
const origPreviewCanvas = $("origPreviewCanvas");
const origPreviewCtx = origPreviewCanvas.getContext("2d");

const MAX_UNDO = 20;

const state = {
  sourceBlob: null,
  sourceFilename: "image.png",
  imgW: 0,
  imgH: 0,
  hasCutout: false,
  isProcessing: false,
  isWindows: true,
  dragCounter: 0,
  toastTimer: null,

  // Compare
  comparing: false,
  compareRatio: 0.5,
  peekingOriginal: false,

  // Brush & Smart AI Refine
  brushMode: "smart",   // "smart" | "direct"
  tool: "none",         // "none" | "erase" | "restore"
  brushSize: 32,        // in native image pixels scaled cleanly
  brushSoftness: 0.25,
  isPainting: false,
  lastPt: null,
  hasSmartStrokes: false,

  // Undo/Redo stack of mask ImageData snapshots
  initialMaskData: null,
  undoStack: [],
  redoStack: [],
};

// ---------------------------------------------------------------------------
// Toast & Status
// ---------------------------------------------------------------------------
function showToast(msg, type = "") {
  const el = $("toast");
  el.textContent = msg;
  el.className = "toast visible" + (type ? " " + type : "");
  clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => el.classList.remove("visible"), 2400);
}

let statusTimer = null;
async function pollStatus() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    state.isWindows = !!data.is_windows;
    if (!state.isWindows) $("btnWinV").style.display = "none";

    const dot = $("statusDot");
    const txt = $("statusText");
    const dlBar = $("downloadBar");

    if (data.state === "ready") {
      dot.className = "status-dot ready";
      const prov = (data.provider || "").includes("Dml")
        ? "GPU · DirectML"
        : (data.provider || "").includes("CUDA")
        ? "GPU · CUDA"
        : (data.provider || "").includes("CoreML")
        ? "GPU · CoreML"
        : "CPU";
      txt.textContent = `Ready · ${prov}`;
      dlBar.classList.remove("visible");
      return;
    } else if (data.state === "downloading") {
      dot.className = "status-dot pulse";
      txt.textContent = `Downloading ${Math.round(data.progress || 0)}%`;
      dlBar.classList.add("visible");
      $("downloadMsg").textContent = data.message || "Downloading model...";
      $("downloadPct").textContent = `${Math.round(data.progress || 0)}%`;
      $("downloadFill").style.width = `${data.progress || 0}%`;
    } else if (data.state === "loading") {
      dot.className = "status-dot pulse";
      txt.textContent = "Loading model...";
      dlBar.classList.add("visible");
      $("downloadMsg").textContent = data.message || "Loading model into memory...";
      $("downloadPct").textContent = "100%";
      $("downloadFill").style.width = "100%";
    } else if (data.state === "error") {
      dot.className = "status-dot error";
      txt.textContent = "Model error";
      dlBar.classList.remove("visible");
      return;
    } else {
      dot.className = "status-dot pulse";
      txt.textContent = "Initializing...";
    }
  } catch {
    // Booting
  }
  statusTimer = setTimeout(pollStatus, 500);
}

// ---------------------------------------------------------------------------
// Image & Mask Canvas Helpers
// ---------------------------------------------------------------------------
function loadBlobAsImage(blob) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(blob);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      resolve(img);
    };
    img.onerror = (err) => {
      URL.revokeObjectURL(url);
      reject(err);
    };
    img.src = url;
  });
}

function canvasToBlob(canvas, type = "image/png", quality = 0.94) {
  return new Promise((resolve) => canvas.toBlob(resolve, type, quality));
}

function initCanvasesForSize(w, h) {
  state.imgW = w;
  state.imgH = h;
  for (const c of [origCanvas, maskCanvas, strokeCanvas, cutoutCanvas, displayCanvas, origPreviewCanvas]) {
    c.width = w;
    c.height = h;
  }
}

function loadCutoutIntoMask(cutoutImg) {
  // Store cutout's alpha channel inside maskCanvas (as opaque white * alpha)
  maskCtx.clearRect(0, 0, state.imgW, state.imgH);
  maskCtx.globalCompositeOperation = "source-over";
  maskCtx.drawImage(cutoutImg, 0, 0, state.imgW, state.imgH);
  // Keep only alpha (turn RGB to pure white so mask operations are crystal clean)
  maskCtx.globalCompositeOperation = "source-in";
  maskCtx.fillStyle = "#ffffff";
  maskCtx.fillRect(0, 0, state.imgW, state.imgH);
  maskCtx.globalCompositeOperation = "source-over";
}

function rebuildCutout() {
  cutoutCtx.clearRect(0, 0, state.imgW, state.imgH);
  cutoutCtx.globalCompositeOperation = "source-over";
  cutoutCtx.drawImage(origCanvas, 0, 0);
  cutoutCtx.globalCompositeOperation = "destination-in";
  cutoutCtx.drawImage(maskCanvas, 0, 0);
  cutoutCtx.globalCompositeOperation = "source-over";
}

function renderDisplay() {
  if (!state.imgW || !state.imgH) return;
  rebuildCutout();

  displayCanvas.width = state.imgW;
  displayCanvas.height = state.imgH;
  displayCtx.clearRect(0, 0, state.imgW, state.imgH);
  displayCtx.drawImage(cutoutCanvas, 0, 0);

  // Draw pending Smart AI selection strokes overlay
  if (state.hasSmartStrokes) {
    displayCtx.save();
    displayCtx.globalAlpha = 0.58;
    displayCtx.drawImage(strokeCanvas, 0, 0);
    displayCtx.restore();
  }

  origPreviewCanvas.width = state.imgW;
  origPreviewCanvas.height = state.imgH;
  origPreviewCtx.clearRect(0, 0, state.imgW, state.imgH);
  origPreviewCtx.drawImage(origCanvas, 0, 0);

  updateCompareVisual();
}

// ---------------------------------------------------------------------------
// Undo / Redo for Mask Edits
// ---------------------------------------------------------------------------
function captureMaskSnapshot() {
  return maskCtx.getImageData(0, 0, state.imgW, state.imgH);
}

function pushUndoSnapshot() {
  if (!state.hasCutout) return;
  state.undoStack.push(captureMaskSnapshot());
  if (state.undoStack.length > MAX_UNDO) state.undoStack.shift();
  state.redoStack = [];
  updateMaskButtons();
}

function undoMask() {
  if (state.undoStack.length === 0) return;
  state.redoStack.push(captureMaskSnapshot());
  const prev = state.undoStack.pop();
  maskCtx.putImageData(prev, 0, 0);
  renderDisplay();
  updateMaskButtons();
}

function redoMask() {
  if (state.redoStack.length === 0) return;
  state.undoStack.push(captureMaskSnapshot());
  const nxt = state.redoStack.pop();
  maskCtx.putImageData(nxt, 0, 0);
  renderDisplay();
  updateMaskButtons();
}

function resetMaskToInitial() {
  if (!state.initialMaskData) return;
  pushUndoSnapshot();
  maskCtx.putImageData(state.initialMaskData, 0, 0);
  clearSmartStrokes();
  renderDisplay();
  showToast("Reset to original AI cutout");
}

function clearSmartStrokes() {
  strokeCtx.clearRect(0, 0, state.imgW, state.imgH);
  state.hasSmartStrokes = false;
  updateMaskButtons();
  renderDisplay();
}

function updateMaskButtons() {
  $("btnUndo").disabled = state.undoStack.length === 0 || state.isProcessing;
  $("btnRedo").disabled = state.redoStack.length === 0 || state.isProcessing;
  $("btnResetMask").disabled = !state.initialMaskData || state.isProcessing;
  $("btnSmartRefine").disabled = !state.hasSmartStrokes || state.isProcessing;
  $("btnClearStrokes").disabled = !state.hasSmartStrokes || state.isProcessing;
}

// ---------------------------------------------------------------------------
// Core Background Removal & Smart AI Refine
// ---------------------------------------------------------------------------
async function processImageBlob(blob, filename = "image.png") {
  if (!blob) return;
  state.sourceBlob = blob;
  state.sourceFilename = filename;
  state.hasCutout = false;
  state.undoStack = [];
  state.redoStack = [];
  state.initialMaskData = null;

  const img = await loadBlobAsImage(blob);
  initCanvasesForSize(img.naturalWidth || img.width, img.naturalHeight || img.height);
  origCtx.clearRect(0, 0, state.imgW, state.imgH);
  origCtx.drawImage(img, 0, 0);

  // Fill mask fully opaque initially while processing
  maskCtx.fillStyle = "#ffffff";
  maskCtx.fillRect(0, 0, state.imgW, state.imgH);
  strokeCtx.clearRect(0, 0, state.imgW, state.imgH);
  state.hasSmartStrokes = false;

  $("emptyState").style.display = "none";
  $("workspace").classList.add("visible");
  renderDisplay();

  await runRemoval();
}

async function runRemoval() {
  if (!state.sourceBlob || state.isProcessing) return;
  state.isProcessing = true;
  $("processingOverlay").classList.add("visible");
  $("processingText").textContent = "Removing background...";
  $("btnCopy").disabled = true;
  $("btnDownload").disabled = true;
  updateMaskButtons();

  const model = $("modelSelect").value;
  const form = new FormData();
  form.append("file", state.sourceBlob, state.sourceFilename);
  form.append("model", model);

  clearTimeout(statusTimer);
  pollStatus();

  try {
    const res = await fetch("/api/remove", { method: "POST", body: form });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: "Processing failed" }));
      throw new Error(err.detail || "Processing failed");
    }

    const totalMs = res.headers.get("X-Total-Ms");
    const infMs = res.headers.get("X-Inference-Ms");
    const width = res.headers.get("X-Width");
    const height = res.headers.get("X-Height");
    const outBlob = await res.blob();
    const outImg = await loadBlobAsImage(outBlob);

    // Sync canvas sizes in case EXIF orientation rotated the image on the backend
    if (outImg.naturalWidth !== state.imgW || outImg.naturalHeight !== state.imgH) {
      const origResized = await loadBlobAsImage(state.sourceBlob);
      initCanvasesForSize(outImg.naturalWidth, outImg.naturalHeight);
      origCtx.drawImage(origResized, 0, 0, state.imgW, state.imgH);
    }

    loadCutoutIntoMask(outImg);
    state.hasCutout = true;
    state.initialMaskData = captureMaskSnapshot();
    state.undoStack = [];
    state.redoStack = [];
    state.hasSmartStrokes = false;
    strokeCtx.clearRect(0, 0, state.imgW, state.imgH);

    renderDisplay();

    const badge = $("metaBadge");
    if (totalMs) {
      $("metaSpeed").textContent = `${totalMs} ms` + (infMs ? ` (AI ${infMs} ms)` : "");
      $("metaDims").textContent = width && height ? `· ${width}×${height}` : "";
      badge.style.display = "flex";
    }
  } catch (err) {
    showToast(err.message || "Background removal failed", "error");
  } finally {
    state.isProcessing = false;
    $("processingOverlay").classList.remove("visible");
    $("btnCopy").disabled = !state.hasCutout;
    $("btnDownload").disabled = !state.hasCutout;
    updateMaskButtons();
    clearTimeout(statusTimer);
    pollStatus();
  }
}

async function runSmartRefine() {
  if (!state.sourceBlob || !state.hasCutout || !state.hasSmartStrokes || state.isProcessing) return;
  state.isProcessing = true;
  $("processingOverlay").classList.add("visible");
  $("processingText").textContent = "Re-analyzing with AI...";
  $("btnCopy").disabled = true;
  $("btnDownload").disabled = true;
  updateMaskButtons();

  try {
    pushUndoSnapshot();
    const [maskBlob, strokeBlob] = await Promise.all([
      canvasToBlob(maskCanvas, "image/png"),
      canvasToBlob(strokeCanvas, "image/png"),
    ]);

    const form = new FormData();
    form.append("image", state.sourceBlob, state.sourceFilename);
    form.append("current_mask", maskBlob, "mask.png");
    form.append("strokes", strokeBlob, "strokes.png");
    form.append("model", $("modelSelect").value);

    const res = await fetch("/api/refine", { method: "POST", body: form });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: "Refinement failed" }));
      throw new Error(err.detail || "Refinement failed");
    }

    const totalMs = res.headers.get("X-Total-Ms");
    const infMs = res.headers.get("X-Inference-Ms");
    const outBlob = await res.blob();
    const outImg = await loadBlobAsImage(outBlob);

    loadCutoutIntoMask(outImg);
    strokeCtx.clearRect(0, 0, state.imgW, state.imgH);
    state.hasSmartStrokes = false;
    renderDisplay();

    if (totalMs) {
      $("metaSpeed").textContent = `Refined ${totalMs} ms` + (infMs ? ` (AI ${infMs} ms)` : "");
      showToast(`AI re-analyzed cutout in ${totalMs} ms`, "success");
    }
  } catch (err) {
    // Restore undo state on error
    if (state.undoStack.length) {
      const prev = state.undoStack.pop();
      maskCtx.putImageData(prev, 0, 0);
      renderDisplay();
    }
    showToast(err.message || "AI refinement failed", "error");
  } finally {
    state.isProcessing = false;
    $("processingOverlay").classList.remove("visible");
    $("btnCopy").disabled = !state.hasCutout;
    $("btnDownload").disabled = !state.hasCutout;
    updateMaskButtons();
  }
}

// ---------------------------------------------------------------------------
// Interactive Brush Painting (Smart AI Selection + Direct Alpha Painting)
// ---------------------------------------------------------------------------
function setBrushMode(mode) {
  state.brushMode = mode;
  $("modeSmart").classList.toggle("active", mode === "smart");
  $("modeDirect").classList.toggle("active", mode === "direct");
  $("softnessRow").style.display = mode === "direct" ? "flex" : "none";
  $("smartRefineRow").style.display = mode === "smart" ? "flex" : "none";
  updateBrushHint();
}

function setTool(tool) {
  state.tool = tool;
  $("toolNone").className = "btn btn-xs" + (tool === "none" ? " active-toggle" : "");
  $("toolErase").className = "btn btn-xs" + (tool === "erase" ? " active-erase" : "");
  $("toolRestore").className = "btn btn-xs" + (tool === "restore" ? " active-restore" : "");

  if (tool !== "none" && state.comparing) {
    state.comparing = false;
    $("btnCompare").classList.remove("active-toggle");
    updateCompareVisual();
  }

  $("canvasWrap").classList.toggle("brush-active", tool !== "none");
  if (tool === "none") $("brushCursor").style.display = "none";
  updateBrushHint();
}

function updateBrushHint() {
  const hint = $("brushHint");
  if (state.tool === "none") {
    hint.classList.remove("visible");
    return;
  }
  if (state.brushMode === "smart") {
    hint.textContent =
      state.tool === "erase"
        ? "Mark unwanted areas in red, then click AI Re-analyze (Enter)"
        : "Mark areas to keep in green, then click AI Re-analyze (Enter)";
  } else {
    hint.textContent =
      state.tool === "erase"
        ? "Direct Erase · Paint to remove pixels · [ ] brush size"
        : "Direct Restore · Paint to bring back original pixels · [ ] brush size";
  }
  hint.classList.add("visible");
}

function getCanvasPoint(e) {
  const rect = displayCanvas.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return null;
  const x = ((e.clientX - rect.left) / rect.width) * displayCanvas.width;
  const y = ((e.clientY - rect.top) / rect.height) * displayCanvas.height;
  return { x, y, scaleX: rect.width / displayCanvas.width };
}

function getEffectiveNativeRadius() {
  const rect = displayCanvas.getBoundingClientRect();
  if (rect.width <= 0) return state.brushSize * 0.5;
  // Interpret brushSize as screen pixels so cursor size feels consistent across all image resolutions
  const ratio = displayCanvas.width / rect.width;
  return Math.max(1.5, (state.brushSize * 0.5) * ratio);
}

function drawBrushDab(ctx, x, y, radius, softness, color, compositeOp) {
  ctx.save();
  ctx.globalCompositeOperation = compositeOp;
  if (softness <= 0.02) {
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, Math.PI * 2);
    ctx.fill();
  } else {
    const inner = radius * (1 - softness * 0.85);
    const grad = ctx.createRadialGradient(x, y, inner, x, y, radius);
    grad.addColorStop(0, color);
    grad.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

function paintSegment(fromPt, toPt) {
  const radius = getEffectiveNativeRadius();
  const dx = toPt.x - fromPt.x;
  const dy = toPt.y - fromPt.y;
  const dist = Math.hypot(dx, dy);
  const step = Math.max(1, radius * 0.25);
  const steps = Math.max(1, Math.ceil(dist / step));

  if (state.brushMode === "smart") {
    const color = state.tool === "erase" ? "rgba(239, 68, 68, 1)" : "rgba(34, 197, 94, 1)";
    strokeCtx.save();
    strokeCtx.lineCap = "round";
    strokeCtx.lineJoin = "round";
    strokeCtx.strokeStyle = color;
    strokeCtx.lineWidth = radius * 2;
    strokeCtx.beginPath();
    strokeCtx.moveTo(fromPt.x, fromPt.y);
    strokeCtx.lineTo(toPt.x, toPt.y);
    strokeCtx.stroke();
    strokeCtx.restore();
    state.hasSmartStrokes = true;
    updateMaskButtons();
  } else {
    const op = state.tool === "erase" ? "destination-out" : "source-over";
    for (let i = 0; i <= steps; i++) {
      const t = i / steps;
      const px = fromPt.x + dx * t;
      const py = fromPt.y + dy * t;
      drawBrushDab(maskCtx, px, py, radius, state.brushSoftness, "rgba(255,255,255,1)", op);
    }
  }
  renderDisplay();
}

function updateBrushCursorPos(e) {
  const cur = $("brushCursor");
  if (state.tool === "none" || !state.hasCutout) {
    cur.style.display = "none";
    return;
  }
  cur.style.display = "block";
  cur.className = "brush-cursor " + state.tool;
  cur.style.width = `${state.brushSize}px`;
  cur.style.height = `${state.brushSize}px`;
  cur.style.left = `${e.clientX}px`;
  cur.style.top = `${e.clientY}px`;
}

$("canvasWrap").addEventListener("pointerenter", updateBrushCursorPos);
$("canvasWrap").addEventListener("pointerleave", () => {
  $("brushCursor").style.display = "none";
});

$("canvasWrap").addEventListener("pointerdown", (e) => {
  if (state.comparing) {
    draggingCompare = true;
    setCompareFromEvent(e);
    return;
  }
  if (state.tool === "none" || !state.hasCutout || state.isProcessing) return;
  if (e.button !== 0) return;

  e.preventDefault();
  $("canvasWrap").setPointerCapture(e.pointerId);
  const pt = getCanvasPoint(e);
  if (!pt) return;

  if (state.brushMode === "direct") {
    pushUndoSnapshot();
  }
  state.isPainting = true;
  state.lastPt = pt;
  paintSegment(pt, pt);
});

window.addEventListener("pointermove", (e) => {
  if (draggingCompare) {
    setCompareFromEvent(e);
    return;
  }
  if (state.tool !== "none" && $("canvasWrap").matches(":hover")) {
    updateBrushCursorPos(e);
  }
  if (!state.isPainting) return;
  const pt = getCanvasPoint(e);
  if (!pt || !state.lastPt) return;
  paintSegment(state.lastPt, pt);
  state.lastPt = pt;
});

window.addEventListener("pointerup", () => {
  draggingCompare = false;
  state.isPainting = false;
  state.lastPt = null;
});

// ---------------------------------------------------------------------------
// Input Methods: Browse, Paste, Drag & Drop, Recent Clipboard
// ---------------------------------------------------------------------------
function openFileDialog() {
  $("fileInput").value = "";
  $("fileInput").click();
}

$("fileInput").addEventListener("change", (e) => {
  const file = e.target.files && e.target.files[0];
  if (file) processImageBlob(file, file.name);
});

async function pasteFromClipboard() {
  try {
    const res = await fetch("/api/clipboard/paste", { method: "POST" });
    if (res.ok) {
      const filename = res.headers.get("X-Filename") || "clipboard.png";
      const blob = await res.blob();
      await processImageBlob(blob, filename);
      return;
    }
  } catch {
    // Fallback
  }

  if (navigator.clipboard && navigator.clipboard.read) {
    try {
      const items = await navigator.clipboard.read();
      for (const item of items) {
        const imgType = item.types.find((t) => t.startsWith("image/"));
        if (imgType) {
          const blob = await item.getType(imgType);
          await processImageBlob(blob, "clipboard.png");
          return;
        }
      }
    } catch {
      // Denied
    }
  }
  showToast("No image on clipboard — copy an image first", "error");
}

window.addEventListener("paste", async (e) => {
  if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA")) return;
  const items = e.clipboardData && e.clipboardData.items;
  if (items) {
    for (const item of items) {
      if (item.type && item.type.startsWith("image/")) {
        e.preventDefault();
        const file = item.getAsFile();
        if (file) {
          closeHistoryModal();
          await processImageBlob(file, file.name || "pasted.png");
          return;
        }
      }
    }
  }
  e.preventDefault();
  closeHistoryModal();
  await pasteFromClipboard();
});

window.addEventListener("dragenter", (e) => {
  e.preventDefault();
  state.dragCounter++;
  $("dragOverlay").classList.add("visible");
});
window.addEventListener("dragleave", (e) => {
  e.preventDefault();
  state.dragCounter = Math.max(0, state.dragCounter - 1);
  if (state.dragCounter === 0) $("dragOverlay").classList.remove("visible");
});
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => {
  e.preventDefault();
  state.dragCounter = 0;
  $("dragOverlay").classList.remove("visible");
  const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
  if (file && file.type.startsWith("image/")) {
    closeHistoryModal();
    processImageBlob(file, file.name);
  } else if (file) {
    showToast("Please drop an image file (PNG, JPG, WebP, etc.)", "error");
  }
});

// ---------------------------------------------------------------------------
// Windows 11 Recent Clipboard Modal
// ---------------------------------------------------------------------------
async function openHistoryModal() {
  $("historyModal").classList.add("visible");
  await loadClipboardHistory();
}

function closeHistoryModal() {
  $("historyModal").classList.remove("visible");
}

async function loadClipboardHistory() {
  const body = $("historyBody");
  const countEl = $("historyCount");
  countEl.style.display = "none";
  body.innerHTML = `
    <div class="history-empty">
      <div class="spinner"></div>
      <p>Loading Windows 11 clipboard history...</p>
    </div>`;

  try {
    const res = await fetch("/api/clipboard/history");
    const data = await res.json();

    if (!data.supported) {
      body.innerHTML = `
        <div class="history-empty">
          <h3>System clipboard history unavailable</h3>
          <p>${data.message || "Recent clipboard history requires Windows 10/11."}</p>
        </div>`;
      return;
    }

    if (!data.enabled) {
      body.innerHTML = `
        <div class="history-empty">
          <h3>Windows Clipboard History is turned off</h3>
          <p>Turn on Clipboard History in Windows Settings (or press <kbd>Win</kbd> + <kbd>V</kbd>) so SnapCut can show your recent copied images.</p>
          <div style="display:flex;gap:10px;margin-top:6px">
            <button class="btn btn-primary btn-sm" id="btnOpenWinSettings" type="button">Open Clipboard Settings</button>
            <button class="btn btn-sm" id="btnRetryHistory" type="button">Check Again</button>
          </div>
        </div>`;
      $("btnOpenWinSettings").onclick = async () => {
        await fetch("/api/clipboard/open-settings", { method: "POST" });
      };
      $("btnRetryHistory").onclick = loadClipboardHistory;
      return;
    }

    if (data.access_denied) {
      body.innerHTML = `
        <div class="history-empty">
          <h3>Windows Clipboard History</h3>
          <p>${data.message}</p>
          <button class="btn btn-primary btn-sm" id="btnOpenWinVInline" type="button">Open Win + V</button>
        </div>`;
      $("btnOpenWinVInline").onclick = async () => {
        closeHistoryModal();
        await fetch("/api/clipboard/win-v", { method: "POST" });
      };
      return;
    }

    const items = data.items || [];
    countEl.textContent = `${items.length} image${items.length === 1 ? "" : "s"}`;
    countEl.style.display = "inline-flex";

    if (items.length === 0) {
      body.innerHTML = `
        <div class="history-empty">
          <h3>No recent images in clipboard</h3>
          <p>Copy any image or take a screenshot with <kbd>Win</kbd> + <kbd>Shift</kbd> + <kbd>S</kbd>, then hit Refresh.</p>
        </div>`;
      return;
    }

    const grid = document.createElement("div");
    grid.className = "history-grid";
    for (const item of items) {
      const card = document.createElement("div");
      card.className = "history-card";
      card.innerHTML = `
        <div class="history-thumb-wrap">
          <img src="${item.thumb}" alt="Clipboard image" loading="lazy" />
          <div class="history-hover-badge"><span>Remove BG</span></div>
        </div>
        <div class="history-meta">
          <span>${item.width}×${item.height}</span>
          <span>${item.relative_time || item.clock || ""}</span>
        </div>`;
      card.addEventListener("click", () => selectHistoryItem(item));
      grid.appendChild(card);
    }
    body.innerHTML = "";
    body.appendChild(grid);
  } catch {
    body.innerHTML = `
      <div class="history-empty">
        <h3>Could not load clipboard history</h3>
        <p>Make sure the local server is running and try again.</p>
      </div>`;
  }
}

async function selectHistoryItem(item) {
  closeHistoryModal();
  try {
    const res = await fetch(`/api/clipboard/history/${encodeURIComponent(item.id)}`);
    if (!res.ok) throw new Error("Item no longer available");
    const filename = res.headers.get("X-Filename") || item.filename || "clipboard.png";
    const blob = await res.blob();
    await processImageBlob(blob, filename);
  } catch (err) {
    showToast(err.message || "Failed to load clipboard item", "error");
  }
}

// ---------------------------------------------------------------------------
// Export: Copy & Download
// ---------------------------------------------------------------------------
async function renderExportBlob() {
  rebuildCutout();
  return await canvasToBlob(cutoutCanvas, "image/png");
}

async function copyResultToClipboard() {
  if (!state.hasCutout) return;
  const blob = await renderExportBlob();

  if (state.isWindows) {
    try {
      const form = new FormData();
      form.append("file", blob, "cutout.png");
      const res = await fetch("/api/clipboard/copy", { method: "POST", body: form });
      if (res.ok) {
        showToast("Copied PNG to clipboard!", "success");
        return;
      }
    } catch {
      // Fallback
    }
  }

  try {
    await navigator.clipboard.write([new ClipboardItem({ "image/png": blob })]);
    showToast("Copied to clipboard!", "success");
  } catch {
    showToast("Could not copy to clipboard", "error");
  }
}

async function downloadResult() {
  if (!state.hasCutout) return;
  const blob = await renderExportBlob();
  const base = (state.sourceFilename || "image").replace(/\.[^.]+$/, "");
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `${base}-nobg.png`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  showToast(`Saved ${base}-nobg.png`, "success");
}

// ---------------------------------------------------------------------------
// Compare Slider & Peek Original
// ---------------------------------------------------------------------------
function updateCompareVisual() {
  const overlay = $("origOverlay");
  const line = $("compareLine");
  const stage = $("stage");

  if (state.peekingOriginal) {
    overlay.style.clipPath = "inset(0 0% 0 0)";
    stage.classList.remove("comparing");
    return;
  }

  if (state.comparing) {
    stage.classList.add("comparing");
    const pct = Math.max(0, Math.min(100, state.compareRatio * 100));
    overlay.style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
    line.style.left = `${pct}%`;
  } else {
    stage.classList.remove("comparing");
    overlay.style.clipPath = "inset(0 100% 0 0)";
  }
}

let draggingCompare = false;
function setCompareFromEvent(e) {
  const rect = $("canvasWrap").getBoundingClientRect();
  if (rect.width <= 0) return;
  const clientX = e.touches ? e.touches[0].clientX : e.clientX;
  state.compareRatio = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
  updateCompareVisual();
}

// ---------------------------------------------------------------------------
// Event Wiring & Keyboard Shortcuts
// ---------------------------------------------------------------------------
$("dropzone").addEventListener("click", openFileDialog);
$("dropzone").addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    openFileDialog();
  }
});

$("btnBrowseEmpty").addEventListener("click", openFileDialog);
$("btnBrowseDock").addEventListener("click", openFileDialog);
$("btnPasteEmpty").addEventListener("click", pasteFromClipboard);
$("btnPasteDock").addEventListener("click", pasteFromClipboard);
$("btnHistoryEmpty").addEventListener("click", openHistoryModal);
$("btnHistoryDock").addEventListener("click", openHistoryModal);
$("btnWinV").addEventListener("click", async () => {
  closeHistoryModal();
  await fetch("/api/clipboard/win-v", { method: "POST" });
});
$("btnRefreshHistory").addEventListener("click", loadClipboardHistory);
$("btnCloseHistory").addEventListener("click", closeHistoryModal);
$("historyModal").addEventListener("click", (e) => {
  if (e.target === $("historyModal")) closeHistoryModal();
});

$("btnCopy").addEventListener("click", copyResultToClipboard);
$("btnDownload").addEventListener("click", downloadResult);

$("btnCompare").addEventListener("click", () => {
  if (!state.comparing && state.tool !== "none") setTool("none");
  state.comparing = !state.comparing;
  $("btnCompare").classList.toggle("active-toggle", state.comparing);
  updateCompareVisual();
});

$("modeSmart").addEventListener("click", () => setBrushMode("smart"));
$("modeDirect").addEventListener("click", () => setBrushMode("direct"));
$("toolNone").addEventListener("click", () => setTool("none"));
$("toolErase").addEventListener("click", () => setTool("erase"));
$("toolRestore").addEventListener("click", () => setTool("restore"));

$("brushSizeSlider").addEventListener("input", (e) => {
  state.brushSize = Number(e.target.value);
  $("brushSizeVal").textContent = `${state.brushSize} px`;
});
$("brushSoftSlider").addEventListener("input", (e) => {
  state.brushSoftness = Number(e.target.value) / 100;
  $("brushSoftVal").textContent = `${e.target.value}%`;
});

$("btnSmartRefine").addEventListener("click", runSmartRefine);
$("btnClearStrokes").addEventListener("click", clearSmartStrokes);
$("btnUndo").addEventListener("click", undoMask);
$("btnRedo").addEventListener("click", redoMask);
$("btnResetMask").addEventListener("click", resetMaskToInitial);

$("modelSelect").addEventListener("change", () => {
  const model = $("modelSelect").value;
  if (state.sourceBlob) {
    runRemoval();
  } else {
    const form = new FormData();
    form.append("model", model);
    fetch("/api/warmup", { method: "POST", body: form });
    clearTimeout(statusTimer);
    pollStatus();
  }
});

window.addEventListener("keydown", (e) => {
  const inInput = e.target && (e.target.tagName === "INPUT" || e.target.tagName === "SELECT" || e.target.tagName === "TEXTAREA");
  if (e.key === "Escape") {
    if ($("historyModal").classList.contains("visible")) closeHistoryModal();
    else if (state.tool !== "none") setTool("none");
    return;
  }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "o") {
    e.preventDefault();
    openFileDialog();
    return;
  }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s" && state.hasCutout) {
    e.preventDefault();
    downloadResult();
    return;
  }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "c" && state.hasCutout && !inInput) {
    const sel = window.getSelection();
    if (!sel || !sel.toString()) {
      e.preventDefault();
      copyResultToClipboard();
    }
    return;
  }
  if ((e.ctrlKey || e.metaKey) && !e.shiftKey && e.key.toLowerCase() === "z" && state.hasCutout && !inInput) {
    e.preventDefault();
    undoMask();
    return;
  }
  if ((e.ctrlKey || e.metaKey) && (e.key.toLowerCase() === "y" || (e.shiftKey && e.key.toLowerCase() === "z")) && state.hasCutout && !inInput) {
    e.preventDefault();
    redoMask();
    return;
  }
  if (inInput) return;

  if (e.key === "Enter" && state.hasSmartStrokes && state.brushMode === "smart" && !$("historyModal").classList.contains("visible")) {
    e.preventDefault();
    runSmartRefine();
    return;
  }
  if (!e.ctrlKey && !e.metaKey && !e.altKey) {
    const k = e.key.toLowerCase();
    if (k === "h") {
      if ($("historyModal").classList.contains("visible")) closeHistoryModal();
      else openHistoryModal();
      return;
    }
    if (state.hasCutout && !$("historyModal").classList.contains("visible")) {
      if (k === "e") { setTool(state.tool === "erase" ? "none" : "erase"); return; }
      if (k === "r") { setTool(state.tool === "restore" ? "none" : "restore"); return; }
      if (k === "[") {
        state.brushSize = Math.max(4, state.brushSize - 8);
        $("brushSizeSlider").value = state.brushSize;
        $("brushSizeVal").textContent = `${state.brushSize} px`;
        return;
      }
      if (k === "]") {
        state.brushSize = Math.min(140, state.brushSize + 8);
        $("brushSizeSlider").value = state.brushSize;
        $("brushSizeVal").textContent = `${state.brushSize} px`;
        return;
      }
    }
  }
  if (e.code === "Space" && state.hasCutout && !$("historyModal").classList.contains("visible")) {
    if (document.activeElement.tagName !== "BUTTON") {
      e.preventDefault();
      if (!state.peekingOriginal) {
        state.peekingOriginal = true;
        updateCompareVisual();
      }
    }
  }
});

window.addEventListener("keyup", (e) => {
  if (e.code === "Space" && state.peekingOriginal) {
    state.peekingOriginal = false;
    updateCompareVisual();
  }
});

pollStatus();
