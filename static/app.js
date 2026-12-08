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

const selectMaskCanvas = document.createElement("canvas");
const selectMaskCtx = selectMaskCanvas.getContext("2d", { willReadFrequently: true });
const selectOutlineCanvas = document.createElement("canvas");
const selectOutlineCtx = selectOutlineCanvas.getContext("2d");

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
  tool: "none",         // "none" | "select" | "erase" | "restore"
  brushSize: 32,        // in native image pixels scaled cleanly
  brushSoftness: 0.25,
  ghostOpacity: 0.35,   // faint original image underlay opacity in restore/select mode
  isPainting: false,
  lastPt: null,
  hasSmartStrokes: false,
  hasObjectSelection: false,

  // Undo/Redo stack of mask ImageData snapshots
  initialMaskData: null,
  undoStack: [],
  redoStack: [],

  // Background styling (WYSIWYG — applied to preview AND export)
  bgType: "none",        // "none" | "solid" | "gradient"
  bgColor: "#ffffff",
  gradFrom: "#6366f1",
  gradTo: "#a855f7",
  gradAngle: 135,
  paddingPct: 0,

  // Instant Resize & Export
  outW: 0,
  outH: 0,
  aspectLocked: true,
  autoTrim: false,
  trimBounds: null,      // { x, y, w, h } cached tight alpha bounding box
  exportFormat: "png",   // "png" | "webp" | "jpeg"
  showResizeFrame: true,
  resizeDrag: null,      // { handle, startX, startY, startW, startH, pxPerOutX, pxPerOutY }

  // Cached layout transform between native cutoutCanvas and displayCanvas
  layout: { srcX: 0, srcY: 0, srcW: 1, srcH: 1, dstX: 0, dstY: 0, dstW: 1, dstH: 1 },

  // Smooth Zoom & Pan state
  zoom: 1,
  targetZoom: 1,
  panX: 0,
  panY: 0,
  targetPanX: 0,
  targetPanY: 0,
  zoomRaf: null,
  isPanning: false,
  panStartX: 0,
  panStartY: 0,
  panOriginX: 0,
  panOriginY: 0,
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
  for (const c of [
    origCanvas, maskCanvas, strokeCanvas, cutoutCanvas,
    selectMaskCanvas, selectOutlineCanvas, displayCanvas, origPreviewCanvas,
  ]) {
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

function computeTrimBounds() {
  if (!state.imgW || !state.imgH) return { x: 0, y: 0, w: 1, h: 1 };
  const data = maskCtx.getImageData(0, 0, state.imgW, state.imgH).data;
  const w = state.imgW;
  const h = state.imgH;
  let minX = w, minY = h, maxX = -1, maxY = -1;
  for (let y = 0; y < h; y++) {
    const rowOff = y * w * 4;
    for (let x = 0; x < w; x++) {
      if (data[rowOff + x * 4 + 3] > 12) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (maxX < minX || maxY < minY) {
    return { x: 0, y: 0, w, h };
  }
  return { x: minX, y: minY, w: maxX - minX + 1, h: maxY - minY + 1 };
}

function getActiveSourceRect() {
  if (state.autoTrim) {
    if (!state.trimBounds) state.trimBounds = computeTrimBounds();
    return state.trimBounds;
  }
  return { x: 0, y: 0, w: state.imgW, h: state.imgH };
}

function syncResizeInputsFromBase(resetToBase = false) {
  const src = getActiveSourceRect();
  if (resetToBase || !state.outW || !state.outH) {
    state.outW = src.w;
    state.outH = src.h;
  }
  $("resizeW").value = state.outW;
  $("resizeH").value = state.outH;
  $("origDimsHint").textContent = `${src.w}×${src.h}`;
  updateExportSummary();
}

function updateExportSummary() {
  const fmt = state.exportFormat.toUpperCase();
  const bgDesc =
    state.bgType === "none"
      ? state.exportFormat === "jpeg"
        ? "White BG (JPG)"
        : "Transparent"
      : state.bgType === "solid"
      ? state.bgColor.toUpperCase()
      : "Gradient";
  $("exportSummaryText").textContent = `Export: ${state.outW} × ${state.outH} · ${fmt} · ${bgDesc}`;
}

function drawBackgroundFill(ctx, w, h, forceOpaque = false) {
  if (state.bgType === "solid") {
    ctx.fillStyle = state.bgColor;
    ctx.fillRect(0, 0, w, h);
    return;
  }
  if (state.bgType === "gradient") {
    const rad = ((state.gradAngle - 90) * Math.PI) / 180;
    const cx = w / 2;
    const cy = h / 2;
    const halfLen = (Math.abs(w * Math.cos(rad)) + Math.abs(h * Math.sin(rad))) / 2;
    const x0 = cx - Math.cos(rad) * halfLen;
    const y0 = cy - Math.sin(rad) * halfLen;
    const x1 = cx + Math.cos(rad) * halfLen;
    const y1 = cy + Math.sin(rad) * halfLen;
    const grad = ctx.createLinearGradient(x0, y0, x1, y1);
    grad.addColorStop(0, state.gradFrom);
    grad.addColorStop(1, state.gradTo);
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, h);
    return;
  }
  if (forceOpaque) {
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, w, h);
  }
}

function computeLayout(targetW, targetH) {
  const src = getActiveSourceRect();
  const pad = Math.max(0, Math.min(0.4, state.paddingPct / 100));
  const availW = Math.max(1, targetW * (1 - 2 * pad));
  const availH = Math.max(1, targetH * (1 - 2 * pad));
  const scale = Math.min(availW / src.w, availH / src.h);
  const dstW = src.w * scale;
  const dstH = src.h * scale;
  const dstX = (targetW - dstW) / 2;
  const dstY = (targetH - dstH) / 2;
  return { srcX: src.x, srcY: src.y, srcW: src.w, srcH: src.h, dstX, dstY, dstW, dstH };
}

function renderComposition(ctx, targetW, targetH, includeOverlays = false, forceOpaque = false) {
  ctx.clearRect(0, 0, targetW, targetH);
  drawBackgroundFill(ctx, targetW, targetH, forceOpaque);

  const lay = computeLayout(targetW, targetH);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";

  // In restore or click-select mode, draw a faint original image underlay beneath the cutout
  // so hidden/removed areas are clearly visible while editing (never included in exports!)
  const showGhost =
    includeOverlays &&
    state.hasCutout &&
    state.ghostOpacity > 0 &&
    (state.tool === "restore" || state.tool === "select");
  if (showGhost) {
    ctx.save();
    ctx.globalAlpha = state.ghostOpacity;
    ctx.drawImage(
      origCanvas,
      lay.srcX, lay.srcY, lay.srcW, lay.srcH,
      lay.dstX, lay.dstY, lay.dstW, lay.dstH
    );
    ctx.restore();
  }

  ctx.drawImage(
    cutoutCanvas,
    lay.srcX, lay.srcY, lay.srcW, lay.srcH,
    lay.dstX, lay.dstY, lay.dstW, lay.dstH
  );

  if (includeOverlays && state.hasSmartStrokes) {
    ctx.save();
    ctx.globalAlpha = 0.58;
    ctx.drawImage(
      strokeCanvas,
      lay.srcX, lay.srcY, lay.srcW, lay.srcH,
      lay.dstX, lay.dstY, lay.dstW, lay.dstH
    );
    ctx.restore();
  }
  if (includeOverlays && state.hasObjectSelection) {
    ctx.drawImage(
      selectOutlineCanvas,
      lay.srcX, lay.srcY, lay.srcW, lay.srcH,
      lay.dstX, lay.dstY, lay.dstW, lay.dstH
    );
  }
  return lay;
}

function renderDisplay() {
  if (!state.imgW || !state.imgH) return;
  rebuildCutout();

  const targetW = Math.max(16, state.outW || state.imgW);
  const targetH = Math.max(16, state.outH || state.imgH);

  // Cap live preview canvas resolution at 1800px for silky 60fps brush strokes
  const previewScale = Math.min(1, 1800 / Math.max(targetW, targetH));
  const pw = Math.max(16, Math.round(targetW * previewScale));
  const ph = Math.max(16, Math.round(targetH * previewScale));

  displayCanvas.width = pw;
  displayCanvas.height = ph;
  state.layout = renderComposition(displayCtx, pw, ph, true, false);

  // Show checker behind canvas only when background is transparent
  $("canvasWrap").classList.toggle("checker-box", state.bgType === "none");

  // Keep compare original overlay aligned with the same layout
  origPreviewCanvas.width = pw;
  origPreviewCanvas.height = ph;
  origPreviewCtx.clearRect(0, 0, pw, ph);
  origPreviewCtx.fillStyle = "#13161f";
  origPreviewCtx.fillRect(0, 0, pw, ph);
  origPreviewCtx.drawImage(
    origCanvas,
    state.layout.srcX, state.layout.srcY, state.layout.srcW, state.layout.srcH,
    state.layout.dstX, state.layout.dstY, state.layout.dstW, state.layout.dstH
  );

  updateCompareVisual();
  updateResizeFrameVisibility();
  updateExportSummary();
}

function updateResizeFrameVisibility() {
  const show =
    state.hasCutout &&
    state.showResizeFrame &&
    state.tool === "none" &&
    !state.comparing &&
    !state.peekingOriginal;
  $("resizeFrame").classList.toggle("visible", show);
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
  state.trimBounds = null;
  renderDisplay();
  updateMaskButtons();
}

function redoMask() {
  if (state.redoStack.length === 0) return;
  state.undoStack.push(captureMaskSnapshot());
  const nxt = state.redoStack.pop();
  maskCtx.putImageData(nxt, 0, 0);
  state.trimBounds = null;
  renderDisplay();
  updateMaskButtons();
}

function resetMaskToInitial() {
  if (!state.initialMaskData) return;
  pushUndoSnapshot();
  maskCtx.putImageData(state.initialMaskData, 0, 0);
  state.trimBounds = null;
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

function clearObjectSelection() {
  selectMaskCtx.clearRect(0, 0, state.imgW, state.imgH);
  selectOutlineCtx.clearRect(0, 0, state.imgW, state.imgH);
  state.hasObjectSelection = false;
  $("selectActionBar").classList.remove("visible");
  renderDisplay();
}

function buildObjectOutlineOverlay() {
  // Build crisp glowing contour + subtle tint from selectMaskCanvas on a fast <=640px grid
  const scale = Math.min(1, 640 / Math.max(state.imgW, state.imgH));
  const sw = Math.max(16, Math.round(state.imgW * scale));
  const sh = Math.max(16, Math.round(state.imgH * scale));

  const tmp = document.createElement("canvas");
  tmp.width = sw;
  tmp.height = sh;
  const tctx = tmp.getContext("2d", { willReadFrequently: true });
  tctx.drawImage(selectMaskCanvas, 0, 0, sw, sh);
  const src = tctx.getImageData(0, 0, sw, sh).data;

  const outImg = tctx.createImageData(sw, sh);
  const dst = outImg.data;
  const th = 95;

  for (let y = 0; y < sh; y++) {
    for (let x = 0; x < sw; x++) {
      const idx = (y * sw + x) * 4;
      const a = src[idx + 3];
      if (a <= th) continue;

      // Check 2px neighborhood for edge boundary
      let isEdge = false;
      for (let dy = -2; dy <= 2 && !isEdge; dy++) {
        const ny = y + dy;
        if (ny < 0 || ny >= sh) { isEdge = true; break; }
        for (let dx = -2; dx <= 2; dx++) {
          const nx = x + dx;
          if (nx < 0 || nx >= sw || src[(ny * sw + nx) * 4 + 3] <= th) {
            isEdge = true;
            break;
          }
        }
      }

      if (isEdge) {
        // Crisp bright cyan/indigo outline
        dst[idx] = 56;
        dst[idx + 1] = 189;
        dst[idx + 2] = 248;
        dst[idx + 3] = 245;
      } else {
        // Subtle interior tint
        dst[idx] = 99;
        dst[idx + 1] = 102;
        dst[idx + 2] = 241;
        dst[idx + 3] = 56;
      }
    }
  }
  tctx.putImageData(outImg, 0, 0);

  selectOutlineCtx.clearRect(0, 0, state.imgW, state.imgH);
  selectOutlineCtx.imageSmoothingEnabled = true;
  selectOutlineCtx.drawImage(tmp, 0, 0, state.imgW, state.imgH);
}

async function selectObjectAtNativePoint(nx, ny) {
  if (!state.sourceBlob || !state.hasCutout || state.isProcessing) return;
  if (nx < 0 || ny < 0 || nx >= state.imgW || ny >= state.imgH) return;

  state.isProcessing = true;
  $("processingOverlay").classList.add("visible");
  $("processingText").textContent = "Detecting object outline...";
  updateMaskButtons();

  try {
    const form = new FormData();
    form.append("image", state.sourceBlob, state.sourceFilename);
    form.append("x", (nx / state.imgW).toFixed(5));
    form.append("y", (ny / state.imgH).toFixed(5));
    form.append("model", $("modelSelect").value);

    const res = await fetch("/api/select-object", { method: "POST", body: form });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: "Selection failed" }));
      throw new Error(err.detail || "Selection failed");
    }

    const found = res.headers.get("X-Object-Found") === "true";
    const totalMs = res.headers.get("X-Total-Ms");
    const maskBlob = await res.blob();

    if (!found) {
      showToast("No distinct object detected at that point — try clicking the object center", "error");
      return;
    }

    const maskImg = await loadBlobAsImage(maskBlob);
    selectMaskCtx.clearRect(0, 0, state.imgW, state.imgH);
    selectMaskCtx.drawImage(maskImg, 0, 0, state.imgW, state.imgH);
    buildObjectOutlineOverlay();
    state.hasObjectSelection = true;

    $("selectActionLabel").textContent = totalMs ? `Object detected (${totalMs} ms)` : "Object detected";
    $("selectActionBar").classList.add("visible");
    renderDisplay();
  } catch (err) {
    showToast(err.message || "Object selection failed", "error");
  } finally {
    state.isProcessing = false;
    $("processingOverlay").classList.remove("visible");
    updateMaskButtons();
  }
}

function applyObjectSelection(mode) {
  if (!state.hasObjectSelection) return;
  pushUndoSnapshot();
  maskCtx.save();
  maskCtx.globalCompositeOperation = mode === "restore" ? "source-over" : "destination-out";
  maskCtx.drawImage(selectMaskCanvas, 0, 0);
  maskCtx.restore();
  state.trimBounds = null;
  if (state.autoTrim) syncResizeInputsFromBase(true);
  clearObjectSelection();
  showToast(mode === "restore" ? "Object restored cleanly!" : "Object erased cleanly!", "success");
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
  resetZoomPan(true);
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
    state.trimBounds = null;
    strokeCtx.clearRect(0, 0, state.imgW, state.imgH);

    syncResizeInputsFromBase(true);
    setActiveScaleChip(1);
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
    state.trimBounds = null;
    if (state.autoTrim) syncResizeInputsFromBase(true);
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
  $("toolSelect").className = "btn btn-xs" + (tool === "select" ? " active-select" : "");
  $("toolErase").className = "btn btn-xs" + (tool === "erase" ? " active-erase" : "");
  $("toolRestore").className = "btn btn-xs" + (tool === "restore" ? " active-restore" : "");

  if (tool !== "none" && state.comparing) {
    state.comparing = false;
    $("btnCompare").classList.remove("active-toggle");
    updateCompareVisual();
  }

  if (tool !== "select" && state.hasObjectSelection) {
    clearObjectSelection();
  }

  const isBrush = tool === "erase" || tool === "restore";
  const showGhostControls = tool === "restore" || tool === "select";
  $("ghostOpacityRow").style.display = showGhostControls ? "flex" : "none";
  $("canvasWrap").classList.toggle("brush-active", isBrush);
  $("canvasWrap").classList.toggle("select-active", tool === "select");
  $("stage").classList.toggle("pan-ready", tool === "none" && !state.comparing);
  if (!isBrush) $("brushCursor").style.display = "none";
  updateBrushHint();
  renderDisplay();
}

function updateBrushHint() {
  const hint = $("brushHint");
  if (state.tool === "none" || state.hasObjectSelection) {
    hint.classList.remove("visible");
    return;
  }
  if (state.tool === "select") {
    hint.textContent = "Click any object (car, person, item) to auto-detect its outline";
  } else if (state.brushMode === "smart") {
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
  const cx = ((e.clientX - rect.left) / rect.width) * displayCanvas.width;
  const cy = ((e.clientY - rect.top) / rect.height) * displayCanvas.height;
  const lay = state.layout;
  const nx = lay.srcX + ((cx - lay.dstX) / lay.dstW) * lay.srcW;
  const ny = lay.srcY + ((cy - lay.dstY) / lay.dstH) * lay.srcH;
  return { x: nx, y: ny };
}

function getEffectiveNativeRadius() {
  const rect = displayCanvas.getBoundingClientRect();
  if (rect.width <= 0) return state.brushSize * 0.5;
  const lay = state.layout;
  const cssToDisplay = displayCanvas.width / rect.width;
  const displayToNative = lay.srcW / Math.max(1, lay.dstW);
  return Math.max(1.5, state.brushSize * 0.5 * cssToDisplay * displayToNative);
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
  const isBrush = state.tool === "erase" || state.tool === "restore";
  if (!isBrush || !state.hasCutout) {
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

// ---------------------------------------------------------------------------
// Smooth Cursor-Centered Zoom & Effortless Pan
// ---------------------------------------------------------------------------
function applyViewportTransform() {
  $("stageViewport").style.transform = `translate3d(${state.panX.toFixed(2)}px, ${state.panY.toFixed(2)}px, 0) scale(${state.zoom.toFixed(4)})`;
  $("btnZoomReset").textContent = `${Math.round(state.zoom * 100)}%`;
}

function animateZoomPan() {
  const ease = 0.28;
  state.zoom += (state.targetZoom - state.zoom) * ease;
  state.panX += (state.targetPanX - state.panX) * ease;
  state.panY += (state.targetPanY - state.panY) * ease;

  const done =
    Math.abs(state.targetZoom - state.zoom) < 0.001 &&
    Math.abs(state.targetPanX - state.panX) < 0.2 &&
    Math.abs(state.targetPanY - state.panY) < 0.2;

  if (done) {
    state.zoom = state.targetZoom;
    state.panX = state.targetPanX;
    state.panY = state.targetPanY;
    applyViewportTransform();
    state.zoomRaf = null;
    return;
  }

  applyViewportTransform();
  state.zoomRaf = requestAnimationFrame(animateZoomPan);
}

function scheduleZoomAnim() {
  if (!state.zoomRaf) state.zoomRaf = requestAnimationFrame(animateZoomPan);
}

function resetZoomPan(instant = false) {
  state.targetZoom = 1;
  state.targetPanX = 0;
  state.targetPanY = 0;
  if (instant) {
    if (state.zoomRaf) { cancelAnimationFrame(state.zoomRaf); state.zoomRaf = null; }
    state.zoom = 1;
    state.panX = 0;
    state.panY = 0;
    applyViewportTransform();
  } else {
    scheduleZoomAnim();
  }
}

function zoomTowardPoint(newZoom, clientX = null, clientY = null) {
  const clamped = Math.max(0.25, Math.min(8, newZoom));
  const stageRect = $("stage").getBoundingClientRect();
  const cx = clientX !== null ? clientX - (stageRect.left + stageRect.width / 2) : 0;
  const cy = clientY !== null ? clientY - (stageRect.top + stageRect.height / 2) : 0;

  const ratio = clamped / state.targetZoom;
  state.targetPanX = cx - (cx - state.targetPanX) * ratio;
  state.targetPanY = cy - (cy - state.targetPanY) * ratio;
  state.targetZoom = clamped;

  // Gently recenter when zooming back down to <= 100%
  if (clamped <= 1.02) {
    state.targetPanX *= 0.5;
    state.targetPanY *= 0.5;
  }
  scheduleZoomAnim();
}

$("stage").addEventListener("wheel", (e) => {
  if (!state.hasCutout) return;
  e.preventDefault();
  const factor = Math.exp(-e.deltaY * 0.0016);
  zoomTowardPoint(state.targetZoom * factor, e.clientX, e.clientY);
}, { passive: false });

$("stage").addEventListener("dblclick", (e) => {
  if (e.target.closest(".zoom-bar") || e.target.closest(".select-action-bar")) return;
  if (state.tool === "none" && !state.comparing) {
    resetZoomPan(false);
  }
});

$("stage").addEventListener("pointerdown", (e) => {
  if (!state.hasCutout) return;
  if (e.target.closest(".zoom-bar") || e.target.closest(".select-action-bar") || e.target.closest(".resize-handle")) return;

  // Pan on: Middle mouse button, Alt + Left drag (any tool), OR Left drag in View mode (when not comparing)
  if (e.target.closest(".compare-scrub-bar")) return;
  const wantPan =
    e.button === 1 ||
    (e.button === 0 && e.altKey) ||
    (e.button === 0 && state.tool === "none" && !state.comparing);

  if (!wantPan) return;

  e.preventDefault();
  state.isPanning = true;
  state.panStartX = e.clientX;
  state.panStartY = e.clientY;
  state.panOriginX = state.targetPanX;
  state.panOriginY = state.targetPanY;
  $("stage").classList.add("panning");
  $("brushCursor").style.display = "none";
});

$("canvasWrap").addEventListener("pointerenter", updateBrushCursorPos);
$("canvasWrap").addEventListener("pointerleave", () => {
  $("brushCursor").style.display = "none";
});

$("canvasWrap").addEventListener("pointerdown", (e) => {
  if (e.button === 1 || e.altKey) return; // Handled by stage pan listener
  if (state.comparing) {
    draggingCompare = true;
    setCompareFromEvent(e);
    return;
  }
  if (state.tool === "none" || !state.hasCutout || state.isProcessing) return;
  if (e.button !== 0) return;

  const pt = getCanvasPoint(e);
  if (!pt) return;

  if (state.tool === "select") {
    e.preventDefault();
    selectObjectAtNativePoint(pt.x, pt.y);
    return;
  }

  e.preventDefault();
  $("canvasWrap").setPointerCapture(e.pointerId);

  if (state.brushMode === "direct") {
    pushUndoSnapshot();
  }
  state.isPainting = true;
  state.lastPt = pt;
  paintSegment(pt, pt);
});

window.addEventListener("pointermove", (e) => {
  if (state.resizeDrag) {
    handleResizeFrameDrag(e);
    return;
  }
  if (state.isPanning) {
    const dx = e.clientX - state.panStartX;
    const dy = e.clientY - state.panStartY;
    state.targetPanX = state.panOriginX + dx;
    state.targetPanY = state.panOriginY + dy;
    state.panX = state.targetPanX;
    state.panY = state.targetPanY;
    applyViewportTransform();
    return;
  }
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
  if (state.resizeDrag) {
    state.resizeDrag = null;
    $("resizeFrame").classList.remove("dragging");
  }
  if (state.isPanning) {
    state.isPanning = false;
    $("stage").classList.remove("panning");
  }
  if (state.isPainting && state.brushMode === "direct") {
    state.trimBounds = null;
  }
  draggingCompare = false;
  state.isPainting = false;
  state.lastPt = null;
});

$("btnZoomIn").addEventListener("click", () => zoomTowardPoint(state.targetZoom * 1.3));
$("btnZoomOut").addEventListener("click", () => zoomTowardPoint(state.targetZoom / 1.3));
$("btnZoomReset").addEventListener("click", () => resetZoomPan(false));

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
// Export: Copy & Download (WYSIWYG Resize + Background + Format)
// ---------------------------------------------------------------------------
async function renderExportBlob(formatOverride = null) {
  rebuildCutout();
  const fmt = formatOverride || state.exportFormat;
  const targetW = Math.max(16, Math.min(8192, Math.round(state.outW || state.imgW)));
  const targetH = Math.max(16, Math.min(8192, Math.round(state.outH || state.imgH)));

  const expCanvas = document.createElement("canvas");
  expCanvas.width = targetW;
  expCanvas.height = targetH;
  const expCtx = expCanvas.getContext("2d");

  const forceOpaque = fmt === "jpeg";
  renderComposition(expCtx, targetW, targetH, false, forceOpaque);

  const mime = fmt === "jpeg" ? "image/jpeg" : fmt === "webp" ? "image/webp" : "image/png";
  return await canvasToBlob(expCanvas, mime, 0.94);
}

async function copyResultToClipboard() {
  if (!state.hasCutout) return;
  const blob = await renderExportBlob("png");

  if (state.isWindows) {
    try {
      const form = new FormData();
      form.append("file", blob, "cutout.png");
      const res = await fetch("/api/clipboard/copy", { method: "POST", body: form });
      if (res.ok) {
        showToast(`Copied ${state.outW}×${state.outH} PNG to clipboard!`, "success");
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
  const fmt = state.exportFormat;
  const ext = fmt === "jpeg" ? "jpg" : fmt;
  const blob = await renderExportBlob(fmt);
  const base = (state.sourceFilename || "image").replace(/\.[^.]+$/, "");
  const suffix = state.bgType === "none" ? "nobg" : "edited";
  const filename = `${base}-${suffix}-${state.outW}x${state.outH}.${ext}`;

  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  showToast(`Saved ${filename}`, "success");
}

// ---------------------------------------------------------------------------
// Background Styling & Resize Controls
// ---------------------------------------------------------------------------
function setBgType(type) {
  state.bgType = type;
  $("bgTypeNone").classList.toggle("active", type === "none");
  $("bgTypeSolid").classList.toggle("active", type === "solid");
  $("bgTypeGradient").classList.toggle("active", type === "gradient");
  $("solidControls").style.display = type === "solid" ? "flex" : "none";
  $("gradientControls").style.display = type === "gradient" ? "flex" : "none";
  $("bgModeLabel").textContent =
    type === "none" ? "Transparent" : type === "solid" ? state.bgColor.toUpperCase() : `${state.gradAngle}° Gradient`;
  renderDisplay();
}

function setSolidColor(hex) {
  if (!/^#[0-9a-fA-F]{6}$/.test(hex)) return;
  state.bgColor = hex.toLowerCase();
  $("solidColorPicker").value = state.bgColor;
  $("solidHexInput").value = state.bgColor;
  $("solidSwatches").querySelectorAll(".swatch").forEach((s) => {
    s.classList.toggle("active", s.dataset.color.toLowerCase() === state.bgColor);
  });
  if (state.bgType !== "solid") setBgType("solid");
  else {
    $("bgModeLabel").textContent = state.bgColor.toUpperCase();
    renderDisplay();
  }
}

function setActiveScaleChip(scaleVal) {
  $("scalePresets").querySelectorAll(".chip").forEach((c) => {
    c.classList.toggle("active", scaleVal !== null && Number(c.dataset.scale) === scaleVal);
  });
}

function clearPresetChips() {
  setActiveScaleChip(null);
  $("sizePresets").querySelectorAll(".chip").forEach((c) => c.classList.remove("active"));
}

$("bgTypeNone").addEventListener("click", () => setBgType("none"));
$("bgTypeSolid").addEventListener("click", () => setBgType("solid"));
$("bgTypeGradient").addEventListener("click", () => setBgType("gradient"));

$("solidSwatches").querySelectorAll(".swatch").forEach((btn) => {
  btn.addEventListener("click", () => setSolidColor(btn.dataset.color));
});
$("solidColorPicker").addEventListener("input", (e) => setSolidColor(e.target.value));
$("solidHexInput").addEventListener("input", (e) => {
  let v = e.target.value.trim();
  if (!v.startsWith("#")) v = "#" + v;
  if (/^#[0-9a-fA-F]{6}$/.test(v)) setSolidColor(v);
});

$("gradientSwatches").querySelectorAll(".swatch").forEach((btn) => {
  btn.addEventListener("click", () => {
    $("gradientSwatches").querySelectorAll(".swatch").forEach((s) => s.classList.remove("active"));
    btn.classList.add("active");
    state.gradFrom = btn.dataset.from;
    state.gradTo = btn.dataset.to;
    $("gradFromPicker").value = state.gradFrom;
    $("gradToPicker").value = state.gradTo;
    if (state.bgType !== "gradient") setBgType("gradient");
    else renderDisplay();
  });
});

$("gradFromPicker").addEventListener("input", (e) => {
  state.gradFrom = e.target.value;
  $("gradientSwatches").querySelectorAll(".swatch").forEach((s) => s.classList.remove("active"));
  if (state.bgType !== "gradient") setBgType("gradient");
  else renderDisplay();
});
$("gradToPicker").addEventListener("input", (e) => {
  state.gradTo = e.target.value;
  $("gradientSwatches").querySelectorAll(".swatch").forEach((s) => s.classList.remove("active"));
  if (state.bgType !== "gradient") setBgType("gradient");
  else renderDisplay();
});

const GRAD_ANGLES = [135, 90, 45, 180, 0, 225];
$("btnGradAngle").addEventListener("click", () => {
  const idx = (GRAD_ANGLES.indexOf(state.gradAngle) + 1) % GRAD_ANGLES.length;
  state.gradAngle = GRAD_ANGLES[idx];
  $("btnGradAngle").textContent = `${state.gradAngle}°`;
  if (state.bgType === "gradient") {
    $("bgModeLabel").textContent = `${state.gradAngle}° Gradient`;
    renderDisplay();
  }
});

$("paddingSlider").addEventListener("input", (e) => {
  state.paddingPct = Number(e.target.value);
  $("paddingVal").textContent = `${state.paddingPct}%`;
  renderDisplay();
});

// Resize handlers
$("btnLockAspect").addEventListener("click", () => {
  state.aspectLocked = !state.aspectLocked;
  $("btnLockAspect").classList.toggle("active-toggle", state.aspectLocked);
  $("lockIcon").innerHTML = state.aspectLocked
    ? '<rect x="3" y="11" width="18" height="11" rx="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/>'
    : '<rect x="3" y="11" width="18" height="11" rx="2"/><path d="M7 11V7a5 5 0 0 1 9.9-1"/>';
});

$("resizeW").addEventListener("input", (e) => {
  const val = parseInt(e.target.value, 10);
  if (!val || val < 16 || val > 8192) return;
  const src = getActiveSourceRect();
  state.outW = val;
  if (state.aspectLocked && src.w > 0) {
    state.outH = Math.max(16, Math.round((val * src.h) / src.w));
    $("resizeH").value = state.outH;
  }
  clearPresetChips();
  renderDisplay();
});

$("resizeH").addEventListener("input", (e) => {
  const val = parseInt(e.target.value, 10);
  if (!val || val < 16 || val > 8192) return;
  const src = getActiveSourceRect();
  state.outH = val;
  if (state.aspectLocked && src.h > 0) {
    state.outW = Math.max(16, Math.round((val * src.w) / src.h));
    $("resizeW").value = state.outW;
  }
  clearPresetChips();
  renderDisplay();
});

$("scalePresets").querySelectorAll(".chip").forEach((btn) => {
  btn.addEventListener("click", () => {
    const scale = Number(btn.dataset.scale);
    const src = getActiveSourceRect();
    state.outW = Math.max(16, Math.round(src.w * scale));
    state.outH = Math.max(16, Math.round(src.h * scale));
    $("resizeW").value = state.outW;
    $("resizeH").value = state.outH;
    $("sizePresets").querySelectorAll(".chip").forEach((c) => c.classList.remove("active"));
    setActiveScaleChip(scale);
    renderDisplay();
  });
});

$("sizePresets").querySelectorAll(".chip").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.outW = Number(btn.dataset.w);
    state.outH = Number(btn.dataset.h);
    $("resizeW").value = state.outW;
    $("resizeH").value = state.outH;
    setActiveScaleChip(null);
    $("sizePresets").querySelectorAll(".chip").forEach((c) => c.classList.toggle("active", c === btn));
    renderDisplay();
  });
});

// Interactive Draggable Resize Frame (Corners & Edges)
function handleResizeFrameDrag(e) {
  const d = state.resizeDrag;
  if (!d) return;
  const dxScreen = e.clientX - d.startX;
  const dyScreen = e.clientY - d.startY;
  const h = d.handle;

  const isCorner = h.length === 2;
  const dirX = h.includes("e") ? 1 : h.includes("w") ? -1 : 0;
  const dirY = h.includes("s") ? 1 : h.includes("n") ? -1 : 0;

  // Since canvas is centered in viewport, doubling the edge delta keeps the handle locked to the cursor
  const deltaOutX = dirX !== 0 ? (dxScreen * dirX * 2) / Math.max(0.05, d.pxPerOutX) : 0;
  const deltaOutY = dirY !== 0 ? (dyScreen * dirY * 2) / Math.max(0.05, d.pxPerOutY) : 0;

  let newW = d.startW;
  let newH = d.startH;

  if (isCorner) {
    const keepRatio = e.shiftKey ? !state.aspectLocked : state.aspectLocked;
    if (keepRatio && d.startW > 0 && d.startH > 0) {
      const scaleX = (d.startW + deltaOutX) / d.startW;
      const scaleY = (d.startH + deltaOutY) / d.startH;
      const s = Math.abs(scaleX - 1) >= Math.abs(scaleY - 1) ? scaleX : scaleY;
      const clampedS = Math.max(32 / Math.min(d.startW, d.startH), Math.min(8192 / Math.max(d.startW, d.startH), s));
      newW = Math.round(d.startW * clampedS);
      newH = Math.round(d.startH * clampedS);
    } else {
      newW = Math.round(d.startW + deltaOutX);
      newH = Math.round(d.startH + deltaOutY);
    }
  } else {
    // Edge drag adjusts width or height directly; hold Shift to scale proportionally
    if (dirX !== 0) {
      newW = Math.round(d.startW + deltaOutX);
      if (e.shiftKey && d.startW > 0) {
        newH = Math.round((newW * d.startH) / d.startW);
      }
    }
    if (dirY !== 0) {
      newH = Math.round(d.startH + deltaOutY);
      if (e.shiftKey && d.startH > 0) {
        newW = Math.round((newH * d.startW) / d.startH);
      }
    }
  }

  newW = Math.max(32, Math.min(8192, newW));
  newH = Math.max(32, Math.min(8192, newH));

  if (newW !== state.outW || newH !== state.outH) {
    state.outW = newW;
    state.outH = newH;
    $("resizeW").value = newW;
    $("resizeH").value = newH;
    $("resizeLivePill").textContent = `${newW} × ${newH} px`;
    clearPresetChips();
    renderDisplay();
  }
}

document.querySelectorAll(".resize-handle").forEach((el) => {
  el.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 || !state.hasCutout) return;
    e.preventDefault();
    e.stopPropagation();
    const rect = displayCanvas.getBoundingClientRect();
    state.resizeDrag = {
      handle: el.dataset.handle,
      startX: e.clientX,
      startY: e.clientY,
      startW: state.outW || state.imgW,
      startH: state.outH || state.imgH,
      pxPerOutX: rect.width / Math.max(1, state.outW || state.imgW),
      pxPerOutY: rect.height / Math.max(1, state.outH || state.imgH),
    };
    $("resizeLivePill").textContent = `${state.resizeDrag.startW} × ${state.resizeDrag.startH} px`;
    $("resizeFrame").classList.add("dragging");
  });
});

$("chkResizeFrame").addEventListener("change", (e) => {
  state.showResizeFrame = e.target.checked;
  updateResizeFrameVisibility();
});

$("chkAutoTrim").addEventListener("change", (e) => {
  state.autoTrim = e.target.checked;
  state.trimBounds = null;
  syncResizeInputsFromBase(true);
  setActiveScaleChip(1);
  $("sizePresets").querySelectorAll(".chip").forEach((c) => c.classList.remove("active"));
  renderDisplay();
});

document.querySelectorAll(".seg-btn[data-fmt]").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".seg-btn[data-fmt]").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.exportFormat = btn.dataset.fmt;
    updateExportSummary();
  });
});

// ---------------------------------------------------------------------------
// Compare Slider & Peek Original
// ---------------------------------------------------------------------------
function updateCompareVisual() {
  const overlay = $("origOverlay");
  const line = $("compareLine");
  const stage = $("stage");
  const scrubBar = $("compareScrubBar");
  const badgeBefore = $("compareBadgeBefore");
  const badgeAfter = $("compareBadgeAfter");

  if (state.peekingOriginal) {
    overlay.style.clipPath = "inset(0 0% 0 0)";
    stage.classList.remove("comparing");
    scrubBar.classList.remove("visible");
    return;
  }

  if (state.comparing) {
    stage.classList.add("comparing");
    stage.classList.remove("pan-ready");
    scrubBar.classList.add("visible");
    const pct = Math.max(0, Math.min(100, state.compareRatio * 100));
    overlay.style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
    line.style.left = `${pct}%`;
    $("compareSliderInput").value = Math.round(pct);
    badgeBefore.style.opacity = pct < 14 ? "0" : "1";
    badgeAfter.style.opacity = pct > 86 ? "0" : "1";
  } else {
    stage.classList.remove("comparing");
    stage.classList.toggle("pan-ready", state.tool === "none");
    scrubBar.classList.remove("visible");
    overlay.style.clipPath = "inset(0 100% 0 0)";
  }
  updateResizeFrameVisibility();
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

$("compareSliderInput").addEventListener("input", (e) => {
  state.compareRatio = Number(e.target.value) / 100;
  updateCompareVisual();
});

$("modeSmart").addEventListener("click", () => setBrushMode("smart"));
$("modeDirect").addEventListener("click", () => setBrushMode("direct"));
$("toolNone").addEventListener("click", () => setTool("none"));
$("toolSelect").addEventListener("click", () => setTool("select"));
$("toolErase").addEventListener("click", () => setTool("erase"));
$("toolRestore").addEventListener("click", () => setTool("restore"));
$("btnApplySelectRestore").addEventListener("click", () => applyObjectSelection("restore"));
$("btnApplySelectErase").addEventListener("click", () => applyObjectSelection("erase"));
$("btnCancelSelect").addEventListener("click", clearObjectSelection);

$("brushSizeSlider").addEventListener("input", (e) => {
  state.brushSize = Number(e.target.value);
  $("brushSizeVal").textContent = `${state.brushSize} px`;
});
$("brushSoftSlider").addEventListener("input", (e) => {
  state.brushSoftness = Number(e.target.value) / 100;
  $("brushSoftVal").textContent = `${e.target.value}%`;
});
$("ghostOpacitySlider").addEventListener("input", (e) => {
  state.ghostOpacity = Number(e.target.value) / 100;
  $("ghostOpacityVal").textContent = `${e.target.value}%`;
  renderDisplay();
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
    else if (state.hasObjectSelection) clearObjectSelection();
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
      if (k === "s") { setTool(state.tool === "select" ? "none" : "select"); return; }
      if (k === "e") { setTool(state.tool === "erase" ? "none" : "erase"); return; }
      if (k === "r") { setTool(state.tool === "restore" ? "none" : "restore"); return; }
      if (k === "c") { $("btnCompare").click(); return; }
      if (e.key === "+" || e.key === "=") { zoomTowardPoint(state.targetZoom * 1.25); return; }
      if (e.key === "-") { zoomTowardPoint(state.targetZoom / 1.25); return; }
      if (e.key === "0") { resetZoomPan(false); return; }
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
