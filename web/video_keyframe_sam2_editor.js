import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODE_TYPE = "BenVideoKeyframeSAM2MaskEditor";
const MASK_WIDGET = "mask_data";

function findWidget(node, name) {
  return node.widgets?.find((widget) => widget.name === name);
}

function parseMaskData(node) {
  const widget = findWidget(node, MASK_WIDGET);
  try {
    return JSON.parse(widget?.value || "{}");
  } catch {
    return {};
  }
}

function saveMaskData(node, data) {
  const widget = findWidget(node, MASK_WIDGET);
  if (!widget) return;
  widget.value = JSON.stringify(data);
  node.setDirtyCanvas(true, true);
}

function hideWidget(widget) {
  if (!widget || widget.__benHidden) return;
  widget.__benHidden = true;
  widget.__benType = widget.type;
  widget.__benComputeSize = widget.computeSize;
  widget.type = "hidden";
  widget.computeSize = () => [0, -4];
  widget.hidden = true;
}

class KeyframeMaskEditor {
  constructor(node, container) {
    this.node = node;
    this.container = container;
    this.index = 0;
    this.frames = [];
    this.frameIndexes = [];
    this.maskPreviews = [];
    this.previewUrl = null;
    this.pendingPreviewIndex = null;
    this.mode = "positive";
    this.isDrawing = false;
    this.boxStart = null;
    this.naturalWidth = 512;
    this.naturalHeight = 512;
    this.build();
  }

  build() {
    this.container.innerHTML = "";
    this.container.style.cssText = "display:flex;flex-direction:column;gap:6px;width:100%;font:12px sans-serif;";

    const toolbar = document.createElement("div");
    toolbar.style.cssText = "display:flex;gap:4px;align-items:center;flex-wrap:wrap;";

    this.prevButton = this.makeButton("<", () => this.step(-1));
    this.nextButton = this.makeButton(">", () => this.step(1));
    this.label = document.createElement("span");
    this.label.style.cssText = "min-width:140px;color:#ddd;";
    this.posButton = this.makeButton("+Pt", () => { this.mode = "positive"; this.updateButtons(); });
    this.negButton = this.makeButton("-Pt", () => { this.mode = "negative"; this.updateButtons(); });
    this.boxButton = this.makeButton("Box", () => { this.mode = "box"; this.updateButtons(); });
    this.previewButton = this.makeButton("Preview pins", () => this.previewPromptMask());
    this.clearPromptButton = this.makeButton("Clear prompts", () => this.clearPrompts());

    toolbar.append(
      this.prevButton, this.nextButton, this.label,
      this.posButton, this.negButton, this.boxButton,
      this.previewButton, this.clearPromptButton
    );

    this.wrap = document.createElement("div");
    this.wrap.style.cssText = "position:relative;width:100%;height:360px;background:#151515;border:1px solid #444;overflow:hidden;display:flex;align-items:center;justify-content:center;";
    this.canvasLayer = document.createElement("div");
    this.canvasLayer.style.cssText = "position:relative;width:100%;height:100%;max-width:100%;max-height:100%;";
    this.wrap.appendChild(this.canvasLayer);

    this.imageCanvas = document.createElement("canvas");
    this.previewCanvas = document.createElement("canvas");
    this.overlayCanvas = document.createElement("canvas");
    for (const canvas of [this.imageCanvas, this.previewCanvas, this.overlayCanvas]) {
      canvas.style.cssText = "position:absolute;left:0;top:0;width:100%;height:100%;image-rendering:auto;";
      canvas.width = 512;
      canvas.height = 512;
      this.canvasLayer.appendChild(canvas);
    }
    this.previewCanvas.style.opacity = "0.45";
    this.previewCtx = this.previewCanvas.getContext("2d", { willReadFrequently: true });
    this.imageCtx = this.imageCanvas.getContext("2d");
    this.overlayCtx = this.overlayCanvas.getContext("2d");

    this.overlayCanvas.addEventListener("pointerdown", (event) => this.pointerDown(event));
    this.overlayCanvas.addEventListener("pointermove", (event) => this.pointerMove(event));
    this.overlayCanvas.addEventListener("pointerup", (event) => this.pointerUp(event));
    this.overlayCanvas.addEventListener("pointerleave", (event) => this.pointerUp(event));
    this.overlayCanvas.addEventListener("contextmenu", (event) => event.preventDefault());

    if (typeof ResizeObserver !== "undefined") {
      this.resizeObserver = new ResizeObserver(() => this.updateCanvasLayerSize());
      this.resizeObserver.observe(this.wrap);
    }

    this.container.append(toolbar, this.wrap);
    this.updateButtons();
    this.updateCanvasLayerSize();
    this.render();
  }

  makeButton(label, onClick) {
    const button = document.createElement("button");
    button.textContent = label;
    button.style.cssText = "height:24px;padding:0 8px;cursor:pointer;";
    button.addEventListener("click", onClick);
    return button;
  }

  updateFromExecution(message) {
    if (!message?.keyframes?.length) return;
    const pendingPreviewIndex = this.pendingPreviewIndex;
    this.frames = message.keyframes;
    this.frameIndexes = message.indexes || [];
    this.maskPreviews = message.keyframe_mask_previews || [];
    this.width = Array.isArray(message.width) ? message.width[0] : (message.width || 512);
    this.height = Array.isArray(message.height) ? message.height[0] : (message.height || 512);
    this.index = Math.min(this.index, this.frames.length - 1);
    this.render();
    if (pendingPreviewIndex !== null) {
      this.pendingPreviewIndex = null;
      this.index = Math.max(0, Math.min(this.frames.length - 1, pendingPreviewIndex));
      this.render();
      setTimeout(() => this.showPreviewFromLastRun(), 50);
    }
  }

  step(delta) {
    if (!this.frames.length) return;
    this.index = Math.max(0, Math.min(this.frames.length - 1, this.index + delta));
    this.render();
  }

  updateButtons() {
    if (this.posButton) this.posButton.style.background = this.mode === "positive" ? "#4b6" : "";
    if (this.negButton) this.negButton.style.background = this.mode === "negative" ? "#d55" : "";
    if (this.boxButton) this.boxButton.style.background = this.mode === "box" ? "#58c" : "";
  }

  clearPrompts() {
    const data = parseMaskData(this.node);
    data.prompts ??= {};
    delete data.prompts[String(this.index)];
    saveMaskData(this.node, data);
    this.clearPreview();
    this.render();
  }

  async previewPromptMask() {
    this.clearPreview();
    const data = parseMaskData(this.node);
    if (data.masks) {
      delete data.masks;
      saveMaskData(this.node, data);
    }
    this.pendingPreviewIndex = this.index;
    this.label.textContent = this.frames.length
      ? `key ${this.index + 1}/${this.frames.length} | queueing preview`
      : "queueing preview";
    this.previewButton.disabled = true;
    try {
      await api.queuePrompt(0, await this.buildPreviewPrompt());
    } finally {
      this.previewButton.disabled = false;
    }
  }

  async buildPreviewPrompt() {
    const prompt = structuredClone(await app.graphToPrompt());
    const targetId = String(this.node.id);
    if (!prompt.output?.[targetId]) {
      throw new Error(`Preview target node ${targetId} was not present in graph prompt`);
    }

    const keep = new Set();
    const visit = (id) => {
      const key = String(id);
      if (keep.has(key)) return;
      const node = prompt.output[key];
      if (!node) return;
      keep.add(key);

      for (const value of Object.values(node.inputs || {})) {
        if (Array.isArray(value) && value.length > 0) {
          visit(value[0]);
        }
      }
    };
    visit(targetId);

    const output = {};
    for (const [id, node] of Object.entries(prompt.output)) {
      if (keep.has(String(id))) output[id] = node;
    }
    prompt.output = output;

    if (prompt.workflow?.nodes) {
      const keepNums = new Set([...keep].map((id) => Number(id)));
      prompt.workflow.nodes = prompt.workflow.nodes.filter((node) => keepNums.has(Number(node.id)));
      prompt.workflow.links = (prompt.workflow.links || []).filter((link) => (
        keepNums.has(Number(link[1])) && keepNums.has(Number(link[3]))
      ));
    }

    return prompt;
  }

  showPreviewFromLastRun() {
    if (!this.frames.length) return;
    const url = this.maskPreviews[this.index];
    if (!url) return;
    this.previewUrl = url;
    const img = new Image();
    img.onload = () => {
      this.previewCtx.clearRect(0, 0, this.previewCanvas.width, this.previewCanvas.height);
      this.previewCtx.drawImage(img, 0, 0, this.previewCanvas.width, this.previewCanvas.height);
      this.drawPromptOverlay();
      this.updateButtons();
    };
    img.src = url;
  }

  clearPreview() {
    this.previewUrl = null;
    if (this.previewCtx) this.previewCtx.clearRect(0, 0, this.previewCanvas.width, this.previewCanvas.height);
    this.updateButtons();
  }

  updateCanvasLayerSize(width = this.naturalWidth, height = this.naturalHeight) {
    this.naturalWidth = Math.max(1, Number(width) || 1);
    this.naturalHeight = Math.max(1, Number(height) || 1);
    if (!this.wrap || !this.canvasLayer) return;

    const maxW = Math.max(1, this.wrap.clientWidth || 512);
    const maxH = Math.max(1, this.wrap.clientHeight || 360);
    const aspect = this.naturalWidth / this.naturalHeight;
    let displayW = maxW;
    let displayH = displayW / aspect;

    if (displayH > maxH) {
      displayH = maxH;
      displayW = displayH * aspect;
    }

    this.canvasLayer.style.width = `${Math.max(1, Math.floor(displayW))}px`;
    this.canvasLayer.style.height = `${Math.max(1, Math.floor(displayH))}px`;
  }

  render() {
    const hasFrames = this.frames.length > 0;
    const frameIndex = this.frameIndexes[this.index] ?? this.index;
    this.label.textContent = hasFrames ? `key ${this.index + 1}/${this.frames.length} | frame ${frameIndex}` : "queue once to load keyframes";

    this.imageCtx.clearRect(0, 0, this.imageCanvas.width, this.imageCanvas.height);
    this.previewCtx.clearRect(0, 0, this.previewCanvas.width, this.previewCanvas.height);
    this.overlayCtx.clearRect(0, 0, this.overlayCanvas.width, this.overlayCanvas.height);
    this.previewUrl = null;
    this.updateButtons();
    if (!hasFrames) {
      this.updateCanvasLayerSize(512, 512);
      this.imageCtx.fillStyle = "#222";
      this.imageCtx.fillRect(0, 0, this.imageCanvas.width, this.imageCanvas.height);
      return;
    }

    const img = new Image();
    img.onload = () => {
      this.imageCanvas.width = img.width;
      this.imageCanvas.height = img.height;
      this.previewCanvas.width = img.width;
      this.previewCanvas.height = img.height;
      this.overlayCanvas.width = img.width;
      this.overlayCanvas.height = img.height;
      this.updateCanvasLayerSize(img.width, img.height);
      this.imageCtx.drawImage(img, 0, 0);
      this.drawPromptOverlay();
    };
    img.src = this.frames[this.index];
  }

  currentPrompt(create = false) {
    const data = parseMaskData(this.node);
    if (create) {
      data.prompts ??= {};
      data.prompts[String(this.index)] ??= { positive: [], negative: [] };
      saveMaskData(this.node, data);
    }
    return parseMaskData(this.node).prompts?.[String(this.index)] || null;
  }

  setPrompt(prompt) {
    const data = parseMaskData(this.node);
    data.prompts ??= {};
    data.prompts[String(this.index)] = prompt;
    saveMaskData(this.node, data);
  }

  drawPromptOverlay() {
    this.overlayCtx.clearRect(0, 0, this.overlayCanvas.width, this.overlayCanvas.height);
    const prompt = this.currentPrompt(false);
    if (!prompt) return;
    const ctx = this.overlayCtx;
    const w = this.overlayCanvas.width;
    const h = this.overlayCanvas.height;

    const drawPoint = (point, color, label) => {
      const x = point.x * w;
      const y = point.y * h;
      ctx.save();
      ctx.lineWidth = 3;
      ctx.strokeStyle = "rgba(0,0,0,0.9)";
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(x, y, 8, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = "#fff";
      ctx.font = "bold 12px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(label, x, y + 0.5);
      ctx.restore();
    };

    for (const point of prompt.positive || []) drawPoint(point, "#20c85a", "+");
    for (const point of prompt.negative || []) drawPoint(point, "#d64242", "-");
    if (prompt.box) {
      const x1 = prompt.box.x1 * w;
      const y1 = prompt.box.y1 * h;
      const x2 = prompt.box.x2 * w;
      const y2 = prompt.box.y2 * h;
      ctx.save();
      ctx.strokeStyle = "rgba(60,160,255,0.95)";
      ctx.lineWidth = 3;
      ctx.setLineDash([8, 4]);
      ctx.strokeRect(Math.min(x1, x2), Math.min(y1, y2), Math.abs(x2 - x1), Math.abs(y2 - y1));
      ctx.restore();
    }
  }

  canvasPoint(event) {
    const rect = this.overlayCanvas.getBoundingClientRect();
    return {
      x: (event.clientX - rect.left) * (this.overlayCanvas.width / rect.width),
      y: (event.clientY - rect.top) * (this.overlayCanvas.height / rect.height),
    };
  }

  pointerDown(event) {
    if (!this.frames.length) return;
    event.preventDefault();
    const point = this.canvasPoint(event);
    if (this.mode === "positive" || this.mode === "negative") {
      const prompt = this.currentPrompt(true) || { positive: [], negative: [] };
      const key = this.mode === "positive" ? "positive" : "negative";
      prompt[key] ??= [];
      prompt[key].push({ x: point.x / this.overlayCanvas.width, y: point.y / this.overlayCanvas.height });
      this.setPrompt(prompt);
      this.render();
      return;
    }
    if (this.mode === "box") {
      this.isDrawing = true;
      this.boxStart = point;
      this.overlayCanvas.setPointerCapture(event.pointerId);
      return;
    }
  }

  pointerMove(event) {
    if (!this.isDrawing) return;
    event.preventDefault();
    const point = this.canvasPoint(event);
    if (this.mode === "box" && this.boxStart) {
      this.render();
      const prompt = this.currentPrompt(false) || { positive: [], negative: [] };
      prompt.box = {
        x1: this.boxStart.x / this.overlayCanvas.width,
        y1: this.boxStart.y / this.overlayCanvas.height,
        x2: point.x / this.overlayCanvas.width,
        y2: point.y / this.overlayCanvas.height,
      };
      this.setPrompt(prompt);
      this.drawPromptOverlay();
      return;
    }
  }

  pointerUp(event) {
    if (!this.isDrawing) return;
    event.preventDefault();
    this.isDrawing = false;
    this.boxStart = null;
  }
}

app.registerExtension({
  name: "Benodes.VideoKeyframeSAM2MaskEditor",

  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== NODE_TYPE) return;

    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      onNodeCreated?.apply(this, arguments);
      const widget = findWidget(this, MASK_WIDGET);
      hideWidget(widget);

      const container = document.createElement("div");
      this.benKeyframeEditor = new KeyframeMaskEditor(this, container);
      this.addDOMWidget("keyframe_mask_editor", "BenKeyframeMaskEditor", container, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => 410,
        getMaxHeight: () => 410,
        getHeight: () => 410,
      });
      this.setSize([620, 560]);
    };

    const onExecuted = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (message) {
      onExecuted?.apply(this, arguments);
      this.benKeyframeEditor?.updateFromExecution(message);
    };

    const onSerialize = nodeType.prototype.onSerialize;
    nodeType.prototype.onSerialize = function (workflowNode) {
      return onSerialize?.apply(this, arguments);
    };
  },
});
