import { app } from "../../scripts/app.js";

const NODE_TYPE = "BenOpenAIResponseFollowUp";

function widget(node, name) {
  return node.widgets?.find((item) => item.name === name);
}

function hideWidget(item) {
  if (!item || item.__benHidden) return;
  item.__benHidden = true;
  item.type = "hidden";
  item.computeSize = () => [0, -4];
  item.hidden = true;
}

class ResponseTerminal {
  constructor(node, root) {
    this.node = node;
    this.root = root;
    this.busy = false;
    this.stopping = false;
    this.reader = null;
    this.imageData = null;
    this.imageName = "";
    this.build();
  }

  field(name) {
    return widget(this.node, name);
  }

  get(name) {
    return this.field(name)?.value;
  }

  set(name, value) {
    const item = this.field(name);
    if (item) item.value = value;
    this.node.setDirtyCanvas(true, true);
  }

  build() {
    this.root.style.cssText = "display:flex;flex-direction:column;gap:6px;width:100%;height:100%;font:12px ui-monospace,Consolas,monospace;color:#ddd;";

    const idRow = document.createElement("div");
    idRow.style.cssText = "display:flex;gap:5px;align-items:center;";
    const idLabel = document.createElement("span");
    idLabel.textContent = "response id";
    idLabel.style.cssText = "white-space:nowrap;color:#aaa;";
    this.idInput = document.createElement("input");
    this.idInput.value = this.get("previous_response_id") || "";
    this.idInput.placeholder = "resp_...";
    this.idInput.style.cssText = "flex:1;min-width:0;background:#171717;color:#ddd;border:1px solid #555;padding:4px;";
    this.idInput.addEventListener("change", () => this.set("previous_response_id", this.idInput.value.trim()));
    const clearConsoleButton = document.createElement("button");
    clearConsoleButton.textContent = "Clear console";
    clearConsoleButton.title = "Clear only the visible terminal text; retain the current response ID.";
    clearConsoleButton.addEventListener("click", () => this.clearConsole());
    const newSessionButton = document.createElement("button");
    newSessionButton.textContent = "New session";
    newSessionButton.title = "Clear the terminal and response ID so no prior conversation can continue.";
    newSessionButton.addEventListener("click", () => this.newSession());
    idRow.append(idLabel, this.idInput, clearConsoleButton, newSessionButton);

    this.transcript = document.createElement("div");
    this.transcript.style.cssText = "flex:1;min-height:250px;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere;background:#101010;border:1px solid #444;padding:8px;user-select:text;";
    this.transcript.textContent = "Paste a response ID, type a follow-up, and press Enter.\nShift+Enter inserts a newline.\n";

    const promptRow = document.createElement("div");
    promptRow.style.cssText = "display:flex;gap:5px;align-items:stretch;";
    this.prompt = document.createElement("textarea");
    this.prompt.placeholder = "follow-up";
    this.prompt.rows = 2;
    this.prompt.style.cssText = "flex:1;resize:vertical;background:#171717;color:#eee;border:1px solid #555;padding:6px;font:inherit;";
    this.prompt.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        this.send();
      }
    });
    this.prompt.addEventListener("paste", (event) => {
      const imageItem = [...(event.clipboardData?.items || [])].find((item) =>
        item.type.startsWith("image/")
      );
      if (imageItem) {
        event.preventDefault();
        this.attachFile(imageItem.getAsFile());
      }
    });
    this.sendButton = document.createElement("button");
    this.sendButton.textContent = "Send";
    this.sendButton.style.cssText = "width:58px;cursor:pointer;";
    this.sendButton.addEventListener("click", () => this.send());
    this.stopButton = document.createElement("button");
    this.stopButton.textContent = "Stop";
    this.stopButton.disabled = true;
    this.stopButton.style.cssText = "width:58px;cursor:pointer;color:#ff8888;";
    this.stopButton.addEventListener("click", () => this.stop());
    promptRow.append(this.prompt, this.sendButton, this.stopButton);

    const attachmentRow = document.createElement("div");
    attachmentRow.style.cssText = "display:flex;gap:5px;align-items:center;min-height:26px;";
    this.fileInput = document.createElement("input");
    this.fileInput.type = "file";
    this.fileInput.accept = "image/*";
    this.fileInput.style.display = "none";
    this.fileInput.addEventListener("change", () => this.attachFile(this.fileInput.files?.[0]));
    const attachButton = document.createElement("button");
    attachButton.textContent = "Attach image";
    attachButton.addEventListener("click", () => this.fileInput.click());
    this.attachmentLabel = document.createElement("span");
    this.attachmentLabel.textContent = "paste, drop, or choose an image";
    this.attachmentLabel.style.cssText = "flex:1;color:#888;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;";
    const clearButton = document.createElement("button");
    clearButton.textContent = "Clear";
    clearButton.addEventListener("click", () => this.clearAttachment());
    attachmentRow.append(attachButton, this.fileInput, this.attachmentLabel, clearButton);

    const blockComfyDrop = (event) => {
      // Windows commonly leaves DataTransferItem.type blank until drop. Test
      // for a file drag, not an image MIME type, and consume the event before
      // LiteGraph can interpret an image's embedded workflow metadata.
      if (!(event.dataTransfer?.types || []).includes("Files")) return;
      event.preventDefault();
      event.stopPropagation();
      event.stopImmediatePropagation();
      this.root.style.outline = "2px solid #58a6ff";
    };
    this.root.addEventListener("dragenter", blockComfyDrop, true);
    this.root.addEventListener("dragover", blockComfyDrop, true);
    this.root.addEventListener("dragleave", (event) => {
      event.stopPropagation();
      this.root.style.outline = "";
    }, true);
    this.root.addEventListener("drop", (event) => {
      event.preventDefault();
      event.stopPropagation();
      event.stopImmediatePropagation();
      this.root.style.outline = "";
      const file = [...(event.dataTransfer?.files || [])].find((item) => item.type.startsWith("image/"));
      if (file) {
        this.attachFile(file);
      }
    }, true);

    const settings = document.createElement("details");
    const summary = document.createElement("summary");
    summary.textContent = "settings";
    summary.style.cursor = "pointer";
    const settingsGrid = document.createElement("div");
    settingsGrid.style.cssText = "display:grid;grid-template-columns:auto 1fr;gap:4px 6px;padding-top:5px;";
    for (const [name, label] of [
      ["base_url", "base url"], ["model", "model"], ["max_tokens", "answer tokens"],
      ["reasoning_token_limit", "reasoning limit"], ["temperature", "temperature"],
      ["top_p", "top p"], ["timeout_seconds", "timeout sec"],
    ]) {
      const caption = document.createElement("span");
      caption.textContent = label;
      caption.style.color = "#aaa";
      const input = document.createElement("input");
      input.value = this.get(name);
      input.style.cssText = "min-width:0;background:#171717;color:#ddd;border:1px solid #555;padding:3px;";
      input.addEventListener("change", () => {
        const current = this.get(name);
        this.set(name, typeof current === "number" ? Number(input.value) : input.value);
      });
      settingsGrid.append(caption, input);
    }
    settings.append(summary, settingsGrid);

    this.root.append(idRow, this.transcript, attachmentRow, promptRow, settings);
  }

  attachFile(file) {
    if (!file || !file.type.startsWith("image/")) return;
    const reader = new FileReader();
    reader.addEventListener("load", () => {
      this.imageData = String(reader.result || "");
      this.imageName = file.name || "clipboard image";
      const size = (file.size / 1024 / 1024).toFixed(2);
      this.attachmentLabel.textContent = `${this.imageName} (${size} MB) attached`;
      this.attachmentLabel.style.color = "#7ee787";
    });
    reader.readAsDataURL(file);
  }

  clearAttachment() {
    this.imageData = null;
    this.imageName = "";
    this.fileInput.value = "";
    this.attachmentLabel.textContent = "paste, drop, or choose an image";
    this.attachmentLabel.style.color = "#888";
  }

  clearConsole() {
    this.transcript.replaceChildren();
  }

  newSession() {
    this.clearConsole();
    this.clearAttachment();
    this.prompt.value = "";
    this.idInput.value = "";
    this.set("previous_response_id", "");
    this.append("New session. Paste a response ID from a Vision Response node to begin.\n", "reasoning");
  }

  append(text, style = "") {
    const span = document.createElement("span");
    span.textContent = text;
    if (style === "user") span.style.color = "#8ecbff";
    if (style === "reasoning") span.style.color = "#888";
    if (style === "error") span.style.color = "#ff7777";
    this.transcript.appendChild(span);
    this.transcript.scrollTop = this.transcript.scrollHeight;
  }

  consume(event) {
    const type = event.type || "";
    if (type === "response.created") {
      const id = event.response?.id;
      if (id) this.updateId(id);
      return;
    }
    if (type === "response.output_text.delta") {
      this.append(event.delta || "");
      return;
    }
    if (type.includes("reasoning") && type.endsWith(".delta")) {
      this.append(event.delta || "", "reasoning");
      return;
    }
    if (type === "response.completed") {
      const id = event.response?.id;
      if (id) this.updateId(id);
      const usage = event.response?.usage;
      const hasAnswer = (event.response?.output || []).some((item) =>
        item.type === "message"
      );
      if (!hasAnswer && usage?.total_tokens && usage.total_tokens === 2048) {
        this.append(
          "\n[context exhausted at 2048 tokens; this was not a complete answer]\n",
          "error",
        );
      }
    }
  }

  updateId(id) {
    this.idInput.value = id;
    this.set("previous_response_id", id);
  }

  async send() {
    const text = this.prompt.value.trim();
    const previousId = this.idInput.value.trim();
    if (!text || this.busy) return;
    if (!previousId) {
      this.append("\n[response ID required]\n", "error");
      return;
    }
    this.busy = true;
    this.sendButton.disabled = true;
    this.stopButton.disabled = false;
    this.prompt.value = "";
    const attachedImage = this.imageData;
    this.append(`\n> ${text}${attachedImage ? `\n[image attached: ${this.imageName}]` : ""}\n`, "user");

    const reasoningLimit = Number(this.get("reasoning_token_limit"));
    const answerTokens = Number(this.get("max_tokens"));
    const payload = {
      model: this.get("model"),
      previous_response_id: previousId,
      input: attachedImage ? [
        {
          role: "user",
          content: [
            { type: "input_text", text },
            { type: "input_image", image_url: attachedImage },
          ],
        },
      ] : text,
      max_output_tokens: answerTokens + (reasoningLimit > 0 ? reasoningLimit : 0),
      thinking_budget_tokens: reasoningLimit === 0 ? -1 : reasoningLimit,
      temperature: Number(this.get("temperature")),
      top_p: Number(this.get("top_p")),
      stream: true,
      store: true,
    };

    try {
      const controller = new AbortController();
      this.controller = controller;
      const timeout = setTimeout(
        () => controller.abort(),
        Number(this.get("timeout_seconds")) * 1000,
      );
      const response = await fetch(`${String(this.get("base_url")).replace(/\/$/, "")}/responses`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: controller.signal,
      });
      clearTimeout(timeout);
      if (!response.ok) throw new Error(await response.text());
      const reader = response.body.getReader();
      this.reader = reader;
      const decoder = new TextDecoder();
      let buffer = "";
      while (true) {
        const { value, done } = await reader.read();
        buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
        const records = buffer.split(/\r?\n\r?\n/);
        buffer = records.pop() || "";
        for (const record of records) {
          for (const line of record.split(/\r?\n/)) {
            if (!line.startsWith("data:")) continue;
            const raw = line.slice(5).trim();
            if (!raw || raw === "[DONE]") continue;
            try { this.consume(JSON.parse(raw)); } catch { /* incomplete/non-JSON SSE */ }
          }
        }
        if (done) break;
      }
      this.append("\n");
      if (attachedImage === this.imageData) this.clearAttachment();
    } catch (error) {
      if (error?.name === "AbortError") {
        this.append("\n[stopped]\n", "error");
      } else {
        this.append(`\n[error] ${error.message || error}\n`, "error");
      }
    } finally {
      this.reader = null;
      this.controller = null;
      this.busy = false;
      this.sendButton.disabled = false;
      this.stopButton.disabled = true;
      this.prompt.focus();
    }
  }

  async stop() {
    if (!this.busy || this.stopping) return;
    this.stopping = true;
    this.stopButton.disabled = true;
    this.stopButton.textContent = "Stopping…";
    this.append("\n[stopping generation…]\n", "error");
    try {
      // Cancelling the active ReadableStream sends cancellation upstream. An
      // AbortController alone only stopped our local fetch consumer in LM
      // Studio's Responses implementation and left inference running.
      await this.reader?.cancel("user_stop");
      this.controller?.abort("user_stop");
      this.append("[generation aborted]\n", "reasoning");
    } catch (error) {
      this.append(`\n[STOP FAILED] ${error.message || error}\n`, "error");
    } finally {
      this.stopping = false;
      this.stopButton.textContent = "Stop";
    }
  }
}

app.registerExtension({
  name: "benodes.responseTerminal",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== NODE_TYPE) return;
    const original = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const result = original?.apply(this, arguments);
      for (const item of this.widgets || []) hideWidget(item);
      const container = document.createElement("div");
      this.addDOMWidget("response_terminal", "BenResponseTerminal", container, {
        serialize: false,
        hideOnZoom: false,
      });
      this.size = [560, 520];
      this.__benResponseTerminal = new ResponseTerminal(this, container);
      return result;
    };
  },
});
