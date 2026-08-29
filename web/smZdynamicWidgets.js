import { app as _app } from "../../scripts/app.js";

const ids1 = new Set(["BenClipTextEncodeWithPrompt"]);
const widgets = ["mean_normalization", "multi_conditioning", "use_old_emphasis_implementation", "with_SDXL"];
const widgets_sdxl = ["ascore", "width", "height", "crop_w", "crop_h", "target_width", "target_height", "text_g", "text_l"];
const getSetWidgets = new Set(["parser", "with_SDXL"]);

const HIDDEN_TAG = "smZhidden";

const findWidgetByName = (node, name) => node.widgets.find((w) => w.name === name);
const findWidgetsByName = (node, name) => node.widgets.filter((w) => w.name.endsWith(name));

function round(number, increment = 10, offset = 0) {
  return Math.ceil((number - offset) / increment) * increment + offset;
}

function toggleWidget(node, widget, force) {
  if (!widget) return;

  widget.options[HIDDEN_TAG] ??= (
    widget.options.origType = widget.type,
    widget.options.origComputeSize = widget.computeSize,
    HIDDEN_TAG
  );

  const hide = force ?? (widget.type !== HIDDEN_TAG);
  widget.type = hide ? widget.options[HIDDEN_TAG] : widget.options.origType;

  if (hide) {
    widget.hidden = true;
  } else {
    delete widget.hidden;
  }

  widget.computeSize = hide ? () => [0, -3.3] : widget.options.origComputeSize;
  widget.linkedWidgets?.forEach((w) => toggleWidget(node, w, force));

  for (const el of ["inputEl", "input"]) {
    widget[el]?.classList?.toggle(HIDDEN_TAG, force);
  }

  const height = hide ? node.size[1] : Math.max(node.computeSize()[1], node.size[1]);
  node.setSize([node.size[0], height]);

  if (hide) {
    widget.computedHeight = 0;
  } else {
    delete widget.computedHeight;
  }
}

function toggleMenuOption(node, widget_arr, show) {
  const [widget_name, companion_widget_name] = Array.isArray(widget_arr) ? widget_arr : [widget_arr];
  const widgetsToToggle = companion_widget_name
    ? [findWidgetByName(node, widget_name)]
    : findWidgetsByName(node, widget_name);
  const hide = show !== undefined ? !show : undefined;

  widgetsToToggle.forEach((widget) => {
    toggleWidget(node, widget, hide);
    node.setDirtyCanvas(true);
  });
}

function widgetLogic(node, widget) {
  const wname = widget.name;
  const uoei = widgets[widgets.length - 2];

  if (wname.endsWith("parser")) {
    const in_comfy = widget?.value?.includes?.("comfy");
    toggleMenuOption(node, ["mean_normalization", wname], widget.value !== "comfy");
    toggleMenuOption(node, [uoei, wname], in_comfy ? false : findWidgetsByName(node, uoei)?.some((x) => x?.value));
  } else if (wname.endsWith("with_SDXL")) {
    toggleMenuOption(node, ["text", wname], !widget.value);
    toggleMenuOption(node, ["multi_conditioning", wname], !widget.value);

    if (!widget.value) {
      if (widget.init === false) {
        node.setSize([node.size[0], Math.max(100, round(node.size[1] / 1.5))]);
      }
    } else {
      widget.init = false;
    }

    for (const w of widgets_sdxl) {
      toggleMenuOption(node, [w, wname], widget.value);
    }

    if (widget.value && widget.type === HIDDEN_TAG) {
      toggleMenuOption(node, [widget.name, wname], true);
    }
  }
}

function applyWidgetLogic(node) {
  if (!node.widgets?.length) return;

  const uoei = widgets[widgets.length - 2];
  const in_comfy = findWidgetsByName(node, "parser")?.some((it) => it?.value?.includes?.("comfy"));
  const uoei_w = findWidgetByName(node, uoei);
  toggleMenuOption(node, [uoei, uoei], in_comfy ? false : uoei_w.value);

  for (const w of node.widgets) {
    for (const gsw of getSetWidgets) {
      if (!w.name.endsWith(gsw)) continue;
      widgetLogic(node, w);

      let val = w.value;
      Object.defineProperty(w, "value", {
        get() {
          return val;
        },
        set(newVal) {
          if (newVal !== val) {
            val = newVal;
            widgetLogic(node, w);
          }
        },
      });

      if (w.name.endsWith("with_SDXL")) {
        toggleMenuOption(node, ["with_SDXL", w.name]);
        w.init = true;
        toggleMenuOption(node, ["smZ_steps", w.name], false);
      }
    }
  }

  node.setSize([node.size[0], 220]);
}

function create_custom_option(content, callback) {
  return {
    content,
    callback: () => callback(),
  };
}

_app.registerExtension({
  name: "Comfy.Benodes.smZDynamicWidgets",

  init() {
    const style = document.createElement("style");
    style.appendChild(document.createTextNode(`.${HIDDEN_TAG} { hidden: "hidden"; display: none; }`));
    document.head.appendChild(style);
  },

  nodeCreated(node) {
    const nodeType = node.type || node.constructor?.type;
    if (!ids1.has(nodeType)) return;

    applyWidgetLogic(node);

    const getExtraMenuOptions = node.getExtraMenuOptions;
    node.getExtraMenuOptions = function (_, options) {
      const result = getExtraMenuOptions ? getExtraMenuOptions.apply(this, arguments) : undefined;
      const hiddenWidgets = node.widgets.filter((w) => w.type === HIDDEN_TAG);
      const parser = node.widgets.find((w) => w.name.endsWith("parser"));
      const in_comfy = parser?.value?.includes?.("comfy");

      let menuOptions = widgets.map((widget_name) =>
        create_custom_option(`Hide/show ${widget_name}`, toggleMenuOption.bind(this, node, widget_name))
      );
      menuOptions = menuOptions.filter(
        (w) =>
          (in_comfy && parser.value !== "comfy" && w.content.includes("mean_normalization")) ||
          (in_comfy && w.content.includes("with_SDXL")) ||
          !in_comfy ||
          w.content.includes("multi_conditioning")
      );

      const filteredOptions = options.filter(
        (option) => option === null || (option && !hiddenWidgets.some((w) => option.content.includes(`Convert ${w.name} to input`)))
      );
      options.splice(0, options.length, ...filteredOptions);
      options.splice(options.length - 1, 0, ...menuOptions);
      return result;
    };
  },
});
