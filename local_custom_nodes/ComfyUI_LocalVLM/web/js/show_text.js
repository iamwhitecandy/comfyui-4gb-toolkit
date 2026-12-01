import { app } from "../../scripts/app.js";
import { ComfyWidgets } from "../../scripts/widgets.js";

app.registerExtension({
  name: "LocalVLM.ShowTextPrompt",
  async beforeRegisterNodeDef(nodeType, nodeData, appInstance) {
    if (nodeData.name !== "ShowTextPrompt") return;

    const onExecuted = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (message) {
      onExecuted?.apply(this, arguments);
      const textArr = message?.text;
      const content = Array.isArray(textArr) ? textArr.join("\n") : String(textArr ?? "");

      let widget = this.widgets?.find((w) => w.name === "display_text");
      if (!widget) {
        widget = ComfyWidgets["STRING"](
          this,
          "display_text",
          ["STRING", { multiline: true }],
          appInstance
        ).widget;
        if (widget?.inputEl) {
          widget.inputEl.readOnly = true;
          widget.inputEl.style.opacity = "0.92";
          widget.inputEl.style.fontFamily = "monospace";
          widget.inputEl.style.fontSize = "12px";
        }
      }
      if (widget) {
        widget.value = content;
      }
      this.onResize?.(this.size);
    };
  },
});
