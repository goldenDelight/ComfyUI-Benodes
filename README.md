# Benodes for ComfyUI

A collection of custom ComfyUI nodes for local/OpenAI-compatible LLM calls, prompt handling, CLIP prompt-element scoring, workflow sanitising, image metadata, and video keyframe work.

## Installation

### ComfyUI Manager

Install **Benodes** from the manager once this repository has been registered, then restart ComfyUI.

### Manual install

Clone this repository into ComfyUI's `custom_nodes` folder and install its Python dependencies using the same embedded Python environment that runs ComfyUI:

```powershell
cd ComfyUI/custom_nodes
git clone https://github.com/YOUR-ACCOUNT/ComfyUI-Benodes.git
cd ComfyUI-Benodes
../../python_embeded/python.exe -m pip install -r requirements.txt
```

For other ComfyUI distributions, use that distribution's Python executable instead. Do not use a separate system Python environment.

## Dependencies

- ComfyUI supplies `torch` and its own `comfy` modules.
- `requirements.txt` supplies the external Python packages used by this pack.
- The LM Studio node imports and contacts LM Studio only when the node runs. ComfyUI can start normally while LM Studio is stopped; enter the model key manually in the node.
- The OpenAI-compatible nodes likewise contact their configured `base_url` only when the node runs.
- **Benodes CLIP Text Encode** extends [ComfyUI-smZNodes](https://github.com/shiimizu/ComfyUI_smZNodes). It is optional: the rest of Benodes loads without it.
- **CLIP Prompt Element Scores** requires a local Hugging Face-compatible CLIP model directory and `transformers`. Set the directory in the node's `model_path` field; no personal filesystem path is stored in this repository.

## Nodes

- LM Studio generation and structured-output nodes
- OpenAI-compatible vision and response nodes
- CLIP text encode with prompt expansion (optional smZNodes integration)
- CLIP prompt-element scoring
- Save Image with final prompt metadata
- Workflow sanitizer and PNG metadata tools
- SAM2-assisted video-keyframe tools

## Security and privacy

Never commit API keys, `.env` files, models, generated images, or personal ComfyUI settings. Configure network endpoints and credentials in your local ComfyUI workflows only.

## License

No license has been selected yet. Until one is added, the code is shared under the default copyright terms.
