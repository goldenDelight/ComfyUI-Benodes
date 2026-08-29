from __future__ import annotations

import requests

from .openai_vision import BenOpenAIVision


def _extract_text(response: dict) -> tuple[str, str]:
    answer: list[str] = []
    reasoning: list[str] = []
    for item in response.get("output", []):
        for content in item.get("content", []):
            text = content.get("text")
            if not text:
                continue
            if item.get("type") == "reasoning" or content.get("type") in {
                "reasoning_text",
                "summary_text",
            }:
                reasoning.append(str(text))
            else:
                answer.append(str(text))
    return "\n".join(answer), "\n".join(reasoning)


def _post(base_url: str, payload: dict, timeout_seconds: int) -> dict:
    response = requests.post(
        f"{base_url.rstrip('/')}/responses",
        json=payload,
        headers={"Authorization": "Bearer local", "Content-Type": "application/json"},
        timeout=timeout_seconds,
    )
    if not response.ok:
        raise RuntimeError(
            f"Responses server returned HTTP {response.status_code}: {response.text}"
        )
    return response.json()


def _generation_fields(max_tokens, reasoning_token_limit, temperature, top_p):
    total_tokens = max_tokens
    if reasoning_token_limit > 0:
        total_tokens += reasoning_token_limit
    return {
        "max_output_tokens": total_tokens,
        "thinking_budget_tokens": (
            -1 if reasoning_token_limit == 0 else reasoning_token_limit
        ),
        "temperature": temperature,
        "top_p": top_p,
        "store": True,
    }


def _common_inputs():
    return {
        "base_url": ("STRING", {"default": "http://127.0.0.1:1234/v1"}),
        "model": ("STRING", {"default": "Qwen-Image-Bench"}),
        "max_tokens": ("INT", {"default": 1024, "min": 1, "max": 16384}),
        "reasoning_token_limit": (
            "INT",
            {
                "default": 0,
                "min": 0,
                "max": 16384,
                "tooltip": "Maximum reasoning tokens. 0 means unlimited.",
            },
        ),
        "temperature": (
            "FLOAT",
            {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.05},
        ),
        "top_p": (
            "FLOAT",
            {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01},
        ),
        "timeout_seconds": (
            "INT",
            {"default": 900, "min": 10, "max": 7200, "step": 10},
        ),
    }


class BenOpenAIVisionResponse:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "user_prompt": (
                    "STRING",
                    {"multiline": True, "default": "Describe this image."},
                ),
                "system_prompt": (
                    "STRING",
                    {"multiline": True, "default": "You are a helpful vision assistant."},
                ),
                **_common_inputs(),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("Response", "Reasoning", "Response ID")
    FUNCTION = "evaluate"
    CATEGORY = "ComfyExpo/LLM"

    def evaluate(
        self,
        image,
        user_prompt,
        system_prompt,
        base_url,
        model,
        max_tokens,
        reasoning_token_limit,
        temperature,
        top_p,
        timeout_seconds,
    ):
        payload = {
            "model": model,
            "instructions": str(system_prompt),
            "input": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": BenOpenAIVision._prompt_text(user_prompt),
                        },
                        {
                            "type": "input_image",
                            "image_url": BenOpenAIVision._image_data_url(image),
                        },
                    ],
                }
            ],
            **_generation_fields(
                max_tokens, reasoning_token_limit, temperature, top_p
            ),
        }
        data = _post(base_url, payload, timeout_seconds)
        answer, reasoning = _extract_text(data)
        return answer, reasoning, str(data.get("id") or "")


class BenOpenAIResponseFollowUp:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "previous_response_id": (
                    "STRING",
                    {"default": "", "tooltip": "Response ID from the turn to continue."},
                ),
                "follow_up": (
                    "STRING",
                    {"multiline": True, "default": "Explain your score."},
                ),
                **_common_inputs(),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("Response", "Reasoning", "Response ID")
    FUNCTION = "follow_up"
    CATEGORY = "ComfyExpo/LLM"

    def follow_up(
        self,
        previous_response_id,
        follow_up,
        base_url,
        model,
        max_tokens,
        reasoning_token_limit,
        temperature,
        top_p,
        timeout_seconds,
    ):
        response_id = str(previous_response_id).strip()
        if not response_id:
            raise ValueError("previous_response_id is required")
        payload = {
            "model": model,
            "previous_response_id": response_id,
            "input": str(follow_up),
            **_generation_fields(
                max_tokens, reasoning_token_limit, temperature, top_p
            ),
        }
        data = _post(base_url, payload, timeout_seconds)
        answer, reasoning = _extract_text(data)
        return answer, reasoning, str(data.get("id") or "")


class BenOpenAIResponseTerminal:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "previous_response_id": ("STRING", {"default": ""}),
                **_common_inputs(),
            }
        }

    RETURN_TYPES = ()
    FUNCTION = "noop"
    CATEGORY = "ComfyExpo/LLM"

    def noop(self, **kwargs):
        return ()


NODE_CLASS_MAPPINGS = {
    "BenOpenAIVisionResponse": BenOpenAIVisionResponse,
    "BenOpenAIResponseFollowUp": BenOpenAIResponseTerminal,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BenOpenAIVisionResponse": "Benodes OpenAI Vision Response",
    "BenOpenAIResponseFollowUp": "Benodes Response Follow-Up Terminal",
}
