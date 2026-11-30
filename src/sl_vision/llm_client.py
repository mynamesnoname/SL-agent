"""OpenAI-compatible multimodal client for deepseek-flash loaded from .env."""
from __future__ import annotations

import base64
import json
import os
import re
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import openai

DEFAULT_ENV_PATH = Path("/Users/auhuf/code/sl-agent/.env")


def _extract_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from raw text or markdown code fences."""
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.S)
    if fence:
        return json.loads(fence.group(1))
    # Find outermost {...}
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return json.loads(cleaned[start : end + 1])
    raise ValueError(f"No JSON object found in model output: {cleaned[:300]}")


def _encode_image_b64(path: Path) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode("ascii")


class DeepSeekVisionClient:
    """Thin wrapper around deepseek-flash multimodal chat completions."""

    def __init__(self, env_path: Path = DEFAULT_ENV_PATH, timeout: float = 120.0):
        load_dotenv(env_path)
        api_key = os.environ.get("API_KEY")
        base_url = os.environ.get("BASE_URL")
        model = os.environ.get("MODEL", "deepseek-flash")
        if not api_key or not base_url:
            raise RuntimeError(f"Missing API_KEY or BASE_URL in {env_path}")
        self.model = model
        self.client = openai.OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)

    def chat_json(
        self,
        system_prompt: str,
        user_text: str,
        image_paths: list[Path],
        max_tokens: int = 8192,
        max_retries: int = 3,
    ) -> tuple[dict[str, Any], dict[str, Any], str]:
        """Send multimodal prompt and return (parsed_json, usage_dict, reasoning_text)."""
        content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
        for img_path in image_paths:
            b64 = _encode_image_b64(img_path)
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64}"},
            })

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ]

        last_err: Exception | None = None
        for attempt in range(max_retries):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_tokens=max_tokens,
                )
                msg = resp.choices[0].message
                finish_reason = resp.choices[0].finish_reason
                raw_content = msg.content or ""
                reasoning = getattr(msg, "reasoning_content", None) or ""
                if not raw_content.strip():
                    raise ValueError(f"Empty content (finish_reason={finish_reason}, reasoning_len={len(reasoning)})")
                parsed = _extract_json_object(raw_content)
                usage = {
                    "prompt_tokens": getattr(resp.usage, "prompt_tokens", 0) or 0,
                    "completion_tokens": getattr(resp.usage, "completion_tokens", 0) or 0,
                    "total_tokens": getattr(resp.usage, "total_tokens", 0) or 0,
                    "finish_reason": resp.choices[0].finish_reason,
                }
                return parsed, usage, reasoning
            except Exception as exc:
                last_err = exc
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"deepseek-flash call failed after {max_retries} attempts: {last_err}")
