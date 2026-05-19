"""Doubao Seed vision client."""

from __future__ import annotations

import base64
import mimetypes
import os
import time

import httpx

from config import ARK_API_KEY, DOUBAO_VISION_MODEL


ARK_RESPONSES_ENDPOINT = "https://ark.cn-beijing.volces.com/api/v3/responses"
DEFAULT_DOUBAO_VISION_MODEL = "doubao-seed-2-0-mini-260428"


def _text_from_response(data: dict) -> str:
    text = data.get("output_text")
    if isinstance(text, str) and text.strip():
        return text.strip()

    parts: list[str] = []
    output = data.get("output")
    if isinstance(output, list):
        for item in output:
            if not isinstance(item, dict):
                continue
            content = item.get("content")
            if isinstance(content, list):
                for c in content:
                    if not isinstance(c, dict):
                        continue
                    t = c.get("text") or c.get("output_text")
                    if isinstance(t, str) and t.strip():
                        parts.append(t.strip())
    if parts:
        return "\n".join(parts)

    choices = data.get("choices")
    if isinstance(choices, list) and choices:
        msg = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}
        content = msg.get("content")
        if isinstance(content, str) and content.strip():
            return content.strip()

    raise ValueError("响应中未找到识图文本")


def _image_url(image_path_or_url: str) -> str:
    src = str(image_path_or_url or "").strip()
    if src.startswith(("http://", "https://", "data:")):
        return src
    mime = mimetypes.guess_type(src)[0] or "image/png"
    with open(src, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def analyze_doubao_image(
    image_path_or_url: str,
    question: str = "你看见了什么？",
    api_key: str | None = None,
    timeout: float = 120.0,
) -> dict:
    key = api_key or ARK_API_KEY
    if not key:
        return {"text": "", "error": "缺少 ARK_API_KEY，请在环境变量或 .env 中配置豆包 Ark API Key", "exit_code": -1, "_elapsed_s": 0}

    question = str(question or "你看见了什么？").strip() or "你看见了什么？"
    t0 = time.time()
    try:
        payload = {
            "model": DOUBAO_VISION_MODEL or DEFAULT_DOUBAO_VISION_MODEL,
            "input": [{
                "role": "user",
                "content": [
                    {"type": "input_image", "image_url": _image_url(image_path_or_url)},
                    {"type": "input_text", "text": question},
                ],
            }],
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
        }
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            resp = client.post(ARK_RESPONSES_ENDPOINT, headers=headers, json=payload)
            resp.raise_for_status()
            text = _text_from_response(resp.json())
        return {"text": text, "error": "", "exit_code": 0, "_elapsed_s": round(time.time() - t0, 1)}
    except Exception as exc:
        return {"text": "", "error": f"豆包识图失败: {type(exc).__name__}: {exc}", "exit_code": -1, "_elapsed_s": round(time.time() - t0, 1)}
