"""Doubao SeedDream image generation client."""

from __future__ import annotations

import base64
import mimetypes
import os
import time
import uuid
from urllib.parse import urlparse

import httpx

from config import ARK_API_KEY, DOUBAO_IMAGE_MODEL


ARK_IMAGE_ENDPOINT = "https://ark.cn-beijing.volces.com/api/v3/images/generations"
DEFAULT_DOUBAO_IMAGE_MODEL = "doubao-seedream-5-0-260128"


def _image_url_from_response(data: dict) -> str:
    items = data.get("data")
    if isinstance(items, list) and items:
        first = items[0]
        if isinstance(first, dict):
            url = first.get("url")
            if isinstance(url, str) and url:
                return url
    url = data.get("url")
    if isinstance(url, str) and url:
        return url
    raise ValueError("响应中未找到图片URL")


def _extension_from_url(url: str) -> str:
    path = urlparse(url).path.lower()
    for ext in (".png", ".jpg", ".jpeg", ".webp"):
        if path.endswith(ext):
            return ext
    return ".png"


def _input_image_url(image_path_or_url: str) -> str:
    src = str(image_path_or_url or "").strip()
    if src.startswith(("http://", "https://", "data:")):
        return src
    mime = mimetypes.guess_type(src)[0] or "image/png"
    with open(src, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def generate_doubao_image(
    prompt: str,
    output_dir: str,
    api_key: str | None = None,
    size: str = "2K",
    image: str = "",
    timeout: float = 120.0,
) -> dict:
    key = api_key or ARK_API_KEY
    if not key:
        return {
            "images": [],
            "files": [],
            "error": "缺少 ARK_API_KEY，请在环境变量或 .env 中配置豆包 Ark API Key",
            "exit_code": -1,
            "_elapsed_s": 0,
        }

    prompt = str(prompt or "").strip()
    if not prompt:
        return {
            "images": [],
            "files": [],
            "error": "生图提示词为空",
            "exit_code": -1,
            "_elapsed_s": 0,
        }

    os.makedirs(output_dir, exist_ok=True)
    model = DOUBAO_IMAGE_MODEL or DEFAULT_DOUBAO_IMAGE_MODEL
    payload = {
        "model": model,
        "prompt": prompt[:4000],
        "sequential_image_generation": "disabled",
        "response_format": "url",
        "size": size or "2K",
        "stream": False,
        "watermark": False,
    }
    if image:
        payload["image"] = _input_image_url(image)
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {key}",
    }

    t0 = time.time()
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            resp = client.post(ARK_IMAGE_ENDPOINT, headers=headers, json=payload)
            resp.raise_for_status()
            image_url = _image_url_from_response(resp.json())
            img_resp = client.get(image_url)
            img_resp.raise_for_status()

        ext = _extension_from_url(image_url)
        path = os.path.join(output_dir, f"doubao_image_{uuid.uuid4().hex[:12]}{ext}")
        with open(path, "wb") as f:
            f.write(img_resp.content)

        return {
            "images": [path],
            "files": [],
            "error": "",
            "exit_code": 0,
            "stdout": f"图片已生成: {os.path.basename(path)}",
            "stderr": "",
            "_elapsed_s": round(time.time() - t0, 1),
        }
    except Exception as exc:
        return {
            "images": [],
            "files": [],
            "error": f"豆包生图失败: {type(exc).__name__}: {exc}",
            "exit_code": -1,
            "stdout": "",
            "stderr": "",
            "_elapsed_s": round(time.time() - t0, 1),
        }
