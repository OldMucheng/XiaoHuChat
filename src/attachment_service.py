"""Attachment helpers shared by Web chat and QQ routes."""

from __future__ import annotations

import os
import re

from fastapi import HTTPException
from pydantic import BaseModel, Field

from config import FILES_DIR, IMAGES_DIR, PUBLIC_URL
from file_extractors import is_extractable_document
from media_intent import (
    INTENT_IMAGE_GENERATION,
    INTENT_IMAGE_QUESTION_ANSWER,
    INTENT_IMAGE_TO_DOC,
    MediaIntentInput,
    classify_media_intent,
)


class Attachment(BaseModel):
    type: str = "file"
    name: str
    path: str
    url: str = ""
    size: int = 0


class ChatRequest(BaseModel):
    session_id: str
    message: str
    attachments: list[Attachment] = Field(default_factory=list)


class ResetRequest(BaseModel):
    session_id: str


def resolve_public_url(local_path: str) -> str | None:
    if not local_path or not os.path.isfile(local_path):
        return None
    abspath = os.path.normcase(os.path.abspath(local_path))
    files_dir = os.path.normcase(os.path.abspath(FILES_DIR))
    images_dir = os.path.normcase(os.path.abspath(IMAGES_DIR))

    if abspath.startswith(files_dir + os.sep):
        rel = os.path.relpath(abspath, files_dir).replace("\\", "/")
        return f"{PUBLIC_URL}/files/{rel}"

    if abspath.startswith(images_dir + os.sep):
        fname = os.path.basename(abspath)
        return f"{PUBLIC_URL}/images/{fname}"

    return None


def safe_upload_filename(raw_name: str) -> str:
    name = os.path.basename(str(raw_name or "").replace("\\", "/")).strip()
    name = re.sub(r"[^\w.\-一-鿿]+", "_", name, flags=re.UNICODE).strip("._ ")
    if not name:
        return "uploaded_file"
    if len(name) <= 120:
        return name
    stem, ext = os.path.splitext(name)
    ext = ext[:20]
    return (stem[:120 - len(ext)] + ext) or "uploaded_file"


def is_image_file(name: str) -> bool:
    return os.path.splitext(str(name or "").lower())[1] in {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}


def attachment_payload(path: str) -> dict:
    url = resolve_public_url(path) or ""
    name = os.path.basename(path)
    return {
        "url": url,
        "name": name,
        "type": "image" if is_image_file(name) else "file",
    }


def chat_attachments(bot) -> dict:
    images = [attachment_payload(p) for p in bot.last_images if resolve_public_url(p)]
    files = [attachment_payload(p) for p in bot.last_files if resolve_public_url(p)]
    return {"images": images, "files": files}


def resolve_session_attachment(session_id: str, rel_path: str) -> str:
    session_dir = os.path.abspath(os.path.join(FILES_DIR, session_id))
    target = os.path.abspath(os.path.join(session_dir, rel_path.replace("\\", "/")))
    if target != session_dir and not target.startswith(session_dir + os.sep):
        raise HTTPException(status_code=400, detail="附件路径无效")
    if not os.path.isfile(target):
        raise HTTPException(status_code=404, detail="附件不存在")
    return target


def build_web_attachment_context(session_id: str, bot, attachments: list[Attachment], message: str, file_chunk_threshold_kb: int) -> str:
    if not attachments:
        return ""

    parts = ["\n\n（用户刚才在网页端上传了以下附件，已保存到当前会话文件夹："]
    for item in attachments:
        local_path = resolve_session_attachment(session_id, item.path)
        rel_path = os.path.relpath(local_path, os.path.join(FILES_DIR, session_id)).replace("\\", "/")
        name = item.name or os.path.basename(local_path)
        size = os.path.getsize(local_path)
        if is_image_file(name):
            bot.last_input_image = local_path
            decision = classify_media_intent(MediaIntentInput(message, has_image=True, has_file=False, file_name=name))
            if decision.intent in {INTENT_IMAGE_TO_DOC, INTENT_IMAGE_QUESTION_ANSWER}:
                hint = (
                    f"如果用户要求识别、提取、解题、整理为 Word/docx/文档/报告，必须先调用 "
                    f"analyze_image(image_path=\"{rel_path}\", question=\"...用户需求...\")，"
                    f"再继续按需求生成文档或答案，不要只回复识图文字。"
                )
            elif decision.intent == INTENT_IMAGE_GENERATION:
                hint = f"如果用户要求参考此图生成/改图/图生图，必须调用 generate_image 并把 image 参数设为 \"{rel_path}\"。"
            else:
                hint = (
                    f"如果用户要求识别/提取/分析图片内容，调用 analyze_image(image_path=\"{rel_path}\", question=\"...用户需求...\")；"
                    f"如果用户意图不明确，请先询问是要识别图片、整理成文档，还是参考图片生成新图。"
                )
            parts.append(f"\n- 图片「{name}」({size:,} 字节)，路径：{local_path}。{hint}")
        elif is_extractable_document(name):
            ext = os.path.splitext(name)[1].lower()
            if ext in {".docx", ".xlsx", ".xls", ".pdf"} or size > file_chunk_threshold_kb * 1024:
                parts.append(
                    f"\n- 文档「{name}」({size:,} 字节)，路径：{local_path}。"
                    f"必须先调用 read_file_parallel(filepath=\"{rel_path}\", task=\"...用户需求...\") 分段读取，再回答或生成结果。"
                )
            else:
                parts.append(
                    f"\n- 文本文件「{name}」({size:,} 字节)，路径：{local_path}。"
                    f"可以直接读取，也可以调用 read_file_parallel(filepath=\"{rel_path}\", task=\"...用户需求...\")。"
                )
        else:
            parts.append(f"\n- 文件「{name}」({size:,} 字节)，路径：{local_path}。如果需要处理，请先判断文件类型是否可读取。")
    parts.append("\n如果用户已经提出处理要求，请直接依据附件处理，不要只回复已收到。）")
    return "".join(parts)
