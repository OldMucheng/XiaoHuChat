"""QQ webhook helper functions and pending media state."""

from __future__ import annotations

import os
import threading
import time

from config import CQ_IMAGE_MODE
from attachment_service import resolve_public_url
from media_intent import (
    wants_followup_file,
    wants_image_document_task,
    wants_image_generation,
    wants_image_recognition,
    wants_programmatic_plot,
)


def wrap_message(user_id: int, text: str, master_qq: int = 0, master_nick: str = "", nickname: str = "",
                 user_reference: str = "主人", friend_reference: str = "主人的朋友") -> str:
    if master_qq and user_id == master_qq:
        return f"（你的{user_reference}{master_nick or user_reference}来找你了）{text}"
    display = nickname or str(user_id)
    return f"（说话的是{friend_reference}「{display}」）{text}"


def build_image_cq_codes(image_paths: list[str]) -> str:
    if not image_paths:
        return ""
    parts = []
    mode = CQ_IMAGE_MODE
    for path in image_paths:
        if not path or not os.path.isfile(path):
            continue
        url = resolve_public_url(path)
        if mode == "path":
            parts.append(f"[CQ:image,file={os.path.abspath(path)}]")
        elif mode == "file":
            file_uri = os.path.abspath(path).replace(os.sep, "/")
            parts.append(f"[CQ:image,file=file:///{file_uri}]")
        elif url is not None:
            parts.append(f"[CQ:image,url={url}]")
    return "\n" + "\n".join(parts) if parts else ""


def build_file_cq_codes(file_paths: list[str]) -> str:
    if not file_paths:
        return ""
    parts = []
    for path in file_paths:
        url = resolve_public_url(path)
        if url is None:
            continue
        fname = os.path.basename(path)
        parts.append(f"[CQ:file,url={url},name={fname}]")
    return "\n" + "\n".join(parts) if parts else ""


_pending_file_tasks: dict[str, tuple[float, str]] = {}
_pending_file_task_lock = threading.Lock()
_pending_image_questions: dict[str, tuple[float, str]] = {}
_pending_image_lock = threading.Lock()
_pending_image_doc_tasks: dict[str, tuple[float, str]] = {}
_pending_image_doc_lock = threading.Lock()
_group_user_images: dict[str, str] = {}
_group_user_images_lock = threading.Lock()


def _pending_image_key(group_id: int, user_id: int) -> str:
    return f"grp_{group_id}_{user_id}"


def remember_group_user_image(group_id: int, user_id: int, image_path: str):
    with _group_user_images_lock:
        _group_user_images[_pending_image_key(group_id, user_id)] = image_path


def get_group_user_image(group_id: int, user_id: int) -> str:
    with _group_user_images_lock:
        path = _group_user_images.get(_pending_image_key(group_id, user_id), "")
    return path if path and os.path.isfile(path) else ""


def remember_pending_file_task(session_key: str, task: str):
    now = time.time()
    with _pending_file_task_lock:
        _pending_file_tasks[session_key] = (now, task)
        stale = [k for k, (ts, _) in _pending_file_tasks.items() if now - ts > 300]
        for k in stale:
            del _pending_file_tasks[k]


def pop_pending_file_task(session_key: str) -> str:
    with _pending_file_task_lock:
        ts, task = _pending_file_tasks.pop(session_key, (0, ""))
    if time.time() - ts < 300:
        return task
    return ""


def remember_pending_image_question(group_id: int, user_id: int, question: str):
    now = time.time()
    with _pending_image_lock:
        _pending_image_questions[_pending_image_key(group_id, user_id)] = (now, question)
        stale = [k for k, (ts, _) in _pending_image_questions.items() if now - ts > 120]
        for k in stale:
            del _pending_image_questions[k]


def pop_pending_image_question(group_id: int, user_id: int) -> str:
    key = _pending_image_key(group_id, user_id)
    with _pending_image_lock:
        ts, question = _pending_image_questions.pop(key, (0, ""))
    if time.time() - ts < 90:
        return question
    return ""


def remember_pending_image_doc_task(session_key: str, task: str):
    now = time.time()
    with _pending_image_doc_lock:
        _pending_image_doc_tasks[session_key] = (now, task)
        stale = [k for k, (ts, _) in _pending_image_doc_tasks.items() if now - ts > 300]
        for k in stale:
            del _pending_image_doc_tasks[k]


def pop_pending_image_doc_task(session_key: str) -> str:
    with _pending_image_doc_lock:
        ts, task = _pending_image_doc_tasks.pop(session_key, (0, ""))
    if time.time() - ts < 300:
        return task
    return ""


def extract_napcat_file_data(resp: dict | None) -> dict:
    if not isinstance(resp, dict):
        return {}
    data = resp.get("data", resp)
    return data if isinstance(data, dict) else {}
