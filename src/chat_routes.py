"""Web chat, upload, and session routes."""

from __future__ import annotations

import json
import os
import re

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from attachment_service import (
    ChatRequest,
    ResetRequest,
    build_web_attachment_context,
    chat_attachments,
    is_image_file,
    resolve_public_url,
    safe_upload_filename,
)
from config import FILES_DIR
from logger import log


def create_chat_router(manager, file_max_size_mb: int, file_chunk_threshold_kb: int) -> APIRouter:
    router = APIRouter()

    @router.post("/session")
    def create_session():
        sid = manager.create()
        log.api_request(sid, "/session", "POST")
        return {"session_id": sid}

    @router.post("/upload")
    async def upload_file(session_id: str = Form(...), file: UploadFile = File(...)):
        if not session_id or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", session_id):
            raise HTTPException(status_code=400, detail="session_id 无效")

        raw_name = file.filename or "uploaded_file"
        fname = safe_upload_filename(raw_name)
        upload_dir = os.path.join(FILES_DIR, session_id, "uploads")
        os.makedirs(upload_dir, exist_ok=True)

        stem, ext = os.path.splitext(fname)
        save_path = os.path.join(upload_dir, fname)
        counter = 1
        while os.path.exists(save_path):
            fname = f"{stem}_{counter}{ext}"
            save_path = os.path.join(upload_dir, fname)
            counter += 1

        max_bytes = file_max_size_mb * 1024 * 1024
        size = 0
        try:
            with open(save_path, "wb") as out:
                while chunk := await file.read(1024 * 1024):
                    size += len(chunk)
                    if size > max_bytes:
                        out.close()
                        try:
                            os.remove(save_path)
                        except OSError:
                            pass
                        raise HTTPException(status_code=413, detail=f"文件超过 {file_max_size_mb} MB")
                    out.write(chunk)
        finally:
            await file.close()

        rel_path = os.path.relpath(save_path, os.path.join(FILES_DIR, session_id)).replace("\\", "/")
        return {
            "type": "image" if is_image_file(fname) else "file",
            "name": fname,
            "path": rel_path,
            "url": resolve_public_url(save_path),
            "size": size,
        }

    @router.post("/chat")
    def chat(req: ChatRequest):
        log.api_request(req.session_id, "/chat", "POST")
        bot = manager.get(req.session_id)
        context = build_web_attachment_context(
            req.session_id,
            bot,
            req.attachments,
            req.message,
            file_chunk_threshold_kb,
        )
        response = bot.chat(req.message + context)
        attachments = chat_attachments(bot)
        return {
            "response": response,
            "images": [a["url"] for a in attachments["images"]],
            "files": [a["url"] for a in attachments["files"]],
            "attachments": attachments,
        }

    @router.post("/chat/stream")
    def chat_stream(req: ChatRequest):
        log.api_request(req.session_id, "/chat/stream", "POST")
        bot = manager.get(req.session_id)

        def generate():
            for token in bot.chat_stream(req.message):
                yield f"data: {json.dumps({'token': token}, ensure_ascii=False)}\n\n"
            attachments = chat_attachments(bot)
            yield f"data: {json.dumps({'attachments': attachments}, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(generate(), media_type="text/event-stream")

    @router.post("/reset")
    def reset(req: ResetRequest):
        manager.reset(req.session_id)
        return {"status": "reset"}

    return router
