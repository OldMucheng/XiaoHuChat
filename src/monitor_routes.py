"""Execution and operation log monitor routes."""

from __future__ import annotations

import os

from fastapi import APIRouter
from fastapi.responses import FileResponse, HTMLResponse

from config import WEB_DIR
from log_store import exec_log, op_log, validation_log


router = APIRouter()


@router.get("/monitor")
def monitor_redirect():
    try:
        return FileResponse(os.path.join(WEB_DIR, "exec_log.html"))
    except FileNotFoundError:
        return HTMLResponse("<h2>exec_log.html not found</h2>", status_code=404)


@router.get("/exec-log")
def get_exec_log(session_id: str = "", limit: int = 50, error_only: bool = False):
    sid = session_id or None
    entries = exec_log.list(limit=min(limit, 200), session_id=sid, error_only=error_only)
    return {
        "stats": exec_log.stats(),
        "entries": [
            {
                "id": e.id,
                "timestamp": e.timestamp,
                "session_id": e.session_id,
                "code": e.code[:300],
                "stdout": e.stdout[:300] if e.stdout else "",
                "stderr": e.stderr[:200] if e.stderr else "",
                "error": e.error,
                "exit_code": e.exit_code,
                "elapsed_ms": e.elapsed_ms,
            }
            for e in entries
        ],
    }


@router.get("/exec-log/page")
def exec_log_page():
    try:
        return FileResponse(os.path.join(WEB_DIR, "exec_log.html"))
    except FileNotFoundError:
        return HTMLResponse("<h2>exec_log.html not found</h2>", status_code=404)


@router.get("/validation-log")
def get_validation_log(session_id: str = "", limit: int = 50, error_only: bool = False):
    sid = session_id or None
    entries = validation_log.list(limit=min(limit, 200), session_id=sid, error_only=error_only)
    return {
        "stats": validation_log.stats(),
        "entries": [
            {
                "id": e.id,
                "timestamp": e.timestamp,
                "session_id": e.session_id,
                "filepath": e.filepath,
                "filetype": e.filetype,
                "ok": e.ok,
                "stdout": e.stdout[:300] if e.stdout else "",
                "stderr": e.stderr[:200] if e.stderr else "",
                "error": e.error,
                "skipped": e.skipped or "",
                "elapsed_ms": e.elapsed_ms,
            }
            for e in entries
        ],
    }


@router.get("/op-log")
def get_op_log(session_id: str = "", limit: int = 50, op_type: str = "",
               tool_name: str = "", error_only: bool = False):
    sid = session_id or None
    ot = op_type or None
    tn = tool_name or None
    entries = op_log.list(limit=min(limit, 200), session_id=sid,
                          op_type=ot, tool_name=tn, error_only=error_only)
    return {
        "stats": op_log.stats(),
        "entries": [
            {
                "id": e.id,
                "timestamp": e.timestamp,
                "session_id": e.session_id,
                "op_type": e.op_type,
                "tool_name": e.tool_name,
                "summary": e.summary,
                "detail": e.detail[:300],
                "result_ok": e.result_ok,
                "elapsed_ms": e.elapsed_ms,
            }
            for e in entries
        ],
    }
