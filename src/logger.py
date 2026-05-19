"""Complete file-based logging for the 小狐 chatbot.

Writes timestamped, structured logs to logs/ directory with rotation.
Not a visualization system — logs are plain text for human inspection.

Log files:
  logs/xiaohu.log        — all events (main log, 10MB × 10 rotations)
  logs/sessions/          — per-session detailed logs

Usage:
  from logger import log
  log.info("message")
  log.llm_request(session_id, model, messages, tools_count)
  log.llm_response(session_id, content, tool_calls, elapsed_ms)
  log.tool_call(session_id, tool_name, code_preview, result_ok, elapsed_ms)
  log.ai_safety(session_id, language, is_safe, reason, elapsed_ms)
  log.execution(session_id, language, exit_code, elapsed_ms, error)
  log.session_create(session_id)
  log.session_destroy(session_id)
"""

import os
import time
import json
import threading
import logging
from logging.handlers import RotatingFileHandler
from dataclasses import dataclass, field

from config import LOG_DIR

MAIN_LOG_MAX_BYTES = 10 * 1024 * 1024  # 10 MB
MAIN_LOG_BACKUPS = 10


# ---------------------------------------------------------------------------
# Structured log entries (kept in sync with log_store for consistency)
# ---------------------------------------------------------------------------

@dataclass
class LogEntry:
    timestamp: float = field(default_factory=time.time)
    level: str = "INFO"
    category: str = ""       # llm / tool / safety / execution / session / system
    session_id: str = ""
    message: str = ""
    detail: dict | None = None

    def to_line(self) -> str:
        """Render as a single-line JSON string (machine-parseable)."""
        obj = {
            "ts": round(self.timestamp, 3),
            "lvl": self.level,
            "cat": self.category,
            "sid": self.session_id[:12] if self.session_id else "",
            "msg": self.message,
        }
        if self.detail:
            obj["det"] = self.detail
        return json.dumps(obj, ensure_ascii=False, default=str)


# ---------------------------------------------------------------------------
# File logger setup
# ---------------------------------------------------------------------------

class ChatLogger:
    """Thread-safe file logger with convenience methods for each event type."""

    def __init__(self):
        os.makedirs(LOG_DIR, exist_ok=True)
        self._lock = threading.Lock()

        # Root logger
        self._logger = logging.getLogger("xiaohu")
        self._logger.setLevel(logging.DEBUG)
        self._logger.handlers.clear()

        # Main log file (JSON lines, machine-parseable)
        main_path = os.path.join(LOG_DIR, "xiaohu.log")
        main_handler = RotatingFileHandler(
            main_path, maxBytes=MAIN_LOG_MAX_BYTES,
            backupCount=MAIN_LOG_BACKUPS, encoding="utf-8",
        )
        main_handler.setLevel(logging.DEBUG)
        main_handler.setFormatter(logging.Formatter("%(message)s"))
        self._logger.addHandler(main_handler)

        # Human-readable text log (for quick inspection)
        text_path = os.path.join(LOG_DIR, "xiaohu.txt")
        text_handler = RotatingFileHandler(
            text_path, maxBytes=MAIN_LOG_MAX_BYTES,
            backupCount=MAIN_LOG_BACKUPS, encoding="utf-8",
        )
        text_handler.setLevel(logging.DEBUG)
        text_handler.setFormatter(logging.Formatter(
            "%(asctime)s | %(levelname)-7s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        ))
        self._logger.addHandler(text_handler)

        # Console: warnings and above only
        console = logging.StreamHandler()
        console.setLevel(logging.WARNING)
        console.setFormatter(logging.Formatter(
            "[%(levelname)s] %(message)s"
        ))
        self._logger.addHandler(console)

    # ---- Raw log ----
    def _write(self, entry: LogEntry):
        level = getattr(logging, entry.level, logging.INFO)
        with self._lock:
            # Machine-parseable JSON line — uses the entry's actual level
            self._logger.log(level, entry.to_line())
            # Human-readable companion (via text handler, always DEBUG)
            detail_str = ""
            if entry.detail:
                detail_str = " | " + json.dumps(entry.detail, ensure_ascii=False, default=str)
            self._logger.debug(
                f"[{entry.category}] [{entry.session_id[:8] if entry.session_id else 'system'}] "
                f"{entry.message}{detail_str}"
            )

    # ---- Convenience methods ----

    def info(self, message: str, session_id: str = "", category: str = "system"):
        self._write(LogEntry(category=category, session_id=session_id, message=message, level="INFO"))

    def warning(self, message: str, session_id: str = "", category: str = "system"):
        self._write(LogEntry(category=category, session_id=session_id, message=message, level="WARN"))

    def error(self, message: str, session_id: str = "", category: str = "system"):
        self._write(LogEntry(category=category, session_id=session_id, message=message, level="ERROR"))

    def llm_request(self, session_id: str, model: str, message_count: int,
                    tools_count: int, estimated_tokens: int = 0):
        self._write(LogEntry(
            category="llm", session_id=session_id,
            message=f"LLM请求 → model={model}, messages={message_count}, tools={tools_count}, ~{estimated_tokens} tokens",
            detail={"model": model, "messages": message_count, "tools": tools_count, "est_tokens": estimated_tokens},
        ))

    def llm_response(self, session_id: str, finish_reason: str,
                     content_len: int, tool_calls: int, elapsed_ms: int):
        self._write(LogEntry(
            category="llm", session_id=session_id,
            message=f"LLM响应 ← reason={finish_reason}, content={content_len}chars, tool_calls={tool_calls}, {elapsed_ms}ms",
            detail={"finish_reason": finish_reason, "content_len": content_len,
                    "tool_calls": tool_calls, "elapsed_ms": elapsed_ms},
        ))

    def tool_call(self, session_id: str, tool_name: str, summary: str,
                  result_ok: bool, elapsed_ms: int, code_preview: str = ""):
        status = "OK" if result_ok else "FAIL"
        detail = {"tool": tool_name, "ok": result_ok, "elapsed_ms": elapsed_ms}
        if code_preview:
            detail["code"] = code_preview[:200]
        self._write(LogEntry(
            level="INFO" if result_ok else "WARN",
            category="tool", session_id=session_id,
            message=f"工具调用 [{tool_name}] {status} {elapsed_ms}ms — {summary}",
            detail=detail,
        ))

    def ai_safety(self, session_id: str, language: str, is_safe: bool,
                  reason: str, elapsed_ms: int):
        verdict = "SAFE" if is_safe else "BLOCKED"
        self._write(LogEntry(
            level="ERROR" if not is_safe else "INFO",
            category="safety", session_id=session_id,
            message=f"AI安全检测 [{language}] {verdict} {elapsed_ms}ms — {reason}",
            detail={"language": language, "safe": is_safe, "reason": reason, "elapsed_ms": elapsed_ms},
        ))

    def execution(self, session_id: str, language: str, exit_code: int,
                  elapsed_ms: int, error: str = "", cancelled: bool = False):
        status = "CANCELLED" if cancelled else ("OK" if exit_code == 0 else f"ERR({exit_code})")
        if cancelled:
            level = "WARN"
        elif exit_code != 0:
            level = "ERROR"
        else:
            level = "INFO"
        self._write(LogEntry(
            level=level, category="execution", session_id=session_id,
            message=f"代码执行 [{language}] {status} {elapsed_ms}ms" + (f" — {error}" if error else ""),
            detail={"language": language, "exit_code": exit_code, "elapsed_ms": elapsed_ms,
                    "error": error, "cancelled": cancelled},
        ))

    def session_create(self, session_id: str):
        self._write(LogEntry(category="session", session_id=session_id, message="会话创建"))

    def session_destroy(self, session_id: str, reason: str = ""):
        self._write(LogEntry(category="session", session_id=session_id,
                             message=f"会话销毁" + (f" — {reason}" if reason else "")))

    def api_request(self, session_id: str, endpoint: str, method: str = "POST"):
        self._write(LogEntry(category="api", session_id=session_id,
                             message=f"API请求 {method} {endpoint}"))

    def qq_event(self, session_id: str, event_type: str, user_id: int, group_id: int = 0):
        self._write(LogEntry(
            category="qq", session_id=session_id,
            message=f"QQ事件 {event_type} user={user_id}" + (f" group={group_id}" if group_id else ""),
            detail={"event_type": event_type, "user_id": user_id, "group_id": group_id},
        ))

    def correction(self, session_id: str, kinds: str, detail: str = ""):
        self._write(LogEntry(
            category="correction", session_id=session_id,
            message=f"行为纠正 [{kinds}]",
            detail={"kinds": kinds, "prompt": detail[:300]},
        ))


# Global singleton
log = ChatLogger()
