"""Thread-safe in-memory execution log store with ring-buffer eviction."""

import time
import threading
from collections import deque
from dataclasses import dataclass, field


MAX_ENTRIES = 500  # keep at most 500 log entries


@dataclass
class ExecLogEntry:
    timestamp: float
    session_id: str
    code: str
    stdout: str
    stderr: str
    error: str
    exit_code: int
    elapsed_ms: int
    # auto-generated
    id: int = 0


class ExecLogStore:
    """Ring-buffer store for code execution records. Thread-safe.

    Backed by a ``deque(maxlen=N)`` — appending past capacity automatically
    evicts the oldest entry in O(1), unlike list.pop(0) which was O(n).
    """

    def __init__(self, max_entries: int = MAX_ENTRIES):
        self._entries: deque[ExecLogEntry] = deque(maxlen=max_entries)
        self._lock = threading.Lock()
        self._counter = 0
        self._max = max_entries

    def add(self, entry: ExecLogEntry) -> int:
        with self._lock:
            self._counter += 1
            entry.id = self._counter
            self._entries.append(entry)  # deque auto-evicts oldest at maxlen
            return entry.id

    def list(self, limit: int = 50, session_id: str | None = None,
             error_only: bool = False) -> list[ExecLogEntry]:
        with self._lock:
            entries = list(self._entries)
        # Filter
        if session_id:
            entries = [e for e in entries if e.session_id == session_id]
        if error_only:
            entries = [e for e in entries if e.error or e.exit_code != 0]
        # Latest first
        entries.reverse()
        return entries[:limit]

    def stats(self) -> dict:
        with self._lock:
            total = len(self._entries)
            if total == 0:
                return {"total": 0, "errors": 0, "avg_ms": 0}
            errors = sum(1 for e in self._entries if e.error or e.exit_code != 0)
            avg_ms = sum(e.elapsed_ms for e in self._entries) // total
        return {
            "total": total,
            "errors": errors,
            "avg_ms": avg_ms,
        }


@dataclass
class ValidationLogEntry:
    timestamp: float
    session_id: str
    filepath: str
    filetype: str   # ".py" or ".c"
    ok: bool
    stdout: str
    stderr: str
    error: str
    skipped: str | None  # reason if skipped, None otherwise
    elapsed_ms: int
    id: int = 0


class ValidationLogStore:
    """Ring-buffer store for file validation records. Thread-safe.

    Same deque-based eviction as ExecLogStore.
    """

    def __init__(self, max_entries: int = MAX_ENTRIES):
        self._entries: deque[ValidationLogEntry] = deque(maxlen=max_entries)
        self._lock = threading.Lock()
        self._counter = 0
        self._max = max_entries

    def add(self, entry: ValidationLogEntry) -> int:
        with self._lock:
            self._counter += 1
            entry.id = self._counter
            self._entries.append(entry)  # deque auto-evicts oldest at maxlen
            return entry.id

    def list(self, limit: int = 50, session_id: str | None = None,
             error_only: bool = False) -> list[ValidationLogEntry]:
        with self._lock:
            entries = list(self._entries)
        if session_id:
            entries = [e for e in entries if e.session_id == session_id]
        if error_only:
            entries = [e for e in entries if not e.ok]
        entries.reverse()
        return entries[:limit]

    def stats(self) -> dict:
        with self._lock:
            total = len(self._entries)
            if total == 0:
                return {"total": 0, "errors": 0, "avg_ms": 0}
            errors = sum(1 for e in self._entries if not e.ok)
            avg_ms = sum(e.elapsed_ms for e in self._entries) // total if total else 0
        return {"total": total, "errors": errors, "avg_ms": avg_ms}


# Global singletons
exec_log = ExecLogStore()
validation_log = ValidationLogStore()


# ============================================================================
# Unified operation log — tracks every tool call, file read, and action
# ============================================================================

@dataclass
class OpLogEntry:
    timestamp: float
    session_id: str
    op_type: str       # "tool_call" | "code_extract" | "correction" | "file_read"
    tool_name: str     # "run_python" | "run_c" | "read_file_parallel" | ""
    summary: str       # one-line description (e.g. "生成 sin 曲线图", "编译 hello.c")
    detail: str        # arguments / code snippet / result summary
    result_ok: bool
    elapsed_ms: int
    id: int = 0


class OpLogStore:
    """Ring-buffer store for operation records. Thread-safe."""

    def __init__(self, max_entries: int = 1000):
        self._entries: deque[OpLogEntry] = deque(maxlen=max_entries)
        self._lock = threading.Lock()
        self._counter = 0
        self._max = max_entries

    def add(self, entry: OpLogEntry) -> int:
        with self._lock:
            self._counter += 1
            entry.id = self._counter
            self._entries.append(entry)
            return entry.id

    def list(self, limit: int = 50, session_id: str | None = None,
             op_type: str | None = None, tool_name: str | None = None,
             error_only: bool = False) -> list[OpLogEntry]:
        with self._lock:
            entries = list(self._entries)
        if session_id:
            entries = [e for e in entries if e.session_id == session_id]
        if op_type:
            entries = [e for e in entries if e.op_type == op_type]
        if tool_name:
            entries = [e for e in entries if e.tool_name == tool_name]
        if error_only:
            entries = [e for e in entries if not e.result_ok]
        entries.reverse()
        return entries[:limit]

    def stats(self) -> dict:
        with self._lock:
            total = len(self._entries)
            if total == 0:
                return {"total": 0, "errors": 0, "avg_ms": 0, "by_tool": {}, "by_type": {}}
            errors = sum(1 for e in self._entries if not e.result_ok)
            avg_ms = sum(e.elapsed_ms for e in self._entries) // total

            by_tool: dict[str, int] = {}
            by_type: dict[str, int] = {}
            for e in self._entries:
                if e.tool_name:
                    by_tool[e.tool_name] = by_tool.get(e.tool_name, 0) + 1
                by_type[e.op_type] = by_type.get(e.op_type, 0) + 1

        return {
            "total": total,
            "errors": errors,
            "avg_ms": avg_ms,
            "by_tool": by_tool,
            "by_type": by_type,
        }


op_log = OpLogStore()
