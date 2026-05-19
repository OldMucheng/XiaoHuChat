"""SandboxPool — pool of long-lived sandbox worker processes.

Replaces the old "spawn fresh subprocess + run SANDBOX_PREAMBLE" path in
executor.py. The pool is a singleton, owned by executor.py; ChatBot interacts
with it through executor.execute_python() which preserves the original
function signature.

Key design points:

  • Workers are started with multiprocessing's `spawn` context regardless of
    platform. spawn → cleanly minimal worker process; fork → would clone the
    server's already-loaded modules (anthropic SDK, FastAPI, etc.) into every
    worker for no reason.

  • Each worker handles up to MAX_TASKS_PER_WORKER tasks before the pool
    recycles it. This bounds the impact of:
      - sys.modules pollution by user code
      - atexit handlers registered by user code
      - any other process-global state we can't reliably reset

  • Cancellation is brutal-by-design: SandboxPool.cancel(session_id) calls
    Process.terminate() on the worker that owns that session. The worker dies,
    the parent's recv() raises EOFError, the pool replaces the worker. This
    avoids any need for cooperative cancellation inside the worker.

  • The pool tracks (session_id → WorkerHandle) only WHILE a task is in flight.
    Outside of that window, session_id is unknown to the pool, so cancel() on
    an idle session is a no-op (returns False).
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import queue
import threading
import time
from typing import Any

from config import SANDBOX_MAX_TASKS_PER_WORKER, SANDBOX_READY_TIMEOUT, SANDBOX_WORKERS

logger = logging.getLogger("sandbox_pool")

# ---------------------------------------------------------------------------
# Tunables
# ---------------------------------------------------------------------------
DEFAULT_N_WORKERS = SANDBOX_WORKERS
MAX_TASKS_PER_WORKER = SANDBOX_MAX_TASKS_PER_WORKER
WORKER_READY_TIMEOUT = SANDBOX_READY_TIMEOUT
WORKER_RECV_GRACE = 5.0       # extra seconds beyond task timeout before we kill


# ---------------------------------------------------------------------------
# WorkerHandle — wraps one Process + one Pipe
# ---------------------------------------------------------------------------
class WorkerHandle:
    """A single sandbox worker process. Created/destroyed by SandboxPool."""

    def __init__(self, slot: int, ctx: Any):
        self.slot = slot                           # stable index into pool.workers
        self._ctx = ctx
        self.process: mp.Process | None = None
        self.parent_conn = None                    # multiprocessing.Connection
        self.task_count: int = 0
        self.alive: bool = False
        self._task_lock = threading.Lock()         # serializes cancel() vs execute() recycle

    def start(self) -> None:
        from sandbox_worker import worker_main
        parent_conn, child_conn = self._ctx.Pipe(duplex=True)
        proc = self._ctx.Process(
            target=worker_main,
            args=(child_conn,),
            name=f"sbx-worker-{self.slot}",
            daemon=True,                           # die with the parent
        )
        proc.start()
        # The child end of the Pipe is unused in the parent — close to avoid
        # holding an extra fd. (The OS gives the child its own copy anyway.)
        try:
            child_conn.close()
        except Exception:
            pass

        self.process = proc
        self.parent_conn = parent_conn

        # Wait for "ready" handshake — confirms setup_sandbox() finished
        try:
            if self.parent_conn.poll(WORKER_READY_TIMEOUT):
                msg = self.parent_conn.recv()
                if isinstance(msg, dict) and msg.get("type") == "ready":
                    self.alive = True
                    logger.info(f"worker[{self.slot}] ready (pid={msg.get('pid')})")
                    return
        except (EOFError, OSError):
            pass

        # No handshake — worker is broken; kill it
        self._kill_proc()
        raise RuntimeError(f"worker[{self.slot}] failed to send ready handshake")

    def is_healthy(self) -> bool:
        return (
            self.alive
            and self.process is not None
            and self.process.is_alive()
        )

    def execute(self, task: dict, total_timeout: float | None,
                progress_cb=None) -> dict:
        """Send task, wait for response.

        When progress_cb is provided, the worker sends periodic progress
        messages (every ~30s) which are forwarded to progress_cb(elapsed_s).
        This enables long-running-task heartbeats.

        When total_timeout is None, block indefinitely until the worker responds
        or dies. Otherwise poll with the given timeout + grace period.

        On any IPC error or worker death, returns an error result dict and
        leaves the WorkerHandle marked dead. The pool will replace it.
        """
        if not self.is_healthy() or self.parent_conn is None:
            return _error_result(task.get("id", ""), "worker not alive")

        try:
            self.parent_conn.send(task)
        except (BrokenPipeError, OSError) as e:
            self.alive = False
            return _error_result(task.get("id", ""), f"send failed: {e}")

        t0 = time.time()

        try:
            while True:
                # --- Determine poll timeout ---
                if total_timeout is None:
                    # No overall timeout, but if progress_cb is set we wake every
                    # 30s to check for progress messages (or to report "still running"
                    # from the parent side as a fallback).
                    poll_sec = 30.0 if progress_cb else None
                else:
                    remaining = (total_timeout + WORKER_RECV_GRACE
                                 - (time.time() - t0))
                    if remaining <= 0:
                        self._kill_proc()
                        return _error_result(
                            task.get("id", ""),
                            f"代码执行超时（>{int(total_timeout)}秒），已自动终止。请检查是否有死循环。",
                        )
                    # Wake at most every 30s so we can forward progress
                    poll_sec = min(30.0, remaining) if progress_cb else remaining

                # --- Wait for a message ---
                if not self.parent_conn.poll(poll_sec):
                    # poll timed out — no message yet
                    if progress_cb:
                        progress_cb(time.time() - t0)
                    continue

                msg = self.parent_conn.recv()

                if isinstance(msg, dict) and msg.get("type") == "progress":
                    if progress_cb:
                        progress_cb(msg.get("elapsed", time.time() - t0))
                    continue

                if isinstance(msg, dict) and msg.get("type") == "result":
                    self.task_count += 1
                    return msg

                # Unexpected message format
                self.alive = False
                return _error_result(task.get("id", ""), "malformed worker response")

        except (EOFError, BrokenPipeError, OSError) as e:
            # Worker died — typically because cancel() called terminate()
            self.alive = False
            return _error_result(task.get("id", ""), f"worker died: {e}", cancelled=True)

    def _kill_proc(self) -> None:
        self.alive = False
        if self.process is None:
            return
        try:
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=3)
                if self.process.is_alive():
                    self.process.kill()
                    self.process.join(timeout=2)
        except Exception:
            pass
        try:
            if self.parent_conn is not None:
                self.parent_conn.close()
        except Exception:
            pass

    def shutdown(self) -> None:
        """Graceful shutdown — send 'shutdown' message, then kill if needed."""
        if self.parent_conn is not None and self.is_healthy():
            try:
                self.parent_conn.send({"type": "shutdown"})
                self.process.join(timeout=2)
            except Exception:
                pass
        self._kill_proc()


def _error_result(task_id: str, error: str, cancelled: bool = False) -> dict:
    return {
        "type": "result",
        "id": task_id,
        "stdout": "", "stderr": "",
        "error": error,
        "exit_code": -1,
        "images": [], "files": [],
        "_slow": False, "_elapsed_s": 0,
        "_cancelled": cancelled,
    }


# ---------------------------------------------------------------------------
# SandboxPool — main entry point used by executor.execute_python
# ---------------------------------------------------------------------------
class SandboxPool:
    """Pool of N persistent sandbox workers.

    Thread-safe. Multiple chatbot threads may call execute() concurrently;
    each one acquires an idle worker, runs its task, returns the worker to
    the pool. If concurrent demand exceeds N, callers block on the idle queue.
    """

    def __init__(self, n_workers: int = DEFAULT_N_WORKERS,
                 max_tasks_per_worker: int = MAX_TASKS_PER_WORKER):
        if n_workers < 1:
            n_workers = 1
        self.n_workers = n_workers
        self.max_tasks = max_tasks_per_worker

        # Force spawn so workers don't inherit the server's loaded modules
        self._ctx = mp.get_context("spawn")

        self._workers: list[WorkerHandle] = []
        self._idle_q: queue.Queue[int] = queue.Queue()

        self._lock = threading.Lock()
        self._sid_to_worker: dict[str, WorkerHandle] = {}     # active-task tracking
        self._cancel_requested: set[str] = set()

        self._closed = False
        self._init_workers()

    # ---- pool init / replacement ----
    def _init_workers(self) -> None:
        for slot in range(self.n_workers):
            self._spawn_into_slot(slot, append=True)

    def _spawn_into_slot(self, slot: int, append: bool = False) -> None:
        """Spawn a fresh worker into `slot`. Caller must NOT hold self._lock."""
        handle = WorkerHandle(slot, self._ctx)
        try:
            handle.start()
        except Exception as e:
            logger.error(f"failed to start worker[{slot}]: {e}")
            handle.alive = False
        if append:
            self._workers.append(handle)
        else:
            self._workers[slot] = handle
        if handle.is_healthy():
            self._idle_q.put(slot)
        else:
            # Even broken handles take their slot — we'll retry-replace on next checkout
            logger.warning(f"worker[{slot}] is dead at startup; will retry on checkout")

    def _replace_worker(self, slot: int) -> None:
        old = self._workers[slot]
        try:
            old._kill_proc()
        except Exception:
            pass
        self._spawn_into_slot(slot, append=False)

    # ---- main API ----
    def execute(
        self,
        code: str,
        *,
        files_dir: str = "",
        images_dir: str = "",
        session_id: str = "",
        timeout: float | None = None,
        project_dir: str = "",
        progress_cb=None,
    ) -> dict:
        """Execute `code` in an idle worker. Blocks until done or timeout.

        progress_cb, if provided, is called as progress_cb(elapsed_s) for every
        heartbeat message from the worker (every ~30s). This lets the caller
        surface "已运行 X 秒" updates to the user.

        Result dict matches executor.execute_python's contract:
            stdout, stderr, error, exit_code, images, files, _slow, _elapsed_s
        """
        if self._closed:
            return _error_result(session_id, "sandbox pool is closed")

        # ---- Acquire a worker ----
        slot = self._idle_q.get()                     # blocks if all busy

        # If the worker we just got is sick, replace it before using
        worker = self._workers[slot]
        if not worker.is_healthy():
            self._replace_worker(slot)
            # _spawn_into_slot puts the new slot back on idle_q, but we already
            # popped slot, so re-pop the same one
            try:
                self._idle_q.get_nowait()
            except queue.Empty:
                pass
            worker = self._workers[slot]
            if not worker.is_healthy():
                # Second failure → give up cleanly
                self._idle_q.put(slot)
                return _error_result(session_id, "worker spawn failed twice")

        # ---- Register (session_id → worker) so cancel() can find us ----
        with self._lock:
            self._cancel_requested.discard(session_id)
            if session_id:
                self._sid_to_worker[session_id] = worker

        task = {
            "type": "task",
            "id": session_id,
            "code": code,
            "images_dir": images_dir,
            "files_dir": files_dir,
            "project_dir": project_dir,
        }

        try:
            result = worker.execute(task, total_timeout=timeout, progress_cb=progress_cb)
        finally:
            with self._lock:
                if session_id and self._sid_to_worker.get(session_id) is worker:
                    del self._sid_to_worker[session_id]

        # ---- Cancel detection: worker died OR cancel flag set during run ----
        with self._lock:
            cancel_flag = session_id in self._cancel_requested
            self._cancel_requested.discard(session_id)

        if cancel_flag or result.get("_cancelled"):
            result["_cancelled"] = True
            if not result.get("error"):
                result["error"] = "代码执行被新命令覆盖（用户取消了当前操作）。"

        # ---- Worker recycling: dead, used too many times, or just killed for cancel ----
        # Hold _task_lock while recycling so cancel() can't kill a worker that has
        # already been reassigned to a different session.
        with worker._task_lock:
            if (not worker.is_healthy()
                    or worker.task_count >= self.max_tasks
                    or result.get("_cancelled")):
                self._replace_worker(slot)
            else:
                self._idle_q.put(slot)

        return result

    def cancel(self, session_id: str) -> bool:
        """Kill whatever worker is currently running session_id's task.

        Returns True if a kill actually happened. The worker's parent-side
        recv() will see EOFError and the execute() call will return with
        _cancelled=True. Pool will replace the killed worker afterward.

        Uses worker._task_lock to prevent killing a worker that has already
        finished its task and been reassigned to a different session.
        """
        with self._lock:
            self._cancel_requested.add(session_id)
            worker = self._sid_to_worker.get(session_id)
        if worker is None:
            return False

        # Acquire _task_lock to serialize with execute()'s finally block.
        # execute() holds _task_lock while returning the worker to the idle
        # queue — this ensures we don't kill a worker that just moved on.
        with worker._task_lock:
            with self._lock:
                # Re-check: worker may have finished between our first lookup
                # and acquiring _task_lock
                if self._sid_to_worker.get(session_id) is not worker:
                    return False
            try:
                worker._kill_proc()
                return True
            except Exception:
                return False

    def is_executing(self, session_id: str) -> bool:
        with self._lock:
            return session_id in self._sid_to_worker

    def stats(self) -> dict:
        with self._lock:
            return {
                "n_workers": self.n_workers,
                "alive_workers": sum(1 for w in self._workers if w.is_healthy()),
                "idle_workers": self._idle_q.qsize(),
                "active_sessions": len(self._sid_to_worker),
                "task_counts": [w.task_count for w in self._workers],
            }

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        for w in self._workers:
            try:
                w.shutdown()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Module-level singleton, lazily constructed
# ---------------------------------------------------------------------------
_pool: SandboxPool | None = None
_pool_lock = threading.Lock()


def get_pool() -> SandboxPool:
    """Lazy-construct the singleton. Safe to call from any thread."""
    global _pool
    if _pool is not None:
        return _pool
    with _pool_lock:
        if _pool is None:
            _pool = SandboxPool()
    return _pool


def shutdown_pool() -> None:
    """Tear down the pool (call on server shutdown for cleanliness)."""
    global _pool
    with _pool_lock:
        if _pool is not None:
            _pool.shutdown()
            _pool = None
