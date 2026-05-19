"""Sandbox worker — runs as a separate process, executes user code on demand.

Lifecycle:
  1. Parent spawns this process via multiprocessing.Process(target=worker_main).
  2. Worker calls setup_sandbox() ONCE — pays the matplotlib/scipy/sklearn import
     cost (1–3 s) up front instead of on every task.
  3. Worker enters a recv() loop on the Pipe. For each task:
       a. set_dirs(images_dir, files_dir)
       b. snapshot existing files in those dirs (for new-file detection)
       c. exec(user_code, fresh_globals) under captured stdout/stderr
       d. finalize_task() — auto-save unsaved figs, close all
       e. scan for new/modified files
       f. send result back through the Pipe
  4. On {"type": "shutdown"} or pipe EOF, worker exits cleanly.

Cancellation is handled at the parent side: parent calls Process.terminate()
on the worker, the Pipe goes to EOF, parent recv() raises EOFError, parent
spawns a replacement worker. The killed worker doesn't have to handle anything
gracefully — its process is gone.

The Pipe protocol uses Connection.send/recv which auto-pickles. Tasks are
plain dicts so this is portable across spawn/fork start methods.

v2 changes:
  - _snapshot / _scan_new switched from size-based to mtime-based detection.
    Previous behavior missed files where the LLM rewrote a template to a new
    file of equal byte length (common with .docx/.xlsx template overwrites).
    This brings sandbox_worker.py in sync with c_executor.py which fixed the
    same issue earlier. Same-size edits ARE now detected as changes.
  - MAX_IMAGE_SIZE bumped 5 MB → 10 MB.
  - MAX_FILE_SIZE  bumped 10 MB → 50 MB. Large generated docx/xlsx with many
    embedded charts (e.g. an academic paper with 12+ figures) sometimes broke
    the 10 MB ceiling and got silently dropped.
"""

from __future__ import annotations

import contextlib
import glob
import io
import os
import threading
import time
import traceback
from typing import Any

# Limits — kept in sync with executor.py
MAX_OUTPUT_INLINE = 5000
MAX_STDERR_LINES = 40
SLOW_THRESHOLD = 10
MAX_IMAGE_SIZE = 10 * 1024 * 1024     # was 5 MB
MAX_FILE_SIZE = 50 * 1024 * 1024      # was 10 MB


def _snapshot(dirs: list[str]) -> dict[str, float]:
    """Record existing file mtimes so we can detect new/modified ones afterward.

    Uses mtime (not size) because same-size edits ARE changes — e.g. rewriting
    a template .docx to a new one of equal size, or overwriting a CSV with a
    refreshed dataset of identical row count. This matches c_executor.py's fix
    for the same issue.

    Scans recursively so files in project_dir subdirectories are captured.

    Returns dict[abs_path -> mtime_seconds]. Missing/unstattable files map to -1.0.
    """
    snap: dict[str, float] = {}
    for d in dirs:
        if not d:
            continue
        for fpath in glob.glob(os.path.join(d, "**", "*"), recursive=True):
            if not os.path.isfile(fpath):
                continue
            try:
                snap[fpath] = os.path.getmtime(fpath)
            except OSError:
                snap[fpath] = -1.0
    return snap


def _scan_new(dirs_with_limits: list[tuple[str, int]],
              before: dict[str, float]) -> list[list[str]]:
    """For each (dir, max_size) pair, return new/changed files (mtime-based).

    A file is "new/changed" if it's not in `before` OR its mtime differs.
    Files larger than max_size are skipped — they're returned as nothing
    rather than as a partial result, since downstream truncation would
    misrepresent the file.

    Scans recursively so files in project_dir subdirectories are captured.
    """
    out: list[list[str]] = []
    for d, max_size in dirs_with_limits:
        collected: list[str] = []
        if d:
            for fpath in glob.glob(os.path.join(d, "**", "*"), recursive=True):
                if not os.path.isfile(fpath):
                    continue
                try:
                    fsize = os.path.getsize(fpath)
                    fmtime = os.path.getmtime(fpath)
                except OSError:
                    continue
                if fsize > max_size:
                    continue
                old = before.get(fpath)
                if old is None or old != fmtime:
                    collected.append(fpath)
        out.append(collected)
    return out


def _truncate_stderr(stderr: str) -> str:
    """Match executor.format_result's stderr trimming."""
    lines = stderr.split("\n")
    if len(lines) > MAX_STDERR_LINES:
        lines = lines[:3] + ["...(中间省略)"] + lines[-(MAX_STDERR_LINES - 3):]
    return "\n".join(lines)


def _run_one_task(task: dict, runtime) -> dict:
    """Execute a single task and return a result dict.

    `runtime` is the imported sandbox_runtime module — passed in to avoid the
    extra `global` declarations that would otherwise litter this function.
    """
    code = task.get("code", "")
    images_dir = os.path.abspath(task.get("images_dir", "")) if task.get("images_dir") else ""
    files_dir = os.path.abspath(task.get("files_dir", "")) if task.get("files_dir") else ""
    project_dir = task.get("project_dir", "")

    # Resolve to absolute paths BEFORE set_dirs changes CWD.
    # set_dirs chdirs into the project directory, which would break
    # relative-path glob scans in _snapshot / _scan_new.
    runtime.set_dirs(images_dir, files_dir, project_dir)

    before = _snapshot([d for d in (images_dir, files_dir) if d])

    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    exit_code = 0
    error_msg = ""
    t0 = time.time()

    user_globals = runtime.make_user_globals()

    try:
        with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
            try:
                compiled = compile(code, "<user>", "exec")
                exec(compiled, user_globals)
            except SystemExit as e:
                ec = e.code
                exit_code = ec if isinstance(ec, int) else (0 if ec is None else 1)
            except KeyboardInterrupt:
                # Should not happen unless the parent sent SIGINT; treat as clean cancel
                exit_code = -1
                error_msg = "执行被中断"
            except BaseException as e:
                # Print traceback to stderr buffer so the LLM sees it
                traceback.print_exc(file=stderr_buf)
                exit_code = 1
                error_msg = f"{type(e).__name__}: {e}"
    finally:
        # Always run finalize, even on failure — auto-saves any unsaved figs
        try:
            runtime.finalize_task()
        except Exception:
            pass

    elapsed = time.time() - t0

    images, files = _scan_new(
        [(images_dir, MAX_IMAGE_SIZE), (files_dir, MAX_FILE_SIZE)],
        before,
    )

    # When images_dir is a subdirectory of files_dir (project_dir mode),
    # both scans capture the same files. Filter so images only contain
    # actual image files and the files list is deduplicated.
    _IMAGE_EXTS = frozenset({'.png', '.jpg', '.jpeg', '.gif', '.svg',
                              '.pdf', '.bmp', '.webp', '.tiff', '.tif'})
    images_filtered = [p for p in images
                       if os.path.splitext(p)[1].lower() in _IMAGE_EXTS]
    images_set = set(images_filtered)
    files = [f for f in files if f not in images_set]

    stdout_text = stdout_buf.getvalue().strip()[:MAX_OUTPUT_INLINE]
    stderr_text = _truncate_stderr(stderr_buf.getvalue().strip())[:MAX_OUTPUT_INLINE]

    return {
        "type": "result",
        "id": task.get("id", ""),
        "stdout": stdout_text,
        "stderr": stderr_text,
        "error": error_msg,
        "exit_code": exit_code,
        "images": images_filtered,
        "files": files,
        "_slow": elapsed > SLOW_THRESHOLD,
        "_elapsed_s": round(elapsed, 1),
        # Echoed back so the caller / format_result can show the LLM where
        # its files landed — needed for multi-call project continuity.
        "_project_dir": project_dir,
    }


def worker_main(child_conn: Any) -> None:
    """Entry point — spawned by SandboxPool.

    Imports sandbox_runtime, calls setup_sandbox(), then loops on child_conn
    until shutdown or EOF.
    """
    # On Windows, Python defaults to the system ANSI code page (e.g. GBK on
    # Chinese Windows) for console output.  Characters like ✓ (✓) cause
    # UnicodeEncodeError.  Reconfigure stdout/stderr to UTF-8 early, before any
    # import or setup code tries to print non-ASCII text.
    import sys as _sys
    for _stream in (_sys.stdout, _sys.stderr):
        try:
            if hasattr(_stream, "reconfigure"):
                _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    # Import is deliberately INSIDE worker_main so that on `spawn` start method
    # the import cost is paid by the worker process, not duplicated in the parent.
    import sandbox_runtime as runtime
    runtime.setup_sandbox()

    # Signal readiness so the parent can mark this worker as live
    try:
        child_conn.send({"type": "ready", "pid": os.getpid()})
    except Exception:
        return

    while True:
        try:
            task = child_conn.recv()
        except (EOFError, ConnectionError, OSError):
            return

        if not isinstance(task, dict):
            continue
        kind = task.get("type")
        if kind == "shutdown":
            return
        if kind != "task":
            continue

        # Heartbeat thread: sends progress every 30s so the parent can report
        # "已运行 X 秒" to the user for long-running tasks.
        _stop_hb = threading.Event()
        _task_start = time.time()

        def _heartbeat():
            while not _stop_hb.is_set():
                _stop_hb.wait(30.0)
                if not _stop_hb.is_set():
                    try:
                        child_conn.send({
                            "type": "progress",
                            "elapsed": time.time() - _task_start,
                        })
                    except Exception:
                        break

        _hb_thread = threading.Thread(target=_heartbeat, daemon=True)
        _hb_thread.start()

        try:
            result = _run_one_task(task, runtime)
        except BaseException as e:
            # Last-ditch — should never reach here because _run_one_task itself
            # has a broad except. If it does, send a synthetic error result so
            # the parent doesn't deadlock waiting for a response.
            result = {
                "type": "result",
                "id": task.get("id", ""),
                "stdout": "", "stderr": "",
                "error": f"worker内部异常: {type(e).__name__}: {e}",
                "exit_code": -1,
                "images": [], "files": [],
                "_slow": False, "_elapsed_s": 0,
                "_project_dir": task.get("project_dir", ""),
            }
        finally:
            _stop_hb.set()

        try:
            child_conn.send(result)
        except (BrokenPipeError, OSError):
            return


if __name__ == "__main__":
    # Allow running this file directly for debugging:
    #    python sandbox_worker.py
    # → reads pickled tasks from stdin (length-prefixed), writes results to stdout.
    # Useful when the SandboxPool's spawn/Pipe path needs to be bypassed.
    import struct
    import pickle
    import sys
    import sandbox_runtime as runtime
    runtime.setup_sandbox()

    while True:
        hdr = sys.stdin.buffer.read(4)
        if len(hdr) < 4:
            break
        n = struct.unpack("!I", hdr)[0]
        body = sys.stdin.buffer.read(n)
        if len(body) < n:
            break
        task = pickle.loads(body)
        if task.get("type") == "shutdown":
            break
        try:
            result = _run_one_task(task, runtime)
        except BaseException as e:
            result = {"type": "result", "id": task.get("id", ""),
                      "error": f"{type(e).__name__}: {e}",
                      "stdout": "", "stderr": "", "exit_code": -1,
                      "images": [], "files": [], "_elapsed_s": 0, "_slow": False,
                      "_project_dir": task.get("project_dir", "")}
        out = pickle.dumps(result)
        sys.stdout.buffer.write(struct.pack("!I", len(out)))
        sys.stdout.buffer.write(out)
        sys.stdout.buffer.flush()
