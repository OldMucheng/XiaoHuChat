"""Safe Python code execution — now backed by a persistent worker pool.

Defense layers (in order):
  1. AST static scan (cheap, in-process; rejects obvious bad code without IPC)
  2. AI safety check (in bot.py, with whitelist + cache; see code_safety.py)
  3. SandboxPool — a long-lived worker process executes user code with:
       • builtins.open replacement (path jail to images_dir / files_dir)
       • __import__ hook (blocks subprocess / socket / ctypes / pickle / …)
       • monkey-patched os.system / os.popen / os.fork / …
       • blocked input() / breakpoint()
       • RLIMIT (POSIX only, applied per-process at worker spawn)
  4. Soft timeout — pool kills hung workers; cancellable via cancel_execution()

Public API (unchanged from the original module — bot.py / server.py / c_executor
do NOT need to be modified):

    execute_python(code, ...) -> dict
    format_result(result, files_dir="") -> str
    cancel_execution(session_id) -> bool
    is_executing(session_id) -> bool
    validate_generated_file(filepath, timeout=30) -> dict       # legacy, kept for compat
    _find_gcc() -> str | None                                    # used by c_executor

Internal symbols still imported by c_executor.py (do NOT rename):
    _running_lock, _running_processes, _cancel_requested
"""

from __future__ import annotations

import ast
import glob as _glob
import os
import subprocess
import threading

# ---------------------------------------------------------------------------
# Limits — same as before; kept for format_result and validate_generated_file
# ---------------------------------------------------------------------------
MAX_OUTPUT_INLINE = 5000
MAX_STDERR_LINES = 40
MAX_IMAGE_SIZE = 5 * 1024 * 1024
MAX_FILE_SIZE = 10 * 1024 * 1024


# ---------------------------------------------------------------------------
# Cancellation registry — STILL USED by c_executor.py for its own subprocess
# slots. Python execution now goes through SandboxPool.cancel() (see below),
# but we keep this registry so c_executor's `from executor import _running_lock,
# _running_processes, _cancel_requested` stays valid.
# ---------------------------------------------------------------------------
_running_lock = threading.Lock()
_running_processes: dict[str, subprocess.Popen] = {}
_cancel_requested: set[str] = set()


# ---------------------------------------------------------------------------
# AST blocklist — first cheap defense layer, still runs in-process
# ---------------------------------------------------------------------------
DANGEROUS_CALLS = frozenset({
    "exec",
    "compile",
    "breakpoint",
    "__import__",
})

# Modules with no legitimate sandbox use AND trivial paths to escape.
# Note: subprocess/socket/urllib/etc. are NOT in this AST list — they're blocked
# at runtime by the import hook in sandbox_runtime.py. This keeps the AI-safety
# check's "show me how socket works" educational allowances usable.
_BLOCKED = frozenset({
    "ctypes",
    "importlib",
    "pickle", "marshal",
    "code",
    "pkgutil",
})


class CodeRejected(Exception):
    """Raised when a code snippet fails the AST safety scan."""

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


def _get_call_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _scan_ast(code: str) -> None:
    """Reject calls to exec/compile/__import__/breakpoint and imports of blocked
    modules. Anything else (legitimate-looking science/data code) passes through.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return                                  # let the worker emit a useful traceback

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = _get_call_name(node.func)
            if name and name in DANGEROUS_CALLS:
                raise CodeRejected(
                    f"禁止调用 {name}()——该函数在沙箱中不可用"
                )
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            else:
                names = [node.module or ""]
            for n in names:
                top = n.split(".")[0]
                if top in _BLOCKED:
                    raise CodeRejected(
                        f"禁止导入模块 {top}——该模块在沙箱中不可用"
                    )


# ---------------------------------------------------------------------------
# Main execution API — now a thin wrapper over SandboxPool
# ---------------------------------------------------------------------------
def execute_python(
    code: str,
    timeout: int | None = None,
    images_dir: str = "",
    files_dir: str = "",
    session_id: str = "",
    project_dir: str = "",
    progress_cb=None,
) -> dict:
    """Execute Python code in a sandboxed worker.

    progress_cb, if provided, is called as progress_cb(elapsed_s) for every
    heartbeat message from the worker (every ~30s). This lets the caller
    surface "已运行 X 秒" updates to the user.

    Returns a dict with the same keys the legacy subprocess path returned:
        stdout, stderr, error, exit_code, images, files, _slow, _elapsed_s
    Plus optionally _cancelled when the user issued cancel_execution().

    Layer 1 — AST scan: catches exec/compile/__import__/etc. without paying
    the IPC cost.

    Layer 2 — pool.execute(): hands off to a persistent worker process.
    The worker has matplotlib/scipy/sklearn pre-imported, so a typical
    "make a chart" task takes 50ms of IPC + the actual plotting time, instead
    of 1.5–3s of import overhead per call.
    """
    # Layer 1
    try:
        _scan_ast(code)
    except CodeRejected as e:
        return {
            "stdout": "", "stderr": "",
            "error": str(e.reason),
            "exit_code": -1,
            "images": [], "files": [],
        }

    # Layer 2 — delegate to the pool
    from sandbox_pool import get_pool
    pool = get_pool()
    return pool.execute(
        code,
        files_dir=files_dir,
        images_dir=images_dir,
        session_id=session_id,
        timeout=float(timeout) if timeout is not None else None,
        project_dir=project_dir,
        progress_cb=progress_cb,
    )


def cancel_execution(session_id: str) -> bool:
    """Kill running execution for `session_id`. Routes to BOTH:
       (a) the new SandboxPool (Python tasks), and
       (b) the legacy _running_processes registry (C compilations / runs in
           c_executor.py).
    Returns True if at least one of those actually killed something.
    """
    killed = False

    # Path B — c_executor's subprocess registry
    with _running_lock:
        _cancel_requested.add(session_id)
        proc = _running_processes.pop(session_id, None)
    if proc is not None and proc.poll() is None:
        try:
            proc.kill()
        except Exception:
            pass
        try:
            proc.wait(timeout=3)
        except Exception:
            pass
        killed = True
    else:
        # No C process was running — clean up the cancel flag we just added.
        # If a C process WAS running, c_executor.py's finally block will
        # discard the entry when the process completes.
        with _running_lock:
            _cancel_requested.discard(session_id)

    # Path A — SandboxPool (lazy: skip if pool was never created)
    try:
        import sandbox_pool
        if sandbox_pool._pool is not None:
            if sandbox_pool._pool.cancel(session_id):
                killed = True
    except Exception:
        pass

    return killed


def is_executing(session_id: str) -> bool:
    """True if `session_id` has either a running Python task or C subprocess."""
    # Python (pool)
    try:
        import sandbox_pool
        if sandbox_pool._pool is not None and sandbox_pool._pool.is_executing(session_id):
            return True
    except Exception:
        pass
    # C (legacy registry)
    with _running_lock:
        proc = _running_processes.get(session_id)
    return proc is not None and proc.poll() is None


# ---------------------------------------------------------------------------
# format_result — unchanged from the original
# ---------------------------------------------------------------------------
def format_result(result: dict, files_dir: str = "") -> str:
    has_error = bool(result.get("error") or result.get("exit_code") not in (0, None))
    parts: list[str] = []
    output_files: list[str] = []

    def _maybe_file(label: str, content: str, suffix: str = "out") -> str:
        if len(content) <= MAX_OUTPUT_INLINE or not files_dir:
            return f"[{label}]\n{content}"
        os.makedirs(files_dir, exist_ok=True)
        i = len(output_files) + 1
        fname = f"output_{i}_{suffix}.txt"
        fpath = os.path.join(files_dir, fname)
        try:
            with open(fpath, "w", encoding="utf-8") as f:
                f.write(content)
            output_files.append(fpath)
            preview = content[:200].replace("\n", " ")
            return (
                f"[{label} — 输出过长（{len(content)}字符），已保存至 {fname}]\n"
                f"（文件位于灵力文件库，可用 open('{fname}','r') 读取完整内容）\n"
                f"预览: {preview}…"
            )
        except Exception:
            return f"[{label}]\n{content}"

    # ---- Heartbeat / progress ticks ----
    ticks = result.get("_progress_ticks") or []
    if ticks:
        longest = int(ticks[-1])
        parts.append(f"[灵力运转中… 已运行 {longest} 秒]")

    if result.get("_slow"):
        elapsed = result.get("_elapsed_s", "?")
        parts.append(f"[灵力运转耗时 {elapsed}s，复杂度较高，下次可以考虑优化算法～]")

    if has_error:
        parts.append("=== 执行异常（请定位报错行号，只修改出错处，不要重写整个代码）===")

    if result.get("stdout"):
        parts.append(_maybe_file("stdout", result["stdout"], "out"))
    if result.get("stderr"):
        stderr = result["stderr"]
        stderr_lines = stderr.split("\n")
        if len(stderr_lines) > MAX_STDERR_LINES:
            stderr_lines = stderr_lines[:3] + ["...(中间省略)"] + stderr_lines[-(MAX_STDERR_LINES - 3):]
            stderr = "\n".join(stderr_lines)
        parts.append(_maybe_file("stderr", stderr, "err"))
    if result.get("error"):
        parts.append(f"[执行异常]\n{result['error']}")
    if result.get("exit_code", 0) not in (0, -1):
        parts.append(f"exit_code={result['exit_code']}")
    if not parts:
        parts.append("(no output, exit_code=0)")

    # ---- Detailed failure feedback: when a task errors out, surface where it failed ----
    if has_error:
        elapsed = result.get("_elapsed_s", 0)
        cancelled = result.get("_cancelled", False)
        if cancelled:
            parts.append(
                f"[诊断] 任务在运行 {elapsed}s 时被取消。"
                f"如果这是意外终止，请检查是否有新命令覆盖了当前操作。"
            )
        elif result.get("error", "").startswith("代码执行超时"):
            parts.append(
                f"[诊断] 任务在 {elapsed}s 时超时。可能原因：死循环、无限递归、"
                f"等待外部资源、数据量过大。请检查代码中的循环条件和递归出口。"
                f"\n⚠️ 禁止通过简化测试用例或缩小数据规模来绕过超时。请优化算法或修复逻辑问题。"
            )
        elif result.get("error", "").startswith("worker"):
            parts.append(
                f"[诊断] 沙箱工作进程异常退出（运行 {elapsed}s）。"
                f"可能原因：内存不足（OOM）、段错误（C扩展）、或系统资源耗尽。"
                f"请检查代码中是否有大量内存分配或危险的底层操作。"
                f"\n⚠️ 禁止通过简化测试用例或缩小数据规模来绕过此错误。"
                f"请修复代码逻辑，然后用相同的输入重新运行。"
            )
        elif elapsed > 5 and not result.get("stdout") and not result.get("stderr"):
            parts.append(
                f"[诊断] 任务运行了 {elapsed}s 但无任何输出。"
                f"可能原因：代码陷入死循环或阻塞操作，但未被超时机制捕获。"
                f"请检查 while/for 循环条件、网络/文件阻塞调用。"
            )
        else:
            # Catch-all: surface where the error occurred based on stderr traceback
            stderr = result.get("stderr", "")
            if stderr:
                # Extract the last traceback line (the actual error location)
                tb_lines = [l for l in stderr.split("\n") if l.strip()
                           and ("File " in l or "Error:" in l or "Error " in l)]
                if tb_lines:
                    last = tb_lines[-1].strip()
                    parts.append(
                        f"[诊断] 代码在运行 {elapsed}s 后出错。"
                        f"关键位置：{last[:200]}"
                        f"——请定位到具体行号，只修改出错的那一行。"
                    )
                else:
                    parts.append(
                        f"[诊断] 代码在运行 {elapsed}s 后出错（{result.get('error', '未知错误')}）。"
                        f"请查看 stderr 的 traceback 定位具体行号。"
                    )
            else:
                parts.append(
                    f"[诊断] 代码在运行 {elapsed}s 后出错（{result.get('error', '未知错误')[:200]}）。"
                    f"请检查代码逻辑和变量定义。"
                    f"\n⚠️ 禁止通过简化测试用例或缩小数据规模来绕过此错误。请修复代码逻辑，然后用相同的输入重新运行。"
                )

    # Surface the project_dir actually used so the LLM knows where its
    # files landed (and can pass the same value next round). Echoed back
    # by sandbox_worker._run_one_task. Without this hint, the LLM only
    # sees basename(...) in [文件已生成] and has no way to know that
    # `main.c` actually lives in `5月3日（1）/`.
    if result.get("_project_dir"):
        parts.append(f"[工程目录] {result['_project_dir']}")

    if result.get("images"):
        names = [os.path.basename(p) for p in result["images"]]
        parts.append(f"[图表已保存]\n" + ", ".join(names))
    all_files = list(result.get("files", [])) + output_files
    if all_files:
        names = [os.path.basename(p) for p in all_files]
        parts.append(f"[文件已生成]\n" + ", ".join(names))

    # Remind the LLM that files persist across tool calls within the same session.
    # The working directory is session-scoped — files written by one run_python
    # call ARE visible to subsequent ones. If you need a file that should already
    # exist, verify with os.path.exists() before assuming it's missing.
    if result.get("images") or all_files:
        parts.append(
            "所有生成的文件都保存在当前会话目录中，"
            "后续的 run_python 调用可以直接读取这些文件（用 os.path.exists() 确认后使用）。"
            "如需读取数据+生成产物，建议在同一段代码中完成以避免文件路径混淆。"
        )

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# GCC discovery — used by c_executor.py
# ---------------------------------------------------------------------------
def _find_gcc() -> str | None:
    """Locate gcc on the system. Returns a path or None."""
    import shutil
    gcc = shutil.which("gcc")
    if gcc:
        return gcc
    candidates = [
        r"C:\msys64\mingw64\bin\gcc.exe",
        r"C:\mingw64\bin\gcc.exe",
        r"C:\MinGW\bin\gcc.exe",
        r"C:\Program Files\mingw64\bin\gcc.exe",
    ]
    local = os.path.expandvars(r"%LOCALAPPDATA%")
    for pat in [
        rf"{local}\Microsoft\WinGet\Packages\*WinLibs*\mingw64\bin\gcc.exe",
        rf"{local}\Microsoft\WinGet\Packages\*LLVM-MinGW*\bin\gcc.exe",
    ]:
        for p in _glob.glob(pat):
            if os.path.isfile(p):
                candidates.append(p)
    for p in candidates:
        if os.path.isfile(p):
            return p
    return None


# ---------------------------------------------------------------------------
# Legacy validate_generated_file — kept verbatim for any caller that still uses it
# ---------------------------------------------------------------------------
def validate_generated_file(filepath: str, timeout: int = 30) -> dict:
    """Compile/run a generated .c or .py file to verify correctness.

    Note: this calls the *system* python and *system* gcc directly, NOT the
    sandbox. It is only used for one-off validation of files Claude produced
    and is being phased out — c_executor.execute_c is the supported path.
    """
    import shutil
    filepath = os.path.abspath(filepath)
    ext = os.path.splitext(filepath)[1].lower()
    cwd = os.path.dirname(filepath) or "."

    if ext == ".py":
        py = shutil.which("python") or shutil.which("python3") or "python"
        try:
            r = subprocess.run(
                [py, filepath],
                capture_output=True, text=True,
                timeout=timeout, encoding="utf-8", errors="replace",
                cwd=cwd,
            )
            return {
                "ok": r.returncode == 0,
                "stdout": r.stdout.strip(),
                "stderr": r.stderr.strip(),
                "error": "" if r.returncode == 0 else f"exit_code={r.returncode}",
                "_skipped": None,
            }
        except subprocess.TimeoutExpired:
            return {"ok": False, "stdout": "", "stderr": "",
                    "error": f"Python运行超时（>{timeout}s）", "_skipped": None}
        except Exception as e:
            return {"ok": False, "stdout": "", "stderr": "", "error": str(e), "_skipped": None}

    if ext == ".c":
        gcc = _find_gcc()
        if not gcc:
            return {"ok": True, "stdout": "", "stderr": "", "error": "",
                    "_skipped": "gcc 未安装，跳过编译验证（文件已正常生成）"}
        base = os.path.splitext(filepath)[0]
        exe_path = base + (".exe" if os.name == "nt" else "")
        try:
            cr = subprocess.run(
                [gcc, filepath, "-o", exe_path, "-Wall", "-std=c11"],
                capture_output=True, text=True,
                timeout=timeout, encoding="utf-8", errors="replace",
                cwd=cwd,
            )
            if cr.returncode != 0:
                try: os.unlink(exe_path)
                except OSError: pass
                return {
                    "ok": False, "stdout": "",
                    "stderr": cr.stderr.strip(),
                    "error": f"编译失败 (exit_code={cr.returncode})",
                    "_skipped": None,
                }
            rr = subprocess.run(
                [exe_path],
                capture_output=True, text=True,
                timeout=10, encoding="utf-8", errors="replace",
                cwd=cwd,
            )
            try: os.unlink(exe_path)
            except OSError: pass
            return {
                "ok": rr.returncode == 0,
                "stdout": rr.stdout.strip(),
                "stderr": rr.stderr.strip(),
                "error": "" if rr.returncode == 0 else f"运行时 exit_code={rr.returncode}",
                "_skipped": None,
            }
        except subprocess.TimeoutExpired:
            try: os.unlink(exe_path)
            except OSError: pass
            return {"ok": False, "stdout": "", "stderr": "",
                    "error": "编译或运行超时", "_skipped": None}
        except Exception as e:
            return {"ok": False, "stdout": "", "stderr": "", "error": str(e), "_skipped": None}

    return {"ok": True, "stdout": "", "stderr": "", "error": "",
            "_skipped": f"不支持验证的文件类型 ({ext})"}
