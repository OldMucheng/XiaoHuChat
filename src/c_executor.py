"""Compile and run C code with safety controls.

This is the C-side counterpart to executor.execute_python.  It is the *only*
sanctioned path for running C — older validate_generated_file() calls that
ran .c binaries unsandboxed should be removed in favour of explicit `run_c`
tool calls from the LLM.

Defense layers:
  1. AI intent check  — performed by bot.py BEFORE this function is called
  2. Working-dir jail — compile + run inside files_dir (per-session)
  3. Compile-time timeout (30 s) and run-time timeout (default 360 s)
  4. POSIX RLIMIT_CPU / RLIMIT_AS / RLIMIT_NPROC / RLIMIT_FSIZE
  5. Output truncation to MAX_C_OUTPUT chars
  6. Cancellable via the same _running_processes registry as Python

Static token scanning (DANGEROUS_C_TOKENS) has been removed — it produced
too many false positives (fork(), socket(), system() in educational C code).
High-level intent detection is now handled by the AI safety checker in code_safety.py.
The OS-level defenses (RLIMIT, timeout, working-dir jail) remain as the
true last-resort containment layer.

v2 changes:
  - MAX_C_FILES bumped 10 → 30 (multi-allocator/multi-module C projects easily
    exceed 10 files when you count source + headers + generated CSV/log).
  - format_c_result now warns the LLM when files were truncated, instead of
    silently dropping them — previously the LLM and the user both had no idea
    the trailing files existed.
  - execute_c gained an `extra_sources: dict[str, str] | None = None` parameter.
    This lets the LLM compile a multi-file C project in a single tool call by
    passing the additional .c/.h files alongside the main source. .c files are
    added to the gcc command line; .h files are written to disk for #include
    but not compiled directly.
  - extra_sources filenames are sanitized (basename only, must end in .c/.h).
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import time

from executor import (
    _find_gcc,
    _running_lock,
    _running_processes,
    _cancel_requested,
)

C_COMPILE_TIMEOUT = 30          # per-file compile timeout — KEPT
MAX_C_OUTPUT = 5000
MAX_C_FILES = 30                         # was 10

# ---- project_dir validation ----
_PROJECT_DIR_RE = re.compile(r"^[\w\-][\w\-\.]{0,63}$", re.UNICODE)

ALLOWED_COMPILE_FLAGS_PREFIX = (
    "-O", "-W", "-std", "-D", "-U", "-f", "-g",
    "-pedantic", "-pthread",
    "-l", "-I",
)


def _validate_compile_flags(flags: list[str]) -> list[str]:
    """Drop any flag that doesn't start with an allowed prefix."""
    safe: list[str] = []
    for f in flags:
        if not isinstance(f, str):
            continue
        if any(f.startswith(p) for p in ALLOWED_COMPILE_FLAGS_PREFIX):
            safe.append(f)
    return safe


def _sanitize_project_dir(name: str) -> str:
    """Validate and clean a project_dir name. Returns the sanitized name or ""."""
    if not name or not isinstance(name, str):
        return ""
    name = name.strip()
    if not name:
        return ""
    # Reject path traversal attempts
    if "/" in name or "\\" in name or ".." in name:
        return ""
    # Leading dot would create hidden directories — reject
    if name.startswith("."):
        return ""
    if len(name) > 64:
        return ""
    if not _PROJECT_DIR_RE.match(name):
        return ""
    return name


def _write_extra_sources(
    extra_sources: dict[str, str] | None,
    work_dir: str,
) -> tuple[list[str], list[str], list[str]]:
    """Write extra source files (.c/.h) into work_dir.

    Returns:
        (extra_c_paths, all_extra_paths, rejected_names)
    - extra_c_paths     — .c files; passed to gcc command line for linking
    - all_extra_paths   — every file written (including .h); for the file list
                          returned to the caller
    - rejected_names    — filenames we refused to write (logged, not raised)
    """
    extra_c_paths: list[str] = []
    all_extra: list[str] = []
    rejected: list[str] = []
    if not extra_sources:
        return extra_c_paths, all_extra, rejected
    if not isinstance(extra_sources, dict):
        return extra_c_paths, all_extra, rejected

    for raw_name, raw_code in extra_sources.items():
        if not isinstance(raw_name, str) or not isinstance(raw_code, str):
            rejected.append(str(raw_name))
            continue
        # Reject path-like names on the RAW input (before basename) — otherwise
        # "../escape.c" silently renames to "escape.c" via basename(), which is
        # confusing and risks collisions even though work_dir contains the write.
        if "/" in raw_name or "\\" in raw_name or ".." in raw_name:
            rejected.append(raw_name)
            continue
        clean = os.path.basename(raw_name).strip()
        if not clean:
            rejected.append(raw_name)
            continue
        if not (clean.endswith(".c") or clean.endswith(".h")):
            rejected.append(raw_name)
            continue
        # Don't allow extra_sources to silently overwrite the main source
        # if they collide — caller's own filename takes precedence at write time
        # (we write extras first, then the main source).
        path = os.path.join(work_dir, clean)
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(raw_code)
        except OSError:
            rejected.append(raw_name)
            continue
        all_extra.append(path)
        if clean.endswith(".c"):
            extra_c_paths.append(path)

    return extra_c_paths, all_extra, rejected


# ── K-alt: Static analysis of C code before compilation ──

def _static_analyze_c(code: str, extra_sources: dict[str, str] | None = None) -> list[str]:
    """Scan C code for common crash-prone patterns before compilation.

    Returns a list of warning strings (empty if no issues found).
    These warnings are appended to the compile result for the LLM to see.
    """
    warnings: list[str] = []
    all_code = [code]
    if extra_sources:
        all_code.extend(extra_sources.values())
    combined = "\n".join(all_code)

    # Check for recursive functions that risk stack overflow at scale
    funcs = re.findall(
        r"^(?:static\s+)?(?:\w+\s+)+\*?\s*(\w+)\s*\([^)]*\)\s*\{",
        combined, re.MULTILINE,
    )
    known_bounded = {
        "main", "now_us", "gen_data", "max", "min", "height",
        "size", "get_balance", "new_node", "find_min",
        "min_value_node", "transplant", "rotate_left",
        "rotate_right", "insert_fixup", "delete_fixup",
    }
    for func_name in set(funcs):
        if func_name in known_bounded:
            continue
        call_pattern = re.compile(r"\b" + re.escape(func_name) + r"\s*\(")
        if len(call_pattern.findall(combined)) > 3:
            warnings.append(
                f"[静态分析] 函数 '{func_name}' 疑似多次递归调用自身。"
                f"如果数据规模 >= 100000，请确认递归深度有界（O(log n)），"
                f"否则改用迭代实现避免栈溢出。"
            )

    # Check for malloc without NULL check when allocating >100000 elements
    large_allocs = re.findall(
        r"malloc\s*\(\s*(\d+)\s*\*\s*sizeof", combined,
    )
    for size_str in large_allocs:
        if int(size_str) >= 100000:
            if "if" not in combined or "NULL" not in combined:
                warnings.append(
                    f"[静态分析] 检测到大数组 malloc({size_str} * sizeof(...)) "
                    f"但代码中未发现 NULL 检查。如果内存不足，malloc 返回 NULL 会导致崩溃。"
                    f"建议：添加 if (!ptr) {{ fprintf(stderr, \"malloc failed\"); return 1; }}"
                )
            break

    return warnings


def execute_c(
    code: str,
    filename: str = "main.c",
    stdin_data: str = "",
    compile_flags: list[str] | None = None,
    files_dir: str = "",
    session_id: str = "",
    timeout: int | None = None,
    extra_sources: dict[str, str] | None = None,
    project_dir: str = "",
    progress_cb=None,
) -> dict:
    """Compile and run a C source string.

    progress_cb, if provided, is called as progress_cb(elapsed_s) every ~30s
    while the compiled program is running. This lets the caller surface
    "已运行 X 秒" updates to the user.

    Defense layers:
      1. Working-dir jail — compile + run inside files_dir (per-session)
      2. Compile-time timeout (30 s per file) — KEPT
      3. POSIX RLIMIT_CPU / RLIMIT_AS / RLIMIT_NPROC / RLIMIT_FSIZE
      4. Output truncation to MAX_C_OUTPUT chars
      5. Cancellable via the same _running_processes registry as Python

    AI-based intent check is performed in bot.py BEFORE this function is called.

    Args:
        code:           the main .c source text.
        filename:       name for the main source (default "main.c"); .c forced.
        stdin_data:     bytes piped into the compiled program's stdin.
        compile_flags:  optional list of gcc flags (validated against whitelist).
        files_dir:      per-session working directory; compile+run happens here.
        session_id:     for cancel_execution() and process registry.
        timeout:        runtime timeout in seconds; None means no limit.
        extra_sources:  optional {filename: code} dict for additional .c/.h files
                        in a multi-file project. .c files are linked; .h files
                        are just written to disk for #include. Filenames are
                        sanitized (basename only, must end in .c or .h).

    Returns dict with the same shape as execute_python:
        stdout, stderr, error, exit_code, files, compile_warnings, _elapsed_s
        Plus optional _truncated_files when MAX_C_FILES was exceeded.
    """
    # ---- Resolve gcc ----
    gcc = _find_gcc()
    if not gcc:
        return {
            "stdout": "", "stderr": "",
            "error": "gcc 未安装 — 请安装 mingw-w64 (Windows) 或 gcc (Linux/macOS)",
            "exit_code": -1, "files": [], "compile_warnings": "",
            "_elapsed_s": 0,
        }

    # ---- Sanitise filename ----
    filename = os.path.basename(filename or "main.c").strip()
    if not filename:
        filename = "main.c"
    if not filename.endswith(".c"):
        filename = os.path.splitext(filename)[0] + ".c"

    # ---- Working dir ----
    if files_dir:
        work_dir = os.path.abspath(files_dir)
        os.makedirs(work_dir, exist_ok=True)
        cleanup_workdir = False
    else:
        work_dir = tempfile.mkdtemp(prefix="cbuild_")
        cleanup_workdir = True

    # ---- project_dir subdirectory ----
    proj_name = _sanitize_project_dir(project_dir) if project_dir else ""
    if proj_name:
        work_dir = os.path.join(work_dir, proj_name)
        os.makedirs(work_dir, exist_ok=True)

    src_path = os.path.join(work_dir, filename)
    exe_suffix = ".exe" if os.name == "nt" else ""
    exe_path = os.path.join(work_dir, os.path.splitext(filename)[0] + exe_suffix)

    # ---- Snapshot existing files (mtime, not size — same-size edits ARE changes) ----
    _before: dict[str, float] = {}
    for f in os.listdir(work_dir):
        fp = os.path.join(work_dir, f)
        if os.path.isfile(fp):
            try:
                _before[fp] = os.path.getmtime(fp)
            except OSError:
                pass

    # ---- Write extra_sources first (so main source can overwrite if names collide) ----
    extra_c_paths, all_extra_paths, rejected_extras = _write_extra_sources(
        extra_sources, work_dir,
    )

    # ---- Write main source ----
    try:
        with open(src_path, "w", encoding="utf-8") as f:
            f.write(code)
    except OSError as e:
        return {
            "stdout": "", "stderr": "",
            "error": f"写入源文件失败: {e}",
            "exit_code": -1, "files": [], "compile_warnings": "",
            "_elapsed_s": 0,
        }

    t0 = time.time()

    # ---- Static analysis (K-alt) ----
    static_warnings = _static_analyze_c(code, extra_sources)
    static_warn_text = "\n".join(static_warnings) if static_warnings else ""

    # ---- Compile ----
    flags = _validate_compile_flags(compile_flags) if compile_flags else []
    if not flags:
        flags = ["-Wall", "-std=c11", "-O2"]

    try:
        cr = subprocess.run(
            [gcc, src_path, *extra_c_paths, "-o", exe_path, *flags],
            capture_output=True, text=True,
            timeout=C_COMPILE_TIMEOUT,
            encoding="utf-8", errors="replace",
            cwd=work_dir,
        )
    except subprocess.TimeoutExpired:
        return {
            "stdout": "", "stderr": "",
            "error": f"编译超时（>{C_COMPILE_TIMEOUT}s）",
            "exit_code": -1,
            "files": [src_path] + all_extra_paths,
            "compile_warnings": static_warn_text,
            "_elapsed_s": round(time.time() - t0, 1),
        }
    except Exception as e:
        return {
            "stdout": "", "stderr": "",
            "error": f"编译启动失败: {type(e).__name__}: {e}",
            "exit_code": -1,
            "files": [src_path] + all_extra_paths,
            "compile_warnings": static_warn_text,
            "_elapsed_s": round(time.time() - t0, 1),
        }

    if cr.returncode != 0:
        warn_msg = ""
        if rejected_extras:
            warn_msg = (
                f"\n[注意] 以下 extra_sources 文件被拒绝（仅允许 .c/.h，且不能含路径分隔符）："
                f"{', '.join(rejected_extras)}"
            )
        if static_warn_text:
            warn_msg = static_warn_text + "\n" + warn_msg
        return {
            "stdout": "",
            "stderr": (cr.stderr or "").strip()[:MAX_C_OUTPUT] + warn_msg,
            "error": f"编译失败 (exit_code={cr.returncode})",
            "exit_code": cr.returncode,
            "files": [src_path] + all_extra_paths,
            "compile_warnings": static_warn_text,
            "_elapsed_s": round(time.time() - t0, 1),
        }
    compile_warnings = (cr.stderr or "").strip()
    if static_warn_text:
        compile_warnings = static_warn_text + ("\n" + compile_warnings if compile_warnings else "")

    # ---- Run with RLIMIT (POSIX) ----
    preexec_fn = None
    if os.name == "posix":
        try:
            import resource as _resource

            cpu_limit = timeout if timeout is not None else 86400  # 24h fallback

            def _set_limits():
                for key, val in (
                    (_resource.RLIMIT_CPU, (cpu_limit, cpu_limit * 2)),
                    (_resource.RLIMIT_AS, (1024 * 1024 * 1024,) * 2),
                    (_resource.RLIMIT_NPROC, (32, 32)),
                    (_resource.RLIMIT_FSIZE, (50 * 1024 * 1024,) * 2),
                ):
                    try:
                        _resource.setrlimit(key, val)
                    except (ValueError, OSError):
                        pass

            preexec_fn = _set_limits
        except ImportError:
            preexec_fn = None

    proc: subprocess.Popen | None = None
    stdout_text = ""
    stderr_text = ""
    exit_code = -1
    timed_out = False
    cancelled = False
    _hb_stop = None
    import threading as _threading

    try:
        proc = subprocess.Popen(
            [exe_path],
            stdin=subprocess.PIPE if stdin_data else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace",
            cwd=work_dir,
            preexec_fn=preexec_fn,
        )
        if session_id:
            with _running_lock:
                _running_processes[session_id] = proc
                _cancel_requested.discard(session_id)

        # ---- Heartbeat thread: reports progress every ~30s while process runs ----
        if progress_cb:
            _hb_stop = _threading.Event()
            _hb_start = time.time()

            def _hb():
                while not _hb_stop.is_set():
                    _hb_stop.wait(30.0)
                    if not _hb_stop.is_set():
                        # Check if process is still alive
                        if proc is not None and proc.poll() is None:
                            try:
                                progress_cb(time.time() - _hb_start)
                            except Exception:
                                break

            _hb_thread = _threading.Thread(target=_hb, daemon=True)
            _hb_thread.start()

        try:
            stdout_text, stderr_text = proc.communicate(
                input=stdin_data or None, timeout=timeout,
            )
            exit_code = proc.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                proc.kill()
                proc.wait(timeout=3)
            except Exception:
                pass
            try:
                stdout_text, stderr_text = proc.communicate()
            except Exception:
                pass
        finally:
            if _hb_stop is not None:
                _hb_stop.set()

        # Was this run cancelled by the user via cancel_execution()?
        if session_id:
            with _running_lock:
                if session_id in _cancel_requested:
                    cancelled = True

    except Exception as e:
        return {
            "stdout": "", "stderr": "",
            "error": f"运行启动失败: {type(e).__name__}: {e}",
            "exit_code": -1,
            "files": [src_path] + all_extra_paths,
            "compile_warnings": compile_warnings,
            "_elapsed_s": round(time.time() - t0, 1),
        }
    finally:
        if session_id:
            with _running_lock:
                _running_processes.pop(session_id, None)
                _cancel_requested.discard(session_id)
        # Always clean up the executable — never ship binaries to users
        try:
            os.unlink(exe_path)
        except OSError:
            pass
        if cleanup_workdir and not os.listdir(work_dir):
            try:
                os.rmdir(work_dir)
            except OSError:
                pass

    elapsed = round(time.time() - t0, 1)

    if timed_out:
        return {
            "stdout": (stdout_text or "").strip()[:MAX_C_OUTPUT],
            "stderr": (stderr_text or "").strip()[:MAX_C_OUTPUT],
            "error": f"运行超时（>{timeout}s）",
            "exit_code": -1,
            "files": [src_path] + all_extra_paths,
            "compile_warnings": compile_warnings,
            "_elapsed_s": elapsed,
        }
    if cancelled:
        return {
            "stdout": (stdout_text or "").strip()[:MAX_C_OUTPUT],
            "stderr": (stderr_text or "").strip()[:MAX_C_OUTPUT],
            "error": "运行被新命令取消",
            "exit_code": -1,
            "files": [src_path] + all_extra_paths,
            "compile_warnings": compile_warnings,
            "_elapsed_s": elapsed,
            "_cancelled": True,
        }

    # ---- Detect new/modified files (mtime-based, NOT size-based) ----
    new_files: list[str] = []
    for f in os.listdir(work_dir):
        fp = os.path.join(work_dir, f)
        if not os.path.isfile(fp):
            continue
        # Skip build artefacts that the user doesn't want
        if f.endswith((".exe", ".obj", ".o", ".pdb", ".ilk")):
            continue
        try:
            mt = os.path.getmtime(fp)
        except OSError:
            continue
        if fp not in _before or _before[fp] != mt:
            new_files.append(fp)
    # Make sure the main source and all written extras appear even if mtime
    # logic somehow excluded them
    for must_include in [src_path] + all_extra_paths:
        if must_include not in new_files and os.path.isfile(must_include):
            new_files.append(must_include)
    # Put main source first for nicer display
    if src_path in new_files:
        new_files.remove(src_path)
        new_files.insert(0, src_path)

    truncated_count = max(0, len(new_files) - MAX_C_FILES)

    result = {
        "stdout": (stdout_text or "").strip()[:MAX_C_OUTPUT],
        "stderr": (stderr_text or "").strip()[:MAX_C_OUTPUT],
        "error": "" if exit_code == 0 else f"运行时 exit_code={exit_code}",
        "exit_code": exit_code,
        "files": new_files[:MAX_C_FILES],
        "compile_warnings": compile_warnings,
        "_elapsed_s": elapsed,
        "_project_dir": proj_name,
    }
    if truncated_count > 0:
        result["_truncated_files"] = truncated_count
    if rejected_extras:
        result["_rejected_extras"] = rejected_extras
    return result


def format_c_result(result: dict) -> str:
    """Format C execution result for the LLM."""
    parts: list[str] = []
    has_error = bool(result.get("error")) or result.get("exit_code", 0) != 0

    # ---- Heartbeat / progress ticks ----
    ticks = result.get("_progress_ticks") or []
    if ticks:
        longest = int(ticks[-1])
        parts.append(f"[C 程序运行中… 已运行 {longest} 秒]")

    if has_error:
        parts.append("=== C 程序执行异常（请定位报错行号，只修改出错处，不要重写整个代码）===")

    cw = result.get("compile_warnings", "")
    if cw:
        parts.append(f"[编译警告]\n{cw[:1000]}")

    if result.get("stdout"):
        parts.append(f"[stdout]\n{result['stdout']}")
    if result.get("stderr"):
        parts.append(f"[stderr]\n{result['stderr']}")
    if result.get("error"):
        parts.append(f"[执行异常]\n{result['error']}")
    if result.get("exit_code", 0) not in (0, -1):
        parts.append(f"exit_code={result['exit_code']}")
    if not parts:
        parts.append("(C 程序无输出, exit_code=0)")

    # ---- Detailed failure diagnostics ----
    if has_error:
        elapsed = result.get("_elapsed_s", 0)
        cancelled = result.get("_cancelled", False)
        if cancelled:
            parts.append(
                f"[诊断] C 程序在运行 {elapsed}s 时被取消。"
                f"如果这是意外终止，请检查是否有新命令覆盖了当前操作。"
            )
        elif result.get("error", "").startswith("运行超时"):
            parts.append(
                f"[诊断] C 程序在 {elapsed}s 时超时。可能原因：死循环、无限递归、"
                f"等待输入(stdin未提供)、数据量过大。请检查循环条件和输入处理。"
                f"\n⚠️ 禁止通过缩小数据规模来绕过超时。请优化算法或修复死循环/无限递归。"
            )
        elif result.get("error", "").startswith("编译"):
            # Check if the error looks like a missing definition (linker error)
            stderr = result.get("stderr", "")
            hint_extra = ""
            if stderr and ("undefined reference" in stderr or "ld returned" in stderr):
                hint_extra = (
                    f"\n[诊断] stderr 中出现 'undefined reference'——"
                    f"这说明 main.c 调用了其他 .c 文件中定义的函数，"
                    f"但编译时没有把这些文件链接进去。\n"
                    f"解决方法：使用 run_c 的 extra_sources 参数，"
                    f"把其他 .c 文件的内容一起传给编译器。\n"
                    f"格式：extra_sources={{\"other_file.c\": \"文件内容\", ...}}\n"
                    f"如果文件已通过 run_python 写入，先用 run_python 读取内容再传入。"
                )
            parts.append(
                f"[诊断] C 程序编译失败（耗时 {elapsed}s）。"
                f"请查看上方 stderr 中的 gcc 报错信息，定位到具体行号后只修改那一行。"
                + hint_extra
            )
        elif result.get("error", "").startswith("运行时"):
            parts.append(
                f"[诊断] C 程序运行时异常退出（耗时 {elapsed}s）。"
                f"可能原因：段错误(segfault)、除零、空指针、栈溢出。"
                f"请检查数组越界、指针操作和内存管理。"
                f"\n⚠️ 禁止通过缩小数据规模（如 N=500000→N=10000）来绕过此错误。"
                f"请定位并修复代码bug，然后用相同规模重新运行。"
            )
        elif elapsed > 5 and not result.get("stdout") and not result.get("stderr"):
            parts.append(
                f"[诊断] C 程序运行了 {elapsed}s 但无任何输出。"
                f"可能原因：代码陷入死循环或阻塞等待。请检查循环条件。"
            )
        else:
            parts.append(
                f"[诊断] C 程序在运行 {elapsed}s 后出错（{result.get('error', '未知错误')[:200]}）。"
                f"请根据上方信息定位具体行号。"
                f"\n⚠️ 禁止通过缩小数据规模来绕过此错误。请定位并修复代码bug，然后用相同规模重新运行。"
            )

    if result.get("_elapsed_s"):
        parts.append(f"[耗时 {result['_elapsed_s']}s]")

    # Surface the project_dir actually used so the LLM knows where its
    # files landed (and can pass the same value next round).  Without this,
    # auto-allocated dirs are invisible — the LLM thinks every call works
    # at files_dir root and writes path-relative names that miss the folder.
    if result.get("_project_dir"):
        parts.append(f"[工程目录] {result['_project_dir']}")

    if result.get("files"):
        names = [os.path.basename(p) for p in result["files"]]
        line = f"[源文件已保存]\n" + ", ".join(names)
        # Surface truncation so the LLM knows additional files exist
        if result.get("_truncated_files"):
            n = result["_truncated_files"]
            line += (
                f"\n[警告] 还有 {n} 个文件未列出（超过 MAX_C_FILES={MAX_C_FILES} 上限）。"
                f"如有需要请用 run_python 列目录读取，或减少单次产生的文件数。"
            )
        parts.append(line)

    if result.get("_rejected_extras"):
        names = result["_rejected_extras"]
        parts.append(
            f"[extra_sources 拒绝] 以下文件未被写入（仅允许 .c/.h 后缀，且不能含路径分隔符）："
            f"{', '.join(map(str, names))}"
        )

    return "\n".join(parts)
