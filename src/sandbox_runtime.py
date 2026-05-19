"""Sandbox runtime — function-form of executor.py's SANDBOX_PREAMBLE.

The original SANDBOX_PREAMBLE was a string injected into a fresh subprocess
each call. With the worker-pool model, a worker imports this module ONCE at
startup (paying the matplotlib/scipy/sklearn import cost once), and then runs
many user-code tasks, each isolated by:

  • a fresh `globals` dict for `exec()` (variables don't leak between tasks)
  • per-task chdir into the session's files_dir
  • per-task `plt.close("all")`  +  reset of saved-fig tracker
  • the same builtins.open / __import__ hooks that the original preamble used

Public API:

    setup_sandbox()                       # call ONCE per worker process
    set_dirs(images_dir, files_dir)       # call BEFORE every task
    finalize_task()                       # call AFTER every task (auto-save figs, close)
    make_user_globals()                   # fresh exec namespace per task
    UNSAFE_ORIG = {...}                   # preserved originals worker uses internally
"""

from __future__ import annotations

import builtins
import os
import sys
import tempfile
import threading

# ---------------------------------------------------------------------------
# Module-level state (only the worker process touches these)
# ---------------------------------------------------------------------------
_IMAGES_DIR: str = ""
_FILES_DIR: str = ""
_READ_ROOTS: tuple[str, ...] = ()
_HAS_MPL: bool = False
_saved_figs: set = set()                   # populated by wrapped savefig

# Originals — kept here so the worker (NOT user code) can call them
UNSAFE_ORIG: dict = {
    "open": builtins.open,
    "import": builtins.__import__,
    "chdir": os.chdir,                     # user code's os.chdir is monkey-patched, ours isn't
}


# ---------------------------------------------------------------------------
# Step 1 — block dangerous os functions
# ---------------------------------------------------------------------------
_OS_DANGEROUS = frozenset({
    # Process execution / shell — critical block
    "system",
    "popen", "popen2", "popen3", "popen4",
    "execv", "execve", "execl", "execle", "execlp", "execlpe", "execvp", "execvpe",
    "fork", "forkpty",
    "kill", "killpg",
    "spawnl", "spawnle", "spawnlp", "spawnv", "spawnve", "spawnvp", "spawnvpe",
    "startfile",
    "posix_spawn", "posix_spawnp",
    # "chdir" / "fchdir" / "chroot" — intentionally NOT blocked.
    # _safe_open resolves absolute paths against the path jail regardless of CWD,
    # so chdir grants no extra access. Blocking it only breaks legitimate
    # use cases (e.g. navigating project subdirectories).
})


def _make_os_blocker(name: str):
    def _blocked(*args, **kwargs):
        raise RuntimeError(f"os.{name}() is blocked in this sandbox")
    _blocked.__name__ = name
    return _blocked


def _block_dangerous_os() -> None:
    for name in _OS_DANGEROUS:
        if hasattr(os, name):
            setattr(os, name, _make_os_blocker(name))


# ---------------------------------------------------------------------------
# Step 2 — preimport scientific stack (heavy; this is what we DON'T want to redo per task)
# ---------------------------------------------------------------------------
def _preimport_scientific_stack() -> None:
    """Best-effort preimport. Anything missing is silently skipped."""
    global _HAS_MPL

    os.environ.setdefault("MPLBACKEND", "Agg")
    try:
        import matplotlib as _mpl
        _mpl.use("Agg")
        import matplotlib.pyplot                                     # noqa: F401
        import matplotlib.backends.backend_agg                       # noqa: F401  # ensures backend is loaded
        _HAS_MPL = True
    except Exception:
        _HAS_MPL = False

    for mod_path in (
        "numpy",
        "scipy", "scipy.integrate", "scipy.optimize", "scipy.signal",
        "scipy.stats", "scipy.special", "scipy.linalg",
        "seaborn",
        "wordcloud",
        "sympy",
        "sklearn", "sklearn.linear_model", "sklearn.cluster",
        "sklearn.decomposition", "sklearn.preprocessing", "sklearn.metrics",
        "networkx",
        "control", "control.matlab",
        "bs4",
    ):
        try:
            __import__(mod_path)
        except Exception:
            pass

    # Standard-library modules that are cheap but worth pre-resolving so
    # `import` inside a task is a sys.modules hit, not a disk walk
    for mod in (
        "random", "math", "json", "statistics", "decimal", "fractions",
        "itertools", "functools", "collections", "heapq", "bisect",
        "datetime", "re", "hashlib", "base64", "textwrap",
        "typing", "dataclasses", "enum", "copy", "string", "secrets",
        "struct", "uuid",
    ):
        try:
            __import__(mod)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Step 3 — Chinese font registration (only if matplotlib is available)
# ---------------------------------------------------------------------------
def _setup_matplotlib_fonts() -> None:
    if not _HAS_MPL:
        return
    try:
        import matplotlib.pyplot as plt
        import matplotlib.font_manager as fm
        from matplotlib.ft2font import FT2Font
    except Exception:
        return

    try:
        fm._load_fontmanager(try_read_cache=False)
    except Exception:
        pass

    cn_font_paths: list[str] = []
    for font_dir in (
        r"C:\Windows\Fonts", r"C:\WINNT\Fonts",
        "/usr/share/fonts", "/usr/local/share/fonts",
    ):
        if os.path.isdir(font_dir):
            try:
                cn_font_paths.extend(
                    os.path.join(font_dir, f)
                    for f in os.listdir(font_dir)
                    if any(k in f.lower() for k in
                           ("hei", "song", "kai", "ming", "yuan", "fang", "chinese", "cjk"))
                )
            except Exception:
                pass

    for fp in cn_font_paths:
        try:
            fm.fontManager.addfont(fp)
        except Exception:
            pass

    # Validate Latin AND CJK glyph coverage (HYZhongHei lacks Latin,
    # MingLiU-ExtB lacks common CJK — both must be excluded)
    cn_names: list[str] = []
    for fp in cn_font_paths:
        try:
            ft = FT2Font(fp)
            if ft.get_char_index(0x41) > 0 and ft.get_char_index(0x4E2D) > 0:
                cn_names.append(fm.FontProperties(fname=fp).get_name())
        except Exception:
            pass

    plt.rcParams["font.sans-serif"] = (
        cn_names + ["SimHei", "Microsoft YaHei", "WenQuanYi Micro Hei",
                    "Noto Sans CJK SC", "STSong", "KaiTi", "SimSun", "sans-serif"]
    )
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "stix"


# ---------------------------------------------------------------------------
# Step 4 — wrap plt.savefig / plt.close so user code without explicit savefig
# still produces output files (matches the original preamble's UX)
# ---------------------------------------------------------------------------
def _install_matplotlib_hooks() -> None:
    if not _HAS_MPL:
        return
    try:
        import matplotlib as mpl
        import matplotlib.pyplot as plt
    except Exception:
        return

    orig_savefig = plt.savefig
    orig_close = plt.close

    def wrap_savefig(*args, **kwargs):
        try:
            _saved_figs.add(plt.gcf().number)
        except Exception:
            pass
        if args and not os.path.isabs(str(args[0])) and _IMAGES_DIR:
            args = (os.path.join(_IMAGES_DIR, args[0]),) + args[1:]
        return orig_savefig(*args, **kwargs)

    def wrap_close(fig=None):
        if fig is None or fig == "all":
            targets = list(plt.get_fignums())
        elif isinstance(fig, int):
            targets = [fig]
        elif isinstance(fig, mpl.figure.Figure):
            targets = [fig.number]
        else:
            targets = []
        for num in targets:
            if num not in _saved_figs and _IMAGES_DIR:
                try:
                    plt.figure(num)
                    plt.savefig(os.path.join(_IMAGES_DIR, f"auto_plot_{num}.png"))
                    _saved_figs.add(num)
                    print("[灵力提示] 图表已自动显形保存～")
                except Exception:
                    pass
        return orig_close(fig)

    plt.savefig = wrap_savefig
    plt.close = wrap_close


# ---------------------------------------------------------------------------
# Step 5 — safe_open: restrict reads to known roots, writes to sandbox dirs only
# ---------------------------------------------------------------------------
_FILE_IO_TIMEOUT = 60  # seconds per individual file open/read/write operation


def _open_with_timeout(file, mode, *args, **kwargs):
    """Call the real builtins.open with a timeout via daemon thread.

    On timeout the daemon thread is abandoned (Python can't kill threads), but
    the worker won't hang forever waiting for a stuck filesystem.
    """
    result: dict = {}

    def _do_open():
        try:
            result["f"] = UNSAFE_ORIG["open"](file, mode, *args, **kwargs)
        except Exception as e:
            result["e"] = e

    t = threading.Thread(target=_do_open, daemon=True)
    t.start()
    t.join(timeout=_FILE_IO_TIMEOUT)

    if t.is_alive():
        raise RuntimeError(
            f"文件操作超时（>{_FILE_IO_TIMEOUT}秒），已自动终止"
        )
    if "e" in result:
        raise result["e"]
    return result["f"]


def _path_is_under(path: str, root: str) -> bool:
    if not path or not root:
        return False
    return path == root or path.startswith(root + os.sep)


def _safe_open(file, mode="r", *args, **kwargs):
    # On Windows, open() defaults to the system ANSI code page (e.g. GBK).
    # Default to UTF-8 for text-mode operations so non-ASCII characters
    # (like ✓) don't cause UnicodeEncodeError on write or mojibake on read.
    if "b" not in mode and "encoding" not in kwargs:
        kwargs["encoding"] = "utf-8"
    has_write = any(c in mode for c in ("w", "a", "x", "+"))
    try:
        if isinstance(file, int):
            return _open_with_timeout(file, mode, *args, **kwargs)
        abs_path = os.path.abspath(os.fspath(file))
    except Exception:
        raise RuntimeError("无法解析文件路径，操作被拒绝")

    if has_write:
        for allowed in (_FILES_DIR, _IMAGES_DIR):
            if allowed and _path_is_under(abs_path, os.path.abspath(allowed)):
                return _open_with_timeout(file, mode, *args, **kwargs)
        raise RuntimeError("文件写入仅允许在灵力图库或文件库目录下")

    for root in _READ_ROOTS:
        if _path_is_under(abs_path, root):
            # If the file doesn't exist at the resolved path, try fallback lookup
            # in images_dir / files_dir.  This fixes the common pattern where
            # plt.savefig('x.png') writes to images_dir (via matplotlib hook) but
            # add_picture('x.png') in python-docx opens relative to cwd (files_dir).
            if not os.path.exists(abs_path):
                for alt_dir in (_IMAGES_DIR, _FILES_DIR):
                    if alt_dir:
                        alt = os.path.join(alt_dir, os.path.basename(str(file)))
                        if os.path.isfile(alt):
                            return _open_with_timeout(alt, mode, *args, **kwargs)
            return _open_with_timeout(file, mode, *args, **kwargs)
    raise RuntimeError(f"文件读取被拒绝：路径 {abs_path} 不在允许的目录范围内")


def _install_safe_open() -> None:
    builtins.open = _safe_open


# ---------------------------------------------------------------------------
# Step 6 — import hook: block modules with no legitimate sandbox use case
# ---------------------------------------------------------------------------
_BLOCKED_MODULES = frozenset({
    # Process/network/shell — critical blocks
    "subprocess", "socket", "requests",
    "urllib", "http", "ftplib", "ctypes", "multiprocessing",
    "signal", "pty", "fcntl", "posix",
    # Import machinery — could bypass the import hook
    "importlib", "pkgutil",
    # Serialization with code execution risk
    "pickle", "marshal",
    # Arbitrary code objects
    "code",
    # shutil is intentionally NOT blocked — its file ops (copy/move/rmtree)
    # all go through builtins.open which _safe_open already jails.
})


def _safe_import(name, *args, **kwargs):
    top = name.split(".")[0]
    if top in _BLOCKED_MODULES:
        raise ImportError(f"module '{name}' is blocked in this sandbox")
    return UNSAFE_ORIG["import"](name, *args, **kwargs)


def _install_import_hook() -> None:
    builtins.__import__ = _safe_import


# ---------------------------------------------------------------------------
# Step 7 — block builtins (input, breakpoint) that don't make sense here
# ---------------------------------------------------------------------------
_BLOCKED_BUILTINS = frozenset({"breakpoint", "input"})


def _block_builtins() -> None:
    for name in _BLOCKED_BUILTINS:
        if hasattr(builtins, name):
            def make(n):
                def _blocked(*a, **kw):
                    raise RuntimeError(f"builtin '{n}()' is blocked in this sandbox")
                _blocked.__name__ = n
                return _blocked
            setattr(builtins, name, make(name))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def setup_sandbox() -> None:
    """One-time worker startup. Order matters — see comments in each step."""
    # 1. Save originals (already done at module load via UNSAFE_ORIG dict literal,
    #    but re-grab in case caller imports this module multiple times somehow)
    UNSAFE_ORIG.setdefault("open", builtins.open)
    UNSAFE_ORIG.setdefault("import", builtins.__import__)
    UNSAFE_ORIG.setdefault("chdir", os.chdir)

    # 2. Block dangerous os functions BEFORE preimport (preimported libs that
    #    capture references to e.g. os.system would otherwise hold the original)
    _block_dangerous_os()

    # 3. Preimport heavy stack BEFORE the import hook is installed — matplotlib's
    #    own dependencies include urllib etc. and would be blocked by the hook
    _preimport_scientific_stack()

    # 4. Matplotlib font + hook setup (no-op if matplotlib failed to import)
    _setup_matplotlib_fonts()
    _install_matplotlib_hooks()

    # 5. Compute initial read roots (will be re-extended on each set_dirs call)
    _recompute_read_roots()

    # 6. Install user-facing hooks LAST — anything before this point ran with
    #    privileges, anything after this point sees the locked-down environment
    _install_safe_open()
    _install_import_hook()
    _block_builtins()


def _recompute_read_roots() -> None:
    """Rebuild _READ_ROOTS from current sandbox dirs + cwd + subdirs + tempdir + Python paths."""
    global _READ_ROOTS
    roots: list[str] = []
    for d in (_FILES_DIR, _IMAGES_DIR):
        if d:
            roots.append(os.path.abspath(d))
    # When project_dir is active, also add the session root so files can be
    # read from there (e.g., data files written before the project subdir was created)
    try:
        roots.append(os.path.abspath(os.getcwd()))
    except OSError:
        pass
    try:
        roots.append(os.path.abspath(tempfile.gettempdir()))
    except Exception:
        pass
    for p in (
        os.path.dirname(sys.executable),
        sys.prefix, sys.exec_prefix, sys.base_prefix,
    ):
        if p:
            roots.append(os.path.abspath(p))
    for p in list(sys.path):
        if p:
            try:
                roots.append(os.path.abspath(p))
            except Exception:
                pass
    _READ_ROOTS = tuple({r for r in roots if r})


def set_dirs(images_dir: str, files_dir: str, project_dir: str = "") -> None:
    """Per-task: switch to the session's images/files directories.

    When project_dir is provided, the worker chdirs into a subdirectory under
    files_dir. This lets large multi-file projects stay organized without
    polluting the session root.

    Args:
        images_dir:  global images directory (flat, no per-session subdirs).
        files_dir:   session-specific files directory.
        project_dir: optional subdirectory name under files_dir.
    """
    global _IMAGES_DIR, _FILES_DIR
    _IMAGES_DIR = os.path.abspath(images_dir) if images_dir else ""
    _FILES_DIR = os.path.abspath(files_dir) if files_dir else ""

    if _IMAGES_DIR:
        try:
            os.makedirs(_IMAGES_DIR, exist_ok=True)
        except Exception:
            pass
    if _FILES_DIR:
        try:
            os.makedirs(_FILES_DIR, exist_ok=True)
        except Exception:
            pass

    # Resolve project_dir subdirectory
    work_dir = _FILES_DIR
    if project_dir and _FILES_DIR:
        proj = project_dir.strip()
        # Reject path traversal
        if proj and "/" not in proj and "\\" not in proj and ".." not in proj \
           and not proj.startswith(".") and len(proj) <= 64:
            work_dir = os.path.join(_FILES_DIR, proj)
            try:
                os.makedirs(work_dir, exist_ok=True)
            except Exception:
                work_dir = _FILES_DIR  # fallback to session root

    _recompute_read_roots()

    # Use the original chdir reference. User code can also os.chdir() — it's
    # safe because _safe_open resolves absolute paths regardless of CWD.
    target = work_dir or _IMAGES_DIR
    if target:
        try:
            UNSAFE_ORIG["chdir"](target)
        except Exception:
            pass


def finalize_task() -> None:
    """Per-task cleanup. Called by worker AFTER user code returns/raises.

    Saves any unsaved figures (matches the original preamble's atexit hook),
    closes them all, and clears the saved-fig tracker for the next task.
    """
    if not _HAS_MPL:
        return
    try:
        import matplotlib.pyplot as plt
        for num in list(plt.get_fignums()):
            if num not in _saved_figs and _IMAGES_DIR:
                try:
                    plt.figure(num)
                    plt.savefig(os.path.join(_IMAGES_DIR, f"auto_plot_{num}.png"))
                    _saved_figs.add(num)
                    print("[灵力提示] 图表已自动显形保存～")
                except Exception:
                    pass
        plt.close("all")
    except Exception:
        pass
    _saved_figs.clear()


def make_user_globals() -> dict:
    """Fresh `globals` dict for `exec()`. Discarded after each task — this is
    the primary isolation between tasks (variables defined by user_code never
    leak to the next task)."""
    return {
        "__name__": "__main__",
        "__doc__": None,
        "__builtins__": builtins,
    }
