"""FastAPI server exposing the 小狐 chatbot as a REST API with session isolation."""

import os
import re
import json
import uuid
import time
import threading

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from bot import ChatBot
from character_config import load_character
from config import (
    ALLOWED_ORIGINS,
    API_KEY,
    BASE_URL,
    CHARACTER_PATH,
    FILE_CHUNK_THRESHOLD_KB,
    FILE_MAX_SIZE_MB,
    FILES_DIR,
    IMAGE_CLEANUP_INTERVAL,
    IMAGE_MAX_AGE_HOURS,
    IMAGE_MAX_COUNT,
    IMAGES_DIR,
    MASTER_NICK,
    MASTER_QQ,
    MODEL,
    PROVIDER,
    WEB_DIR,
)
from chat_routes import create_chat_router
from file_routes import create_file_router
from logger import log
from monitor_routes import router as monitor_router
from qq_routes import create_qq_router
from vision_backend import analyze_doubao_image

SERVER_CHARACTER = load_character(CHARACTER_PATH)

app = FastAPI(title=f"{SERVER_CHARACTER.display_title} Chat API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)

# ---- Directories ----
os.makedirs(IMAGES_DIR, exist_ok=True)
os.makedirs(FILES_DIR, exist_ok=True)


class ImageManager:
    """Monitors and cleans up the images and files directories in a background thread."""

    def __init__(self, images_dir: str, files_dir: str = "", max_age_hours: int = 24,
                 max_count: int = 0, cleanup_interval: int = 3600):
        self.images_dir = images_dir
        self.files_dir = files_dir
        self.max_age_hours = max_age_hours
        self.max_count = max_count
        self.cleanup_interval = cleanup_interval
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def stats(self) -> dict:
        """Return statistics about stored images."""
        files = []
        total_size = 0
        for fname in os.listdir(self.images_dir):
            fpath = os.path.join(self.images_dir, fname)
            if os.path.isfile(fpath):
                try:
                    st = os.stat(fpath)
                    files.append({
                        "name": fname,
                        "size": st.st_size,
                        "created": st.st_ctime,
                        "modified": st.st_mtime,
                    })
                    total_size += st.st_size
                except OSError:
                    pass

        files.sort(key=lambda f: f["modified"], reverse=True)
        return {
            "count": len(files),
            "total_size": total_size,
            "total_size_mb": round(total_size / (1024 * 1024), 2),
            "max_age_hours": self.max_age_hours,
            "max_count": self.max_count or "unlimited",
            "cleanup_interval_s": self.cleanup_interval,
            "files": files[:100],
        }

    def files_stats(self) -> dict:
        """Return per-session statistics for the files directory."""
        sessions = {}
        total_files = 0
        total_size = 0
        if not self.files_dir or not os.path.isdir(self.files_dir):
            return {"sessions": {}, "total_files": 0, "total_size_mb": 0}
        for sid in os.listdir(self.files_dir):
            sess_dir = os.path.join(self.files_dir, sid)
            if not os.path.isdir(sess_dir):
                continue
            fcount = 0
            fsize = 0
            flist = []
            for fname in os.listdir(sess_dir):
                fpath = os.path.join(sess_dir, fname)
                if os.path.isfile(fpath):
                    try:
                        sz = os.path.getsize(fpath)
                        fcount += 1
                        fsize += sz
                        flist.append({"name": fname, "size": sz})
                    except OSError:
                        pass
            sessions[sid] = {"count": fcount, "size_mb": round(fsize / (1024 * 1024), 2), "files": flist}
            total_files += fcount
            total_size += fsize
        return {"sessions": sessions, "total_files": total_files, "total_size_mb": round(total_size / (1024 * 1024), 2)}

    def cleanup(self, max_age_hours: int | None = None,
                max_count: int | None = None) -> dict:
        """Remove old/excess images and files. Returns summary of what was deleted."""
        age_limit = max_age_hours if max_age_hours is not None else self.max_age_hours
        count_limit = max_count if max_count is not None else self.max_count
        now = time.time()
        deleted = []
        deleted_size = 0

        # Clean images directory
        all_files = self._collect_files(self.images_dir)
        del_files, del_size = self._purge(all_files, age_limit, count_limit, now)
        deleted.extend(del_files)
        deleted_size += del_size

        # Clean files directory (each session subfolder)
        if self.files_dir and os.path.isdir(self.files_dir):
            for sid in os.listdir(self.files_dir):
                sess_dir = os.path.join(self.files_dir, sid)
                if not os.path.isdir(sess_dir):
                    continue
                sess_files = self._collect_files(sess_dir)
                del_files, del_size = self._purge(sess_files, age_limit, count_limit, now)
                deleted.extend(f"{sid}/{f}" for f in del_files)
                deleted_size += del_size
                # Remove empty session directories
                try:
                    if not os.listdir(sess_dir):
                        os.rmdir(sess_dir)
                except OSError:
                    pass

        return {
            "deleted_count": len(deleted),
            "deleted_size_mb": round(deleted_size / (1024 * 1024), 2),
            "deleted_files": deleted[:50],
        }

    @staticmethod
    def _collect_files(directory: str) -> list[tuple[str, float, int]]:
        files = []
        if not os.path.isdir(directory):
            return files
        for fname in os.listdir(directory):
            fpath = os.path.join(directory, fname)
            if os.path.isfile(fpath):
                try:
                    files.append((fpath, os.path.getmtime(fpath), os.path.getsize(fpath)))
                except OSError:
                    pass
        files.sort(key=lambda x: x[1])
        return files

    @staticmethod
    def _purge(files: list[tuple[str, float, int]], age_limit: int,
               count_limit: int, now: float) -> tuple[list[str], int]:
        deleted = []
        deleted_size = 0
        remaining = []
        for fpath, mtime, fsize in files:
            if age_limit > 0 and mtime < now - age_limit * 3600:
                try:
                    os.remove(fpath)
                    deleted.append(os.path.basename(fpath))
                    deleted_size += fsize
                except OSError:
                    remaining.append((fpath, mtime, fsize))
            else:
                remaining.append((fpath, mtime, fsize))
        if count_limit > 0 and len(remaining) > count_limit:
            excess = remaining[:len(remaining) - count_limit]
            for fpath, mtime, fsize in excess:
                try:
                    os.remove(fpath)
                    deleted.append(os.path.basename(fpath))
                    deleted_size += fsize
                except OSError:
                    pass
        return deleted, deleted_size

    def _loop(self):
        """Background cleanup loop."""
        while not self._stop.wait(self.cleanup_interval):
            self.cleanup()

    def start(self):
        """Start the background cleanup thread."""
        if self._thread is not None:
            return
        self.cleanup()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        """Stop the background cleanup thread."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None


image_manager = ImageManager(
    IMAGES_DIR,
    files_dir=FILES_DIR,
    max_age_hours=IMAGE_MAX_AGE_HOURS,
    max_count=IMAGE_MAX_COUNT,
    cleanup_interval=IMAGE_CLEANUP_INTERVAL,
)

# NOTE: API routes (e.g. /images/stats) MUST be registered BEFORE the StaticFiles mount,
# otherwise the mount catches everything under /images/*.
# These routes are registered below after the class definitions.



class BotManager:
    """Thread-safe session manager — each session has its own ChatBot instance with isolated history."""

    def __init__(self):
        self._bots: dict[str, ChatBot] = {}
        self._last_access: dict[str, float] = {}
        self._lock = threading.Lock()
        self._ttl = 3600  # 1 hour idle timeout
        # Background GC thread — runs even when no requests come in.
        self._gc_stop = threading.Event()
        self._gc_thread: threading.Thread | None = None

    def _factory(self, sid: str = "default") -> ChatBot:
        provider = PROVIDER
        kwargs = {}
        if MODEL:
            kwargs["model"] = MODEL
        if BASE_URL:
            kwargs["base_url"] = BASE_URL
        if API_KEY:
            kwargs["api_key"] = API_KEY
        # Each session gets its own subfolder under files/
        session_files_dir = os.path.join(FILES_DIR, sid)
        return ChatBot(character_path=CHARACTER_PATH,
                       provider=provider, session_id=sid,
                       images_dir=IMAGES_DIR, files_dir=session_files_dir,
                       master_qq=MASTER_QQ, master_nick=MASTER_NICK,
                       **kwargs)

    def create(self) -> str:
        """Create a new session, return its ID."""
        sid = uuid.uuid4().hex[:12]
        with self._lock:
            self._bots[sid] = self._factory(sid)
            self._last_access[sid] = time.time()
        log.session_create(sid)
        return sid

    def get(self, sid: str) -> ChatBot:
        with self._lock:
            self._gc_locked()
            bot = self._bots.get(sid)
            if bot is None:
                bot = self._factory(sid)
                self._bots[sid] = bot
                log.session_create(sid)
            self._last_access[sid] = time.time()
            return bot

    def reset(self, sid: str):
        with self._lock:
            if sid in self._bots:
                self._bots[sid].reset()
                self._last_access[sid] = time.time()

    def remove(self, sid: str):
        with self._lock:
            self._bots.pop(sid, None)
            self._last_access.pop(sid, None)
        # Drop generation counter outside our own lock (it has its own).
        with _gen_lock:
            _session_generation.pop(sid, None)

    def _gc_locked(self):
        """Remove sessions idle longer than TTL. Caller must hold self._lock."""
        now = time.time()
        stale = [sid for sid, t in self._last_access.items() if now - t > self._ttl]
        for sid in stale:
            self._bots.pop(sid, None)
            self._last_access.pop(sid, None)
            log.session_destroy(sid, "会话空闲超时")
        # Also drop their generation counters so the dict doesn't grow forever.
        if stale:
            with _gen_lock:
                for sid in stale:
                    _session_generation.pop(sid, None)

    def _gc_loop(self):
        """Periodic cleanup so idle sessions get evicted even if no /chat lands."""
        while not self._gc_stop.wait(300):  # every 5 minutes
            try:
                with self._lock:
                    self._gc_locked()
            except Exception:
                pass

    def start_gc(self):
        if self._gc_thread is not None:
            return
        self._gc_thread = threading.Thread(target=self._gc_loop, daemon=True)
        self._gc_thread.start()

    def stop_gc(self):
        self._gc_stop.set()

    @property
    def session_count(self) -> int:
        with self._lock:
            return len(self._bots)


manager = BotManager()

# Generation counter per session — prevents stale threads from sending replies
# after being overridden by a new command.  Protected by _gen_lock.
_session_generation: dict[str, int] = {}
_gen_lock = threading.Lock()

# Per-session chat completion events — ensures old chat thread is fully done
# (including history rollback) before a new one starts.  Protected by _gen_lock.
_session_chat_done: dict[str, threading.Event] = {}


def _next_gen(sid: str) -> int:
    """Atomically increment and return the generation for a session."""
    with _gen_lock:
        gen = _session_generation.get(sid, 0) + 1
        _session_generation[sid] = gen
    return gen


def _current_gen(sid: str) -> int:
    """Read the current generation for a session (atomic)."""
    with _gen_lock:
        return _session_generation.get(sid, 0)


app.include_router(create_chat_router(manager, FILE_MAX_SIZE_MB, FILE_CHUNK_THRESHOLD_KB))
app.include_router(monitor_router)
app.include_router(create_file_router(image_manager))


@app.get("/")
def root():
    try:
        return FileResponse(
            os.path.join(WEB_DIR, "chat.html"),
            headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
        )
    except FileNotFoundError:
        return HTMLResponse("<h2>chat.html not found</h2>", status_code=404)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "character": SERVER_CHARACTER.name,
        "display_title": SERVER_CHARACTER.display_title,
        "chat_placeholder": SERVER_CHARACTER.chat_placeholder,
        "greeting_fallback": SERVER_CHARACTER.greeting_fallback,
        "sessions": manager.session_count,
        "model": MODEL or "default",
    }


def _word_formula_text_to_omml(formula: str):
    from html import escape
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls

    def run(text: str) -> str:
        if not text:
            return ""
        symbols = {
            r"\alpha": "α", r"\beta": "β", r"\gamma": "γ", r"\delta": "δ",
            r"\epsilon": "ε", r"\varepsilon": "ε", r"\zeta": "ζ", r"\eta": "η",
            r"\theta": "θ", r"\vartheta": "θ", r"\iota": "ι", r"\kappa": "κ",
            r"\lambda": "λ", r"\mu": "μ", r"\nu": "ν", r"\xi": "ξ",
            r"\pi": "π", r"\varpi": "π", r"\rho": "ρ", r"\varrho": "ρ",
            r"\sigma": "σ", r"\varsigma": "ς", r"\tau": "τ", r"\upsilon": "υ",
            r"\phi": "φ", r"\varphi": "φ", r"\chi": "χ", r"\psi": "ψ", r"\omega": "ω",
            r"\Gamma": "Γ", r"\Delta": "Δ", r"\Theta": "Θ", r"\Lambda": "Λ",
            r"\Xi": "Ξ", r"\Pi": "Π", r"\Sigma": "Σ", r"\Upsilon": "Υ",
            r"\Phi": "Φ", r"\Psi": "Ψ", r"\Omega": "Ω",
            r"\nabla": "∇", r"\partial": "∂", r"\infty": "∞", r"\hbar": "ℏ",
            r"\ell": "ℓ", r"\Re": "Re", r"\Im": "Im", r"\degree": "°", r"\circ": "°",
            r"\times": "×", r"\div": "÷", r"\pm": "±", r"\mp": "∓",
            r"\cdot": "·", r"\ast": "*", r"\star": "*", r"\propto": "∝",
            r"\le": "≤", r"\leq": "≤", r"\ge": "≥", r"\geq": "≥",
            r"\neq": "≠", r"\ne": "≠", r"\approx": "≈", r"\simeq": "≈",
            r"\sim": "~", r"\equiv": "≡", r"\cong": "≅", r"\ll": "≪", r"\gg": "≫",
            r"\in": "∈", r"\notin": "∉", r"\ni": "∋", r"\subset": "⊂", r"\supset": "⊃",
            r"\subseteq": "⊆", r"\supseteq": "⊇", r"\cup": "∪", r"\cap": "∩",
            r"\emptyset": "∅", r"\varnothing": "∅", r"\forall": "∀", r"\exists": "∃",
            r"\to": "→", r"\rightarrow": "→", r"\leftarrow": "←", r"\leftrightarrow": "<->",
            r"\mapsto": "->", r"\Rightarrow": "=>", r"\Leftarrow": "<=", r"\Leftrightarrow": "<=>",
            r"\uparrow": "↑", r"\downarrow": "↓", r"\rightleftharpoons": "<->",
            r"\sin": "sin", r"\cos": "cos", r"\tan": "tan", r"\cot": "cot",
            r"\sec": "sec", r"\csc": "csc", r"\arcsin": "arcsin", r"\arccos": "arccos",
            r"\arctan": "arctan", r"\sinh": "sinh", r"\cosh": "cosh", r"\tanh": "tanh",
            r"\ln": "ln", r"\lg": "lg", r"\log": "log", r"\exp": "exp",
            r"\max": "max", r"\min": "min", r"\arg": "arg", r"\det": "det", r"\rank": "rank",
            r"\limsup": "lim sup", r"\liminf": "lim inf",
            r"\mid": "|", r"\vert": "|", r"\lvert": "|", r"\rvert": "|",
            r"\parallel": "∥", r"\perp": "⊥", r"\angle": "∠", r"\triangle": "△",
            r"\therefore": "因此", r"\because": "因为", r"\cdots": "...", r"\ldots": "...",
            r"\quad": "    ", r"\qquad": "        ", r"\,": " ", r"\;": " ", r"\:": " ", r"\!": "",
        }
        for key, value in symbols.items():
            text = text.replace(key, value)
        return f"<m:r><m:t>{escape(text)}</m:t></m:r>"

    def render(nodes) -> str:
        return "".join(render_node(node) for node in nodes if node is not None)

    def render_node(node) -> str:
        if node is None:
            return ""
        kind = node[0]
        if kind == "text":
            return run(node[1])
        if kind == "frac":
            return f"<m:f><m:num>{render(node[1])}</m:num><m:den>{render(node[2])}</m:den></m:f>"
        if kind == "sqrt":
            return f"<m:rad><m:deg/><m:e>{render(node[1])}</m:e></m:rad>"
        if kind == "root":
            return f"<m:rad><m:deg>{render(node[1])}</m:deg><m:e>{render(node[2])}</m:e></m:rad>"
        if kind == "sup":
            return f"<m:sSup><m:e>{render_node(node[1])}</m:e><m:sup>{render(node[2])}</m:sup></m:sSup>"
        if kind == "sub":
            return f"<m:sSub><m:e>{render_node(node[1])}</m:e><m:sub>{render(node[2])}</m:sub></m:sSub>"
        if kind == "subsup":
            return f"<m:sSubSup><m:e>{render_node(node[1])}</m:e><m:sub>{render(node[2])}</m:sub><m:sup>{render(node[3])}</m:sup></m:sSubSup>"
        if kind == "limlow":
            return f"<m:limLow><m:e>{run('lim')}</m:e><m:lim>{render(node[1])}</m:lim></m:limLow>"
        if kind == "nary":
            chr_xml = escape(node[1], quote=True)
            return (
                f'<m:nary><m:naryPr><m:chr m:val="{chr_xml}"/></m:naryPr>'
                f"<m:sub>{render(node[2])}</m:sub><m:sup>{render(node[3])}</m:sup>"
                f"<m:e>{render(node[4])}</m:e></m:nary>"
            )
        if kind == "matrix":
            rows_xml = []
            for row in node[3]:
                cells = "".join(f"<m:e>{render(cell)}</m:e>" for cell in row)
                rows_xml.append(f"<m:mr>{cells}</m:mr>")
            matrix = "<m:m>" + "".join(rows_xml) + "</m:m>"
            if node[1] or node[2]:
                beg = escape(node[1], quote=True)
                end = escape(node[2], quote=True)
                return f'<m:d><m:dPr><m:begChr m:val="{beg}"/><m:endChr m:val="{end}"/></m:dPr><m:e>{matrix}</m:e></m:d>'
            return matrix
        return run(str(node[1]) if len(node) > 1 else "")

    def strip_math_delimiters(text: str) -> str:
        text = re.sub(r"\s+", " ", text or "").strip()
        text = text.replace("≤ft", "").replace(r"\le ft", r"\left")
        text = text.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
        text = text.replace(r"\geq", r"\ge").replace(r"\leq", r"\le")
        text = re.sub(r"\\frac\s*([A-Za-z0-9])\s*([A-Za-z0-9])", r"\\frac{\1}{\2}", text)
        text = re.sub(r"\\sqrt\s+([A-Za-z0-9]+)", r"\\sqrt{\1}", text)
        text = re.sub(r"(?<!\\)iint\b", r"\\iint", text)
        text = re.sub(r"(?<!\\)lim\\limits\s*([A-Za-z])\s*\\to\s*([A-Za-z0-9+\-^{}]+)", r"\\lim_{\1 \\to \2}", text)
        text = re.sub(r"\\lim\\limits\s*([A-Za-z])\s*\\to\s*([A-Za-z0-9+\-^{}]+)", r"\\lim_{\1 \\to \2}", text)
        text = re.sub(r"\\lim\\limits\s*_", r"\\lim_", text)
        text = re.sub(r"\\limits(?=[A-Za-z])", r"\\limits_", text)
        text = re.sub(r"(?<!\\)d([xyztr])\b", r"\\mathrm{d}\1", text)
        text = re.sub(r"\b([xyztuvwe])([23])\b", r"\1^\2", text)
        text = re.sub(r"\be-([A-Za-z0-9]+)\b", r"e^{-\1}", text)
        pairs = (("$$", "$$"), (r"\[", r"\]"), (r"\(", r"\)"), ("$", "$"))
        for left, right in pairs:
            if text.startswith(left) and text.endswith(right) and len(text) >= len(left) + len(right):
                return text[len(left):-len(right)].strip()
        return text

    def split_top_level(text: str, delimiter: str) -> list[str]:
        parts: list[str] = []
        start = 0
        depth = 0
        i = 0
        while i < len(text):
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}" and depth:
                depth -= 1
            elif depth == 0 and text.startswith(delimiter, i):
                parts.append(text[start:i])
                i += len(delimiter)
                start = i
                continue
            i += 1
        parts.append(text[start:])
        return parts

    class Parser:
        def __init__(self, text: str):
            self.text = text
            self.i = 0

        def parse(self, stop: str = "") -> list:
            nodes = []
            while self.i < len(self.text):
                if stop and self.text[self.i] in stop:
                    break
                if self.text.startswith(r"\end{", self.i):
                    break
                before = self.i
                atom = self.parse_atom()
                if atom is None:
                    if self.i == before:
                        self.i += 1
                    continue
                nodes.append(self.with_scripts(atom))
            return nodes

        def parse_atom(self):
            ch = self.text[self.i]
            if ch == "{":
                self.i += 1
                nodes = self.parse("}")
                if self.i < len(self.text) and self.text[self.i] == "}":
                    self.i += 1
                return ("text", "") if not nodes else ("group", nodes)
            if ch == "}":
                return None
            if ch == "\\":
                return self.parse_command()
            if ch in "^_":
                self.i += 1
                return ("text", ch)
            start = self.i
            while self.i < len(self.text) and self.text[self.i] not in r"\{}^_":
                self.i += 1
            return ("text", self.text[start:self.i])

        def parse_command(self):
            if self.text.startswith(r"\begin{", self.i):
                return self.parse_matrix_env()
            start = self.i
            self.i += 1
            while self.i < len(self.text) and self.text[self.i].isalpha():
                self.i += 1
            command = self.text[start:self.i]
            if self.i == start + 1 and self.i < len(self.text):
                command += self.text[self.i]
                self.i += 1
            if command in {r"\frac", r"\dfrac", r"\tfrac"}:
                return ("frac", self.read_group(), self.read_group())
            if command == r"\sqrt":
                self.skip_spaces()
                if self.i < len(self.text) and self.text[self.i] == "[":
                    deg = self.read_bracket_group()
                    return ("root", deg, self.read_group())
                return ("sqrt", self.read_group())
            if command in {r"\int", r"\iint", r"\iiint", r"\oint", r"\sum", r"\prod", r"\coprod"}:
                char = {r"\int": "∫", r"\iint": "∫∫", r"\iiint": "∫∫∫", r"\oint": "∮", r"\sum": "∑", r"\prod": "∏", r"\coprod": "∐"}[command]
                sub, sup = self.read_optional_scripts()
                return ("nary", char, sub, sup, [])
            if command == r"\lim":
                self.skip_ignored_command(r"\limits")
                sub, sup = self.read_optional_scripts()
                if sub:
                    return ("limlow", sub)
                base = ("text", "lim")
                if sup:
                    return ("sup", base, sup)
                return base
            if command in {r"\limits", r"\left", r"\right"}:
                self.skip_spaces()
                if self.i < len(self.text) and self.text[self.i] in "()[]|{}.":
                    ch = self.text[self.i]
                    self.i += 1
                    return ("text", "" if ch == "." else ch)
                return ("text", "")
            if command in {r"\mathrm", r"\mathbf", r"\mathit", r"\text"}:
                return ("group", self.read_group())
            if command in {r"\vec", r"\bar", r"\overline", r"\hat", r"\dot"}:
                return ("group", self.read_group())
            if command == r"\to":
                return ("text", "→")
            if command in {r"\le", r"\leq"}:
                return ("text", "≤")
            if command in {r"\ge", r"\geq"}:
                return ("text", "≥")
            if command in {r"\ne", r"\neq"}:
                return ("text", "≠")
            if command in {r"\approx", r"\simeq"}:
                return ("text", "≈")
            if command in {r"\in", r"\notin", r"\subset", r"\subseteq", r"\cup", r"\cap"}:
                set_symbols = {r"\in": "∈", r"\notin": "∉", r"\subset": "⊂", r"\subseteq": "⊆", r"\cup": "∪", r"\cap": "∩"}
                return ("text", set_symbols[command])
            if command == r"\mid":
                return ("text", "|")
            if command == r"\partial":
                return ("text", "∂")
            if command in {r"\sin", r"\cos", r"\tan", r"\cot", r"\sec", r"\csc", r"\arcsin", r"\arccos", r"\arctan", r"\sinh", r"\cosh", r"\tanh", r"\ln", r"\lg", r"\log", r"\exp", r"\max", r"\min", r"\arg", r"\det", r"\rank"}:
                return ("text", command[1:])
            if command in {r"\quad", r"\qquad"}:
                return ("text", "    ")
            if command == r"\big":
                return ("text", "")
            if command == r"\underline":
                content = ''.join(node[1] if node[0] == "text" else "_" for node in self.read_group()).strip()
                return ("text", "____" if not content else content)
            if command in {r"\\", r"\,", r"\;", r"\!"}:
                return ("text", " ")
            if command in {r"\{", r"\}"}:
                return ("text", command[1])
            return ("text", command)

        def parse_matrix_env(self):
            name_start = self.i + len(r"\begin{")
            name_end = self.text.find("}", name_start)
            if name_end < 0:
                self.i += len(r"\begin{")
                return ("text", r"\begin{")
            env = self.text[name_start:name_end]
            end_tag = rf"\end{{{env}}}"
            body_start = name_end + 1
            body_end = self.text.find(end_tag, body_start)
            if body_end < 0:
                self.i = body_start
                return ("text", rf"\begin{{{env}}}")
            body = self.text[body_start:body_end]
            row_marker = "__OMML_ROW_BREAK__"
            body = body.replace(r"\\", row_marker)
            self.i = body_end + len(end_tag)
            delimiters = {
                "pmatrix": ("(", ")"),
                "bmatrix": ("[", "]"),
                "Bmatrix": ("{", "}"),
                "vmatrix": ("|", "|"),
                "cases": ("{", ""),
                "matrix": ("", ""),
                "array": ("", ""),
                "aligned": ("", ""),
                "gathered": ("", ""),
            }
            left, right = delimiters.get(env, ("", ""))
            rows = []
            for row_text in split_top_level(body, row_marker):
                row_text = row_text.strip()
                if not row_text:
                    continue
                rows.append([Parser(cell.strip()).parse() for cell in split_top_level(row_text, "&")])
            return ("matrix", left, right, rows or [[[("text", "")]]])

        def read_group(self, script: bool = False) -> list:
            self.skip_spaces()
            if self.i >= len(self.text):
                return []
            if self.text[self.i] == "{":
                self.i += 1
                nodes = self.parse("}")
                if self.i < len(self.text) and self.text[self.i] == "}":
                    self.i += 1
                return nodes
            if script:
                return [self.read_script_atom()]
            return [self.parse_atom()]

        def read_bracket_group(self) -> list:
            self.skip_spaces()
            if self.i >= len(self.text) or self.text[self.i] != "[":
                return []
            self.i += 1
            start = self.i
            depth = 1
            while self.i < len(self.text):
                if self.text[self.i] == "[":
                    depth += 1
                elif self.text[self.i] == "]":
                    depth -= 1
                    if depth == 0:
                        body = self.text[start:self.i]
                        self.i += 1
                        return Parser(body).parse()
                self.i += 1
            return Parser(self.text[start:self.i]).parse()

        def read_script_atom(self):
            self.skip_spaces()
            if self.i >= len(self.text):
                return ("text", "")
            if self.text[self.i] == "\\":
                return self.parse_command()
            ch = self.text[self.i]
            if ch in "([":
                close = ")" if ch == "(" else "]"
                start = self.i
                depth = 0
                while self.i < len(self.text):
                    if self.text[self.i] == ch:
                        depth += 1
                    elif self.text[self.i] == close:
                        depth -= 1
                        self.i += 1
                        if depth == 0:
                            break
                        continue
                    self.i += 1
                return ("text", self.text[start:self.i])
            self.i += 1
            return ("text", ch)

        def read_optional_scripts(self) -> tuple[list, list]:
            sub: list = []
            sup: list = []
            while True:
                self.skip_spaces()
                self.skip_ignored_command(r"\limits")
                self.skip_spaces()
                if self.i >= len(self.text) or self.text[self.i] not in "^_":
                    break
                mark = self.text[self.i]
                self.i += 1
                value = self.read_group(script=True)
                if mark == "_":
                    sub = value
                else:
                    sup = value
            return sub, sup

        def skip_ignored_command(self, command: str) -> bool:
            if self.text.startswith(command, self.i):
                self.i += len(command)
                return True
            return False

        def read_nary_body(self) -> list:
            start = self.i
            while self.i < len(self.text) and not self.text.startswith(r"\end{", self.i):
                if self.text[self.i] in "+-=,;":
                    break
                self.i += 1
            body = self.text[start:self.i].strip()
            return Parser(body).parse() if body else []

        def with_scripts(self, atom):
            sub, sup = self.read_optional_scripts()
            if atom[0] == "group":
                base = ("text", "") if not atom[1] else atom[1][0] if len(atom[1]) == 1 else ("group", atom[1])
            else:
                base = atom
            if sub and sup:
                return ("subsup", base, sub, sup)
            if sub:
                return ("sub", base, sub)
            if sup:
                return ("sup", base, sup)
            return atom

        def skip_spaces(self):
            while self.i < len(self.text) and self.text[self.i].isspace():
                self.i += 1

    def render_node_with_group(node) -> str:
        if node[0] == "group":
            return render(node[1])
        return render_node(node)

    old_render_node = render_node

    def _safe_render_node(node) -> str:
        if node is None:
            return ""
        if node[0] == "group":
            return render(node[1])
        return old_render_node(node)

    render_node = _safe_render_node

    text = strip_math_delimiters(formula)
    body = render(Parser(text).parse()) or run(text)
    return parse_xml(f'<m:oMath {nsdecls("m")}>{body}</m:oMath>')


def _looks_like_formula_line(line: str) -> bool:
    text = (line or "").strip()
    if not text or len(text) > 180:
        return False
    if re.search(r"(\\frac|\\sqrt|\\sum|\\prod|\\coprod|\\int|\\iint|\\iiint|\\oint|\\lim|\\begin\{|\\end\{|\\mathrm|\\mathbf|\\vec|\\dot|\\bar|\\subset|\\supset|\\in\b|\\notin|\\cup|\\cap|\\forall|\\exists)", text):
        return True
    if re.search(r"[A-Za-z0-9)}\]]\s*[_^]\s*[{A-Za-z0-9(]", text):
        return True
    if re.search(r"[=≈≠≤≥±∓×÷∝∫∮∑∏√∞∂∇πθλμΩωαβγδφσρΓΔΘΛΞΠΣΦΨ∈∉⊂⊃⊆⊇∪∩∀∃∥⊥∠]", text) and re.search(r"[A-Za-z0-9]", text):
        return True
    return bool(re.search(r"\b(sin|cos|tan|log|ln|lim)\b", text, re.I) and re.search(r"[=+\-*/^_]", text))


def _add_word_formula_paragraph(doc, formula: str):
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Pt

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(6)
    p._p.append(_word_formula_text_to_omml(formula))
    return p


def _split_inline_latex(text: str) -> list[tuple[bool, str]]:
    parts: list[tuple[bool, str]] = []
    pos = 0
    pattern = re.compile(r"\\\((.+?)\\\)|\\\[(.+?)\\\]|\$(.+?)\$")
    for match in pattern.finditer(text or ""):
        if match.start() > pos:
            parts.extend(_split_plain_inline_formula(text[pos:match.start()]))
        formula = next(group for group in match.groups() if group is not None)
        parts.append((True, formula.strip()))
        pos = match.end()
    if pos < len(text or ""):
        parts.extend(_split_plain_inline_formula(text[pos:]))
    return parts


def _split_plain_inline_formula(text: str) -> list[tuple[bool, str]]:
    if not text:
        return []
    if re.search(r"[\\{}]", text):
        return [(False, text)]
    formula_token = r"[A-Za-z0-9πθλμΩωαβγδφσρΓΔΘΛΞΠΣΦΨ∫∑∏√∞∂∇≈≠≤≥±∓×÷∝∈∉⊂⊃⊆⊇∪∩∀∃∥⊥∠₀-₉⁰-⁹²³ⁿ₊₋⁺⁻+\-*/=(),.|]+"
    pattern = re.compile(
        rf"(?P<label>【(?:答案|结论)】)\s*(?P<answer>{formula_token})|"
        rf"(?P<formula>(?:[A-Za-zπθλμΩωαβγδφσρ][A-Za-z0-9₀-₉]*|[0-9]+)\s*[₀-₉⁰-⁹²³ⁿ_^]|"
        rf"(?:[A-Za-zπθλμΩωαβγδφσρ][A-Za-z0-9₀-₉]*|[0-9]+)\s*[+\-−*/=]\s*{formula_token}|"
        rf"[∫∑∏√]\s*{formula_token}|"
        rf"{formula_token}\s*(?:²|³|ⁿ|₀|₁|₂|₃|₄|₅|₆|₇|₈|₉))"
    )
    parts: list[tuple[bool, str]] = []
    pos = 0
    for match in pattern.finditer(text):
        start, end = match.span()
        if start > pos:
            parts.append((False, text[pos:start]))
        label = match.groupdict().get("label")
        answer = match.groupdict().get("answer")
        if label and answer:
            parts.append((False, label))
            parts.append((True, _unicode_formula_to_latex(answer)))
        else:
            value = match.group("formula")
            parts.append((True, _unicode_formula_to_latex(value)))
        pos = end
    if pos < len(text):
        parts.append((False, text[pos:]))
    return parts or [(False, text)]


def _unicode_formula_to_latex(text: str) -> str:
    text = (text or "").strip()
    if not text:
        return text
    supers = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻ⁿ", "0123456789+-n")
    subs = str.maketrans("₀₁₂₃₄₅₆₇₈₉₊₋", "0123456789+-")
    text = text.replace("−", "-").replace("×", r"\times ").replace("÷", r"\div ")
    text = re.sub(r"([A-Za-z0-9)\]])([⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻ⁿ]+)", lambda m: f"{m.group(1)}^{{{m.group(2).translate(supers)}}}", text)
    text = re.sub(r"([A-Za-z])([₀₁₂₃₄₅₆₇₈₉₊₋]+)", lambda m: f"{m.group(1)}_{{{m.group(2).translate(subs)}}}", text)
    text = re.sub(r"(?<![A-Za-z])([A-Za-z0-9(){}+\-]+)\s*/\s*([A-Za-z0-9(){}+\-]+)(?![A-Za-z])", r"\\frac{\1}{\2}", text)
    return text


def _append_word_text_run(paragraph, text: str):
    if text:
        paragraph.add_run(text)


def _paragraph_visible_text(paragraph) -> str:
    texts = paragraph._p.xpath(".//w:t/text() | .//m:t/text()")
    return "".join(str(t) for t in texts)


def _convert_inline_latex_in_paragraph(paragraph) -> bool:
    text = paragraph.text or _paragraph_visible_text(paragraph)
    parts = _split_inline_latex(text)
    if not any(is_formula for is_formula, _ in parts):
        return False
    paragraph._p.clear_content()
    for is_formula, value in parts:
        if is_formula:
            try:
                paragraph._p.append(_word_formula_text_to_omml(value))
            except Exception:
                _append_word_text_run(paragraph, r"\(" + value + r"\)")
        else:
            _append_word_text_run(paragraph, value)
    return True


def _count_unconverted_latex(doc) -> int:
    markers = (
        r"\frac", r"\sqrt", r"\lim", r"\begin", r"\end",
        r"\mathrm", r"\vec", r"\mathbf", "≤ft", r"\le ft",
    )
    count = 0
    for p in doc.paragraphs:
        text = p.text or ""
        if any(marker in text for marker in markers):
            count += 1
            continue
        if re.search(r"(?<!\w)[A-Za-z0-9]+[_^][A-Za-z0-9{]", text):
            count += 1
    return count


def _convert_docx_formula_paragraphs(path: str) -> dict[str, int | bool]:
    result = {"changed": False, "remaining": 0, "ok": True}
    if not path.lower().endswith(".docx") or not os.path.isfile(path):
        return result
    from docx import Document

    doc = Document(path)
    changed = False
    for p in doc.paragraphs:
        text = p.text.strip()
        if _convert_inline_latex_in_paragraph(p):
            changed = True
            continue
        if not _looks_like_formula_line(text):
            continue
        if p._p.xpath(".//m:oMath"):
            continue
        p._p.clear_content()
        p._p.append(_word_formula_text_to_omml(text))
        changed = True
    remaining = _count_unconverted_latex(doc)
    if remaining:
        log.warning(f"Word公式转换后仍有 {remaining} 段疑似未转换公式：{path}", "docx", "word")
    if changed:
        doc.save(path)
    return {"changed": changed, "remaining": remaining, "ok": remaining == 0}


def _image_to_word_fallback(bot, task_text: str) -> str:
    image_path = getattr(bot, "last_input_image", "")
    if not image_path or not os.path.isfile(image_path):
        return ""
    vr = analyze_doubao_image(image_path, "请完整提取图片中的文字和主要内容，保持原有顺序与层级。")
    if vr.get("error"):
        return f"[图片转 Word 失败] 识图失败：{vr['error']}"
    text = vr.get("text", "").strip() or "（未识别到文字内容）"
    try:
        from docx import Document
        from docx.shared import Pt
        from docx.oxml.ns import qn
        doc = Document()
        style = doc.styles["Normal"]
        style.font.name = "宋体"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
        style.font.size = Pt(11)
        doc.add_heading("图片内容提取", level=1)
        doc.add_paragraph("原始任务：" + re.sub(r"\s+", " ", task_text).strip()[:300])
        doc.add_paragraph("识别内容：")
        for line in text.splitlines():
            if _looks_like_formula_line(line):
                _add_word_formula_paragraph(doc, line)
            else:
                doc.add_paragraph(line if line.strip() else " ")
        output_path = os.path.join(bot.files_dir, "图片内容提取.docx")
        doc.save(output_path)
        if output_path not in bot.last_files:
            bot.last_files.append(output_path)
        return "[兜底处理] 已根据图片识别结果生成 Word 文档：图片内容提取.docx"
    except Exception as exc:
        return f"[图片转 Word 失败] 生成 Word 失败：{type(exc).__name__}: {exc}"



app.include_router(create_qq_router(
    manager,
    FILES_DIR,
    FILE_MAX_SIZE_MB,
    FILE_CHUNK_THRESHOLD_KB,
    MASTER_QQ,
    MASTER_NICK,
    _next_gen,
    _current_gen,
    _gen_lock,
    _session_chat_done,
    _convert_docx_formula_paragraphs,
    _image_to_word_fallback,
))


def _warmup_prompt_cache():
    """Send a minimal request to the LLM to populate Anthropic's prompt cache.

    The system prompt is marked with cache_control, so the first real user
    request reuses this cached prefix instead of paying a cold-start penalty.
    Runs in a background thread so it doesn't block server startup.
    """
    import logging
    logger = logging.getLogger("warmup")

    # Pre-import heavy modules while we're at it
    try:
        import anthropic  # noqa: F401
        import openai    # noqa: F401
    except Exception:
        pass

    try:
        provider = PROVIDER
        kwargs = {}
        if MODEL:
            kwargs["model"] = MODEL
        if BASE_URL:
            kwargs["base_url"] = BASE_URL
        if API_KEY:
            kwargs["api_key"] = API_KEY

        from bot import ChatBot
        warmup_bot = ChatBot(
            character_path=CHARACTER_PATH,
            provider=provider,
            session_id="_warmup",
            images_dir=IMAGES_DIR,
            files_dir=os.path.join(FILES_DIR, "_warmup"),
            **kwargs,
        )

        # Use a minimal message that won't trigger tools or file ops
        t0 = time.time()
        warmup_bot._light_chat("你好", use_stream=True)
        elapsed = (time.time() - t0) * 1000
        logger.info(f"Prompt cache warmed (light prompt, {elapsed:.0f}ms)")

        # Also warm the full prompt if provider is anthropic
        if provider == "anthropic":
            warmup_bot._upgrade_prompt()
            t0 = time.time()
            warmup_bot._light_chat("你好", use_stream=True)
            elapsed = (time.time() - t0) * 1000
            logger.info(f"Prompt cache warmed (full prompt, {elapsed:.0f}ms)")

        warmup_bot.reset()
    except Exception as e:
        logger.warning(f"Prompt cache warmup skipped: {e}")


@app.on_event("startup")
def _startup():
    image_manager.start()
    manager.start_gc()
    # Warm the LLM prompt cache in background — doesn't block startup
    threading.Thread(target=_warmup_prompt_cache, daemon=True).start()


# Mount static routes — must be AFTER API routes
app.mount("/images", StaticFiles(directory=IMAGES_DIR), name="images")
app.mount("/files", StaticFiles(directory=FILES_DIR), name="files")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True, app_dir=os.path.dirname(__file__))
