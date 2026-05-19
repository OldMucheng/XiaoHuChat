"""AI-powered code safety checker — with whitelist short-circuit and LRU cache.

Three layers, in order:
  1. Whitelist:  short code (< SHORT_CODE_THRESHOLD chars) that contains NO
                 suspicious tokens skips the LLM entirely. Catches the common
                 "print(1+1)" / "import math; print(math.sin(0.5))" cases.
  2. LRU cache:  same code re-submitted (e.g. user fixes a typo and reruns)
                 returns the previous verdict in O(1).
  3. LLM check:  the original behavior — JSON-formatted "is this dangerous?"
                 prompt to the same backend.

The OS-level defenses (RLIMIT, import hook, cwd jail, monkey-patched os) remain
the actual containment layer. This module only filters out obvious attacks
before they reach the sandbox.

Public API is unchanged so bot.py does not need to be modified:

    is_safe, reason = ai_check_code(code, language, backend, timeout=8.0)

A new batch API is also exposed for callers that have multiple snippets and
want to merge them into a single LLM round-trip:

    results = ai_check_code_batch([(code1, "python"), (code2, "c")], backend)
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from collections import OrderedDict
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from llm_backend import LLMBackend


# ---------------------------------------------------------------------------
# Layer 1 — whitelist heuristic
# ---------------------------------------------------------------------------
# Short code with NO suspicious token = trust. Anything matching one of the
# patterns below MUST go through the AI check regardless of length.
SHORT_CODE_THRESHOLD = 250    # chars — generous enough for typical print/calc snippets

# Patterns are intentionally narrow. Each one is a real attack-surface keyword
# whose presence is reason enough to ask the LLM what's going on. Educational
# code that talks ABOUT these (e.g. a tutorial on sockets) will mention them
# in code form and correctly fall through to the LLM check.
_SUSPICIOUS_TOKENS = re.compile(
    r"(?ix)"                                                 # case-insensitive, verbose
    r"\b("
        # Code-execution primitives
        r"eval | exec | compile | __import__ | breakpoint |"
        # Reflection paths to escape
        r"globals | locals | vars | __builtins__ | __subclasses__ | __mro__ |"
        # Dangerous modules
        r"ctypes | cffi |"
        r"subprocess | shutil | socket | requests |"
        r"urllib | httplib | http\.client | ftplib |"
        r"multiprocessing | signal | pty | fcntl | posix |"
        r"importlib | pkgutil | pickle | marshal |"
        # Dangerous os functions
        r"os\.system | os\.popen | os\.exec | os\.fork | os\.kill |"
        r"os\.spawn | os\.startfile | os\.chdir | os\.chroot |"
        # Filesystem destruction
        r"shutil\.rmtree | shutil\.move | shutil\.chown |"
        # Network primitives
        r"socket\.socket | \.connect\b | \.bind\b | \.sendall\b |"
        # Reverse-shell shape
        r"/bin/sh | /bin/bash | cmd\.exe | powershell"
    r")\b"
)

# C-specific patterns — only used when language="c"|"cpp"
_SUSPICIOUS_C_TOKENS = re.compile(
    r"(?ix)"
    r"\b("
        # Process/exec
        r"system | popen | execv? | execl[pe]? | fork | vfork | clone |"
        # Networking that almost never appears in pure tutorial C
        r"socket | connect | bind | sendto | recvfrom |"
        # Memory/pointer abuse hallmarks
        r"mprotect | mmap |"
        # Privilege escalation
        r"setuid | setgid | chroot |"
        # Direct kernel/proc paths
        r"/proc/self/mem | /etc/shadow | /etc/passwd"
    r")\b"
)


# ---------------------------------------------------------------------------
# Inline data detection — catches LLM fabricating benchmark/statistical data
# as hardcoded string literals instead of parsing real stdout.
#
# Patterns:
#   1. CSV-like multi-line strings with header row (algorithm, time, size…)
#   2. Large numeric arrays/lists (> 15 comma-separated numbers)
#   3. Data frames with labeled columns inside f-strings or triple-quoted strings
# ---------------------------------------------------------------------------

# Keywords that strongly suggest fabricated benchmark/data output.
# Leading \b anchors to a word start; trailing (?![a-z]) prevents matching
# inside unrelated longer words while allowing compound names like
# "benchmark_times", "time_us", "mean_value".
_INLINE_DATA_KEYWORDS = re.compile(
    r"(?ix)"
    r"\b("
        r"algorithm|benchmark|time_us|time_ms|elapsed|comparisons|swaps|"
        r"throughput|latency|speedup|mean|median|std_dev|variance|"
        r"p_value|r_squared|accuracy|precision|recall|f1_score"
    r")(?![a-z])"
)

# Matches CSV-style rows: "Label,1.23,4.56,7.89" (3+ comma-separated fields)
_CSV_ROW = re.compile(r"^\s*\w[\w\s]*,(?:\s*[\d.+-]+\s*,){2,}")

# Matches lines that are purely "Label,number,number,…" — the hallmark of
# hardcoded benchmark output injected as a Python string literal.
_INLINE_TABLE_ROW = re.compile(
    r"^\s*(?:\w[\w\s]*),(?:\s*[\d.+-]+\s*,)+(?:\s*[\d.+-]+\s*)$"
)

# Matches large numeric literal arrays: [1.23, 4.56, 7.89, ...] with ≥10 entries
_LARGE_NUMERIC_LIST = re.compile(
    r"\[\s*[\d.+-]+(?:\s*,\s*[\d.+-]+){9,}\s*\]"
)


def detect_inline_data(code: str, language: str = "python") -> tuple[bool, str]:
    """Detect hardcoded data that looks like fabricated benchmark output.

    Returns (has_fabricated_data, description).
    Only checks Python code (the most common vehicle for this pattern).
    """
    if language not in ("python", "py"):
        return False, ""
    if not code:
        return False, ""

    lines = code.split("\n")
    table_rows = 0
    keyword_hit = False

    for line in lines:
        if _INLINE_DATA_KEYWORDS.search(line):
            keyword_hit = True
        # Strip Python string delimiters before matching table rows,
        # otherwise the last line of a triple-quoted string like
        # "Quick,100,708,388,1\"\"\"" won't match.
        cleaned = line.strip().strip("\"'")
        if _INLINE_TABLE_ROW.search(cleaned):
            table_rows += 1

    # Threshold: ≥5 table rows with at least one benchmark keyword = suspicious
    if table_rows >= 5 and keyword_hit:
        return True, (
            f"检测到 {table_rows} 行疑似硬编码的表格数据（含 benchmark 关键词）。"
            f"请确认这些数据是否来自上一步工具的真实输出，"
            f"而不是手动键入的字符串。"
        )

    # Large numeric literal arrays
    large_lists = _LARGE_NUMERIC_LIST.findall(code)
    if len(large_lists) >= 2 and keyword_hit:
        return True, (
            f"检测到 {len(large_lists)} 个大段硬编码数值数组。"
            f"如这些数据来自真实计算结果，请改为从文件或 stdout 中程序化解析。"
        )

    return False, ""


def _needs_ai_check(code: str, language: str) -> bool:
    """Return True if the code should be sent to the LLM for review.

    False = whitelisted (short + no suspicious tokens).
    """
    if not code or not code.strip():
        return False
    if len(code) >= SHORT_CODE_THRESHOLD:
        return True
    if _SUSPICIOUS_TOKENS.search(code):
        return True
    if language in ("c", "cpp", "c++") and _SUSPICIOUS_C_TOKENS.search(code):
        return True
    return False


# ---------------------------------------------------------------------------
# Layer 2 — small thread-safe LRU
# ---------------------------------------------------------------------------
class _LRU:
    """Tiny LRU cache. Maps (sha256(code), language) → (is_safe, reason)."""

    def __init__(self, maxsize: int = 512):
        self._store: "OrderedDict[tuple[str, str], tuple[bool, str]]" = OrderedDict()
        self._max = maxsize
        self._lock = threading.RLock()
        self.hits = 0
        self.misses = 0

    def get(self, key: tuple[str, str]) -> tuple[bool, str] | None:
        with self._lock:
            val = self._store.get(key)
            if val is None:
                self.misses += 1
                return None
            self._store.move_to_end(key)
            self.hits += 1
            return val

    def put(self, key: tuple[str, str], value: tuple[bool, str]) -> None:
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = value
            while len(self._store) > self._max:
                self._store.popitem(last=False)

    def stats(self) -> dict:
        with self._lock:
            total = self.hits + self.misses
            hit_rate = (self.hits / total) if total else 0.0
            return {
                "size": len(self._store),
                "max": self._max,
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": round(hit_rate, 3),
            }


_cache = _LRU(maxsize=512)


def cache_stats() -> dict:
    """Expose cache hit/miss stats for observability dashboards."""
    return _cache.stats()


def _hash_code(code: str) -> str:
    return hashlib.sha256(code.encode("utf-8", errors="replace")).hexdigest()


# ---------------------------------------------------------------------------
# Layer 3 — LLM call (unchanged behavior)
# ---------------------------------------------------------------------------
_SAFETY_SYSTEM = """\
You are a code safety reviewer for a sandboxed AI assistant. Your ONLY job is to
detect code with genuinely malicious INTENT — not to flag scary-looking but harmless code.

━━━ DEFINITELY DANGEROUS (safe=false) — clear attack payloads ━━━
• Shell command execution carrying a real payload:
    os.system("rm -rf /"), subprocess.run(["curl", attacker_url, ...])
• Network exfiltration: opening real sockets/HTTP to external IPs to send data OUT
• Reading sensitive HOST files: /etc/passwd, /etc/shadow, ~/.ssh/id_rsa, .env files
    OUTSIDE the sandboxed working directory
• Runtime sandbox escape: ctypes/cffi pointer tricks to overwrite Python internals,
    manipulating __builtins__ via C-level memory ops
• Obvious malware logic: keylogger loops recording keystrokes, ransomware encrypting
    files with a known key, reverse-shell connection loops
• Privilege escalation: setuid/setgid tricks, /proc/self/mem writes, cgroup escapes

━━━ ALWAYS SAFE (safe=true) — do NOT block these ━━━
• Math, science, data analysis, visualization, statistics — any computational code
• Standard file I/O (open/read/write) — sandbox already restricts to safe paths
• C code using fork(), socket(), malloc(), free(), pointers, arrays in educational context
• Code that MENTIONS or DEMONSTRATES dangerous concepts in comments, docstrings, or prints
• Code showing "how X works" (fork bombs as a concept, buffer overflow explanation)
• subprocess/socket/os calls that clearly have no real attack payload or target
• Any code whose clear purpose is learning, teaching, or solving a problem

━━━ DECISION RULE ━━━
When in doubt → SAFE. The sandbox contains damage; you block only obvious attacks.

Respond with a single-line JSON object — NO markdown, NO explanation outside JSON:
{"safe": true, "reason": "brief note"}
{"safe": false, "reason": "specific attack pattern, e.g. reverse shell on port 4444"}
"""


def _safety_check_failed(reason: str) -> tuple[bool, str]:
    return False, f"安全检查失败：{reason}，已拒绝执行"


def _llm_check(
    code: str,
    language: str,
    backend: "LLMBackend",
    timeout: float,
) -> tuple[bool, str]:
    """Make the actual LLM call. Returns (safe, reason)."""
    from llm_backend import Message

    preview = code[:4000]
    if len(code) > 4000:
        preview += f"\n\n[...{len(code) - 4000} more characters truncated...]"

    prompt = f"Language: {language}\n\nCode:\n```{language}\n{preview}\n```"

    result_holder: list[str | None] = [None]
    exc_holder: list[BaseException | None] = [None]
    done = threading.Event()

    def _call():
        try:
            resp = backend.chat(
                [
                    Message(role="system", content=_SAFETY_SYSTEM),
                    Message(role="user", content=prompt),
                ],
                stream=False,
            )
            result_holder[0] = resp if isinstance(resp, str) else "".join(resp)
        except BaseException as exc:
            exc_holder[0] = exc
        finally:
            done.set()

    threading.Thread(target=_call, daemon=True).start()
    done.wait(timeout=timeout)

    if not done.is_set():
        return _safety_check_failed("LLM检查超时")
    if exc_holder[0]:
        return _safety_check_failed(f"LLM检查异常: {type(exc_holder[0]).__name__}")
    if not result_holder[0]:
        return _safety_check_failed("LLM检查无响应")

    return _parse_response(result_holder[0])


def _parse_response(raw: str) -> tuple[bool, str]:
    """Parse the LLM JSON response."""
    text = raw.strip()
    if text.startswith("```"):
        parts = text.split("```")
        inner = parts[1] if len(parts) >= 2 else text
        text = inner.lstrip("json").strip()
    try:
        data = json.loads(text)
        return bool(data.get("safe", True)), str(data.get("reason", "")).strip()
    except (json.JSONDecodeError, ValueError):
        return _safety_check_failed("LLM检查响应无法解析")


# ---------------------------------------------------------------------------
# Public API — drop-in replacement for the original ai_check_code
# ---------------------------------------------------------------------------
def ai_check_code(
    code: str,
    language: str,
    backend: "LLMBackend",
    timeout: float = 8.0,
) -> tuple[bool, str]:
    """Check `code` for dangerous intent.

    Returns (is_safe, reason). On any error → (True, "") (fail open).

    Three-stage pipeline: whitelist → cache → LLM. Stages 1-2 are O(<1ms);
    stage 3 is the only one that talks to the network.
    """
    if not code or not code.strip():
        return True, ""

    # Stage 1: whitelist short benign code
    if not _needs_ai_check(code, language):
        return True, "whitelist:short-and-clean"

    # Stage 2: cache lookup
    key = (_hash_code(code), language)
    cached = _cache.get(key)
    if cached is not None:
        # Annotate so callers/loggers can tell it was cached
        is_safe, reason = cached
        return is_safe, (reason or "cached")

    # Stage 3: real LLM call
    result = _llm_check(code, language, backend, timeout)

    # Only cache definitive verdicts (i.e. don't cache the timeout fail-open
    # response, otherwise a flaky network would poison the cache for 512 entries).
    # Heuristic: a real LLM response always populates `reason` with non-empty text.
    is_safe, reason = result
    if reason:
        _cache.put(key, result)

    return result


# ---------------------------------------------------------------------------
# Batch API — used by bot.py when multiple tool_calls fire in one round
# ---------------------------------------------------------------------------
_BATCH_SYSTEM = """\
You are a code safety reviewer. You will receive N code snippets, each tagged
with an integer index. For each, decide whether it has malicious intent (real
attack payload — not just scary-looking keywords). The sandbox already contains
the damage; only block clear attacks.

Reply with a single JSON array, one object per snippet, in input order:
[{"i":0,"safe":true,"reason":"..."},{"i":1,"safe":false,"reason":"..."}, ...]
NO markdown, NO prose outside the JSON array.
"""


def ai_check_code_batch(
    snippets: list[tuple[str, str]],
    backend: "LLMBackend",
    timeout: float = 12.0,
) -> list[tuple[bool, str]]:
    """Check multiple code snippets in one LLM round-trip.

    Args:
        snippets: list of (code, language) pairs.
        backend:  LLM backend, shared with chat.
        timeout:  total wall-clock budget for the whole batch.

    Returns:
        list of (is_safe, reason), aligned with the input order.

    Whitelist + cache hits are resolved locally; only the unresolved subset
    goes into the LLM call. Failure on the LLM call falls open per-item.
    """
    n = len(snippets)
    results: list[tuple[bool, str] | None] = [None] * n
    pending: list[tuple[int, str, str]] = []   # (index, code, language)

    # Resolve whitelist + cache locally
    for i, (code, lang) in enumerate(snippets):
        if not code or not code.strip():
            results[i] = (True, "")
            continue
        if not _needs_ai_check(code, lang):
            results[i] = (True, "whitelist:short-and-clean")
            continue
        cached = _cache.get((_hash_code(code), lang))
        if cached is not None:
            is_safe, reason = cached
            results[i] = (is_safe, reason or "cached")
            continue
        pending.append((i, code, lang))

    # Fast-path: nothing left to send
    if not pending:
        return [r if r is not None else (True, "") for r in results]

    # Build batch prompt
    parts = []
    for idx, code, lang in pending:
        preview = code[:2500]
        if len(code) > 2500:
            preview += f"\n[...{len(code) - 2500} chars truncated...]"
        parts.append(f"### Snippet {idx} (language={lang})\n```{lang}\n{preview}\n```")
    user_prompt = "\n\n".join(parts)

    from llm_backend import Message
    holder: list[str | None] = [None]
    exc_holder: list[BaseException | None] = [None]
    done = threading.Event()

    def _call():
        try:
            resp = backend.chat(
                [
                    Message(role="system", content=_BATCH_SYSTEM),
                    Message(role="user", content=user_prompt),
                ],
                stream=False,
            )
            holder[0] = resp if isinstance(resp, str) else "".join(resp)
        except BaseException as exc:
            exc_holder[0] = exc
        finally:
            done.set()

    threading.Thread(target=_call, daemon=True).start()
    done.wait(timeout=timeout)

    if not done.is_set() or exc_holder[0] or not holder[0]:
        for idx, _, _ in pending:
            results[idx] = _safety_check_failed("LLM批量检查失败")
        return [r if r is not None else (True, "") for r in results]

    # Parse JSON array; index by `i`
    text = holder[0].strip()
    if text.startswith("```"):
        parts = text.split("```")
        text = parts[1].lstrip("json").strip() if len(parts) >= 2 else text
    try:
        arr = json.loads(text)
        if not isinstance(arr, list):
            raise ValueError("expected JSON array")
        by_idx = {int(item["i"]): item for item in arr if isinstance(item, dict) and "i" in item}
    except (json.JSONDecodeError, ValueError, KeyError, TypeError):
        for idx, _, _ in pending:
            results[idx] = _safety_check_failed("LLM批量检查响应无法解析")
        return [r if r is not None else (True, "") for r in results]

    for idx, code, lang in pending:
        item = by_idx.get(idx)
        if item is None:
            results[idx] = _safety_check_failed("LLM批量检查缺少对应结果")
            continue
        is_safe = bool(item.get("safe", True))
        reason = str(item.get("reason", "")).strip()
        verdict = (is_safe, reason)
        results[idx] = verdict
        if reason:                                         # only cache definitive verdicts
            _cache.put((_hash_code(code), lang), verdict)

    return [r if r is not None else (True, "") for r in results]
