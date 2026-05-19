"""Chat bot core — conversation management and response generation."""

import datetime
import os
import re
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from character_config import CharacterConfig, load_character
from system_prompt import build_system_prompt, build_light_prompt
from llm_backend import (
    LLMBackend, Message, ToolCall, ChatResponse,
    create_backend, ALL_TOOLS,
    GENERATE_IMAGE_TOOL, ANALYZE_IMAGE_TOOL,
    RUN_PYTHON_TOOL, RUN_C_TOOL,
)
from guard import check_input, in_character_block_response
from executor import execute_python, format_result, cancel_execution
from c_executor import execute_c, format_c_result
from parallel_reader import parallel_read_and_summarize, format_parallel_read_result
from file_extractors import extract_to_text_file, is_extractable_document
from config import CHARACTER_PATH, IMAGES_DIR, FILES_DIR, STEM_DOCX_GUIDELINES_PATH, LOCAL_ENV_DIR
from log_store import exec_log, ExecLogEntry, op_log, OpLogEntry
from image_backend import generate_doubao_image
from vision_backend import analyze_doubao_image
from logger import log
from memory_store import MemoryStore
from media_intent import (
    INTENT_IMAGE_GENERATION,
    INTENT_PROGRAMMATIC_PLOT,
    MediaIntentInput,
    classify_media_intent,
)
from code_safety import ai_check_code
from deliverables_tracker import (
    begin_turn,
    needs_followup,
    format_final_checklist,
    format_task_checklist,
    TrackerState,
    should_track,
)

MAX_TOOL_ITERATIONS = 100  # Complex multi-file C tasks + compile→fix→retest cycles need headroom
MAX_CONTEXT_MSGS = 14     # auto-compress when in-loop messages exceed this
KEEP_RECENT_MSGS = 6      # keep the last N messages un-compressed (3 tool rounds)

RECENT_TURNS = 6   # Bug-fix: was 3; more context = better multi-turn continuity
MEMORY_TOP_K = 8   # max memory entries to retrieve per query
MEMORY_DB_PATH = os.path.join(LOCAL_ENV_DIR, "memory.sqlite3")

# SubAgent resilience
SUBAGENT_MAX_RETRIES = 2         # retry count on failure (3 total attempts)
SUBAGENT_TIMEOUT_S = 120         # per-subagent wall-clock timeout
CIRCUIT_BREAKER_THRESHOLD = 3    # consecutive failures before opening circuit
CIRCUIT_COOLDOWN_S = 60          # cooldown before circuit half-opens


class ChatBot:
    def __init__(self, character_path: str = CHARACTER_PATH,
                 provider: str = "anthropic", session_id: str = "default",
                 images_dir: str = IMAGES_DIR,
                 files_dir: str = FILES_DIR,
                 max_history_turns: int = RECENT_TURNS,
                 master_qq: int = 0, master_nick: str = "",
                 **backend_kwargs):
        self.character: CharacterConfig = load_character(character_path)
        self.master_qq = master_qq
        self.master_nick = master_nick
        self.full_system_prompt: str = build_system_prompt(
            self.character, master_qq=master_qq, master_nick=master_nick,
        )
        self.light_system_prompt: str = build_light_prompt(
            self.character, master_qq=master_qq, master_nick=master_nick,
        )
        # Start with light prompt for faster simple chats; upgrade on demand
        self.system_prompt: str = self.light_system_prompt
        self._prompt_upgraded: bool = False
        # Number of consecutive non-technical turns required to fall back to light
        self._casual_streak: int = 0
        self.DOWNGRADE_AFTER_CASUAL: int = 4
        self.backend: LLMBackend = create_backend(provider, **backend_kwargs)
        self.history: list[Message] = []
        self.session_id: str = session_id
        self.memory: MemoryStore = MemoryStore(
            path=MEMORY_DB_PATH,
            namespace=f"session:{session_id}",
        )
        self._user_memories: dict[int, MemoryStore] = {}   # per-user private memory
        self.images_dir: str = images_dir
        self.files_dir: str = files_dir
        self.max_history_turns: int = max_history_turns
        self.last_images: list[str] = []  # local file paths from last chat turn
        self.last_files: list[str] = []   # generated files (txt, xlsx, docx, py, etc.)
        self.last_input_image: str = ""  # most recent user-sent image path for image-to-image
        # Thread-safe history access (Bug-fix: QQ webhook rollback was racing with appends)
        self._history_lock = threading.RLock()
        self._pending_tool_note: str = ""  # set by _chat_with_tools; consumed by caller
        # Track active sub-session IDs for parallel tool calls (for cancellation)
        self._tool_session_lock = threading.Lock()
        self._active_tool_sessions: set[str] = set()
        # SubAgent circuit breaker — prevents cascading failures
        self._subagent_failures: int = 0
        self._circuit_open: bool = False
        self._circuit_opened_at: float = 0.0
        # Real-time progress reporter for long-running tasks (e.g. QQ push)
        self._progress_reporter = None  # callable or None
        if images_dir:
            os.makedirs(images_dir, exist_ok=True)
        if files_dir:
            os.makedirs(files_dir, exist_ok=True)
        # Deliverables tracking — prevents the LLM from short-circuiting
        # multi-deliverable requests (paper+PPT+Excel+code...)
        self._trackers: dict[str, TrackerState] = {}
        # F: Stdout tracking — detects when LLM ignores large stdout from
        # previous tool and fabricates hardcoded data instead.
        self._prev_stdout_len: int = 0
        self._prev_tool_name: str = ""
        self._max_followup_per_turn = 3
        # I: Crash downgrade tracking — detects when LLM shrinks data size
        # after a crash instead of fixing the bug.
        self._last_crash: tuple | None = None  # (tool_name, sizes, exit_code)
        # Project-dir continuity — set on first auto-allocation in a turn,
        # reused by every subsequent tool call in the SAME user turn so all
        # files land in one folder. Reset at the start of each chat()/chat_stream().
        self._active_project_dir: str | None = None
        # Set of project_dirs actually used in the current turn — used to
        # detect drift (LLM passed different explicit project_dir between calls)
        # so we can fire an early blocking reminder. Reset per turn.
        self._used_project_dirs_this_turn: set[str] = set()
        # Guards _resolve_project_dir so parallel tool calls
        # (ThreadPoolExecutor in _chat_with_tools) don't race-allocate
        # different folders. Without this, two parallel calls can both
        # observe _active_project_dir=None and only one of them allocates,
        # while the other (whose code doesn't trigger _code_produces_output)
        # returns "" — splitting outputs across two locations.
        self._project_dir_lock: threading.Lock = threading.Lock()
        # Serialises chat() / chat_stream() so a new turn cannot start
        # while the previous one is still touching shared bot state
        # (last_files, last_images, history, _active_project_dir, ...).
        # server.py only waits 10 s for an old turn to unwind after cancel
        # — if the LLM is mid-think or the retry loop is still going, both
        # turns can otherwise concurrently mutate this same instance and
        # files from one turn leak into the other's last_files reply.
        self._chat_lock: threading.Lock = threading.Lock()
        # Mod F: Anti-drift loop detection. Sliding window of the last N
        # iterations' (predominant_tool_name, had_any_output) tuples.
        # When the LLM spends 5 consecutive iterations writing source code
        # via run_python without compiling/running/producing deliverables,
        # we inject a blocking reminder. Reset per turn in _chat_with_tools.
        self._recent_tool_types: list[tuple[str, bool]] = []
        # One-shot flag so a single drift streak only fires one reminder.
        # Cleared whenever a "good" iteration breaks the streak.
        self._drift_reminded_streak: bool = False
        # Mod G: Up-frequency deliverable reminders. Tracks when the
        # mid-loop reminder fired and how many consecutive ignores in a row,
        # so we can escalate from regular → consecutive → highest-priority
        # without waiting for the original iter-3/iter-7 schedule.
        self._mid_reminder_last_iter: int = -1
        self._mid_reminder_consecutive: int = 0

    def set_progress_reporter(self, cb):
        """Set a callback for real-time progress during long tool executions.

        cb(message: str) — called at ~60s intervals while Python/C code runs.
        Set to None to disable.  Typical use: push to QQ via napcat.
        """
        self._progress_reporter = cb

    # Regex patterns for technical topic detection — avoids substring false positives
    _TECH_PATTERNS = [
        # Math / physics / engineering
        r"(计算|求解|积分|微分|求导|导数|方程|矩阵|行列式|级数|收敛|极限)",
        r"(傅里叶|拉普拉斯|卷积|特征值|特征向量|正交|对角化)",
        r"(编程|代码|写(一个|段|个)|实现|算法|leetcode|力扣)",
        r"(python|c语言|c\+\+|java|go|rust|javascript|typescript|matlab|verilog)",
        r"(电路|信号|频率|电压|电流|阻抗|滤波|放大|振荡)",
        r"(概率|统计|分布|随机|模拟|蒙特卡洛|回归|分类|聚类)",
        # Drawing & visualization — wide gap to handle mixed CN/EN text
        r"(画|绘制|生成|展示|做|来|帮我)(.{0,15})(图|曲线|图表|图像|散点|柱状|饼图|热力|函数图像|流程图|思维导图)",
        r"(生图|出图|生成图片|画一张|画个|画幅|文生图)",
        r"(plt|matplotlib|seaborn|plot|figure|可视化|画一下|绘一下)",
        # File operations — wide gap + standalone file-format keywords
        r"(修改|读取|分析|处理|编辑|优化)(.{0,15})(文件|html|网页|文档|代码|表格|脚本|数据|配置)",
        r"(生成|创建|制作|写|做|搞|帮我)(.{0,15})(文件|文档|表格|报告|网页|脚本|程序|代码|报表)",
        # Standalone file-format keywords (high precision — these strongly imply file generation)
        r"Excel|Word|PPT|CSV|PDF|docx|xlsx|pptx|markdown|\.json\b|\.csv\b",
        r"(电子表格|演示文稿|文本文档|数据可视化|统计图表)",
        # Standalone general verbs that imply creation with common objects
        r"(帮我|帮忙).{0,10}(生成|创建|制作|写|做|画|改|处理|分析|搞)",
        # English
        r"\b(calculate|solve|integral|derivative|matrix|eigenvalue|algorithm)\b",
        r"\b(plot|graph|chart|visualiz|code|python|circuit|signal)\b",
    ]
    _TECH_COMPILED = [re.compile(p) for p in _TECH_PATTERNS]

    def _looks_technical(self, user_input: str) -> bool:
        """Route technical questions to the full prompt.

        Checks the current message AND recent conversation context, so
        follow-ups like "那从0到1呢?" correctly inherit technical mode.

        Also uses should_track() as a routing signal: if the message looks
        like a multi-deliverable request, it MUST use the full prompt so the
        LLM sees tool definitions. This prevents the "memory allocator bug"
        where light_prompt was accidentally used for a heavy task.
        """
        if should_track(user_input):
            return True
        if self._match_tech(user_input):
            return True
        # Check recent history: if the last few turns were technical,
        # treat this message as a technical follow-up too
        recent = self.history[-6:] if len(self.history) > 6 else self.history
        for m in recent:
            if m.role == "user" and self._match_tech(m.content or ""):
                return True
        return False

    def _match_tech(self, text: str) -> bool:
        """Check if a single piece of text matches any tech pattern."""
        for pat in self._TECH_COMPILED:
            if pat.search(text):
                return True
        return False

    # ------------------------------------------------------------------
    # Project-folder helpers — auto-create dated folders for file/image output
    # ------------------------------------------------------------------
    _OUTPUT_CODE_PATTERNS: tuple[re.Pattern, ...] = ()

    @staticmethod
    def _code_produces_output(code: str) -> bool:
        """Check if code generates a *real deliverable* (image, doc, data file).

        Used to decide whether to auto-allocate a dated project folder.

        v2 (2025-05-03): tightened from the original "anything that opens a
        file for writing" to actual deliverable patterns. The old version
        treated `open("foo.c", "w")` as a deliverable, which made writing
        intermediate source code files trigger a fresh project folder
        allocation — splitting a multi-step task across `5月3日（1）`,
        `5月3日（2）`, `5月3日（3）` etc. and breaking subsequent tool calls
        that tried to read the previously-written files.

        Source-code files (.c/.h/.py written for later compile/import) are
        intentionally NOT treated as deliverables — they're scaffolding,
        not output. The auto-allocation only fires when the code is about
        to produce something the *user* asked for.
        """
        if not code or not isinstance(code, str):
            return False
        if ChatBot._OUTPUT_CODE_PATTERNS == ():
            ChatBot._OUTPUT_CODE_PATTERNS = tuple(re.compile(p) for p in [
                # ── Images ──
                r'(?:plt|figure|fig|ax\d*)\.savefig\s*\(',
                r'plt\.imsave\s*\(',
                r'(?:cv2|imageio|skimage\.io)\.imwrite\s*\(',
                r'PIL\.Image\.', r'Image\.open\s*\(.*\)\.save\s*\(',
                # ── Office documents ──
                r'\bopenpyxl\b',
                r'\bfrom\s+docx\b', r'\bimport\s+docx\b',
                r'\bfrom\s+pptx\b', r'\bimport\s+pptx\b',
                r'wb\.save\s*\(', r'doc\.save\s*\(', r'prs\.save\s*\(',
                # Explicit .save() to office/data formats only — no generic .save
                r'\.save\s*\(\s*[\'"][^\'"]+\.(?:xlsx|docx|pptx|pdf)[\'"]',
                # ── Data files ──
                r'\.to_csv\s*\(', r'\.to_excel\s*\(', r'\.to_json\s*\(',
                r'\.to_parquet\s*\(', r'\.to_pickle\s*\(',
                r'\.to_markdown\s*\(', r'\.to_html\s*\(',
                r'\bjson\.dump\s*\(', r'\bpickle\.dump\s*\(',
                r'csv\.(?:writer|DictWriter)\s*\(',
                # ── Explicit HTML write (the only `open(...)` pattern kept) ──
                r'open\s*\(\s*[\'"][^\'"]+\.html?[\'"]\s*,\s*[\'"][wa]',
                # ── Word/PPT image embedding ──
                r'add_picture\s*\(', r'inline_shapes\.add_picture',
            ])
        for pat in ChatBot._OUTPUT_CODE_PATTERNS:
            if pat.search(code):
                return True
        return False

    def _next_project_dir(self) -> str:
        """Return next dated project folder name, e.g. '5月2日（3）'.

        Scans the session's files_dir for existing folders matching today's
        date pattern and returns the next counter value.
        """
        today = datetime.date.today()
        prefix = f"{today.month}月{today.day}日（"

        max_n = 0
        if os.path.isdir(self.files_dir):
            for name in os.listdir(self.files_dir):
                if name.startswith(prefix) and name.endswith("）"):
                    try:
                        n = int(name[len(prefix):-1])
                        if n > max_n:
                            max_n = n
                    except ValueError:
                        pass
        return f"{prefix}{max_n + 1}）"

    def _resolve_project_dir(self, explicit: str, code: str) -> str:
        """Return the project_dir to use for this tool call.

        Continuity rule (per-turn):
          - LLM explicitly passed project_dir → respect it AND remember it,
            so subsequent calls in the same turn that don't pass project_dir
            still land in the same folder.
          - Already have an active project_dir for this turn → reuse it.
            (This is what fixes the original bug: previously every call
             that didn't pass project_dir got a freshly-allocated folder,
             scattering files across `5月3日（1）`, `（2）`, `（3）` ...)
          - No active dir AND code produces a real deliverable → allocate
            a fresh folder, remember it.
          - Otherwise → "" (work in files_dir root, no subfolder).

        State is reset at the start of each user turn (see chat / chat_stream).

        Thread-safety: guarded by _project_dir_lock because parallel tool
        calls may race here. Without the lock, two threads can both observe
        _active_project_dir=None; the one whose code triggers
        _code_produces_output allocates while the other returns "" —
        splitting outputs across two locations on disk.
        """
        with self._project_dir_lock:
            if explicit:
                self._active_project_dir = explicit
                self._used_project_dirs_this_turn.add(explicit)
                return explicit
            if self._active_project_dir:
                return self._active_project_dir
            if self._code_produces_output(code):
                new_dir = self._next_project_dir()
                self._active_project_dir = new_dir
                self._used_project_dirs_this_turn.add(new_dir)
                return new_dir
            return ""

    # ------------------------------------------------------------------
    # Mod E: SubAgent redundancy detection
    # ------------------------------------------------------------------
    # Common code/data file extensions a SubAgent task description might
    # explicitly name as "write huffman.c", "create main.cpp", etc.
    # Lowercased; matched case-insensitively. We deliberately exclude
    # binary/document extensions (pdf/xlsx/docx/png/...) because those are
    # deliverables the SubAgent is supposed to *produce*, not skip on.
    _SUBAGENT_FILE_EXT_PATTERN = re.compile(
        r'\b([\w\-]+\.(?:c|cc|cpp|cxx|h|hh|hpp|hxx|py|js|ts|java|go|rs|'
        r'rb|md|txt|json|csv|tsv|html|htm|xml|yaml|yml|toml|sh|bash|m|'
        r'asm|s|f|f90))\b',
        re.IGNORECASE,
    )

    @classmethod
    def _extract_subagent_target_files(cls, task: str) -> list[str]:
        """Extract source/data filenames mentioned in a SubAgent task description.

        Returns a deduplicated, sorted list of bare filenames (no path).
        Used to detect whether the SubAgent is being asked to (re-)create
        files that the parent already wrote in the current turn.
        """
        if not task or not isinstance(task, str):
            return []
        seen: set[str] = set()
        for m in cls._SUBAGENT_FILE_EXT_PATTERN.finditer(task):
            fname = m.group(1)
            stem = fname.rsplit(".", 1)[0]
            if not stem:
                continue
            seen.add(fname)
        return sorted(seen)

    def _check_subagent_redundancy(
        self, task: str, sub_proj: str, recency_secs: int = 300,
    ) -> tuple[bool, list[str]]:
        """Return (all_files_recent, files_list) for SubAgent redundancy check.

        Logic: extract concrete filenames from the task description. For each,
        check whether it exists either in `files_dir/<sub_proj>/` or in
        `files_dir/` directly with mtime within `recency_secs` (default 5 min).

        Returns (True, files) only when the task names ≥1 file AND every
        named file already exists recently. In that case the caller should
        skip the SubAgent and tell the LLM the work is already done.

        When the task names no concrete files, or only some exist, returns
        (False, files) — the SubAgent has work to do.
        """
        files = self._extract_subagent_target_files(task)
        if not files:
            return False, []
        candidate_roots: list[str] = []
        if sub_proj:
            candidate_roots.append(os.path.join(self.files_dir, sub_proj))
        candidate_roots.append(self.files_dir)
        # Active project dir at parent level — sometimes set by Mod A pre-allocation
        if self._active_project_dir and self._active_project_dir != sub_proj:
            candidate_roots.append(
                os.path.join(self.files_dir, self._active_project_dir),
            )
        now = time.time()
        recent_count = 0
        for fname in files:
            for root in candidate_roots:
                fpath = os.path.join(root, fname)
                try:
                    if os.path.isfile(fpath):
                        age = now - os.path.getmtime(fpath)
                        if 0 <= age <= recency_secs:
                            recent_count += 1
                            break  # this filename satisfied
                except OSError:
                    continue
        return (recent_count == len(files)), files

    def _upgrade_prompt(self):
        """Switch from light to full system prompt for this session."""
        if not self._prompt_upgraded:
            self.system_prompt = self.full_system_prompt
            self._prompt_upgraded = True
        self._casual_streak = 0

    def _downgrade_prompt_if_idle(self):
        """If we've had enough consecutive non-technical turns, drop back to light prompt
        to save tokens. Counters are reset by _upgrade_prompt()."""
        if not self._prompt_upgraded:
            return
        self._casual_streak += 1
        if self._casual_streak >= self.DOWNGRADE_AFTER_CASUAL:
            self.system_prompt = self.light_system_prompt
            self._prompt_upgraded = False
            self._casual_streak = 0

    def _build_context(self, user_input: str, system_prompt: str,
                       enforcement: bool = False, user_id: int = 0,
                       speaker_name: str = "") -> list[Message]:
        """Build message list with memory retrieval + recent context.

        Always includes the last few turns for conversation flow, plus
        keyword-matched older memories from the memory store.
        Memory section is prepended to the user message (not a system message)
        so the system prompt stays static for Anthropic prompt caching.
        """
        recent_count = self.max_history_turns * 2
        recent = self.history[-recent_count:] if len(self.history) > recent_count else list(self.history)

        # Clean + annotate speakers in recent context
        clean_recent: list[Message] = []
        # All recent messages except the very last assistant turn are PRIOR
        # turns from the LLM's perspective for the *new* user input being
        # built. Stale tool_notes (especially [工程目录]) must not be presented
        # as live state. Mark them archived so the LLM doesn't naively
        # reuse old project directories for new tasks.
        last_assistant_idx = -1
        for i in range(len(recent) - 1, -1, -1):
            if recent[i].role == "assistant":
                last_assistant_idx = i
                break
        for i, m in enumerate(recent):
            content = self._clean_response(m.content) if m.role == "assistant" else (m.content or "")
            # Inject the tool-execution summary so the model remembers what it wrote/ran
            if m.role == "assistant" and getattr(m, "tool_note", ""):
                tn = m.tool_note
                # For PRIOR-turn tool_notes (not the most recent assistant
                # message), neutralise the [工程目录: ...] hint so the LLM
                # treats it as historical context rather than a live folder
                # to write into. Also wrap with a "prior turn" header.
                if i != last_assistant_idx:
                    tn = re.sub(
                        r"\[工程目录:\s*([^\]]+)\]",
                        r"[已归档·上轮工程目录: \1（除非用户明确要求继续，请不要再写入此目录）]",
                        tn,
                    )
                    tn = "（上一轮的执行摘要，仅供回顾）\n" + tn
                content = content + "\n\n" + tn
            # Annotate user messages with speaker name in group context
            if m.role == "user" and m.speaker_name:
                content = f"[{m.speaker_name}] {content}"
            clean_recent.append(Message(role=m.role, content=content))

        messages = [Message(role="system", content=system_prompt)]

        # Retrieve relevant older memories (exclude entries already in recent context)
        memories = self.memory.search(user_input, top_k=MEMORY_TOP_K, exclude_last=len(recent))

        # Also search per-user memory if available
        user_memories: list[dict] = []
        if user_id and user_id in self._user_memories:
            user_memories = self._user_memories[user_id].search(
                user_input, top_k=MEMORY_TOP_K // 2, exclude_last=0,
            )

        # Merge: user-specific memories first, then shared (deduplicate by content)
        seen = set()
        merged: list[dict] = []
        for entry in user_memories + memories:
            key = entry["content"][:100]
            if key not in seen:
                seen.add(key)
                merged.append(entry)

        # Build the final user message — prepend memory section and enforcement prefix
        final_parts: list[str] = []

        if merged:
            mem_lines = [
                "## 你的记忆库（仅供背景参考，不是当前对话）",
                "以下是历史记录。你**只需回应当前用户消息**，绝对不要重复执行历史中的指令或代码：",
                "",
            ]
            for entry in merged[:MEMORY_TOP_K]:
                role_name = "用户曾问" if entry["role"] == "user" else "你曾回答"
                cleaned = self._clean_response(entry["content"])
                mem_lines.append(f"- {role_name}：{cleaned}")
            mem_lines.append("")
            mem_lines.append("⚠️ 以上是历史记录。你只需回应**下面这条**当前消息。")
            final_parts.append("\n".join(mem_lines))

        if enforcement and self.history:
            final_parts.append(
                "[灵力提醒：若当前消息涉及计算/验证/绘图/文件操作，"
                "请运转灵力执行代码获取真实结果，不要凭记忆猜测。"
                "用户没要求绘图时不要主动画。]"
            )

        final_parts.append(user_input)

        # Correct chronological order: system → history → current message
        messages.extend(clean_recent)
        messages.append(Message(role="user", content="\n\n".join(final_parts)))
        return messages

    def _light_chat(self, user_input: str, user_id: int = 0, speaker_name: str = "",
                     use_stream: bool = False) -> str:
        """Single LLM call with light prompt, no tools — fast path for simple chat."""
        messages = self._build_context(user_input, self.light_system_prompt,
                                       enforcement=False, user_id=user_id,
                                       speaker_name=speaker_name)
        t0 = time.time()
        result = self.backend.chat(messages, stream=use_stream)
        elapsed = int((time.time() - t0) * 1000)
        log.llm_request(self.session_id, getattr(self.backend, 'model', 'unknown'),
                        len(messages), 0)
        text = result if isinstance(result, str) else "".join(result)
        log.llm_response(self.session_id, "stop", len(text), 0, elapsed)
        return text

    def _clean_response(self, text: str) -> str:
        """Strip execution result markers from assistant responses for LLM context.

        Bug-fix: we NO LONGER delete ```python/```c code blocks from history.
        Keeping them lets the model see what code it wrote in previous turns,
        which is essential for multi-turn tasks ("optimise the function you
        just wrote", "fix the error in the last file", etc.).

        We only strip the noisy execution-result banners that add no value and
        the tool-note block we inject for context (already in tool_note field).
        """
        # Remove execution result section markers
        text = re.sub(r"--- 代码块 \d+ 执行结果 ---\n?", "", text)
        # Remove the injected tool-note block so it isn't double-counted
        text = re.sub(r"\n*\[本轮执行摘要[^\]]*\].*", "", text, flags=re.DOTALL)
        # Collapse 3+ consecutive newlines into 2
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def _handle_command(self, user_input: str) -> str | None:
        cmd = user_input.strip()
        if cmd in ("/reset", "/重置") or cmd.endswith("/reset") or cmd.endswith("/重置"):
            self.reset()
            return "（小狐的记忆被清空了，重新开始～）"
        return None

    def chat(self, user_input: str, stream: bool = False, user_id: int = 0,
             speaker_name: str = "") -> str:
        # Serialise chat() / chat_stream() so a previous (possibly cancelled-
        # but-not-yet-unwound) turn cannot race against this one on shared
        # bot state. cancel_execution kills the sandbox subprocess; this
        # lock guarantees we wait until the old turn has fully exited
        # chat() before we mutate last_files / last_images / history.
        with self._chat_lock:
            self.last_images = []
            self.last_files = []
            cmd_resp = self._handle_command(user_input)
            if cmd_resp is not None:
                with self._history_lock:
                    self.history.append(Message(role="user", content=user_input, speaker_name=speaker_name))
                    self.history.append(Message(role="assistant", content=cmd_resp))
                return cmd_resp

            safe, reason = check_input(user_input)
            if not safe:
                resp = in_character_block_response()
                with self._history_lock:
                    self.history.append(Message(role="user", content="[消息已被过滤]", speaker_name=speaker_name))
                    self.history.append(Message(role="assistant", content=resp))
                return resp

            # ——— Prompt routing: each message independently decides ———
            self._trackers[self.session_id] = begin_turn(user_input)
            # Reset per-turn project-dir continuity (see _resolve_project_dir)
            self._active_project_dir = None
            self._used_project_dirs_this_turn = set()
            # Reset per-turn data-flow / crash tracking. These fields drive
            # warnings that compare "this tool's behaviour" against "the previous
            # tool's stdout / failure". Across user turns they're stale and
            # produce spurious warnings on Turn 2's first tool call.
            self._prev_stdout_len = 0
            self._prev_tool_name = ""
            self._last_crash = None
            if self._looks_technical(user_input):
                self._upgrade_prompt()
                self._pending_tool_note = ""
                resp = self._chat_with_tools(user_input, user_id=user_id, speaker_name=speaker_name)
                tool_note = self._pending_tool_note
            else:
                self._downgrade_prompt_if_idle()
                resp = self._light_chat(user_input, user_id=user_id, speaker_name=speaker_name)
                tool_note = ""

            with self._history_lock:
                self.history.append(Message(role="user", content=user_input, speaker_name=speaker_name))
                self.history.append(Message(role="assistant", content=resp, tool_note=tool_note))
            self._add_to_memory(user_input, resp, user_id)
            self._trim_history()
            return resp

    def _trim_history(self):
        """Cap in-memory history to prevent unbounded growth."""
        cap = self.max_history_turns * 2 * 4  # 4x buffer for context building
        with self._history_lock:
            if len(self.history) > cap:
                self.history = self.history[-cap:]

    def _add_to_memory(self, user_input: str, resp: str, user_id: int = 0):
        """Store a message in both shared and per-user memory (if applicable)."""
        self.memory.add("user", user_input)
        self.memory.add("assistant", resp)
        if user_id:
            um = self._user_memories.setdefault(
                user_id,
                MemoryStore(path=MEMORY_DB_PATH, namespace=f"user:{user_id}"),
            )
            um.add("user", user_input)
            um.add("assistant", resp)

    def chat_stream(self, user_input: str, user_id: int = 0, speaker_name: str = ""):
        # Same serialisation rationale as chat() — but here we acquire the
        # lock INSIDE the generator body so it's held across yield points
        # for the entire streaming session (the lock is released only when
        # the consumer fully drains the generator or it returns).
        with self._chat_lock:
            self.last_images = []
            self.last_files = []
            cmd_resp = self._handle_command(user_input)
            if cmd_resp is not None:
                with self._history_lock:
                    self.history.append(Message(role="user", content=user_input, speaker_name=speaker_name))
                    self.history.append(Message(role="assistant", content=cmd_resp))
                yield cmd_resp
                return

            safe, reason = check_input(user_input)
            if not safe:
                resp = in_character_block_response()
                with self._history_lock:
                    self.history.append(Message(role="user", content="[消息已被过滤]", speaker_name=speaker_name))
                    self.history.append(Message(role="assistant", content=resp))
                yield resp
                return

            # ——— Prompt routing: each message independently decides ———
            self._trackers[self.session_id] = begin_turn(user_input)
            # Reset per-turn project-dir continuity (see _resolve_project_dir)
            self._active_project_dir = None
            self._used_project_dirs_this_turn = set()
            # Reset per-turn data-flow / crash tracking (see chat() for rationale)
            self._prev_stdout_len = 0
            self._prev_tool_name = ""
            self._last_crash = None
            if self._looks_technical(user_input):
                self._upgrade_prompt()
                # Technical: non-streaming (tool-use loop), then yield characters
                self._pending_tool_note = ""
                resp = self._chat_with_tools(user_input, user_id=user_id, speaker_name=speaker_name)
                tool_note = self._pending_tool_note
                with self._history_lock:
                    self.history.append(Message(role="user", content=user_input, speaker_name=speaker_name))
                    self.history.append(Message(role="assistant", content=resp, tool_note=tool_note))
                self._add_to_memory(user_input, resp, user_id)
                self._trim_history()
                for char in resp:
                    yield char
            else:
                # Casual: true streaming from backend, accumulate for history
                self._downgrade_prompt_if_idle()
                messages = self._build_context(user_input, self.light_system_prompt,
                                               enforcement=False, user_id=user_id,
                                               speaker_name=speaker_name)
                t0 = time.time()
                stream = self.backend.chat(messages, stream=True)
                log.llm_request(self.session_id, getattr(self.backend, 'model', 'unknown'),
                                len(messages), 0)
                full = []
                for chunk in stream:
                    full.append(chunk)
                    yield chunk
                resp = "".join(full)
                log.llm_response(self.session_id, "stop", len(resp), 0,
                                 int((time.time() - t0) * 1000))
                with self._history_lock:
                    self.history.append(Message(role="user", content=user_input, speaker_name=speaker_name))
                    self.history.append(Message(role="assistant", content=resp))
                self._add_to_memory(user_input, resp, user_id)
                self._trim_history()

    def _log_execution(self, code: str, result: dict, elapsed_ms: int):
        """Record a code execution to the global log store."""
        entry = ExecLogEntry(
            timestamp=time.time(),
            session_id=self.session_id,
            code=code,
            stdout=result.get("stdout", ""),
            stderr=result.get("stderr", ""),
            error=result.get("error", ""),
            exit_code=result.get("exit_code", 0),
            elapsed_ms=elapsed_ms,
        )
        exec_log.add(entry)

    def _execute_and_log(self, code: str, sub_session_id: str = "",
                         project_dir: str = "", images_dir: str = "") -> dict:
        """Execute Python code and record the result.

        Args:
            code:           Python source to run.
            sub_session_id: Override session ID for the running-process registry.
            project_dir:    Optional project subdirectory under files_dir.
            images_dir:     Where to save images. When empty, defaults to
                            files_dir/project_dir if project_dir is set,
                            otherwise the global images_dir.

        Progress heartbeats from the worker (every ~30s for tasks >30s) are
        collected into result['_progress_ticks'] so format_result() can surface
        them to the user.
        """
        sid = sub_session_id or self.session_id
        if sub_session_id:
            with self._tool_session_lock:
                self._active_tool_sessions.add(sub_session_id)

        # Resolve images_dir: when project_dir is set, images go to the project
        # folder so everything is in one place for easy integration.
        if not images_dir:
            if project_dir:
                images_dir = os.path.join(self.files_dir, project_dir)
            else:
                images_dir = self.images_dir
        os.makedirs(images_dir, exist_ok=True)

        progress_ticks: list[float] = []
        _last_reported: float = -999.0  # debounce: only push to QQ every 60s

        def _on_progress(elapsed: float) -> None:
            nonlocal _last_reported
            progress_ticks.append(elapsed)
            reporter = self._progress_reporter
            if reporter and elapsed - _last_reported >= 60:
                _last_reported = elapsed
                try:
                    reporter(f"⏳ 灵力运转中… 已运行 {int(elapsed)} 秒")
                except Exception:
                    pass

        t0 = time.time()
        try:
            result = execute_python(code, images_dir=images_dir,
                                    files_dir=self.files_dir,
                                    session_id=sid,
                                    project_dir=project_dir,
                                    progress_cb=_on_progress)
        except Exception as exc:
            result = {
                "stdout": "", "stderr": "",
                "error": f"内部异常: {type(exc).__name__}: {exc}",
                "exit_code": -1,
                "images": [],
                "files": [],
                # Echoed so format_result can still surface [工程目录] hint
                # — the LLM needs project context to retry intelligently.
                "_project_dir": project_dir,
            }
        finally:
            if sub_session_id:
                with self._tool_session_lock:
                    self._active_tool_sessions.discard(sub_session_id)
        elapsed = int((time.time() - t0) * 1000)
        if progress_ticks:
            result["_progress_ticks"] = progress_ticks
        self._log_execution(code, result, elapsed)
        log.execution(self.session_id, "python", result.get("exit_code", 0), elapsed,
                      error=result.get("error", ""),
                      cancelled=result.get("_cancelled", False))
        return result

    def _execute_c_and_log(self, code: str, filename: str = "main.c",
                           stdin_data: str = "",
                           compile_flags: list[str] | None = None,
                           timeout: int | None = None,
                           extra_sources: dict[str, str] | None = None,
                           sub_session_id: str = "",
                           project_dir: str = "") -> dict:
        """Run C code via c_executor and record to exec_log.

        Progress heartbeats (every ~30s while the compiled program runs) are
        collected into result['_progress_ticks'] so format_c_result() can
        surface them to the user.

        Args:
            sub_session_id: Override session ID for parallel-execution slot tracking.
            timeout:        runtime timeout in seconds; None means no limit.
            extra_sources:  optional {filename: code} dict for multi-file C projects.
            project_dir:    optional project subdirectory under files_dir.
        """
        sid = sub_session_id or self.session_id
        if sub_session_id:
            with self._tool_session_lock:
                self._active_tool_sessions.add(sub_session_id)

        progress_ticks: list[float] = []
        _last_reported: float = -999.0  # debounce: only push every 60s

        def _on_progress(elapsed: float) -> None:
            nonlocal _last_reported
            progress_ticks.append(elapsed)
            reporter = self._progress_reporter
            if reporter and elapsed - _last_reported >= 60:
                _last_reported = elapsed
                try:
                    reporter(f"⏳ C程序运行中… 已运行 {int(elapsed)} 秒")
                except Exception:
                    pass

        t0 = time.time()
        try:
            result = execute_c(
                code=code,
                filename=filename,
                stdin_data=stdin_data,
                compile_flags=compile_flags,
                timeout=timeout,
                extra_sources=extra_sources,
                files_dir=self.files_dir,
                session_id=sid,
                project_dir=project_dir,
                progress_cb=_on_progress,
            )
        except Exception as exc:
            result = {
                "stdout": "", "stderr": "",
                "error": f"内部异常: {type(exc).__name__}: {exc}",
                "exit_code": -1, "files": [], "compile_warnings": "",
                # Echoed so format_c_result can still surface [工程目录] hint.
                "_project_dir": project_dir,
            }
        finally:
            if sub_session_id:
                with self._tool_session_lock:
                    self._active_tool_sessions.discard(sub_session_id)
        elapsed = int((time.time() - t0) * 1000)
        if progress_ticks:
            result["_progress_ticks"] = progress_ticks
        exec_log.add(ExecLogEntry(
            timestamp=time.time(),
            session_id=self.session_id,
            code=f"[C/{filename}]\n{code}",
            stdout=result.get("stdout", ""),
            stderr=result.get("stderr", ""),
            error=result.get("error", "") or result.get("compile_warnings", ""),
            exit_code=result.get("exit_code", 0),
            elapsed_ms=elapsed,
        ))
        log.execution(self.session_id, "c", result.get("exit_code", 0), elapsed,
                      error=result.get("error", ""),
                      cancelled=result.get("_cancelled", False))
        return result

    def _ai_check_code(self, code: str, language: str) -> tuple[bool, str]:
        """Run AI-powered safety check on code before execution.

        Returns (is_safe, reason).  Fails open (True, "") on any error so that
        a slow or unavailable backend never blocks legitimate executions —
        the sandbox preamble + RLIMIT remain the ultimate containment layer.
        """
        t0 = time.time()
        try:
            is_safe, reason = ai_check_code(code, language, self.backend)
        except Exception:
            is_safe, reason = True, ""
        elapsed = int((time.time() - t0) * 1000)
        log.ai_safety(self.session_id, language, is_safe, reason, elapsed)
        return is_safe, reason

    def _run_single_tool(
        self,
        tc,                          # ToolCall
        collect_lock: threading.Lock,
        sub_session_id: str,
    ) -> tuple[str, dict]:
        """Execute one tool call and return (result_text, result_dict).

        Thread-safe: uses collect_lock to append to self.last_images / self.last_files.
        sub_session_id is a unique string used as the subprocess registry key so
        parallel tool calls don't clobber each other's cancellation slot.
        """
        result: dict = {"images": [], "files": []}
        result_text = ""

        try:
            # Bug-fix: handle synthetic error ToolCalls created when the JSON was truncated
            if tc.arguments.get("_parse_error"):
                result_text = (
                    f"[工具调用失败] 参数JSON解析失败（很可能是上一次回复被max_tokens截断）。\n"
                    f"错误详情: {tc.arguments['_parse_error']}\n"
                    f"请重新生成完整的代码参数。"
                )
                return result_text, result

            if tc.name == "run_python":
                code = tc.arguments.get("code", "")
                project_dir = self._resolve_project_dir(
                    tc.arguments.get("project_dir", ""), code)

                # AI safety check (runs concurrently with other tools in parallel mode)
                safe, reason = self._ai_check_code(code, "python")
                if not safe:
                    result_text = (
                        f"[🛡 AI安全检测] 代码被识别为危险，已阻止执行。\n"
                        f"原因：{reason}\n"
                        f"请修改代码后重试～"
                    )
                else:
                    # ── PRE-EXEC fake-data block ──
                    # If the previous tool produced large stdout (likely real
                    # benchmark output) AND this code contains a hardcoded
                    # benchmark-style table AND doesn't read from any file,
                    # the LLM is almost certainly fabricating data from memory
                    # of the prior stdout — and the resulting chart will be
                    # WRONG even though it 'runs successfully'. The chart then
                    # gets embedded into the user's Word doc.
                    #
                    # Detection post-exec is too late: the PNG is on disk and
                    # will be picked up. We block PRE-EXEC instead, returning
                    # a synthetic error result so the LLM has to rewrite the
                    # code to actually parse the prior stdout / a real file.
                    from code_safety import detect_inline_data
                    pre_has_fake, pre_warn = detect_inline_data(code)
                    pre_has_file_read = bool(re.search(
                        r"(open\s*\(|pd\.read_csv|json\.load|np\.loadtxt|"
                        r"np\.genfromtxt|csv\.reader|pickle\.load|\bwith\s+open)",
                        code
                    ))
                    if (pre_has_fake
                            and self._prev_stdout_len > 500
                            and self._prev_tool_name
                            and not pre_has_file_read):
                        result_text = (
                            f"[🛡 数据真实性预阻断] 已阻止执行。\n"
                            f"原因：{pre_warn}\n"
                            f"上一步 {self._prev_tool_name} 产生了 "
                            f"{self._prev_stdout_len} 字符的输出，但本次代码"
                            f"既包含硬编码表格数据，又未检测到任何文件读取操作。\n"
                            f"几乎可以肯定这些数字是凭印象重抄的，会让最终图表"
                            f"和用户拿到的产物（如 Word/PPT 嵌图）数据失真。\n"
                            f"请重新编写代码：先把上一步真实 stdout 写入一个 "
                            f"CSV/JSON 文件（或重跑 benchmark 把结果输出到文件），"
                            f"然后用 pd.read_csv / json.load 解析后再绘图。"
                        )
                        # Synthesise a "blocked" result so downstream tracking
                        # treats this as a non-event (no files generated).
                        result = {
                            "stdout": "", "stderr": "",
                            "error": "数据真实性预阻断",
                            "exit_code": -1,
                            "images": [], "files": [],
                            "_elapsed_s": 0,
                            "_project_dir": project_dir,
                        }
                        op_log.add(OpLogEntry(
                            timestamp=time.time(), session_id=self.session_id,
                            op_type="tool_call", tool_name="run_python",
                            summary=f"[blocked] 伪数据预阻断: {code.strip().split(chr(10))[0][:80]}",
                            detail=pre_warn,
                            result_ok=False, elapsed_ms=0,
                        ))
                        log.warning(
                            f"[fake-data-block] {pre_warn}",
                            session_id=self.session_id, category="safety",
                        )
                        # Return early — don't run, don't update _prev_* state,
                        # don't double-log. The LLM gets the synthesised text
                        # and must rewrite the code.
                        return result_text, result

                    t0 = time.time()
                    result = self._execute_and_log(code, sub_session_id=sub_session_id,
                                                   project_dir=project_dir)
                    elapsed = int((time.time() - t0) * 1000)
                    result_text = format_result(result, files_dir=self.files_dir)

                    # Track stdout size for data-flow verification (F)
                    stdout_len = len(result.get("stdout", "")) if isinstance(result, dict) else 0

                    # F: Stdout tracking — if previous tool spewed lots of output
                    # but this code doesn't read from files, the LLM may be
                    # fabricating data instead of parsing real stdout.
                    if self._prev_stdout_len > 500 and self._prev_tool_name:
                        has_file_read = bool(re.search(
                            r"(open\s*\(|pd\.read_csv|json\.load|np\.loadtxt|"
                            r"np\.genfromtxt|csv\.reader|pickle\.load|\bwith\s+open)",
                            code
                        ))
                        if not has_file_read:
                            result_text = (
                                f"[数据流警告] 上一步 {self._prev_tool_name} 产生了 "
                                f"{self._prev_stdout_len} 字符的输出，"
                                f"但本次代码未检测到文件读取操作（open/read_csv/json.load）。\n"
                                f"请确认你的数据来自上一步的真实输出，"
                                f"而不是重新输入的硬编码数值。\n"
                                f"如需从 stdout 解析，应先写入文件再程序化读取。\n"
                                f"{'─' * 40}\n"
                                f"{result_text}"
                            )
                    self._prev_stdout_len = stdout_len
                    self._prev_tool_name = "run_python"

                    # D: Inline data detection — warn if code contains hardcoded
                    # benchmark/data tables instead of parsing real tool output.
                    # (Runs even when pre-exec block didn't trigger — catches
                    # the case where _prev_stdout_len was small but the data
                    # itself still looks fabricated.)
                    from code_safety import detect_inline_data
                    has_fake, warn_msg = detect_inline_data(code)
                    if has_fake:
                        result_text = (
                            f"[数据真实性警告] {warn_msg}\n"
                            f"如果这些数据并非来自上一步真实 stdout/文件，"
                            f"请丢弃本次结果，重新编写代码从实际输出中程序化提取数据。\n"
                            f"{'─' * 40}\n"
                            f"{result_text}"
                        )
                    first_line = code.strip().split("\n")[0][:100] if code.strip() else "(空)"
                    ok = not result.get("error") and result.get("exit_code", 0) == 0
                    op_log.add(OpLogEntry(
                        timestamp=time.time(), session_id=self.session_id,
                        op_type="tool_call", tool_name="run_python",
                        summary=f"Python: {first_line}",
                        detail=code[:500],
                        result_ok=ok, elapsed_ms=elapsed,
                    ))
                    log.tool_call(self.session_id, "run_python", f"Python: {first_line}", ok, elapsed, code[:200])

                    # I: Crash downgrade detection for run_python
                    if not ok and result.get("exit_code", 0) != 0:
                        sizes = ChatBot._extract_size_constants(code)
                        if sizes:
                            self._last_crash = ("run_python", sizes, result.get("exit_code", 0))
                    elif self._last_crash is not None and ok:
                        prev_tool, prev_sizes, prev_code = self._last_crash
                        curr_sizes = ChatBot._extract_size_constants(code)
                        ratio = ChatBot._detect_downgrade(prev_sizes, curr_sizes)
                        if ratio >= 5:
                            prev_n = prev_sizes[0]
                            curr_n = curr_sizes[0] if curr_sizes else 0
                            result_text = (
                                f"[降级警告] 上一个 {prev_tool}（N≈{prev_n}）"
                                f"因 exit_code={prev_code} 崩溃，"
                                f"本次 N≈{curr_n} 缩小了 {ratio:.0f} 倍。\n"
                                f"如果这是为了绕过 bug 而非修复 bug，"
                                f"请回到原始规模修复代码然后重新运行。\n"
                            ) + result_text
                        self._last_crash = None

            elif tc.name == "run_c":
                code     = tc.arguments.get("code", "")
                filename = tc.arguments.get("filename", "main.c")
                project_dir = self._resolve_project_dir(
                    tc.arguments.get("project_dir", ""), code)

                safe, reason = self._ai_check_code(code, "c")
                if not safe:
                    result_text = (
                        f"[🛡 AI安全检测] C代码被识别为危险，已阻止编译。\n"
                        f"原因：{reason}\n"
                        f"请修改代码后重试～"
                    )
                else:
                    t0 = time.time()
                    result = self._execute_c_and_log(
                        code=code,
                        filename=filename,
                        stdin_data=tc.arguments.get("stdin", ""),
                        compile_flags=tc.arguments.get("compile_flags") or None,
                        timeout=int(tc.arguments.get("timeout")) if tc.arguments.get("timeout") is not None else None,
                        extra_sources=tc.arguments.get("extra_sources"),
                        sub_session_id=sub_session_id,
                        project_dir=project_dir,
                    )
                    elapsed = int((time.time() - t0) * 1000)
                    result_text = format_c_result(result)
                    # F: Track stdout size for data-flow verification.
                    # run_c benchmark output is the most common source of
                    # data that the LLM should parse (not re-type).
                    stdout_len = len(result.get("stdout", "")) if isinstance(result, dict) else 0
                    self._prev_stdout_len = stdout_len
                    self._prev_tool_name = "run_c"
                    ok = not result.get("error") and result.get("exit_code", 0) == 0
                    op_log.add(OpLogEntry(
                        timestamp=time.time(), session_id=self.session_id,
                        op_type="tool_call", tool_name="run_c",
                        summary=f"C: {filename}",
                        detail=code[:500],
                        result_ok=ok, elapsed_ms=elapsed,
                    ))
                    log.tool_call(self.session_id, "run_c", f"C: {filename}", ok, elapsed, code[:200])

                    # I: Crash downgrade detection for run_c
                    if not ok and result.get("exit_code", 0) != 0:
                        sizes = ChatBot._extract_size_constants(code)
                        if sizes:
                            self._last_crash = ("run_c", sizes, result.get("exit_code", 0))
                    elif self._last_crash is not None and ok:
                        prev_tool, prev_sizes, prev_code = self._last_crash
                        curr_sizes = ChatBot._extract_size_constants(code)
                        ratio = ChatBot._detect_downgrade(prev_sizes, curr_sizes)
                        if ratio >= 5:
                            prev_n = prev_sizes[0]
                            curr_n = curr_sizes[0] if curr_sizes else 0
                            result_text = (
                                f"[降级警告] 上一个 {prev_tool}（N≈{prev_n}）"
                                f"因 exit_code={prev_code} 崩溃，"
                                f"本次 N≈{curr_n} 缩小了 {ratio:.0f} 倍。\n"
                                f"如果这是为了绕过 bug 而非修复 bug，"
                                f"请回到原始规模修复代码然后重新运行。\n"
                            ) + result_text
                        self._last_crash = None

            elif tc.name == "run_task":
                task = tc.arguments.get("task", "")
                sub_proj = self._resolve_project_dir(
                    tc.arguments.get("project_dir", ""), task)

                # ── Mod E1: Redundancy check ──
                # If the task names concrete files (e.g. "写入 huffman.c 和
                # huffman.h") and every one of them already exists with a
                # recent mtime (≤ 5 min), the parent has already done this
                # work. Spinning up a SubAgent would just hit the same code
                # path, often timing out at SUBAGENT_TIMEOUT_S = 120 s and
                # burning two retry attempts. Skip and tell the LLM.
                is_redundant, target_files = self._check_subagent_redundancy(
                    task, sub_proj,
                )
                if is_redundant:
                    files_str = ", ".join(target_files)
                    proj_label = f"/{sub_proj}" if sub_proj else ""
                    result_text = (
                        f"[子任务跳过] run_task 检测到目标文件 [{files_str}] "
                        f"已由你在最近 5 分钟内通过 run_python/run_c 写入"
                        f"（位于 {self.files_dir}{proj_label}）。"
                        f"无需再次启动子任务做同一件事。\n"
                        f"建议：直接调用 run_c（或 run_python）编译/运行这些文件验证逻辑，"
                        f"不要重复创建。"
                    )
                    result = {
                        "images": [], "files": [],
                        "error": "", "exit_code": 0,
                        "stdout": result_text, "stderr": "",
                        "_elapsed_s": 0, "_slow": False,
                        "_subagent_rounds": 0, "_subagent_retries": 0,
                        "_project_dir": sub_proj,
                        "_skipped_redundant": True,
                    }
                    op_log.add(OpLogEntry(
                        timestamp=time.time(), session_id=self.session_id,
                        op_type="tool_call", tool_name="run_task",
                        summary=f"冗余跳过: {task[:80]}",
                        detail=f"已存在文件: {files_str}",
                        result_ok=True, elapsed_ms=0,
                    ))
                    log.info(
                        f"[run_task] 冗余检测命中：跳过对 [{files_str}] 的重复创建",
                        session_id=self.session_id, category="tool",
                    )

                # ── Circuit breaker check ──
                circuit_blocked = False
                if not is_redundant and self._circuit_open:
                    if time.time() - self._circuit_opened_at < CIRCUIT_COOLDOWN_S:
                        circuit_blocked = True
                        result_text = (
                            f"[子任务熔断] run_task 熔断器开启中（连续{self._subagent_failures}次失败），"
                            f"已拒绝: {task[:100]}"
                        )
                        result = {"images": [], "files": [], "error": "circuit_open",
                                  "exit_code": -1, "stdout": result_text, "stderr": "",
                                  "_elapsed_s": 0, "_slow": False, "_subagent_rounds": 0}
                        op_log.add(OpLogEntry(
                            timestamp=time.time(), session_id=self.session_id,
                            op_type="tool_call", tool_name="run_task",
                            summary=f"熔断拒绝: {task[:80]}",
                            detail=f"连续失败={self._subagent_failures}，熔断冷却中",
                            result_ok=False, elapsed_ms=0,
                        ))
                    else:
                        # Half-open: allow one trial
                        self._circuit_open = False

                if not is_redundant and not circuit_blocked:
                    # ── Retry loop ──
                    sub_files = []
                    sub_images = []
                    summary = ""
                    ok = False
                    rounds = 0
                    last_error = ""
                    total_elapsed = 0

                    for attempt in range(SUBAGENT_MAX_RETRIES + 1):
                        t0 = time.time()
                        deadline = t0 + SUBAGENT_TIMEOUT_S
                        sub = SubAgent(
                            parent=self,
                            task=task,
                            files_dir=self.files_dir,
                            project_dir=sub_proj,
                        )
                        sub_result = sub.run(deadline=deadline)
                        elapsed = int((time.time() - t0) * 1000)
                        total_elapsed += elapsed

                        ok = sub_result.get("ok", False)
                        summary = sub_result.get("summary", "")
                        rounds = sub_result.get("rounds", 0)
                        last_error = sub_result.get("error", "")
                        sub_files = sub_result.get("files", [])
                        sub_images = sub_result.get("images", [])

                        if ok:
                            break

                        if last_error == "timeout":
                            # Don't retry on timeout — task is likely too heavy
                            cancel_execution(f"{self.session_id}_sub")
                            break

                    # ── Circuit breaker update ──
                    if ok:
                        self._subagent_failures = 0
                        self._circuit_open = False
                    else:
                        self._subagent_failures += 1
                        if self._subagent_failures >= CIRCUIT_BREAKER_THRESHOLD:
                            self._circuit_open = True
                            self._circuit_opened_at = time.time()

                    # ── Build result text ──
                    if ok:
                        status = "完成"
                        retry_note = f"，重试{attempt}次" if attempt > 0 else ""
                    else:
                        status = "超时" if last_error == "timeout" else "未完成"
                        retry_note = f"，重试{attempt}次后仍失败" if attempt > 0 else ""
                    # Mirror format_result / format_c_result: surface project_dir
                    # so parent LLM knows where the sub-task's files landed.
                    proj_line = f"\n[工程目录] {sub_proj}" if sub_proj else ""
                    result_text = (
                        f"[子任务执行{status}，{rounds}轮，总耗时{total_elapsed}ms{retry_note}]"
                        f"{proj_line}\n"
                        f"{summary}"
                    )

                    result = {
                        "images": sub_images,
                        "files": sub_files,
                        "error": "" if ok else last_error,
                        "exit_code": 0 if ok else -1,
                        "stdout": summary,
                        "stderr": "",
                        "_elapsed_s": round(total_elapsed / 1000, 1),
                        "_slow": total_elapsed > 30000,
                        "_subagent_rounds": rounds,
                        "_subagent_retries": attempt if ok else -1,
                        # So tool_log entry's project_dir field gets populated
                        "_project_dir": sub_proj,
                    }

                    op_log.add(OpLogEntry(
                        timestamp=time.time(), session_id=self.session_id,
                        op_type="tool_call", tool_name="run_task",
                        summary=f"子任务: {task[:80]}",
                        detail=(
                            f"轮次={rounds}, ok={ok}, 文件={len(sub_files)}, "
                            f"图片={len(sub_images)}, 重试={attempt}, "
                            f"熔断={self._circuit_open}, 连续失败={self._subagent_failures}"
                        ),
                        result_ok=ok, elapsed_ms=total_elapsed,
                    ))
                    log.tool_call(self.session_id, "run_task",
                                 f"子任务: {task[:80]}", ok, total_elapsed)

            elif tc.name == "generate_image":
                prompt = tc.arguments.get("prompt", "")
                size = tc.arguments.get("size", "2K") or "2K"
                image = tc.arguments.get("image", "") or self.last_input_image
                if image and not image.startswith(("http://", "https://", "data:")) and not os.path.isabs(image):
                    image = os.path.join(self.files_dir, image)
                t0 = time.time()
                result = generate_doubao_image(
                    prompt=prompt,
                    size=size,
                    image=image,
                    output_dir=self.files_dir,
                )
                elapsed = int((time.time() - t0) * 1000)
                if result.get("error"):
                    result_text = f"[图片生成失败] {result['error']}"
                else:
                    generated_images = result.get("images", [])
                    if generated_images:
                        self.last_input_image = generated_images[-1]
                    names = [os.path.basename(p) for p in generated_images]
                    result_text = "[图片已生成]\n" + ", ".join(names)
                ok = not result.get("error") and result.get("exit_code", 0) == 0
                op_log.add(OpLogEntry(
                    timestamp=time.time(), session_id=self.session_id,
                    op_type="tool_call", tool_name="generate_image",
                    summary=f"生图: {str(prompt)[:80]}",
                    detail=str(prompt)[:500],
                    result_ok=ok, elapsed_ms=elapsed,
                ))
                log.tool_call(self.session_id, "generate_image", f"生图: {str(prompt)[:80]}", ok, elapsed)

            elif tc.name == "analyze_image":
                image_path = tc.arguments.get("image_path", "")
                if image_path and not image_path.startswith(("http://", "https://", "data:")) and not os.path.isabs(image_path):
                    image_path = os.path.join(self.files_dir, image_path)
                elif not image_path:
                    image_path = self.last_input_image
                if image_path and not image_path.startswith(("http://", "https://", "data:")) and not os.path.isfile(image_path):
                    image_path = self.last_input_image
                question = tc.arguments.get("question", "你看见了什么？")
                t0 = time.time()
                if not image_path or (not image_path.startswith(("http://", "https://", "data:")) and not os.path.isfile(image_path)):
                    result = {"text": "", "error": "没有可用图片路径，请先发送图片", "exit_code": -1, "_elapsed_s": 0}
                else:
                    result = analyze_doubao_image(image_path, question)
                elapsed = int((time.time() - t0) * 1000)
                result_text = f"[识图失败] {result['error']}" if result.get("error") else f"[识图结果]\n{result.get('text', '')}"
                ok = not result.get("error") and result.get("exit_code", 0) == 0
                result = {"images": [], "files": [], **result}
                op_log.add(OpLogEntry(
                    timestamp=time.time(), session_id=self.session_id,
                    op_type="tool_call", tool_name="analyze_image",
                    summary=f"识图: {str(question)[:80]}",
                    detail=f"图片: {image_path} | 问题: {question}",
                    result_ok=ok, elapsed_ms=elapsed,
                ))
                log_detail = f"识图: {str(question)[:80]}"
                if result.get("error"):
                    log_detail += f" | 错误: {result['error']}"
                log.tool_call(self.session_id, "analyze_image", log_detail, ok, elapsed)

            elif tc.name == "read_file_parallel":
                filepath = tc.arguments.get("filepath", "")
                if filepath and not os.path.isabs(filepath):
                    filepath = os.path.join(self.files_dir, filepath)
                task = tc.arguments.get("task", "总结文件内容")
                t0 = time.time()
                original_filepath = filepath
                extraction_note = ""
                if is_extractable_document(filepath):
                    ext = os.path.splitext(filepath)[1].lower()
                    if ext in {".docx", ".xlsx", ".xls", ".pdf"}:
                        filepath = extract_to_text_file(filepath, output_dir=os.path.dirname(filepath))
                        extraction_note = f"[文档提取] 已先将 {os.path.basename(original_filepath)} 提取为 {os.path.basename(filepath)}\n"
                pr_result = parallel_read_and_summarize(
                    filepath=filepath,
                    task=task,
                    backend=self.backend,
                    chunk_size=int(tc.arguments.get("chunk_size", 16384)),
                    max_workers=int(tc.arguments.get("max_workers", 4)),
                )
                elapsed = int((time.time() - t0) * 1000)
                result_text = extraction_note + format_parallel_read_result(pr_result)
                ok = pr_result.get("error") is None
                op_log.add(OpLogEntry(
                    timestamp=time.time(), session_id=self.session_id,
                    op_type="tool_call", tool_name="read_file_parallel",
                    summary=f"并行阅读: {task[:80]}",
                    detail=(
                        f"文件: {original_filepath} | 实际读取: {filepath} | 块数: {pr_result.get('chunk_count', '?')} "
                        f"| 线程: {pr_result.get('max_workers', '?')}"
                    ),
                    result_ok=ok, elapsed_ms=elapsed,
                ))
                log.tool_call(self.session_id, "read_file_parallel", f"并行阅读: {task[:80]}", ok, elapsed)

            else:
                result_text = f"Error: 未知工具 '{tc.name}'"

        except Exception as exc:
            result_text = f"工具 '{tc.name}' 执行异常: {type(exc).__name__}: {exc}"
            result = {"images": [], "files": []}

        # Thread-safe collection of generated files/images
        with collect_lock:
            for img in result.get("images", []):
                if img not in self.last_images:
                    self.last_images.append(img)
            for f in result.get("files", []):
                if f not in self.last_files:
                    self.last_files.append(f)

        return result_text, result

    def _format_tool_log(self, tool_log: list[dict]) -> str:
        """Build a compact tool-execution summary injected into history for the next turn.

        This lets the model remember what files it created and what code it ran
        even across turns, without keeping the full tool_call/tool_result chain.
        Also appends missing deliverable hints when applicable.

        Each entry shows status, label, summary, code first-line, and the
        project_dir actually used (when one was set). The project_dir is
        recorded explicitly on the entry rather than relying on result_summary
        truncation — long stdout would otherwise push the [工程目录] marker
        past the 150-char cutoff.
        """
        if not tool_log:
            return ""
        lines = ["[本轮执行摘要（供后续轮次参考）]"]
        for entry in tool_log:
            status = "✓" if entry.get("ok") else "✗"
            name = entry.get("label", entry.get("tool", "?"))
            summary = entry.get("result_summary", "")[:120]
            proj = entry.get("project_dir", "")
            head = f"  {status} {name}"
            if proj:
                head += f" [工程目录: {proj}]"
            lines.append(f"{head}: {summary}")
            code_first = entry.get("code_first_line", "")
            if code_first:
                lines.append(f"     └ {code_first}")

        # Append missing deliverable hints so the LLM remembers what's owed
        state = self._trackers.get(self.session_id)
        if state is not None and state.expected:
            from deliverables_tracker import verify_deliverables
            still_missing = verify_deliverables(state.expected, self.files_dir)
            if still_missing:
                lines.append("[待完成产物]")
                for s in still_missing:
                    lines.append(f"  ✗ {s.label}")
        return "\n".join(lines)

    def _maybe_compress(self, messages: list[Message],
                        tool_log: list[dict]) -> None:
        """If messages grew too large, replace old tool-call/result pairs with a summary.

        Compresses ALL current tool_log entries into the summary (since they
        all correspond to steps being removed from the message list).  After
        compression tool_log starts fresh for subsequent rounds.

        Structure after compression:
            [0] system
            [1] user (original input)
            [2] summary (user-role, injected context)
            [3..] last KEEP_RECENT_MSGS messages (recent tool rounds)
        """
        total = len(messages)
        if total <= MAX_CONTEXT_MSGS:
            return

        # We keep: [system, user] + last KEEP_RECENT_MSGS
        keep_head = 2          # system + user
        keep_recent = min(KEEP_RECENT_MSGS, total - keep_head)
        compress_start = keep_head
        compress_end = total - keep_recent

        if compress_end <= compress_start:
            return     # nothing to compress

        # Verify there are tool rounds to compress
        has_tool_msgs = any(
            m.role == "assistant" and getattr(m, "tool_calls", None)
            for m in messages[compress_start:compress_end]
        )
        if not has_tool_msgs:
            return

        # Build summary from ALL current tool_log entries (they all correspond
        # to the steps being removed from the message list).
        to_summarize = list(tool_log)
        tool_log.clear()

        summary = (
            "[上下文压缩] 早前执行的步骤（产物已保留，无需重复执行）：\n"
            + self._format_tool_log(to_summarize)
            + "\n\n[以上为压缩历史。请基于**当前最新**的结果继续工作，"
            "不要重复执行已完成的步骤。]"
        )

        # Rebuild messages: system + user + summary + recent tail
        new_msgs = (
            messages[:keep_head]
            + [Message(role="user", content=summary)]
            + messages[compress_end:]
        )

        messages.clear()
        messages.extend(new_msgs)

    def _chat_with_tools(self, user_input: str, user_id: int = 0,
                         speaker_name: str = "") -> str:
        """Run the ReAct tool-use loop and return the final text response.

        When the LLM returns multiple tool_calls in a single response, they are
        executed in parallel using a ThreadPoolExecutor (max 5 workers).
        Single tool calls run directly with no threading overhead.
        """

        self.last_images = []
        self.last_files = []
        any_code_executed = False
        user_wants_file = self._user_wants_file_op(user_input)
        drawing_route = self._drawing_route(user_input)
        if drawing_route == "ambiguous":
            if user_wants_file:
                drawing_route = ""
            else:
                return "你是想让我用 Python 画数据图表，还是生成创意图片？"
        selected_tools = self._select_tools_for_request(drawing_route)
        user_wants_draw = drawing_route in ("python", "doubao")
        messages = self._build_messages(user_input, user_id=user_id,
                                        speaker_name=speaker_name)
        # ── Proactive task checklist: inject numbered deliverables at turn start ──
        # This ensures the LLM sees the full scope of multi-step requests (e.g.
        # "write paper + PPT + code for 5 algorithms") as a persistent checklist
        # before it starts working, rather than forgetting items mid-turn.
        # IMPORTANT: we inject the checklist INTO the last user message rather
        # than appending a new one — adding a separate message shifts indices
        # and causes _maybe_compress to misalign tool-call/tool-result pairs.
        state = self._trackers.get(self.session_id)
        if state is not None and state.expected:
            checklist = format_task_checklist(state.expected)
            if checklist:
                for m in reversed(messages):
                    if m.role == "user":
                        m.content = m.content + "\n\n" + checklist
                        break

        route_hint = {
            "doubao": "[工具路由] 本请求是创意图片生成或图生图，必须直接调用 generate_image，不要先调用 analyze_image，不要先识图，不要询问用户怎么操作。如果上下文提供了参考图片路径，调用时必须填写 image 参数。",
            "python": "[工具路由] 本请求是数据/函数/统计图表，必须调用 run_python 生成确定性图表，不要调用 generate_image。",
        }.get(drawing_route)
        stem_docx_guidelines = self._stem_docx_guidelines(user_input)
        if route_hint or stem_docx_guidelines:
            for m in reversed(messages):
                if m.role == "user":
                    additions = []
                    if route_hint:
                        additions.append(route_hint)
                    if stem_docx_guidelines:
                        additions.append(stem_docx_guidelines)
                    m.content = "\n\n".join(additions) + "\n" + m.content
                    break
        correction_count = 0  # escalate correction strength on repeated text-only responses

        # Accumulate a record of every tool call for multi-turn memory
        tool_log: list[dict] = []

        # Mod F+G: Per-turn state reset for the new tracking windows.
        # These accumulate over the iterations of THIS turn and must not
        # leak into the next user turn.
        self._recent_tool_types = []
        self._drift_reminded_streak = False
        self._mid_reminder_last_iter = -1
        self._mid_reminder_consecutive = 0

        for iteration in range(MAX_TOOL_ITERATIONS):
            # ── Mod F: Anti-drift detection ──
            # When the LLM has spent the last 5 iterations on pure run_python
            # with NO output (i.e. just writing source files), it has likely
            # entered the "compensate-via-more-files" loop seen after a
            # SubAgent failure. Inject a blocking reminder ONCE per streak
            # so the LLM is forced to address the situation rather than
            # writing yet another .c file. Skipped when fewer than 5
            # iterations have completed or when already reminded for this streak.
            if (len(self._recent_tool_types) >= 5
                    and not self._drift_reminded_streak):
                last5 = self._recent_tool_types[-5:]
                if all(name == "run_python" and not had_deliv
                       for name, had_deliv in last5):
                    self._drift_reminded_streak = True
                    state = self._trackers.get(self.session_id)
                    has_missing = False
                    missing_labels = ""
                    if state is not None and state.expected:
                        from deliverables_tracker import verify_deliverables
                        still_missing_now = verify_deliverables(
                            state.expected, self.files_dir,
                        )
                        if still_missing_now:
                            has_missing = True
                            missing_labels = ", ".join(
                                s.label for s in still_missing_now
                            )
                    if has_missing:
                        drift_msg = (
                            f"[系统指令] 灵力检测：你已连续 5 轮只调用 run_python "
                            f"写源代码文件，没有任何编译/运行/产物生成。\n"
                            f"用户要求的产物仍然缺失：{missing_labels}\n"
                            f"请**立即停止写新的源代码文件**，转向：\n"
                            f"  1. 用 run_c 编译并运行你已经写好的代码（验证逻辑），或\n"
                            f"  2. 用 run_python 生成实际的产物文件"
                            f"（图表 / Word / Excel / PPT / 数据 CSV）。\n"
                            f"如果你不知道下一步该做什么，"
                            f"请向用户说明现状，让用户决定。"
                        )
                    else:
                        drift_msg = (
                            f"[系统指令] 灵力检测：你已连续 5 轮只调用 run_python "
                            f"写源代码文件，没有任何编译/运行/产物生成。\n"
                            f"如果任务已经完成，请**直接汇总并停止**——不要再写更多文件。\n"
                            f"如果还有事情要做，请用 run_c 编译/运行你已写好的代码，"
                            f"或调用其它工具（绘图、写文档）产生实际交付物。"
                        )
                    messages.append(Message(role="user", content=drift_msg))
                    log.warning(
                        f"[anti-drift] 连续 5 轮只写源代码无产物，已注入阻断提醒"
                        f"（has_missing={has_missing}）",
                        session_id=self.session_id, category="deliverables",
                    )

            # C: Pre-request log — ensures we can see where the LLM was called
            # even if the request crashes (the post-request log may never fire).
            tools_to_use = selected_tools if 'selected_tools' in locals() else ALL_TOOLS
            log.llm_request(self.session_id, getattr(self.backend, 'model', 'unknown'),
                            len(messages), len(tools_to_use))

            # A+B: Exception protection with retry on transient API errors.
            # Without this, a single API 500 / timeout / connection-reset kills
            # the entire _chat_with_tools() call and loses all progress.
            max_retries = 2
            last_error: Exception | None = None
            for api_attempt in range(max_retries + 1):
                try:
                    t_req = time.time()
                    response: ChatResponse = self.backend.chat_with_tools(messages, tools=tools_to_use)
                    req_elapsed = int((time.time() - t_req) * 1000)
                    break  # success — exit retry loop
                except Exception as e:
                    last_error = e
                    if api_attempt < max_retries:
                        delay = (api_attempt + 1) * 2  # 2s, 4s
                        log.warning(
                            f"[LLM] API调用失败(尝试{api_attempt+1}/{max_retries+1}): {e}",
                            session_id=self.session_id, category="llm",
                        )
                        time.sleep(delay)
                    else:
                        log.error(
                            f"[LLM] API调用最终失败(已重试{max_retries}次): {e}",
                            session_id=self.session_id, category="llm",
                        )
                        fixed = self._repair_orphan_tool_messages(messages)
                        if fixed:
                            log.warning(
                                "[LLM] 已移除失配的tool消息，重试恢复对话",
                                session_id=self.session_id, category="llm",
                            )
                            response = None
                            break
                        self._pending_tool_note = self._format_tool_log(tool_log)
                        return (
                            "呜……小狐的灵力连接中断了……可能是网络波动或者"
                            "灵力源头不稳定。请稍等片刻再试一次，或者检查一下"
                            "API密钥和网络连接～"
                        )

            if response is None:
                continue

            log.llm_response(self.session_id, response.stop_reason or "unknown",
                             len(response.content or ""), len(response.tool_calls or []),
                             req_elapsed)

            # ——— Path A: LLM 用了显式工具调用 ———
            if response.tool_calls and len(response.tool_calls) > 0:
                any_code_executed = True
                assistant_msg = Message(
                    role="assistant",
                    content=response.content,
                    tool_calls=response.tool_calls,
                )
                messages.append(assistant_msg)

                # ── Pre-allocate project_dir for parallel batches ──
                # Without this, a batch like [savefig, compile] would race:
                # the savefig thread allocates a fresh folder while the
                # compile thread (no output trigger) returns "" — outputs
                # split between `5月3日（1）/` and files_dir root.
                # By scanning all codes upfront and pre-setting
                # _active_project_dir if ANY produces output, every
                # parallel thread reuses the same folder via Mod A's
                # "already active → reuse" branch.
                if len(response.tool_calls) > 1:
                    with self._project_dir_lock:
                        any_explicit = ""
                        any_produces = False
                        for tc in response.tool_calls:
                            ex = tc.arguments.get("project_dir", "") or ""
                            if ex:
                                any_explicit = ex
                                break
                            code = (tc.arguments.get("code", "")
                                    or tc.arguments.get("task", ""))
                            if self._code_produces_output(code):
                                any_produces = True
                        if any_explicit:
                            # LLM was explicit on at least one call — use that
                            # value as the active dir for any "" siblings.
                            if not self._active_project_dir:
                                self._active_project_dir = any_explicit
                                self._used_project_dirs_this_turn.add(any_explicit)
                        elif any_produces and not self._active_project_dir:
                            # Auto-allocate one shared dir for the whole batch.
                            new_dir = self._next_project_dir()
                            self._active_project_dir = new_dir
                            self._used_project_dirs_this_turn.add(new_dir)

                collect_lock = threading.Lock()
                tool_results: dict[str, tuple[str, dict]] = {}

                if len(response.tool_calls) > 1:
                    # ── Parallel execution ──
                    max_parallel = min(len(response.tool_calls), 5)
                    with ThreadPoolExecutor(
                        max_workers=max_parallel,
                        thread_name_prefix="tool",
                    ) as pool:
                        future_map = {
                            pool.submit(
                                self._run_single_tool,
                                tc,
                                collect_lock,
                                f"{self.session_id}::{tc.id}",
                            ): tc
                            for tc in response.tool_calls
                        }
                        for future in as_completed(future_map):
                            tc = future_map[future]
                            try:
                                tool_results[tc.id] = future.result()
                            except Exception as exc:
                                tool_results[tc.id] = (
                                    f"工具 '{tc.name}' 并行执行异常: {type(exc).__name__}: {exc}",
                                    {"images": [], "files": []},
                                )
                else:
                    # ── Single tool call — no threading overhead ──
                    tc = response.tool_calls[0]
                    tool_results[tc.id] = self._run_single_tool(
                        tc, collect_lock, self.session_id,
                    )

                # Add tool result messages in original call order + record for tool_log
                for tc in response.tool_calls:
                    result_text, result_dict = tool_results.get(tc.id, ("(无结果)", {}))
                    messages.append(Message(
                        role="tool",
                        content=result_text,
                        tool_call_id=tc.id,
                        name=tc.name,
                    ))
                    # Build a compact tool log entry for history injection
                    code = tc.arguments.get("code", "")
                    ok = (not result_dict.get("error")) and (result_dict.get("exit_code", 0) == 0)
                    code_first = code.strip().split("\n")[0][:80] if code.strip() else ""
                    label = tc.arguments.get("filename") or tc.name
                    elapsed_s = result_dict.get("_elapsed_s", 0)
                    has_files = bool(result_dict.get("images") or result_dict.get("files"))
                    # _has_deliverable: True only when output includes IMAGES or
                    # non-source-code FILES. Pure .c/.h/.py output → False.
                    # This is the signal Mod F/G use to distinguish "LLM is
                    # writing deliverable artefacts" from "LLM is just dumping
                    # source files without compiling them."
                    images_list = result_dict.get("images") or []
                    files_list = result_dict.get("files") or []
                    _SOURCE_FILE_EXTS = frozenset({
                        ".c", ".h", ".py", ".cpp", ".hpp", ".cxx", ".hxx",
                        ".cc", ".java", ".go", ".rs", ".rb", ".js", ".ts",
                        ".sh", ".bash", ".asm", ".s", ".f", ".f90", ".m",
                    })
                    has_deliverable = bool(images_list) or any(
                        not any(f.lower().endswith(ext) for ext in _SOURCE_FILE_EXTS)
                        for f in files_list
                    )
                    # Capture project_dir explicitly — _format_tool_log surfaces it
                    # in the cross-turn summary so the LLM keeps continuity even
                    # when result_summary truncation would clip the [工程目录] line.
                    proj_dir_used = result_dict.get("_project_dir", "") or ""
                    tool_log.append({
                        "tool": tc.name,
                        "label": label,
                        "code_first_line": code_first,
                        "result_summary": result_text[:150],
                        "ok": ok,
                        "_elapsed_s": elapsed_s,
                        "_has_output": has_files,
                        "_has_deliverable": has_deliverable,
                        "project_dir": proj_dir_used,
                    })
                # J: Crash mandatory reminder — inject fix instruction immediately
                # after tool results so the LLM sees it before anything else.
                crashed_tools: list[str] = []
                extra_sources_hint = ""
                for tc in response.tool_calls:
                    _, result_dict = tool_results.get(tc.id, ("", {}))
                    if (result_dict.get("error") or result_dict.get("exit_code", 0) != 0):
                        label = tc.arguments.get("filename") or tc.name
                        exit_code = result_dict.get("exit_code", 0)
                        crashed_tools.append(f"{label} (exit_code={exit_code})")
                        # Detect C compile failures that may be missing extra_sources
                        if tc.name == "run_c" and exit_code == 1:
                            stderr = result_dict.get("stderr", "")
                            if stderr and ("undefined reference" in stderr
                                           or "ld returned" in stderr):
                                extra_sources_hint = (
                                    f"\n💡 编译错误中检测到 'undefined reference'——"
                                    f"这说明有其他 .c 文件的函数未被链接。\n"
                                    f"请使用 run_c 的 **extra_sources** 参数：\n"
                                    f"  run_c(code=main.c, "
                                    f"extra_sources={{\"other.c\": \"文件内容\", ...}})\n"
                                    f"如果文件已在之前的 run_python 中写入，"
                                    f"先用 run_python 读取内容，"
                                    f"然后在 run_c 中通过 extra_sources 传入。"
                                )
                if crashed_tools:
                    crash_list = "\n".join(f"  - {t}" for t in crashed_tools)
                    crash_reminder = (
                        f"[系统指令] 以下工具执行崩溃：\n{crash_list}\n\n"
                        f"请按以下步骤处理（禁止跳过）：\n"
                        f"1. 定位崩溃的具体行号和原因（段错误/空指针/栈溢出/除零/...）\n"
                        f"2. 修复该 bug——只修改出错的代码行，**禁止缩小数据规模**\n"
                        f"3. 用**相同的数据规模**重新执行验证\n"
                        f"4. 修复成功后，继续完成所有原始交付物\n\n"
                        f"⚠️ 禁止做法：把 N 从 500000 改成 10000 然后说\"通过测试\"。"
                        f"这不是修复，这是绕过。"
                        + extra_sources_hint
                    )
                    messages.append(Message(role="user", content=crash_reminder))

                # ── Mod E2: SubAgent failure block ──
                # When a run_task SubAgent returns failure (timeout, max_iter,
                # or exit_code != 0), the LLM's typical recovery is to write
                # *more* code in an attempt to "compensate" — see the LZ77/
                # BWT/HuLZ-BWT cascade in grp_10091882. Block that loop here
                # by injecting an explicit stop-and-summarize instruction.
                # The redundancy-skipped path returns ok=True and is filtered
                # out via _skipped_redundant; only real failures land here.
                subagent_failed_tasks: list[str] = []
                for tc in response.tool_calls:
                    if tc.name != "run_task":
                        continue
                    _, result_dict = tool_results.get(tc.id, ("", {}))
                    if result_dict.get("_skipped_redundant"):
                        continue
                    if (result_dict.get("error")
                            or result_dict.get("exit_code", 0) != 0):
                        task_text = (tc.arguments.get("task", "") or "")[:80]
                        subagent_failed_tasks.append(task_text)
                if subagent_failed_tasks:
                    failed_list = "\n".join(
                        f"  - {t}" for t in subagent_failed_tasks
                    )
                    subagent_block = (
                        f"[系统指令] run_task 子任务执行失败：\n{failed_list}\n\n"
                        f"请**不要继续写代码或启动新的子任务**。请：\n"
                        f"1. 汇总到目前为止 run_python / run_c 实际生成的文件"
                        f"（看上面 [本轮执行摘要] 或 [工程目录]）；\n"
                        f"2. 说明 run_task 失败的原因（超时？编译错误？）；\n"
                        f"3. 让用户决定下一步——是修复并重试、改用其它方案、"
                        f"还是放弃这个子任务。\n\n"
                        f"⚠️ 禁止做法：换一个文件名（如 lz77.c / bwt.c）"
                        f"或换一个算法继续写源代码——这是\"用更多代码弥补失败\""
                        f"的死循环，不会让任务真正完成。"
                    )
                    messages.append(Message(role="user", content=subagent_block))
                    log.warning(
                        f"[run_task] SubAgent失败阻断：{len(subagent_failed_tasks)} 个子任务，"
                        f"已注入停止提醒",
                        session_id=self.session_id, category="tool",
                    )

                # Auto-compress old tool rounds to keep context lean
                self._maybe_compress(messages, tool_log)

                # ── Drift check (iter 2): if two different project_dirs were
                # already used in this turn, fire an early blocking reminder.
                # Modification A makes this normally impossible — but if the
                # LLM explicitly passed conflicting project_dir values, this
                # catches it before the file-not-found cascade starts.
                if iteration == 1 and len(self._used_project_dirs_this_turn) >= 2:
                    drift_dirs = sorted(self._used_project_dirs_this_turn)
                    drift_msg = (
                        f"[严重提醒] 检测到本轮工具调用使用了不同的工程目录："
                        f"{drift_dirs}\n"
                        f"这会导致前一步生成的文件在下一步找不到，"
                        f"产生 FileNotFoundError 链式失败。\n"
                        f"请立即停止当前思路，回顾上面 [工程目录: ...] 标记，"
                        f"确认每个文件实际在哪个目录。所有后续 run_python / run_c "
                        f"调用必须使用统一的 project_dir 参数（推荐: {drift_dirs[0]}）。"
                    )
                    messages.append(Message(role="user", content=drift_msg))
                    log.warning(
                        f"[deliverables] project_dir漂移：{drift_dirs}",
                        session_id=self.session_id, category="deliverables",
                    )

                # ── Mod G: Up-frequency mid-loop deliverable enforcement ──
                # Was: hard-coded `iteration in (3, 7)` — gave the LLM a
                # 4-iteration window to ignore the reminder before the next
                # one fired. In real failures (e.g. grp_10091882) the LLM
                # would write 4 more unrelated source files in that window.
                # Now: first fire at iter 3 (preserves Mod C entry point).
                # If the very next iteration produced no output AND the
                # missing list hasn't shrunk, fire again immediately. After
                # 2 consecutive ignores, the third fire becomes a maximum-
                # priority block that bypasses needs_followup's attempt cap.
                state = self._trackers.get(self.session_id)
                if state is not None and state.expected:
                    fire_reason = None
                    if self._mid_reminder_last_iter == -1 and iteration == 3:
                        fire_reason = "first"
                    elif (self._mid_reminder_last_iter >= 0
                          and iteration == self._mid_reminder_last_iter + 1):
                        # The LLM ran an iteration AFTER our last reminder.
                        # Did it actually address the missing deliverables?
                        n_calls = len(response.tool_calls)
                        recent_log = tool_log[-n_calls:] if n_calls > 0 else []
                        # Use _has_deliverable (not _has_output) — the LLM
                        # writing .c/.h source files does NOT count as
                        # "addressing the missing deliverables."
                        last_iter_had_output = any(
                            e.get("_has_deliverable") for e in recent_log
                        )
                        from deliverables_tracker import verify_deliverables
                        still_missing_now = verify_deliverables(
                            state.expected, self.files_dir,
                        )
                        if (not last_iter_had_output) and still_missing_now:
                            fire_reason = "consecutive_ignore"

                    if fire_reason:
                        if self._mid_reminder_consecutive >= 2:
                            # Third+ consecutive ignore — emergency override.
                            # Bypasses needs_followup's max_attempts cap.
                            from deliverables_tracker import verify_deliverables
                            still_missing_now = verify_deliverables(
                                state.expected, self.files_dir,
                            )
                            missing_labels = (
                                ", ".join(s.label for s in still_missing_now)
                                if still_missing_now else "（任务未完成的产物）"
                            )
                            forced_msg = (
                                f"[系统指令·最高优先级] 已连续 "
                                f"{self._mid_reminder_consecutive + 1} 轮提醒你"
                                f"处理缺失产物但未执行。\n"
                                f"缺失产物：{missing_labels}\n"
                                f"请**现在**就处理这些产物，**不要再写源代码文件**。\n"
                                f"如果确实无法完成，请向用户说明原因，"
                                f"**不要继续写代码或启动新子任务**。"
                            )
                            messages.append(Message(
                                role="user", content=forced_msg,
                            ))
                            log.warning(
                                f"[deliverables] 第 "
                                f"{self._mid_reminder_consecutive + 1} 次"
                                f"最高优先级提醒（iter={iteration+1}），缺：" +
                                ", ".join(s.kind for s in still_missing_now),
                                session_id=self.session_id,
                                category="deliverables",
                            )
                            self._mid_reminder_consecutive += 1
                            self._mid_reminder_last_iter = iteration
                        else:
                            should_remind, reminder = needs_followup(
                                state, self.files_dir,
                            )
                            if should_remind:
                                log.info(
                                    f"[deliverables] 中途第 {iteration+1} 轮"
                                    f"强制提醒（{fire_reason}），缺：" +
                                    ", ".join(spec.kind
                                              for spec in state.expected),
                                    session_id=self.session_id,
                                    category="deliverables",
                                )
                                messages.append(Message(
                                    role="user", content=reminder,
                                ))
                                self._mid_reminder_last_iter = iteration
                                if fire_reason == "consecutive_ignore":
                                    self._mid_reminder_consecutive += 1
                                else:
                                    self._mid_reminder_consecutive = 1

                # ── Mod F: Anti-drift window update ──
                # Track this iteration's signature: (tool_name, had_deliverable).
                # When the iteration is fully run_python AND none of the calls
                # produced any actual deliverable (chart/doc/excel/csv — NOT
                # mere .c/.h/.py source dumps), it counts as a "drift candidate"
                # — the actual streak check happens at the top of the NEXT
                # iteration so the reminder can be injected before the LLM
                # fires off another no-op round.
                n_calls = len(response.tool_calls)
                recent_log_for_drift = tool_log[-n_calls:] if n_calls > 0 else []
                iter_all_python = (n_calls > 0 and all(
                    tc.name == "run_python" for tc in response.tool_calls
                ))
                # _has_deliverable excludes .c/.h/.py/… source files — only
                # charts, docx, xlsx, csv, html, or images count.
                iter_any_deliverable = any(
                    e.get("_has_deliverable") for e in recent_log_for_drift
                )
                iter_signature = (
                    "run_python" if iter_all_python else "mixed",
                    iter_any_deliverable,
                )
                self._recent_tool_types.append(iter_signature)
                if len(self._recent_tool_types) > 5:
                    self._recent_tool_types = self._recent_tool_types[-5:]
                # Reset the one-shot flag whenever the streak is broken.
                # If this iteration WASN'T pure-python-no-deliverable, the next
                # check will fail anyway, but we want a fresh chance to fire
                # if the LLM later relapses.
                if not (iter_all_python and not iter_any_deliverable):
                    self._drift_reminded_streak = False

                continue

            # ——— Path B: 没用工具，检查文本里的代码块 ———
            # Bug-fix: also recognise ```c / ```cpp blocks, not just ```python
            text = response.content or ""
            py_blocks = re.findall(r"```(?:python|py)\s*\n(.*?)```", text, re.DOTALL)
            c_blocks  = re.findall(r"```(?:c|cpp|c\+\+)\s*\n(.*?)```", text, re.DOTALL)

            if (py_blocks or c_blocks) and not any_code_executed:
                any_code_executed = True
                all_results = []

                for i, code in enumerate(py_blocks):
                    code = code.strip()
                    if not code:
                        continue
                    project_dir = self._resolve_project_dir("", code)
                    t0 = time.time()
                    result = self._execute_and_log(code, project_dir=project_dir)
                    elapsed = int((time.time() - t0) * 1000)
                    result_text = format_result(result, files_dir=self.files_dir)
                    all_results.append(f"--- Python代码块 {i+1} 执行结果 ---\n{result_text}")
                    ok = not result.get("error") and result.get("exit_code", 0) == 0
                    op_log.add(OpLogEntry(
                        timestamp=time.time(), session_id=self.session_id,
                        op_type="code_extract", tool_name="run_python",
                        summary=f"从回复提取Python代码块 #{i+1}",
                        detail=code[:300],
                        result_ok=ok, elapsed_ms=elapsed,
                    ))
                    for img in result.get("images", []):
                        if img not in self.last_images:
                            self.last_images.append(img)
                    for f in result.get("files", []):
                        if f not in self.last_files:
                            self.last_files.append(f)

                for i, code in enumerate(c_blocks):
                    code = code.strip()
                    if not code:
                        continue
                    project_dir = self._resolve_project_dir("", code)
                    t0 = time.time()
                    result = self._execute_c_and_log(code=code, filename="auto.c",
                                                     project_dir=project_dir)
                    elapsed = int((time.time() - t0) * 1000)
                    from c_executor import format_c_result
                    result_text = format_c_result(result)
                    all_results.append(f"--- C代码块 {i+1} 执行结果 ---\n{result_text}")
                    ok = not result.get("error") and result.get("exit_code", 0) == 0
                    op_log.add(OpLogEntry(
                        timestamp=time.time(), session_id=self.session_id,
                        op_type="code_extract", tool_name="run_c",
                        summary=f"从回复提取C代码块 #{i+1}",
                        detail=code[:300],
                        result_ok=ok, elapsed_ms=elapsed,
                    ))

                if all_results:
                    messages.append(Message(role="assistant", content=text))
                    messages.append(Message(
                        role="user",
                        content=(
                            "（以上是你的回复。注意：你回复中的代码已被灵力执行，"
                            "以下是真实结果。请基于真实结果修正或完善回答。）\n\n"
                            + "\n\n".join(all_results)
                        ),
                    ))
                    continue

            # ——— 行为检测：用户要图但没生成 / 要文件但没执行 ———
            # Escalates across repeated text-only responses so the LLM can't
            # ignore the correction indefinitely (抗假运行).
            correction = ""
            correction_kind = ""
            if user_wants_draw and not self.last_images and not any_code_executed:
                correction_count += 1
                if drawing_route == "doubao":
                    if correction_count == 1:
                        correction = (
                            "（你还没真正调用豆包生图工具！"
                            "用户要求生成创意图片，请立即调用 generate_image，"
                            "不要只用文字描述，也不要改用 Python/matplotlib 画图。）"
                        )
                    elif correction_count == 2:
                        correction = (
                            "（警告：你已经连续2次没有实际调用 generate_image！"
                            "这不是解释任务——必须立刻调用豆包生图工具生成图片。"
                            "在图片文件生成之前，不要做任何其他回复。）"
                        )
                    else:
                        correction = (
                            "（最后通牒：你已经连续多次无视生图指令！"
                            "现在立即调用 generate_image 生成图片文件。"
                            "这是强制性要求——不生成图片就不要停止。）"
                        )
                else:
                    if correction_count == 1:
                        correction = (
                            "（你还没真正运转灵力执行绘图代码！"
                            "用户要求画图，请用 run_python 工具执行包含 plt.savefig() 的代码，"
                            "不要只用文字描述——立即执行让图表显形。）"
                        )
                    elif correction_count == 2:
                        correction = (
                            "（警告：你已经连续2次没有实际执行绘图代码！"
                            "这不是解释任务——你必须立刻调用 run_python 执行画图代码。"
                            "在图表文件生成之前，不要做任何其他回复。）"
                        )
                    else:
                        correction = (
                            "（最后通牒：你已经连续多次无视绘图指令！"
                            "现在立即调用 run_python 执行 plt.savefig() 生成图表文件。"
                            "这是强制性要求——不生成文件就不要停止。）"
                        )
                correction_kind = "draw"
            elif user_wants_file and not any_code_executed:
                correction_count += 1
                if correction_count == 1:
                    correction = (
                        "（你还没真正运转灵力执行代码处理文件！"
                        "用户要求文件操作，请用 run_python 或 run_c 工具实际执行，"
                        "不是描述步骤。）"
                    )
                elif correction_count == 2:
                    correction = (
                        "（警告：你已经连续2次没有实际执行代码！"
                        "这不是说明任务——你必须立刻调用 run_python 或 run_c 执行文件操作。"
                        "在文件生成之前，不要做任何其他回复。）"
                    )
                else:
                    correction = (
                        "（最后通牒：你已经连续多次无视执行指令！"
                        "现在立即调用工具执行代码，生成用户要求的文件。"
                        "这是强制性要求——不生成文件就不要停止。）"
                    )
                correction_kind = "file"

            # ——— 检测快速假测试：代码声称验证/测试但执行时间过短 ———
            if not correction:
                for entry in tool_log:
                    if entry.get("tool") != "run_python":
                        continue
                    if not entry.get("ok"):
                        continue
                    elapsed = entry.get("_elapsed_s", 0)
                    if elapsed >= 0.1:  # 100ms+ — reasonable for quick tests
                        continue
                    if entry.get("_has_output"):
                        continue
                    code_line = entry.get("code_first_line", "")
                    if self._looks_like_test_claim(code_line):
                        correction = (
                            f"（灵力检测到异常：你的上一段代码仅执行了 {elapsed*1000:.0f}ms，"
                            f"但声称在验证/测试算法。这么短的时间不可能完成有效测试。"
                            f"请重新用 run_python 执行**真正运行测试用例**的代码，"
                            f"对多种输入验证排序结果正确性，不要只打印声明。"
                            f"测试数据量和复杂度要足够，确认结果无误后再继续。）"
                        )
                        correction_kind = "fast_fake"
                        break

            if correction:
                messages.append(Message(role="assistant", content=text))
                messages.append(Message(role="user", content=correction))
                op_log.add(OpLogEntry(
                    timestamp=time.time(), session_id=self.session_id,
                    op_type="correction", tool_name="",
                    summary=f"纠正注入: {correction_kind}#{correction_count}",
                    detail=correction[:300],
                    result_ok=True, elapsed_ms=0,
                ))
                log.correction(self.session_id, correction_kind, correction[:300])
                # Only disable the check after 3 corrections to prevent infinite loops
                if correction_count >= 3:
                    if correction_kind == "draw":
                        user_wants_draw = False
                    elif correction_kind == "file":
                        user_wants_file = False
                continue

            # ——— 完工自检：缺产物就注入提醒并继续 ———
            state = self._trackers.get(self.session_id)
            if state is not None:
                should_remind, reminder = needs_followup(state, self.files_dir)
                if should_remind:
                    log.info(
                        f"[deliverables] 第 {state.attempts} 次提醒，缺：" +
                        ", ".join(spec.kind for spec in state.expected),
                        session_id=self.session_id,
                        category="deliverables",
                    )
                    messages.append(Message(role="user", content=reminder))
                    continue

                # ── Final checklist force: all regular reminders exhausted ──
                # Give the LLM ONE last chance with a numbered checklist and
                # explicit tool instructions for every missing deliverable.
                if (not state._final_forced
                        and state.attempts >= state.max_attempts
                        and state.expected):
                    from deliverables_tracker import verify_deliverables
                    still_missing = verify_deliverables(state.expected, self.files_dir)
                    if still_missing:
                        state._final_forced = True
                        final_msg = format_final_checklist(still_missing)
                        log.info(
                            f"[deliverables] 最终清单核对，缺：" +
                            ", ".join(s.kind for s in still_missing),
                            session_id=self.session_id,
                            category="deliverables",
                        )
                        messages.append(Message(role="user", content=final_msg))
                        continue

            # ——— Normal exit: return response and store tool_note in history ———
            self._pending_tool_note = self._format_tool_log(tool_log)
            return text

        # Bug-fix: Max iterations exhausted — force final summary WITHOUT tools
        # Previously tools=ALL_TOOLS was passed, which sometimes caused the model
        # to ignore the "no more tools" instruction and try to call tools anyway.
        #
        # Check deliverables one last time so the forced summary can acknowledge
        # what's missing instead of silently dropping required outputs.
        state = self._trackers.get(self.session_id)
        missing_note = ""
        if state is not None and state.expected:
            from deliverables_tracker import verify_deliverables
            still_missing = verify_deliverables(state.expected, self.files_dir)
            if still_missing:
                bullet_lines = "\n  - ".join(s.label for s in still_missing)
                missing_note = (
                    f"\n\n⚠ 以下产物尚未生成：\n  - {bullet_lines}\n"
                    f"请在总结中如实说明哪些未完成，并建议用户如何分步获取。"
                )
        messages.append(Message(
            role="user",
            content=(
                "（已达到单轮最大工具调用次数限制，请基于已有执行结果给出最终总结，"
                "不要再调用任何工具。）" + missing_note
            ),
        ))
        t_final = time.time()
        # Use plain chat (no tools) so the model can't make further tool calls
        final_response = self.backend.chat(messages, stream=False)
        final_text = final_response if isinstance(final_response, str) else "".join(final_response)
        log.llm_request(self.session_id, getattr(self.backend, 'model', 'unknown'),
                        len(messages), 0)
        log.llm_response(self.session_id, "stop",
                         len(final_text), 0,
                         int((time.time() - t_final) * 1000))
        self._pending_tool_note = self._format_tool_log(tool_log)
        return final_text

    def _repair_orphan_tool_messages(self, messages: list[Message]) -> bool:
        changed = False
        repaired: list[Message] = []
        pending_tool_ids: set[str] = set()
        for msg in messages:
            if msg.role == "assistant":
                pending_tool_ids = {tc.id for tc in (msg.tool_calls or [])}
                repaired.append(msg)
                continue
            if msg.role == "tool":
                if msg.tool_call_id and msg.tool_call_id in pending_tool_ids:
                    pending_tool_ids.remove(msg.tool_call_id)
                    repaired.append(msg)
                else:
                    changed = True
                continue
            pending_tool_ids = set()
            repaired.append(msg)
        if changed:
            messages[:] = repaired
        return changed

    def _user_wants_draw(self, user_input: str) -> bool:
        """Check if the user is explicitly asking for a drawing/plot."""
        return self._drawing_route(user_input) in ("python", "doubao", "ambiguous")

    def _drawing_route(self, user_input: str) -> str:
        decision = classify_media_intent(MediaIntentInput(
            user_input or "",
            has_image=bool(self.last_input_image),
            has_file="[收到文件:" in (user_input or ""),
            has_recent_image=bool(self.last_input_image),
        ))
        if decision.intent == INTENT_IMAGE_GENERATION:
            return "doubao"
        if decision.intent == INTENT_PROGRAMMATIC_PLOT:
            return "python"
        text = user_input or ""
        if re.search(r"(画|绘制|生成|做).{0,10}(图|图片)", text):
            if self._user_wants_file_op(text) or "[收到文件:" in text:
                return ""
            return "ambiguous"
        return ""

    def _select_tools_for_request(self, drawing_route: str) -> list[dict]:
        if drawing_route == "doubao":
            return [GENERATE_IMAGE_TOOL]
        if drawing_route == "python":
            return RUN_PYTHON_TOOL + [RUN_C_TOOL]
        return ALL_TOOLS

    def _stem_docx_guidelines(self, user_input: str) -> str:
        if not self._is_stem_docx_task(user_input):
            return ""
        path = STEM_DOCX_GUIDELINES_PATH
        try:
            with open(path, "r", encoding="utf-8") as f:
                text = f.read().strip()
        except OSError:
            return ""
        return "[理工科 Word 文档生成规范]\n" + text[:3000]

    def _is_stem_docx_task(self, user_input: str) -> bool:
        text = user_input or ""
        code_deliverable = re.search(
            r"(c文件|\.c\b|c语言|C语言|源代码|实验代码|代码|程序|编程|实现)",
            text,
            re.I,
        )
        if code_deliverable:
            return False
        wants_word_output = re.search(
            r"(生成|创建|制作|写|输出|导出|整理成|整合到|转成|保存为).{0,12}(word|docx|Word文档|文档|报告|论文|讲义|试卷|解析|答案)|"
            r"(word|docx|Word文档).{0,12}(生成|创建|制作|写|输出|导出|保存|发我|给我)",
            text,
            re.I,
        )
        stem = re.search(
            r"(数学|高数|微积分|线代|线性代数|概率|统计|物理|力学|电路|模电|数电|信号|控制|"
            r"化学|工程|算法|数据结构|实验|仿真|课程设计|理工|公式|矩阵|积分|微分)",
            text,
            re.I,
        )
        image_question_doc = re.search(
            r"(图片|照片|截图|图中|图里|这张图|识图|识别|提取).{0,30}"
            r"(题目|试题|试卷|解答|答案|解析|公式)|"
            r"(题目|试题|试卷|解答|答案|解析|公式).{0,30}"
            r"(图片|照片|截图|图中|图里|这张图|识图|识别|提取)",
            text,
            re.I,
        )
        return bool(wants_word_output and (stem or image_question_doc))

    # Patterns to detect if the user is asking for file operations
    _FILE_REQUEST_PATTERNS = [
        r"(修改|改一下|改改|编辑|更新|优化|处理|分析)(.{0,15})(文件|HTML|网页|文档|代码|表格|脚本|数据|配置)",
        r"(生成|创建|制作|写|做|搞)(.{0,15})(文件|文档|表格|报告|脚本|程序|代码|报表|笔记|总结)",
        r"(读取|读一下|看看|查看|分析)(.{0,15})(文件|HTML|文档|代码|数据|内容)",
        r"Excel|Word文档|PPT|CSV|PDF|docx|xlsx|pptx",
        r"电子表格|演示文稿",
        r"(帮我|帮忙).{0,10}(生成|创建|制作|写|做|改|处理|搞)",
    ]
    _FILE_REQUEST_COMPILED = [re.compile(p) for p in _FILE_REQUEST_PATTERNS]

    def _user_wants_file_op(self, user_input: str) -> bool:
        """Check if the user's message involves file operations."""
        for pat in self._FILE_REQUEST_COMPILED:
            if pat.search(user_input):
                return True
        if "[收到文件:" in user_input:
            return True
        return False

    # Patterns for detecting code that claims to test/validate but ran too fast
    _FAST_FAKE_PATTERNS: tuple[re.Pattern, ...] = ()

    @staticmethod
    def _looks_like_test_claim(code_first_line: str) -> bool:
        """Detect code whose first-line comment claims testing/validation/benchmark."""
        if not code_first_line:
            return False
        if ChatBot._FAST_FAKE_PATTERNS == ():
            ChatBot._FAST_FAKE_PATTERNS = tuple(
                re.compile(p) for p in [
                    r"验证", r"测试", r"校验", r"检验",
                    r"\btest\b", r"\bvalidate\b", r"\bverify\b",
                    r"\bbenchmark\b", r"\bbench\b",
                ]
            )
        for pat in ChatBot._FAST_FAKE_PATTERNS:
            if pat.search(code_first_line):
                return True
        return False

    # ── I: Crash downgrade detection helpers ──
    _SIZE_PATTERNS = [
        # C: #define NAME 1000000, #define NAME (1000000)
        re.compile(r"#define\s+\w+\s+\(?(\d{4,})\)?", re.IGNORECASE),
        # C/Python: int n = 500000; int N=500000
        re.compile(r"\bint\s+\w+\s*=\s*(\d{4,})\s*;", re.IGNORECASE),
        # C: const int sizes[] = {1000, 5000, 10000, 50000, 100000, 200000, 500000}
        re.compile(r"\{\s*(\d{4,})\s*(?:,\s*\d+\s*)*\}", re.IGNORECASE),
        # C/Python: n = 100000, N = 500000, MAX_N = 1000000
        re.compile(r"\b[nN]\w*\s*=\s*(\d{4,})"),
        # Python: range(100000), range(0, 500000)
        re.compile(r"range\s*\(\s*\d+\s*,\s*(\d{4,})\s*\)"),
    ]

    @staticmethod
    def _extract_size_constants(code: str) -> list[int]:
        """Extract all numeric constants >= 1000 from code.

        Used to detect when LLM shrinks data size after a crash.
        """
        sizes: list[int] = []
        seen: set[int] = set()
        for pat in ChatBot._SIZE_PATTERNS:
            for m in pat.finditer(code):
                val = int(m.group(1))
                if val >= 1000 and val not in seen:
                    sizes.append(val)
                    seen.add(val)
        return sorted(sizes, reverse=True)  # largest first

    @staticmethod
    def _detect_downgrade(prev_sizes: list[int],
                          curr_sizes: list[int]) -> float:
        """Return downgrade ratio (prev_max / curr_max), or 0 if no downgrade.

        Only considers sizes likely to be "the main N" — the largest value in
        each set. Returns 0.0 if either list is empty or curr >= prev.
        """
        if not prev_sizes or not curr_sizes:
            return 0.0
        prev_max = prev_sizes[0]
        curr_max = curr_sizes[0]
        if curr_max >= prev_max:
            return 0.0
        return prev_max / curr_max

    def _build_messages(self, user_input: str, user_id: int = 0,
                        speaker_name: str = "") -> list[Message]:
        return self._build_context(user_input, self.system_prompt, enforcement=True,
                                   user_id=user_id, speaker_name=speaker_name)

    def reset(self):
        """Clear conversation history, memory, and reset to light prompt."""
        self.history = []
        self.memory.clear()
        for um in self._user_memories.values():
            um.clear()
        self.system_prompt = self.light_system_prompt
        self._prompt_upgraded = False
        self._casual_streak = 0

    def cancel_execution(self) -> bool:
        """Cancel any running code execution for this session.

        Cancels both the main session slot and any active parallel tool
        sub-sessions. Returns True if at least one process was killed.
        """
        killed = cancel_execution(self.session_id)
        with self._tool_session_lock:
            sub_sids = list(self._active_tool_sessions)
        for sid in sub_sids:
            if cancel_execution(sid):
                killed = True
        return killed

    def greet(self) -> str:
        """Generate a greeting to start the conversation."""
        return self.chat("（请注意：这是对话的开始，请用你的角色身份主动打招呼，介绍自己）")


# ---------------------------------------------------------------------------
# SubAgent — lightweight independent agent for delegated sub-tasks
# ---------------------------------------------------------------------------

SUBAGENT_SYSTEM_PROMPT = """你是一个工作线程 Agent。你的任务是完成主线程分配给你的**一个具体子任务**。

核心规则：
1. 你只做被分配的那一件事，完成后立即返回结果
2. **不要**与用户对话、不要解释、不要闲聊
3. **不要**提供建议或后续步骤——只交付产物
4. 用 run_python / run_c 工具执行代码获取真实结果
5. 完成后用纯文本报告：做了什么、产物是什么、关键结果
6. 如果任务包含"写入文件"或"生成图表"，务必确实执行工具调用
7. 如果代码出错，自行修复（最多尝试3次），修复不了则报告失败

你是功能执行者，不是对话者。"""

SUBAGENT_MAX_ITERATIONS = 20
SUBAGENT_TOOLS = RUN_PYTHON_TOOL + [RUN_C_TOOL]


class SubAgent:
    """Lightweight agent that executes a single sub-task independently.

    Each SubAgent has its own message list — context is isolated from the
    parent ChatBot and from other SubAgents running in parallel.

    Code execution and safety checks are delegated to the parent ChatBot,
    which owns the sandbox pool and session infrastructure.
    """

    def __init__(self, parent: 'ChatBot', task: str, files_dir: str,
                 project_dir: str = ""):
        self.parent = parent
        self.backend = parent.backend
        self.files_dir = files_dir
        self.session_id = f"{parent.session_id}_sub"
        self.project_dir = project_dir
        self.task = task
        self._collected_images: list[str] = []
        self._collected_files: list[str] = []

    # ---- tool dispatch ----
    def _run_one_tool(self, tc) -> tuple[str, dict]:
        """Execute a single tool call within the sub-agent context."""
        result: dict = {"images": [], "files": []}
        result_text = ""
        # Resolve project_dir with the same continuity semantics as the
        # parent ChatBot's _resolve_project_dir (Mod A): an explicit value
        # from the LLM persists for subsequent calls in this sub-task that
        # don't pass it. Without this, the LLM's first call could pick
        # "newproj" and the next call (without the param) would revert to
        # whatever was passed in the SubAgent constructor — losing
        # continuity within a single sub-task.
        explicit = tc.arguments.get("project_dir", "") or ""
        if explicit:
            self.project_dir = explicit
        proj_dir = self.project_dir
        # Images always go under files_dir, never to the unused images/ folder
        img_dir = os.path.join(self.files_dir, proj_dir) if proj_dir else self.files_dir

        try:
            if tc.name == "run_python":
                code = tc.arguments.get("code", "")
                safe, reason = self.parent._ai_check_code(code, "python")
                if not safe:
                    result_text = f"[安全检测阻止] {reason}"
                else:
                    result = self.parent._execute_and_log(
                        code, sub_session_id=self.session_id,
                        project_dir=proj_dir,
                        images_dir=img_dir,
                    )
                    result_text = format_result(result, files_dir=self.files_dir)

            elif tc.name == "run_c":
                code = tc.arguments.get("code", "")
                safe, reason = self.parent._ai_check_code(code, "c")
                if not safe:
                    result_text = f"[安全检测阻止] {reason}"
                else:
                    result = self.parent._execute_c_and_log(
                        code=code,
                        filename=tc.arguments.get("filename", "main.c"),
                        stdin_data=tc.arguments.get("stdin", ""),
                        compile_flags=tc.arguments.get("compile_flags") or None,
                        timeout=int(tc.arguments.get("timeout")) if tc.arguments.get("timeout") is not None else None,
                        extra_sources=tc.arguments.get("extra_sources"),
                        sub_session_id=self.session_id,
                        project_dir=proj_dir,
                    )
                    result_text = format_c_result(result)

            else:
                result_text = f"子Agent不支持工具: {tc.name}"

        except Exception as exc:
            result_text = f"工具执行异常: {type(exc).__name__}: {exc}"
            result = {"images": [], "files": []}

        for img in result.get("images", []):
            if img not in self._collected_images:
                self._collected_images.append(img)
        for f in result.get("files", []):
            if f not in self._collected_files:
                self._collected_files.append(f)

        return result_text, result

    # ---- main execution loop ----
    def run(self, deadline: float | None = None) -> dict:
        """Execute the sub-task and return structured results.

        Args:
            deadline: Absolute wall-clock time (time.time() + timeout).
                      When exceeded, the loop aborts with a timeout error.

        Returns:
            {"ok": bool, "summary": str, "files": [...], "images": [...],
             "rounds": int, "tool_log": [...]}
        """
        messages: list[Message] = [
            Message(role="system", content=SUBAGENT_SYSTEM_PROMPT),
            Message(role="user", content=self.task),
        ]
        tool_log: list[dict] = []

        for iteration in range(SUBAGENT_MAX_ITERATIONS):
            if deadline is not None and time.time() > deadline:
                return {
                    "ok": False, "summary": "", "files": [],
                    "images": [], "rounds": iteration,
                    "tool_log": tool_log, "error": "timeout",
                }

            response = self.backend.chat_with_tools(messages, tools=SUBAGENT_TOOLS)

            if response.tool_calls and len(response.tool_calls) > 0:
                assistant_msg = Message(
                    role="assistant",
                    content=response.content,
                    tool_calls=response.tool_calls,
                )
                messages.append(assistant_msg)

                for tc in response.tool_calls:
                    result_text, result_dict = self._run_one_tool(tc)
                    messages.append(Message(
                        role="tool",
                        content=result_text,
                        tool_call_id=tc.id,
                        name=tc.name,
                    ))
                    code = tc.arguments.get("code", "")
                    ok = (not result_dict.get("error")) and (result_dict.get("exit_code", 0) == 0)
                    code_first = code.strip().split("\n")[0][:80] if code.strip() else ""
                    tool_log.append({
                        "tool": tc.name,
                        "label": tc.arguments.get("filename") or tc.name,
                        "code_first_line": code_first,
                        "result_summary": result_text[:150],
                        "ok": ok,
                        "_elapsed_s": result_dict.get("_elapsed_s", 0),
                        "_has_output": bool(result_dict.get("images") or result_dict.get("files")),
                        "_has_deliverable": bool(result_dict.get("images") or any(
                            not any(f.lower().endswith(ext) for ext in {
                                ".c", ".h", ".py", ".cpp", ".hpp", ".cxx",
                                ".hxx", ".cc", ".java", ".go", ".rs", ".rb",
                                ".js", ".ts", ".sh", ".bash", ".asm", ".s",
                                ".f", ".f90", ".m",
                            })
                            for f in (result_dict.get("files") or [])
                        )),
                    })

                # Keep context lean
                self.parent._maybe_compress(messages, tool_log)
                continue

            # No more tool calls — task is done
            return {
                "ok": True,
                "summary": response.content or "",
                "files": list(self._collected_files),
                "images": list(self._collected_images),
                "rounds": iteration + 1,
                "tool_log": tool_log,
            }

        # Max iterations — force final summary
        messages.append(Message(
            role="user",
            content="（已达到最大工具调用轮次，请基于已有执行结果给出最终总结，不要再调用工具）",
        ))
        final = self.backend.chat(messages, stream=False)
        final_text = final if isinstance(final, str) else "".join(final)
        return {
            "ok": False,
            "summary": final_text,
            "files": list(self._collected_files),
            "images": list(self._collected_images),
            "rounds": SUBAGENT_MAX_ITERATIONS,
            "tool_log": tool_log,
            "error": "max_iterations",
        }
