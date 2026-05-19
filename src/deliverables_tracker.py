"""Deliverables tracker — instruction-following enforcement.

This module solves the failure mode where the LLM short-circuits a complex
multi-deliverable user request (e.g. "写论文+PPT+Excel+实现5种算法") by
producing a tiny demo and declaring done.

How it works:
  1. extract_deliverables(user_message) scans the user's message and returns
     the list of expected artifact kinds (Word, PPT, Excel, code files, charts).
  2. After each LLM turn that uses tools, verify_deliverables(expected,
     files_dir) returns the subset that's NOT yet present on disk.
  3. If anything is missing, the bot injects a system reminder (via
     format_missing_reminder) and lets the LLM continue executing instead of
     ending the turn.

Design notes:
  - Detection is intentionally CONSERVATIVE: if the user said "写一份论文"
    we expect a .docx; if they said "写论文要点" we don't (just a discussion).
    The trigger phrases lean toward concrete delivery verbs ("生成", "制作",
    "输出", "做一份") and explicit format names ("Word", "PPT", "Excel").
  - We never reject or block — we only nudge. The bot retains the option to
    accept "user explicitly cancelled" or "task is too big" as a stop signal.
  - State is computed fresh from the filesystem each turn. No persistent
    bookkeeping; if the user moves files or starts over, the tracker
    re-discovers what's there.

Wiring in bot.py (see bot_integration_patch.md for the full diff):
    from deliverables_tracker import (
        extract_deliverables, verify_deliverables, format_missing_reminder,
        should_track,
    )

    # When user sends a message:
    if should_track(user_message):
        session.expected_deliverables = extract_deliverables(user_message)
    else:
        session.expected_deliverables = []

    # After Claude finishes a turn (no more tool_calls in response):
    if session.expected_deliverables:
        missing = verify_deliverables(session.expected_deliverables, files_dir)
        if missing and session.followup_attempts < MAX_FOLLOWUP:
            session.followup_attempts += 1
            inject_system_message(format_missing_reminder(missing))
            # let Claude continue — do NOT end the turn
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass


@dataclass
class DeliverableSpec:
    """One expected output artifact."""
    kind: str                        # "word" / "ppt" / "excel" / "image" / "csv" / "code_c" / "code_py"
    label: str                       # human-readable label for reminders
    extensions: tuple[str, ...]      # file extensions that satisfy this requirement
    matched_pattern: str = ""        # the regex that triggered detection (debug)


# ---- Pattern matrix --------------------------------------------------------
#
# Each row: (kind, label, extensions, list_of_regex_patterns).
# Patterns are matched against the lowercased user message.
# A kind is "expected" if ANY of its patterns matches.
#
# We use word boundaries and short specific keywords to avoid false positives:
#   - "用 Python 解释" should NOT trigger code_py (it's a request for explanation)
#   - "画图" should trigger image
#   - "汇报" should trigger ppt only if it's clearly a presentation context
# ---------------------------------------------------------------------------

_PATTERN_TABLE: list[tuple[str, str, tuple[str, ...], list[str]]] = [
    # Word document
    ("word", "Word 文档（.docx）",
     (".docx", ".doc"),
     [
         r"\bword\b", r"\bdocx\b", r"\.doc\b",
         r"论文",                          # academic paper
         r"研究报告", r"分析报告", r"实验报告", r"调研报告",
         r"白皮书", r"说明书",
         r"写一份.*?(报告|文档)",
         r"输出为.{0,8}(word|docx|文档)",
        r"输出成.{0,8}(word|docx|文档)",
        r"生成.*?(word|文档)",
         r"做一份.*?(报告|文档)",
     ]),

    # PowerPoint
    ("ppt", "PPT 幻灯片（.pptx）",
     (".pptx", ".ppt"),
     [
         r"\bppt\b", r"\bpptx\b",
         r"幻灯片", r"演示文稿", r"演讲稿",
         r"汇报\s*ppt", r"汇报\s*文稿", r"汇报\s*幻灯",
         r"\bslides?\b",
         r"汇报.{0,10}(做|生成|制作)",
     ]),

    # Excel
    ("excel", "Excel 表格（.xlsx）",
     (".xlsx", ".xls"),
     [
         r"\bexcel\b", r"\bxlsx\b",
         r"汇总表", r"数据汇总", r"数据表格",
         r"统计表", r"汇总.*excel",
         r"生成.*?表格",
         r"做.*?表格",
     ]),

    # CSV (loose — often optional)
    ("csv", "CSV 数据文件（.csv）",
     (".csv",),
     [
         r"\bcsv\b",
         r"数据文件", r"原始数据.*文件",
     ]),

    # Image / chart
    ("image", "图表/图片",
     (".png", ".jpg", ".jpeg", ".svg", ".pdf"),
     [
         r"图表", r"图像", r"绘图", r"画图", r"作图", r"出图",
         r"可视化",
         r"\bchart\b", r"\bplot\b", r"\bfigure\b", r"\bgraph\b",
         r"matplotlib",
         r"柱状图", r"折线图", r"散点图", r"饼图", r"热力图", r"曲线图",
         # Loose patterns for "画/绘 ... (something) 图/曲线/散点..." shaped requests
         r"画.{0,20}(图|曲线|散点|柱状|折线|饼|热力)",
         r"绘.{0,20}(图|曲线|制)",
         r"画一(个|张|幅).{0,15}(图|曲线)",
     ]),

    # C code (matches "用 C 实现" / "C 语言实现" / "写 C 程序")
    ("code_c", "C 源代码文件（.c）",
     (".c", ".h"),
     [
         r"\bc\s*语言",
         r"用\s*c\s*(写|实现|编写|开发)",
         r"c\s*(实现|编写|开发|写|算法|程序|代码)",
         r"\bc/c\+\+",
     ]),

    # Python code (only when user asks for a script *file*, not just to use Python)
    ("code_py", "Python 源代码文件（.py）",
     (".py",),
     [
         r"python\s*脚本",
         r"\.py\s*(文件|脚本)",
         r"写.*python.*脚本",
         r"生成.*\.py",
     ]),
]


# Triggers that suggest the user expects a concrete deliverable at all.
# If NONE of these match, we skip tracking entirely to avoid false positives
# on Q&A / explanation / discussion requests.
#
# Patterns are tuned to be specific enough that casual chat doesn't trip them
# (e.g. "画" alone is too generic — we require "画图" / "画一个X曲线" etc).
_DELIVERABLE_INDICATORS = [
    # Explicit production verbs
    r"生成", r"制作", r"产出", r"交付",
    r"写一份", r"写一个", r"写出", r"做一份", r"做一个",
    r"帮我写", r"帮我做", r"帮我画", r"帮我生成",

    # Output-to-file phrasing
    r"输出.{0,8}(文件|报告|文档|表格|图)",
    r"保存到.{0,8}(文件|excel|word|ppt|csv)",

    # Visualization (require concrete plot context, not bare "画")
    r"画.{0,6}(图|图表|曲线|散点|柱状|折线|饼图|热力)",
    r"绘.{0,6}(图|图表|制)",
    r"画一个", r"画一张", r"画一幅",
    r"matplotlib",

    # Algorithm/code implementation
    r"实现.{0,12}(算法|排序|查找|分配器|结构|模块|框架|系统|功能|接口)",
    r"用\s*c\s*(语言)?\s*(写|实现|编写|开发)",
    r"c\s*(语言|代码|程序|算法)\s*(实现|写|编写|开发)?",
    r"用\s*python\s*(写|实现)",
    r"写.*脚本",
    r"python\s*脚本",

    # Format keywords (any of these, even alone, is a strong signal)
    r"\b(论文|报告|白皮书|说明书)\b",
    r"\b(ppt|excel|word|docx|pptx|xlsx)\b",
    r"\b(幻灯片|演示文稿|演讲稿|汇报)\b",

    # Benchmark / comparison tasks
    r"测试.*(性能|速度|耗时|吞吐)",
    r"对比.*(算法|实现|方案|性能)",
    r"benchmark",
]


def _match_any(text_lower: str, patterns: list[str]) -> str | None:
    """Return the first pattern that matches, or None.

    Automatically fixes \\b to be Chinese-aware: Python regex treats CJK
    characters as \\w, so \\bpaper\\b fails on "word论文" (no boundary between
    'd' and '论').  We replace \\b with a boundary that only considers
    [a-zA-Z0-9_] as word characters — matching the ASCII-centric intent of
    the patterns in this module.
    """
    _B = r"(?:(?<=[a-zA-Z0-9_])(?![a-zA-Z0-9_])|(?<![a-zA-Z0-9_])(?=[a-zA-Z0-9_]))"
    for pat in patterns:
        fixed = pat if "\\b" not in pat else pat.replace("\\b", _B)
        if re.search(fixed, text_lower, re.IGNORECASE):
            return pat
    return None


# Interrogative markers — when present in a SHORT message AND there's no
# explicit delivery verb, we treat it as a Q&A and skip tracking. This avoids
# false positives like "你说的那个 word 是什么意思？" → don't expect a .docx.
_INTERROGATIVE_MARKERS = [
    r"什么意思", r"是什么", r"是啥",
    r"什么是", r"什么叫", r"叫什么",
    r"为什么", r"为啥", r"怎么.{0,3}(用|做|写|意思|理解)",
    r"\?$", r"？$",
]

# Strong-delivery verbs — if present, we trust the deliverable signal even if
# the message is interrogative. "你能帮我写一份 PPT 吗?" is a request, not Q&A.
_STRONG_DELIVERY_VERBS = [
    r"帮我(做|写|画|生成|实现|搞)",
    r"做一(份|个)", r"写一(份|个)", r"画一(个|张|幅)",
    r"生成", r"产出", r"交付", r"输出.{0,8}(文件|报告|文档)",
]


def _is_short_question(text: str) -> bool:
    """Detect a short Q&A-style message about a term.

    Returns True iff: ≤ 30 chars AND has interrogative marker AND has no
    strong-delivery verb.
    """
    if len(text.strip()) > 30:
        return False
    text_lower = text.lower()
    if _match_any(text_lower, _STRONG_DELIVERY_VERBS):
        return False
    return _match_any(text_lower, _INTERROGATIVE_MARKERS) is not None


def should_track(user_message: str) -> bool:
    """Heuristic: is this message likely asking for concrete deliverables?

    Conservative — we'd rather miss a tracking opportunity than nag the user
    on a casual chat. The check is:

      1. Message must be non-empty.
      2. At least one deliverable-indicator must match.
      3. NOT a short interrogative message about a term (avoids false
         positives like "Word 是什么意思?" matching the literal keyword "word").

    No general length filter: short-but-clear requests like "做一份 5 页 PPT
    介绍量子计算" must still be tracked.
    """
    if not user_message or not user_message.strip():
        return False
    text_lower = user_message.lower()
    if not _match_any(text_lower, _DELIVERABLE_INDICATORS):
        return False
    if _is_short_question(user_message):
        return False
    return True


def extract_deliverables(user_message: str) -> list[DeliverableSpec]:
    """Scan a user message and return the expected deliverable kinds.

    Each kind appears at most once. Order follows _PATTERN_TABLE for determinism.
    """
    if not user_message:
        return []
    text_lower = user_message.lower()

    found: list[DeliverableSpec] = []
    for kind, label, exts, patterns in _PATTERN_TABLE:
        match = _match_any(text_lower, patterns)
        if match:
            found.append(DeliverableSpec(
                kind=kind, label=label,
                extensions=exts, matched_pattern=match,
            ))
    return found


def verify_deliverables(
    expected: list[DeliverableSpec],
    files_dir: str,
) -> list[DeliverableSpec]:
    """Return the subset of expected deliverables NOT present in files_dir.

    A deliverable is "satisfied" if files_dir (including subdirectories,
    e.g. project_dir folders) contains at least one file whose extension
    matches any of its accepted extensions.

    Recursive scan ensures deliverables in project subdirectories are found.
    """
    if not expected:
        return []
    if not files_dir or not os.path.isdir(files_dir):
        # No directory yet → nothing has been produced
        return list(expected)

    present_exts: set[str] = set()
    try:
        for dirpath, _dirnames, filenames in os.walk(files_dir):
            for fname in filenames:
                ext = os.path.splitext(fname)[1].lower()
                if ext:
                    present_exts.add(ext)
    except OSError:
        return list(expected)

    missing: list[DeliverableSpec] = []
    for spec in expected:
        if not any(e in present_exts for e in spec.extensions):
            missing.append(spec)
    return missing


def format_missing_reminder(
    missing: list[DeliverableSpec],
    *,
    attempt: int = 1,
    max_attempts: int = 3,
) -> str:
    """Build a system-message reminder for the LLM when deliverables are missing.

    Tone escalates with `attempt`:
      attempt=1 → polite reminder
      attempt=2 → firmer reminder
      attempt>=3 → final warning before giving up
    """
    if not missing:
        return ""

    bullet_lines = "\n  - ".join(spec.label for spec in missing)
    bullets = "  - " + bullet_lines

    # Build tool hints for actionable guidance
    tool_hints = []
    for s in missing:
        if s.kind == "word":
            tool_hints.append("Word: 用 run_python + python-docx 库生成 .docx")
        elif s.kind == "image":
            tool_hints.append("图表/图片: 用 run_python + matplotlib 库生成 .png/.jpg")
        elif s.kind == "ppt":
            tool_hints.append("PPT: 用 run_python + python-pptx 库生成 .pptx")
        elif s.kind == "excel":
            tool_hints.append("Excel: 用 run_python + openpyxl 库生成 .xlsx")
        elif s.kind == "csv":
            tool_hints.append("CSV: 用 run_python + csv 模块生成 .csv")
    hint_text = "\n".join(f"    • {h}" for h in tool_hints) if tool_hints else ""

    if attempt <= 1:
        head = "[完工自检] 用户原始要求中包含以下产物，但当前会话目录下还未生成："
        tail = "请立即继续工作把这些产物补齐。补齐前不要声明任务完成。"
    elif attempt == 2:
        head = "[再次提醒] 上一轮已经提示过，但下列产物仍然缺失："
        tail = (
            "请不要用'已说明'、'其余类似'之类的话语绕过——必须实际生成这些文件。"
            "立即调用 run_python 或 run_c，把它们逐一写入会话目录。"
        )
    else:
        head = "[最终提醒] 你已被提醒多次，但仍有产物未交付："
        tail = (
            "如果是因为时间或上下文不够，请如实告诉用户'X 已完成，Y/Z 还需继续'，"
            "并在下一条消息里继续。如果你不打算补齐，请明确说明原因；否则现在就生成它们。"
        )

    body = f"{head}\n{bullets}"
    if hint_text:
        body += f"\n使用以下工具：\n{hint_text}"
    return f"{body}\n{tail} (attempt {attempt}/{max_attempts})"


def format_final_checklist(missing: list[DeliverableSpec]) -> str:
    """Build the final checklist force message — used after all regular reminders
    have been exhausted and deliverables are still missing.

    This is the LAST chance before the bot exits. It lists every missing item
    with exact tool instructions and demands completion now, allowing the LLM
    to split large output across multiple files.
    """
    if not missing:
        return ""

    bullet_lines = "\n  - ".join(s.label for s in missing)

    tool_hints = []
    for s in missing:
        if s.kind == "word":
            tool_hints.append(f"{s.label}: 用 run_python + python-docx 库生成 .docx 文件")
        elif s.kind == "image":
            tool_hints.append(f"{s.label}: 用 run_python + matplotlib 库生成 .png/.jpg 文件（可多张图）")
        elif s.kind == "ppt":
            tool_hints.append(f"{s.label}: 用 run_python + python-pptx 库生成 .pptx 文件")
        elif s.kind == "excel":
            tool_hints.append(f"{s.label}: 用 run_python + openpyxl 库生成 .xlsx 文件")
        elif s.kind == "csv":
            tool_hints.append(f"{s.label}: 用 run_python + csv 模块生成 .csv 文件")
        elif s.kind in ("code_c", "code_py"):
            tool_hints.append(f"{s.label}: 用 run_python 将代码写入对应的源代码文件")
    hint_text = "\n".join(f"  [{i+1}] {h}" for i, h in enumerate(tool_hints))

    return (
        f"[最终清单核对] 以下产物必须生成，缺一不可：\n"
        f"  - {bullet_lines}\n\n"
        f"你需要逐一调用工具生成上述所有文件。可以分多次 run_python 调用，\n"
        f"每次生成一个产物；大产物可以拆分为多个文件分别发送。\n\n"
        f"执行清单：\n{hint_text}\n\n"
        f"现在立即开始，按编号顺序逐一生成。全部完成后再做最终总结。"
    )


def format_task_checklist(expected: list[DeliverableSpec]) -> str:
    """Build a proactive task checklist to inject at the START of a turn.

    Unlike format_missing_reminder (reactive, fires when things are missing),
    this sets clear expectations upfront so the LLM doesn't forget the full
    scope of a complex multi-step request (e.g. "implement 5 algorithms AND
    write an academic paper in Word").

    Returns empty string if there are no actionable deliverables.
    """
    if not expected:
        return ""

    lines: list[str] = []
    for i, spec in enumerate(expected, 1):
        hint = ""
        if spec.kind == "word":
            hint = "→ 用 run_python + python-docx 生成 .docx 文件"
        elif spec.kind == "image":
            hint = "→ 用 run_python + matplotlib 生成 .png 图表"
        elif spec.kind == "ppt":
            hint = "→ 用 run_python + python-pptx 生成 .pptx 文件"
        elif spec.kind == "excel":
            hint = "→ 用 run_python + openpyxl 生成 .xlsx 文件"
        elif spec.kind == "csv":
            hint = "→ 用 run_python + csv 模块生成 .csv 文件"
        elif spec.kind == "code_c":
            hint = "→ 用 run_python 写 C 代码文件，run_c 编译运行"
        elif spec.kind == "code_py":
            hint = "→ 用 run_python 执行 Python 代码"
        lines.append(f"  [{i}] {spec.label} {hint}")

    numbered = "\n".join(lines)
    return (
        f"[任务清单] 用户本次请求包含 {len(expected)} 项需交付的产物，请逐一完成：\n"
        f"{numbered}\n\n"
        f"⚠️ 重要：全部 {len(expected)} 项都必须实际生成文件，缺一不可。\n"
        f"不要在中途声明任务完成——等所有产物都交付后再做最终总结。"
    )


# ---- Optional convenience wrapper for bot.py -------------------------------

@dataclass
class TrackerState:
    """Per-session state. bot.py creates one of these per session."""
    expected: list[DeliverableSpec]
    attempts: int = 0
    max_attempts: int = 3
    _final_forced: bool = False  # one-time final checklist force after attempts exhausted

    def reset(self):
        self.expected = []
        self.attempts = 0
        self._final_forced = False


def begin_turn(user_message: str) -> TrackerState:
    """Build a TrackerState from the new user message.

    Returns an empty state (with empty `expected`) if the message doesn't look
    like a deliverable request — bot.py can use this as a no-op signal.
    """
    if not should_track(user_message):
        return TrackerState(expected=[])
    return TrackerState(expected=extract_deliverables(user_message))


def needs_followup(state: TrackerState, files_dir: str) -> tuple[bool, str]:
    """Decide whether to inject a follow-up reminder and what it should say.

    Returns (should_inject, reminder_text).
    Caller is responsible for re-prompting the LLM when should_inject is True.
    """
    if not state.expected:
        return False, ""
    if state.attempts >= state.max_attempts:
        return False, ""
    missing = verify_deliverables(state.expected, files_dir)
    if not missing:
        return False, ""
    state.attempts += 1
    reminder = format_missing_reminder(
        missing, attempt=state.attempts, max_attempts=state.max_attempts,
    )
    return True, reminder
