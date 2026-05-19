"""Keyword-based memory store for conversation context retrieval.

Each message is indexed by extracted keywords (Chinese bigrams + English words).
Retrieval uses simple intersection scoring — no external dependencies.
Includes synonym expansion so "画图" matches memories about "绘制图表".
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import time


# ---- Synonym map: related terms share a canonical form for better recall ----
# Each group maps to the first term (canonical). During tokenization, every
# variant also produces the canonical form so queries and memories align.
_SYNONYM_GROUPS = [
    # Math
    {"计算", "求解", "算出", "运算", "算", "calculate", "compute", "solve"},
    {"积分", "求积", "不定积分", "定积分", "integral", "integration"},
    {"微分", "求导", "导数", "derivative", "differentiate"},
    {"方程", "等式", "equation", "方程组"},
    {"矩阵", "行列式", "matrix", "determinant", "特征值", "特征向量"},
    {"级数", "数列", "收敛", "series", "sequence"},
    {"极限", "limit", "趋近", "趋向"},
    # Programming
    {"代码", "编程", "程序", "code", "program", "写代码", "实现"},
    {"算法", "algorithm", "数据结构", "复杂度"},
    {"python", "py", "python3"},
    {"c语言", "c++", "cpp", "c", "c语言"},
    {"matlab", "octave"},
    {"verilog", "vhdl", "hdl", "fpga"},
    # Drawing
    {"画图", "绘图", "绘制", "作图", "画", "plot", "draw", "figure", "chart", "graph"},
    {"图表", "图像", "图", "曲线", "散点图", "柱状图", "饼图", "热力图"},
    {"可视化", "visualization", "visualize", "展示"},
    # Files
    {"文件", "文档", "file", "document", "档案"},
    {"读取", "查看", "阅读", "read", "open", "load"},
    {"修改", "编辑", "改", "edit", "modify", "update", "change"},
    {"生成", "创建", "制作", "写", "generate", "create", "make", "build"},
    # Electronics / signals
    {"电路", "电子", "circuit", "electronic", "pcb"},
    {"信号", "波形", "signal", "waveform", "频域", "时域"},
    {"滤波", "滤波器", "filter", "去噪"},
    {"傅里叶", "fourier", "fft", "频谱", "变换"},
    # Stats / probability
    {"概率", "统计", "probability", "statistics", "stats", "随机"},
    {"模拟", "仿真", "simulate", "simulation", "monte", "carlo", "蒙特卡洛"},
    {"回归", "分类", "聚类", "regression", "classification", "clustering"},
    # General
    {"分析", "analysis", "analyze", "检查"},
    {"优化", "optimize", "improve", "改进"},
    {"解释", "说明", "explain", "describe", "描述"},
]

# Build canonical mapping: every term → its group's canonical form
_SYNONYM_MAP: dict[str, str] = {}
for _group in _SYNONYM_GROUPS:
    _sorted = sorted(_group)  # deterministic: first alphabetically
    _canonical = _sorted[0]
    for _term in _sorted:
        _SYNONYM_MAP[_term] = _canonical


def _expand_synonyms(tokens: list[str]) -> list[str]:
    """Add canonical synonyms for each token to improve cross-message matching."""
    extra = set()
    for t in tokens:
        canonical = _SYNONYM_MAP.get(t)
        if canonical and canonical != t:
            extra.add(canonical)
    if extra:
        return list(set(tokens) | extra)
    return tokens


# Chinese particles, common function words — filtered out during keyword extraction
_CN_STOP = frozenset({
    "的", "了", "是", "我", "你", "他", "她", "它", "们", "这", "那",
    "不", "也", "就", "都", "在", "和", "很", "吗", "呢", "吧", "啊",
    "哦", "嗯", "哈", "呀", "呵", "嘛", "啦", "哟", "嘿", "哇", "哼",
    "什么", "怎么", "为什么", "因为", "所以", "如果", "虽然", "但是",
    "可以", "应该", "可能", "觉得", "知道", "想", "说", "看", "做",
    "个", "会", "要", "能", "有", "没", "这个", "那个", "哪个",
    "一下", "一点", "一些", "还是", "只是", "就是", "不是",
    "好", "对", "行", "嗯嗯", "好的", "好吧",
    "今天", "明天", "昨天", "现在", "然后", "已经", "正在",
    "真的", "其实", "当然", "特别", "比较", "非常",
    "过", "着", "把", "被", "让", "给", "跟", "从", "到",
    "吗", "呢", "吧", "啊", "哈", "啦", "哟", "嘛", "嘿",
})

_EN_STOP = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "been",
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "her",
    "my", "your", "his", "its", "our", "their",
    "this", "that", "these", "those",
    "do", "does", "did", "have", "has", "had",
    "not", "no", "yes", "so", "if", "but", "and", "or",
    "in", "on", "at", "to", "for", "of", "with", "from", "by",
    "can", "will", "would", "could", "should", "may",
    "just", "very", "really", "also", "still", "only",
    "what", "when", "where", "which", "who", "how", "why",
    "too", "all", "some", "any", "much", "many",
})

_MEMORY_QUERY_RE = re.compile(r"记得|还记得|之前|上次|刚才|我叫什|叫什么|我的|我喜欢|喜欢什么|生日")
_FACT_VALUE_RE = r"([^，。！？!?,；;\n]{1,40})"
_FACT_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(rf"(?:以后)?(?:叫我|喊我){_FACT_VALUE_RE}"), "你希望我叫你{value}"),
    (re.compile(rf"我叫{_FACT_VALUE_RE}"), "你叫{value}"),
    (re.compile(rf"我是{_FACT_VALUE_RE}"), "你是{value}"),
    (re.compile(rf"我的(?:生日|出生日期)(?:是|在)?{_FACT_VALUE_RE}"), "你的生日是{value}"),
    (re.compile(rf"我(?:的)?(?:家|住址)?住在{_FACT_VALUE_RE}"), "你住在{value}"),
    (re.compile(rf"我来自{_FACT_VALUE_RE}"), "你来自{value}"),
    (re.compile(rf"我的专业是{_FACT_VALUE_RE}"), "你的专业是{value}"),
    (re.compile(rf"我的学校是{_FACT_VALUE_RE}"), "你的学校是{value}"),
    (re.compile(rf"我(?:喜欢|爱吃|爱){_FACT_VALUE_RE}"), "你喜欢{value}"),
    (re.compile(rf"我不喜欢{_FACT_VALUE_RE}"), "你不喜欢{value}"),
]


def _tokenize(text: str) -> list[str]:
    """Extract meaningful tokens from mixed Chinese/English text."""
    tokens = []

    # Extract English words (2+ letters)
    eng_words = re.findall(r"[a-zA-Z]{2,}", text)
    for w in eng_words:
        wl = w.lower()
        if wl not in _EN_STOP:
            tokens.append(wl)

    # Extract Chinese character bigrams
    cn_chars = re.findall(r"[一-鿿]", text)
    for i in range(len(cn_chars) - 1):
        bigram = cn_chars[i] + cn_chars[i + 1]
        if bigram not in _CN_STOP:
            tokens.append(bigram)

    # Extract longer Chinese words (3-4 grams) when continuous
    cn_runs: list[str] = []
    current_run: list[str] = []
    for ch in text:
        if "一" <= ch <= "鿿":
            current_run.append(ch)
        else:
            if current_run:
                cn_runs.append("".join(current_run))
                current_run = []
    if current_run:
        cn_runs.append("".join(current_run))

    for run in cn_runs:
        if len(run) >= 4:  # treat 4+ char runs as a keyword
            tokens.append(run)
            # Also add 3-grams within the run
            for i in range(len(run) - 2):
                trigram = run[i:i + 3]
                if trigram not in _CN_STOP:
                    tokens.append(trigram)

    tokens = list(set(tokens))  # deduplicate
    tokens = _expand_synonyms(tokens)
    return tokens


def _clean_fact_value(value: str) -> str:
    value = re.sub(r"^(是|在|叫|为)", "", value.strip())
    value = re.sub(r"(哦|呀|啦|啊|呢|吧)$", "", value).strip()
    return value


def _extract_facts(text: str) -> list[str]:
    facts: list[str] = []
    seen = set()
    for pattern, template in _FACT_PATTERNS:
        for match in pattern.finditer(text):
            value = _clean_fact_value(match.group(1))
            if not value:
                continue
            fact = template.format(value=value)
            if fact not in seen:
                seen.add(fact)
                facts.append(fact)
    return facts


def _fact_query_score(query: str, content: str) -> float:
    if ("叫" in query or "名字" in query) and "叫" in content:
        return 1.0
    if "生日" in query and "生日" in content:
        return 1.0
    if "喜欢" in query and "喜欢" in content:
        return 1.0
    if "住" in query and "住" in content:
        return 1.0
    if "来自" in query and "来自" in content:
        return 1.0
    if "专业" in query and "专业" in content:
        return 1.0
    if "学校" in query and "学校" in content:
        return 1.0
    return 0.0


class MemoryStore:
    """Keyword-indexed conversation memory with time-decayed scoring."""

    def __init__(self, max_entries: int = 300, path: str = "", namespace: str = "default"):
        self.entries: list[dict] = []
        self.max_entries = max_entries
        self.path = path
        self.namespace = namespace
        if self.path:
            self._init_db()
            self._load_from_db()

    def _connect(self):
        return sqlite3.connect(self.path, timeout=2.0)

    def _init_db(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    namespace TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    keywords TEXT NOT NULL,
                    kind TEXT NOT NULL DEFAULT 'message',
                    ts REAL NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_namespace_ts "
                "ON memories(namespace, ts)"
            )

    def _load_from_db(self):
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT role, content, keywords, kind, ts FROM memories
                WHERE namespace = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (self.namespace, self.max_entries),
            ).fetchall()
        self.entries = []
        for role, content, keywords_json, kind, ts in reversed(rows):
            try:
                keywords = json.loads(keywords_json)
            except json.JSONDecodeError:
                keywords = _tokenize(content)
            self.entries.append({
                "role": role,
                "content": content,
                "keywords": keywords,
                "kind": kind,
                "ts": ts,
            })

    def _persist(self, entry: dict):
        if not self.path:
            return
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO memories(namespace, role, content, keywords, kind, ts)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    self.namespace,
                    entry["role"],
                    entry["content"],
                    json.dumps(entry["keywords"], ensure_ascii=False),
                    entry.get("kind", "message"),
                    entry["ts"],
                ),
            )
            conn.execute(
                """
                DELETE FROM memories
                WHERE namespace = ? AND id NOT IN (
                    SELECT id FROM memories
                    WHERE namespace = ?
                    ORDER BY id DESC
                    LIMIT ?
                )
                """,
                (self.namespace, self.namespace, self.max_entries),
            )

    def _append_entry(self, role: str, content: str, kind: str = "message"):
        keywords = _tokenize(content)
        if not keywords:
            return
        entry = {
            "role": role,
            "content": content[:800],
            "keywords": keywords,
            "kind": kind,
            "ts": time.time(),
        }
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries = self.entries[-self.max_entries:]
        self._persist(entry)

    def add(self, role: str, content: str):
        """Index a message. Skips very short/trivial content."""
        if not content or len(content.strip()) < 4:
            return
        self._append_entry(role, content, "message")
        if role == "user":
            for fact in _extract_facts(content):
                self._append_entry("user", fact, "fact")

    def search(self, query: str, top_k: int = 8, exclude_last: int = 6) -> list[dict]:
        """Find entries relevant to the query.

        Args:
            query: The user's current message.
            top_k: Maximum number of entries to return.
            exclude_last: Skip the most recent N entries (those are always
                included separately as recent context).
        """
        query_kw = _tokenize(query)
        if not query_kw and not query.strip():
            return []

        is_memory_query = bool(_MEMORY_QUERY_RE.search(query))
        end = len(self.entries) if is_memory_query else len(self.entries) - exclude_last
        search_pool = self.entries[:end] if end > 0 else []
        if not search_pool:
            return []

        query_set = set(query_kw)
        scored: list[tuple[float, int, dict]] = []

        # Also boost entries that have keyword overlap with recent entries
        # (topic continuity signal)
        recent_kw: set[str] = set()
        recent_slice = self.entries[-exclude_last:] if len(self.entries) >= exclude_last else self.entries
        for e in recent_slice:
            recent_kw.update(e.get("keywords", []))

        for idx, entry in enumerate(search_pool):
            entry_set = set(entry.get("keywords", []))
            if not entry_set:
                continue
            intersect = len(query_set & entry_set)
            direct_fact_score = _fact_query_score(query, entry.get("content", "")) if entry.get("kind") == "fact" else 0.0
            if intersect == 0 and direct_fact_score == 0:
                continue
            # Bug-fix: use Jaccard (intersect / union) instead of intersect / min(|q|,|e|).
            # The min-denominator formula scores very short entries unrealistically high
            # (a 4-char bigram entry that shares one token with the query gets score=1.0).
            # Jaccard is symmetric and treats short+long entries fairly.
            union = len(query_set | entry_set) or 1
            base_score = intersect / union

            # Boost if entry shares keywords with recent conversation
            recent_overlap = len(entry_set & recent_kw)
            topic_boost = min(recent_overlap * 0.1, 0.3)

            # Time decay: older entries score slightly lower
            age_hours = (time.time() - entry.get("ts", time.time())) / 3600
            time_factor = max(0.6, 1.0 - age_hours * 0.05)

            fact_boost = 0.35 if entry.get("kind") == "fact" and is_memory_query else 0.0
            if entry.get("kind") == "fact" and is_memory_query:
                fact_boost += direct_fact_score
            threshold = 0.12 if entry.get("kind") == "fact" and is_memory_query else 0.3
            final_score = (base_score + topic_boost + fact_boost) * time_factor
            if final_score >= threshold:  # minimum relevance threshold
                scored.append((final_score, idx, entry))

        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [entry for _, _, entry in scored[:top_k]]

    def clear(self):
        """Remove all entries."""
        self.entries = []
        if self.path:
            with self._connect() as conn:
                conn.execute("DELETE FROM memories WHERE namespace = ?", (self.namespace,))

    def stats(self) -> dict:
        return {"total_entries": len(self.entries)}
