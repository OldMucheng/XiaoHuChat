"""Multi-threaded file reading: chunks summarized concurrently, then reduced.

Why this exists:
  Sequential `f.read(4096)` chunks pumped through a single LLM call serialise
  on round-trip latency.  For a 700 KB file that's 175 chunks × ~2 s/call ≈
  6 minutes wall-clock.  Map-reduce with a thread pool of 4 brings that
  down to ~90 s on the same backend.

Threading model:
  - Map stage: ThreadPoolExecutor sends N chunks in parallel, each gets its
    own LLM call returning a per-chunk summary (≤ PER_CHUNK_OUT_LIMIT chars).
  - Reduce stage: a single LLM call merges all chunk summaries into the
    final answer.

Cost note:
  This makes (chunks + 1) LLM calls.  For a long file this can be expensive.
  MAX_CHUNKS hard-caps the spend.  If a file would produce more chunks, we
  truncate and tell the user.

Backends:
  Both anthropic.Anthropic and openai.OpenAI clients are thread-safe, so a
  shared LLMBackend instance can serve concurrent threads without locking.
"""

from __future__ import annotations

import os
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from llm_backend import LLMBackend, Message

DEFAULT_CHUNK_SIZE = 16384      # ~16 KB per chunk
MIN_CHUNK_SIZE = 2048
MAX_CHUNK_SIZE = 65536
DEFAULT_WORKERS = 4
MIN_WORKERS = 1
MAX_WORKERS = 8

PER_CHUNK_OUT_LIMIT = 1500      # chars in chunk-level summary
MAX_CHUNK_INPUT = 12000         # chars sent to LLM per chunk (DeepSeek-friendly)
MAX_CHUNKS = 60                 # safety cap

REDUCE_INPUT_LIMIT = 30000      # max chars fed to reduce stage


def read_file_chunks(
    filepath: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    align_lines: bool = True,
    max_chunks: int = MAX_CHUNKS,
) -> tuple[list[str], bool]:
    """Read a file into N chunks, aligned to line boundaries by default.

    Returns:
        (chunks, was_truncated)
    """
    chunks: list[str] = []
    truncated = False

    file_size = os.path.getsize(filepath)
    if file_size == 0:
        return chunks, False

    with open(filepath, "rb") as f:
        offset = 0
        while offset < file_size:
            if len(chunks) >= max_chunks:
                truncated = True
                break

            target_end = min(offset + chunk_size, file_size)

            # Align forward to the next newline so we don't split mid-line.
            # Skipped on the final chunk and when not asked for alignment.
            if align_lines and target_end < file_size:
                f.seek(target_end)
                f.readline()
                target_end = f.tell()

            f.seek(offset)
            data = f.read(target_end - offset)
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                text = data.decode("utf-8", errors="replace")

            chunks.append(text)
            offset = target_end

    return chunks, truncated


def _summarize_chunk(
    backend: LLMBackend,
    idx: int,
    total: int,
    text: str,
    task: str,
) -> tuple[int, str, str | None]:
    """Send one chunk to the LLM. Returns (idx, summary, error_or_None)."""
    text_in = text[:MAX_CHUNK_INPUT]
    if len(text) > MAX_CHUNK_INPUT:
        text_in += f"\n\n[...本块剩余 {len(text) - MAX_CHUNK_INPUT} 字符已截断...]"

    prompt = (
        f"你是文本分析助手。下面是一个长文件的第 {idx + 1}/{total} 块。\n\n"
        f"【任务】 {task}\n\n"
        f"【片段内容】\n{text_in}\n\n"
        f"【输出要求】\n"
        f"- 用中文，控制在 {PER_CHUNK_OUT_LIMIT} 字以内\n"
        f"- 只提取和任务相关的关键信息（要点/数据/关键代码/关键结论）\n"
        f"- 如该片段与任务无关，回答\"无相关内容\"\n"
        f"- 不复述任务说明，不加任何角色扮演动作描写"
    )
    try:
        result = backend.chat([Message(role="user", content=prompt)], stream=False)
        text_out = result if isinstance(result, str) else "".join(result)
        return idx, text_out.strip()[: PER_CHUNK_OUT_LIMIT * 2], None
    except Exception as e:
        return idx, f"[块 {idx + 1} 分析失败]", f"{type(e).__name__}: {e}"


def parallel_read_and_summarize(
    filepath: str,
    task: str,
    backend: LLMBackend,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    max_workers: int = DEFAULT_WORKERS,
) -> dict:
    """Map-reduce file analysis with concurrent LLM calls.

    Returns:
        {
          "filepath": str, "file_size": int, "chunk_count": int,
          "max_workers": int, "elapsed_ms": int, "truncated": bool,
          "summary": str, "chunk_summaries": list[str],
          "errors": list[str], "error": str | None,
        }
    """
    if not filepath or not os.path.isfile(filepath):
        return {
            "error": f"文件不存在: {filepath}",
            "filepath": filepath, "file_size": 0,
            "chunk_count": 0, "max_workers": 0,
            "elapsed_ms": 0, "truncated": False,
            "summary": "", "chunk_summaries": [], "errors": [],
        }

    # Clamp inputs
    chunk_size = max(MIN_CHUNK_SIZE, min(int(chunk_size), MAX_CHUNK_SIZE))
    max_workers = max(MIN_WORKERS, min(int(max_workers), MAX_WORKERS))

    file_size = os.path.getsize(filepath)
    t0 = time.time()

    try:
        chunks, truncated = read_file_chunks(filepath, chunk_size=chunk_size)
    except Exception as e:
        return {
            "error": f"读取文件失败: {type(e).__name__}: {e}",
            "filepath": filepath, "file_size": file_size,
            "chunk_count": 0, "max_workers": 0,
            "elapsed_ms": int((time.time() - t0) * 1000),
            "truncated": False,
            "summary": "", "chunk_summaries": [], "errors": [],
        }

    if not chunks:
        return {
            "error": "文件为空",
            "filepath": filepath, "file_size": file_size,
            "chunk_count": 0, "max_workers": 0,
            "elapsed_ms": int((time.time() - t0) * 1000),
            "truncated": False,
            "summary": "", "chunk_summaries": [], "errors": [],
        }

    # Cap workers at the number of chunks — no point spinning idle threads
    actual_workers = min(max_workers, len(chunks))

    # ---- Map stage ----
    results: list[str | None] = [None] * len(chunks)
    errors: list[str] = []
    err_lock = threading.Lock()

    with ThreadPoolExecutor(
        max_workers=actual_workers, thread_name_prefix="pread"
    ) as pool:
        futures = [
            pool.submit(_summarize_chunk, backend, i, len(chunks), text, task)
            for i, text in enumerate(chunks)
        ]
        for fut in as_completed(futures):
            try:
                idx, summary, err = fut.result()
                results[idx] = summary
                if err:
                    with err_lock:
                        errors.append(f"块{idx + 1}: {err}")
            except Exception as e:
                with err_lock:
                    errors.append(f"future error: {type(e).__name__}: {e}")

    chunk_summaries = [s if s is not None else "[未完成]" for s in results]

    # ---- Reduce stage ----
    combined_parts: list[str] = []
    used_chars = 0
    for i, s in enumerate(chunk_summaries):
        block = f"### 第 {i + 1} 块\n{s}\n\n"
        if used_chars + len(block) > REDUCE_INPUT_LIMIT:
            combined_parts.append(
                f"[...省略后续 {len(chunk_summaries) - i} 块的分析...]"
            )
            break
        combined_parts.append(block)
        used_chars += len(block)
    combined = "".join(combined_parts)

    reduce_prompt = (
        f"以下是一个长文件的分块分析结果。请综合所有片段，针对任务给出最终回答：\n\n"
        f"【任务】 {task}\n\n"
        f"【各片段分析】\n{combined}\n\n"
        f"【输出要求】\n"
        f"- 用中文，整合所有片段，去除重复\n"
        f"- 突出关键发现与重点\n"
        f"- 如果是代码文件，标注关键函数 / 模块 / 入口\n"
        f"- 如果是数据文件，给出主要统计或趋势\n"
        f"- 如果是日志，提炼异常或关键事件"
    )

    try:
        final = backend.chat(
            [Message(role="user", content=reduce_prompt)], stream=False,
        )
        final_text = final if isinstance(final, str) else "".join(final)
        final_text = final_text.strip()
    except Exception as e:
        errors.append(f"reduce: {type(e).__name__}: {e}")
        final_text = (
            f"[最终汇总失败 — {e}]\n\n"
            f"以下是各分块的独立分析：\n\n{combined}"
        )

    return {
        "error": None,
        "filepath": filepath,
        "file_size": file_size,
        "chunk_count": len(chunks),
        "max_workers": actual_workers,
        "elapsed_ms": int((time.time() - t0) * 1000),
        "truncated": truncated,
        "summary": final_text,
        "chunk_summaries": chunk_summaries,
        "errors": errors,
    }


def format_parallel_read_result(result: dict) -> str:
    """Format the result for LLM consumption."""
    if result.get("error"):
        return f"[文件分析失败] {result['error']}"

    header = (
        f"[并行阅读完成] {result['filepath']} "
        f"({result['file_size']:,} 字节)，"
        f"分 {result['chunk_count']} 块，"
        f"{result['max_workers']} 线程并发，"
        f"耗时 {result['elapsed_ms']} ms"
    )
    parts = [header]
    if result.get("truncated"):
        parts.append(f"⚠️ 文件超过 {MAX_CHUNKS} 块限制，已截断（仅分析前部分）")
    if result.get("errors"):
        first_three = "; ".join(result["errors"][:3])
        more = (
            f"（还有 {len(result['errors']) - 3} 个错误省略）"
            if len(result["errors"]) > 3 else ""
        )
        parts.append(f"[部分失败] {first_three}{more}")
    parts.append(f"\n=== 综合分析结果 ===\n{result['summary']}")
    return "\n".join(parts)
