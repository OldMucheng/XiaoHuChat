from __future__ import annotations

import os

_TEXT_EXTENSIONS = {
    ".txt", ".md", ".csv", ".json", ".py", ".c", ".h", ".cpp", ".hpp",
    ".html", ".htm", ".xml", ".yaml", ".yml", ".log",
}
_DOCUMENT_EXTENSIONS = {".docx", ".xlsx", ".xls", ".pdf"}


def is_extractable_document(path: str) -> bool:
    return os.path.splitext(str(path or ""))[1].lower() in (_TEXT_EXTENSIONS | _DOCUMENT_EXTENSIONS)


def extract_text(path: str, max_chars: int = 20000) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext in _TEXT_EXTENSIONS:
        return _read_text(path, max_chars)
    if ext == ".docx":
        return _extract_docx(path, max_chars)
    if ext in {".xlsx", ".xls"}:
        return _extract_xlsx(path, max_chars)
    if ext == ".pdf":
        return _extract_pdf(path, max_chars)
    raise ValueError(f"不支持提取此文件类型：{ext or '无扩展名'}")


def extract_to_text_file(path: str, output_dir: str | None = None, max_chars: int = 200000) -> str:
    text = extract_text(path, max_chars=max_chars)
    base = os.path.basename(path)
    stem = os.path.splitext(base)[0] or "extracted"
    output_dir = output_dir or os.path.dirname(os.path.abspath(path))
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"{stem}_extracted.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)
    return out_path


def _limit(text: str, max_chars: int) -> str:
    if max_chars > 0 and len(text) > max_chars:
        return text[:max_chars] + f"\n\n[已截断，原始提取文本超过 {max_chars} 字符]"
    return text


def _read_text(path: str, max_chars: int) -> str:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return _limit(f.read(), max_chars)


def _extract_docx(path: str, max_chars: int) -> str:
    try:
        from docx import Document
    except ImportError as exc:
        raise RuntimeError("缺少 python-docx，无法读取 .docx 文件") from exc

    doc = Document(path)
    parts: list[str] = []
    for p in doc.paragraphs:
        text = p.text.strip()
        if text:
            parts.append(text)
    for ti, table in enumerate(doc.tables, 1):
        parts.append(f"\n[表格 {ti}]")
        for row in table.rows:
            parts.append("\t".join(cell.text.strip() for cell in row.cells))
    return _limit("\n".join(parts), max_chars)


def _extract_xlsx(path: str, max_chars: int) -> str:
    try:
        import openpyxl
    except ImportError as exc:
        raise RuntimeError("缺少 openpyxl，无法读取 Excel 文件") from exc

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    parts: list[str] = []
    for ws in wb.worksheets:
        parts.append(f"\n[工作表] {ws.title}")
        for row in ws.iter_rows(values_only=True):
            values = ["" if v is None else str(v) for v in row]
            if any(v.strip() for v in values):
                parts.append(",".join(_csv_escape(v) for v in values))
            if max_chars > 0 and sum(len(p) + 1 for p in parts) > max_chars:
                return _limit("\n".join(parts), max_chars)
    return _limit("\n".join(parts), max_chars)


def _extract_pdf(path: str, max_chars: int) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("缺少 pypdf，无法读取 PDF 文件") from exc

    reader = PdfReader(path)
    parts: list[str] = []
    for i, page in enumerate(reader.pages, 1):
        parts.append(f"\n[第 {i} 页]")
        parts.append(page.extract_text() or "")
        if max_chars > 0 and sum(len(p) + 1 for p in parts) > max_chars:
            break
    return _limit("\n".join(parts), max_chars)


def _csv_escape(value: str) -> str:
    if any(ch in value for ch in [",", '"', "\n", "\r"]):
        return json.dumps(value, ensure_ascii=False)
    return value
