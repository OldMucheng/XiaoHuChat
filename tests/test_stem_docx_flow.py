import os
import sys
from pathlib import Path

from docx import Document

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bot import ChatBot
from qq_service import wants_image_document_task
from server import _convert_docx_formula_paragraphs


def test_image_question_word_task_triggers_stem_guidelines():
    text = "帮我提取图片内容并对题目进行解答，把题目和答案整合到一个word发我"

    assert ChatBot._is_stem_docx_task(ChatBot, text) is True


def test_code_word_task_does_not_trigger_stem_guidelines():
    text = "生成 C 语言代码并写文档"

    assert ChatBot._is_stem_docx_task(ChatBot, text) is False


def test_wants_image_document_task_matches_real_request():
    text = "帮我提取图片内容并对题目进行解答，把题目和答案整合到一个word发我"

    assert wants_image_document_task(text) is True


def test_docx_formula_conversion_handles_plain_answer_formulas(tmp_path):
    path = tmp_path / "plain_formula.docx"
    doc = Document()
    doc.add_paragraph("【答案】3/2")
    doc.add_paragraph("【结论】−3/4")
    doc.add_paragraph("【解析】设 y₁, y₂ 是非齐次特解，则 y₁−y₂ 是齐次解。")
    doc.add_paragraph("按第1行展开计算，最终得 −(ad−bc)²。故选B。")
    doc.save(path)

    status = _convert_docx_formula_paragraphs(str(path))
    converted = Document(path)
    math_count = sum(bool(p._p.xpath(".//m:oMath")) for p in converted.paragraphs)

    assert status["changed"] is True
    assert status["ok"] is True
    assert math_count >= 4


def test_docx_formula_conversion_reports_status(tmp_path):
    path = tmp_path / "formula.docx"
    doc = Document()
    doc.add_paragraph(r"\\(x^{2}\\)")
    doc.add_paragraph(r"\\[\\int_{0}^{1} x\\,\\mathrm{d}x\\]")
    doc.save(path)

    status = _convert_docx_formula_paragraphs(str(path))

    assert status["changed"] is True
    assert status["ok"] is True
    assert status["remaining"] == 0
