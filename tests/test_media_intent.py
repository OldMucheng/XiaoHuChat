import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from media_intent import (
    ACTION_CALL_VISION_DIRECT,
    ACTION_ROUTE_TO_BOT,
    ACTION_SET_PENDING_FILE,
    INTENT_IMAGE_GENERATION,
    INTENT_IMAGE_TO_DOC,
    INTENT_PROGRAMMATIC_PLOT,
    INTENT_SIMPLE_IMAGE_QA,
    INTENT_WAIT_FOR_ATTACHMENT,
    MediaIntentInput,
    classify_media_intent,
)


def decide(text, has_image=False, has_file=False):
    return classify_media_intent(MediaIntentInput(text, has_image=has_image, has_file=has_file))


def test_simple_image_qa_direct_vision():
    decision = decide("帮我看看这张图里有什么", has_image=True)

    assert decision.intent == INTENT_SIMPLE_IMAGE_QA
    assert decision.action == ACTION_CALL_VISION_DIRECT


def test_image_question_word_routes_to_bot():
    decision = decide("把这张图里的题目和答案整理成 word 发我", has_image=True)

    assert decision.intent == INTENT_IMAGE_TO_DOC
    assert decision.action == ACTION_ROUTE_TO_BOT


def test_reference_image_generation_routes_to_bot():
    decision = decide("参考这张图生成二次元头像", has_image=True)

    assert decision.intent == INTENT_IMAGE_GENERATION
    assert decision.action == ACTION_ROUTE_TO_BOT


def test_programmatic_plot_is_not_image_generation():
    decision = decide("画一下 sin(x) 的函数图像")

    assert decision.intent == INTENT_PROGRAMMATIC_PLOT
    assert decision.intent != INTENT_IMAGE_GENERATION


def test_wait_for_attachment_sets_pending_file():
    decision = decide("等下我发实验要求，帮我写报告")

    assert decision.intent == INTENT_WAIT_FOR_ATTACHMENT
    assert decision.action == ACTION_SET_PENDING_FILE


def test_reference_image_report_prefers_document_not_generation():
    decision = decide("参考这张图整理成实验报告", has_image=True)

    assert decision.intent == INTENT_IMAGE_TO_DOC
    assert decision.action == ACTION_ROUTE_TO_BOT


def test_ocr_docx_prefers_document_not_direct_vision():
    decision = decide("识别图片文字并输出为 docx", has_image=True)

    assert decision.intent == INTENT_IMAGE_TO_DOC
    assert decision.action == ACTION_ROUTE_TO_BOT
