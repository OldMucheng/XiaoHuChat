from __future__ import annotations

import os
import re
from dataclasses import dataclass


INTENT_IMAGE_TO_DOC = "image_to_doc"
INTENT_IMAGE_QUESTION_ANSWER = "image_question_answer"
INTENT_SIMPLE_IMAGE_QA = "simple_image_qa"
INTENT_IMAGE_GENERATION = "image_generation"
INTENT_PROGRAMMATIC_PLOT = "programmatic_plot"
INTENT_FILE_READ = "file_read"
INTENT_WAIT_FOR_ATTACHMENT = "wait_for_attachment"
INTENT_NORMAL = "normal"
INTENT_CLARIFY = "clarify"

ACTION_ROUTE_TO_BOT = "route_to_bot"
ACTION_CALL_VISION_DIRECT = "call_vision_direct"
ACTION_SET_PENDING_FILE = "set_pending_file"
ACTION_SET_PENDING_IMAGE_DOC = "set_pending_image_doc"
ACTION_SET_PENDING_IMAGE_QUESTION = "set_pending_image_question"
ACTION_ASK_CLARIFY = "ask_clarify"
ACTION_NORMAL = "normal"


@dataclass(frozen=True)
class MediaIntentInput:
    text: str
    has_image: bool
    has_file: bool
    file_name: str = ""
    has_recent_image: bool = False
    has_pending_file_task: bool = False
    pending_task_text: str = ""


@dataclass(frozen=True)
class MediaIntentDecision:
    intent: str
    action: str
    confidence: float
    reason: str
    clarify_options: tuple[str, ...] = ()


_IMAGE_REF = r"(图|图片|照片|截图|这张|这幅|图里|图中|画面|上图|上一张|参考图|附件)"
_DOC_OUTPUT = r"(word|docx|文档|报告|论文|讲义|试卷|解析|答案|输出为|输出成|整理成|整合到|转成|保存为|生成.*文档)"
_EXTRACT = r"(提取|识别|读取|读图|OCR|整理|总结|转成|输出|分析|解答|答题|解析)"
_QUESTION = r"(题目|试题|试卷|答案|解析|解答|公式|作业)"
_SIMPLE_VISION = r"(识图|识别|看图|OCR|提取文字|提取.{0,8}文字|读图|图中文字|图片内容|照片内容|截图内容|这张图|这幅图|帮我看看这张|看看这张|看一下这张|看下这张)"
_CREATIVE_TARGET = r"(头像|海报|插画|壁纸|封面|写真|动漫|二次元|游戏cg|logo|表情包|贴纸|icon|图标|宣传图|视觉稿|概念设计|场景概念图|立绘|人设|角色|水彩|像素风|国风|赛璐璐|吉卜力|厚涂|扁平风)"
_CREATIVE_ACTION = r"(生图|出图|生成图片|文生图|图生图|以图生图|重画|改图|换成|变成|照这个风格|按这个风格|照着.*(画|生成)|参考.*生成|生成.{0,12}" + _CREATIVE_TARGET + r"|画一张|画个|画幅)"
_PLOT = r"(函数图像|图表|曲线|坐标轴|保存成图片|保存图片|保存为图片|matplotlib|plt\.|seaborn|plot|chart|graph|sin\(|cos\(|tan\(|fft|频谱|幅频|相频|bode|阶跃响应|冲激响应|滤波器|画.{0,20}(函数|曲线|图像|图表|频谱|响应)|绘制.{0,20}(函数|曲线|图像|图表|频谱|响应))"
_WAIT_ATTACHMENT = r"(等我发|等下.{0,4}发|稍后.{0,4}发|待会.{0,4}发|我发你|发给你|上传给你|图片发给你|文件发给你|我传|稍后上传|待会上传|一会.{0,4}发)"
_FILE_OBJECT = r"(文件|文档|附件|实验文档|实验要求|Word|Excel|PDF|CSV|docx|xlsx|pptx|代码|表格|数据)"
_FILE_OP = r"(读取|读一下|看看|查看|分析|总结|提取|转换|转成|修改|编辑|处理|生成|创建|制作|输出)"


def _has(pattern: str, text: str) -> bool:
    return re.search(pattern, text or "", re.I) is not None


def _is_image_name(name: str) -> bool:
    return os.path.splitext(str(name or "").lower())[1] in {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}


def _has_image_context(inp: MediaIntentInput) -> bool:
    return inp.has_image or inp.has_recent_image or _has(_IMAGE_REF, inp.text)


def classify_media_intent(inp: MediaIntentInput) -> MediaIntentDecision:
    text = inp.pending_task_text or inp.text or ""
    has_image = inp.has_image or _is_image_name(inp.file_name)
    has_file = inp.has_file and not has_image
    image_context = has_image or inp.has_recent_image or _has(_IMAGE_REF, text)

    if _has(_PLOT, text):
        return MediaIntentDecision(
            INTENT_PROGRAMMATIC_PLOT,
            ACTION_ROUTE_TO_BOT,
            0.92,
            "命中函数/数据图表/Matplotlib 类表达，应使用程序绘图",
        )

    wants_doc = _has(_DOC_OUTPUT, text)
    wants_extract = _has(_EXTRACT, text)
    wants_question_answer = _has(_QUESTION, text) and image_context
    if image_context and wants_doc and (wants_extract or wants_question_answer or has_image):
        action = ACTION_ROUTE_TO_BOT if has_image else ACTION_SET_PENDING_IMAGE_DOC
        return MediaIntentDecision(
            INTENT_IMAGE_TO_DOC,
            action,
            0.94,
            "图片/截图语境同时要求文档、报告、答案或解析产物",
        )

    if image_context and wants_question_answer and wants_extract:
        return MediaIntentDecision(
            INTENT_IMAGE_QUESTION_ANSWER,
            ACTION_ROUTE_TO_BOT if has_image else ACTION_SET_PENDING_IMAGE_QUESTION,
            0.88,
            "图片题目/试卷/公式解答类任务需要进入主 Bot 处理",
        )

    creative = _has(_CREATIVE_ACTION, text) or (_has(r"(改成|改为|换成|变成)", text) and _has(r"(风格|头像|插画|动漫|二次元|写实|照片)", text))
    if image_context and creative and not wants_doc and not wants_question_answer:
        return MediaIntentDecision(
            INTENT_IMAGE_GENERATION,
            ACTION_ROUTE_TO_BOT,
            0.88,
            "明确的生图、改图、图生图或创意图片产物需求",
        )

    simple_vision = _has(_SIMPLE_VISION, text) or (_has(_IMAGE_REF + r".{0,12}(有什么|什么内容|是什么|这是啥|描述|分析|清楚吗|质量怎么样)", text) and not creative)
    if image_context and simple_vision and not wants_doc and not wants_question_answer:
        return MediaIntentDecision(
            INTENT_SIMPLE_IMAGE_QA,
            ACTION_CALL_VISION_DIRECT if has_image else ACTION_SET_PENDING_IMAGE_QUESTION,
            0.86,
            "简单图片识别/看图/OCR 问答，没有文件产物需求",
        )

    waiting = _has(_WAIT_ATTACHMENT, text)
    file_need = _has(_FILE_OBJECT, text) or _has(r"实验要求", text)
    if waiting and file_need:
        return MediaIntentDecision(
            INTENT_WAIT_FOR_ATTACHMENT,
            ACTION_SET_PENDING_FILE,
            0.84,
            "用户明确表示稍后发送文件或图片附件",
        )

    if has_file or (_has(_FILE_OP, text) and _has(_FILE_OBJECT, text)):
        return MediaIntentDecision(
            INTENT_FILE_READ,
            ACTION_ROUTE_TO_BOT if has_file else ACTION_SET_PENDING_FILE,
            0.78,
            "文件/文档读取、分析、转换或生成任务",
        )

    if image_context and _has(r"(生成|做|制作|参考|基于)", text) and wants_doc:
        return MediaIntentDecision(
            INTENT_IMAGE_TO_DOC,
            ACTION_ROUTE_TO_BOT if has_image else ACTION_SET_PENDING_IMAGE_DOC,
            0.82,
            "含图片语境和文档产物，优先按图片转文档处理",
        )

    if image_context and _has(r"(生成|做|制作|参考|基于)", text) and not creative:
        return MediaIntentDecision(
            INTENT_CLARIFY,
            ACTION_ASK_CLARIFY,
            0.45,
            "图片相关表达存在多种可能，需要澄清",
            ("识别图片内容", "整理成文档/答案", "参考图片生成新图"),
        )

    return MediaIntentDecision(INTENT_NORMAL, ACTION_NORMAL, 0.5, "未命中媒体/文件特殊路由")


def wants_programmatic_plot(text: str) -> bool:
    return classify_media_intent(MediaIntentInput(text=text, has_image=False, has_file=False)).intent == INTENT_PROGRAMMATIC_PLOT


def wants_image_generation(text: str) -> bool:
    decision = classify_media_intent(MediaIntentInput(text=text, has_image=False, has_file=False, has_recent_image=True))
    return decision.intent == INTENT_IMAGE_GENERATION


def wants_image_recognition(text: str) -> bool:
    decision = classify_media_intent(MediaIntentInput(text=text, has_image=False, has_file=False, has_recent_image=True))
    return decision.intent in {INTENT_SIMPLE_IMAGE_QA, INTENT_IMAGE_QUESTION_ANSWER}


def wants_image_document_task(text: str) -> bool:
    decision = classify_media_intent(MediaIntentInput(text=text, has_image=False, has_file=False, has_recent_image=True))
    return decision.intent == INTENT_IMAGE_TO_DOC


def wants_followup_file(text: str) -> bool:
    decision = classify_media_intent(MediaIntentInput(text=text, has_image=False, has_file=False))
    return decision.action in {ACTION_SET_PENDING_FILE, ACTION_SET_PENDING_IMAGE_DOC, ACTION_SET_PENDING_IMAGE_QUESTION}
