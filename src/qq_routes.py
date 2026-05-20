"""QQ OneBot webhook routes."""

from __future__ import annotations

import os
import re
import shutil
import threading
import time

from fastapi import APIRouter

from attachment_service import is_image_file as safe_is_image_file
from attachment_service import safe_upload_filename
from executor import cancel_execution
from file_extractors import is_extractable_document
from logger import log
from media_intent import (
    ACTION_ASK_CLARIFY,
    ACTION_CALL_VISION_DIRECT,
    ACTION_SET_PENDING_FILE,
    ACTION_SET_PENDING_IMAGE_DOC,
    ACTION_SET_PENDING_IMAGE_QUESTION,
    MediaIntentInput,
    classify_media_intent,
)
from qq_adapter import (
    check_pending_file,
    download_file,
    get_file,
    get_group_member_list,
    get_member_name,
    mark_pending_file,
    parse_event,
    send_group_msg,
    send_private_msg,
    upload_group_file,
    upload_private_file,
)
from qq_service import (
    build_file_cq_codes,
    build_image_cq_codes,
    extract_napcat_file_data,
    get_group_user_image,
    pop_pending_file_task,
    pop_pending_image_doc_task,
    pop_pending_image_question,
    remember_group_user_image,
    remember_pending_file_task,
    remember_pending_image_doc_task,
    remember_pending_image_question,
    wants_image_document_task,
    wrap_message,
)
from vision_backend import analyze_doubao_image


def create_qq_router(
    manager,
    files_dir: str,
    file_max_size_mb: int,
    file_chunk_threshold_kb: int,
    master_qq: int,
    master_nick: str,
    next_gen,
    current_gen,
    gen_lock,
    session_chat_done: dict[str, threading.Event],
    convert_docx_formula_paragraphs,
    image_to_word_fallback,
) -> APIRouter:
    router = APIRouter()

    @router.post("/qq/webhook")
    def qq_webhook(data: dict):
        try:
            return _qq_webhook_impl(
                data,
                manager,
                files_dir,
                file_max_size_mb,
                file_chunk_threshold_kb,
                master_qq,
                master_nick,
                next_gen,
                current_gen,
                gen_lock,
                session_chat_done,
                convert_docx_formula_paragraphs,
                image_to_word_fallback,
            )
        except Exception:
            import traceback
            log.error(f"qq_webhook crashed:\n{traceback.format_exc()}", "webhook", "")
            return {"status": "error", "detail": "internal error — see server log"}

    return router


def _qq_webhook_impl(
    data: dict,
    manager,
    files_dir: str,
    file_max_size_mb: int,
    file_chunk_threshold_kb: int,
    master_qq: int,
    master_nick: str,
    next_gen,
    current_gen,
    gen_lock,
    session_chat_done: dict[str, threading.Event],
    convert_docx_formula_paragraphs,
    image_to_word_fallback,
):
    ev = parse_event(data)
    if ev is None:
        return {"status": "ignored"}

    raw_msg = ev["message"].strip()

    if raw_msg in ("/reset", "/重置"):
        if ev["type"] == "private":
            sid = f"qq_{ev['user_id']}"
        else:
            sid = f"grp_{ev['group_id']}"
        cancel_execution(sid)
        bot = manager.get(sid)
        bot.reset()
        reset_message = bot.character.reset_message
        if ev["type"] == "private":
            send_private_msg(ev["user_id"], reset_message)
        else:
            send_group_msg(ev["group_id"], f"[CQ:at,qq={ev['user_id']}] {reset_message}")
        return {"status": "reset", "session": sid}

    file_info = ev.get("file")
    image_info = ev.get("image")
    silent_group_image = False

    if ev["type"] == "private":
        sid = f"qq_{ev['user_id']}"
        decision = classify_media_intent(MediaIntentInput(raw_msg, has_image=bool(image_info), has_file=bool(file_info)))
        log.info(f"媒体意图路由：intent={decision.intent}, action={decision.action}, confidence={decision.confidence:.2f}, reason={decision.reason}", sid, "intent")
        if not image_info and not file_info and decision.action == ACTION_SET_PENDING_IMAGE_DOC:
            remember_pending_image_doc_task(sid, raw_msg)
            send_private_msg(ev["user_id"], "收到～请把要整理成 Word 的图片发给小狐，图片到达后小狐会自动生成文档。")
            log.info(f"等待后续私聊图片用于生成Word：{raw_msg}", sid, "qq")
            return {"status": "waiting_for_image_doc", "session": sid}
        if not image_info and not file_info and decision.action == ACTION_SET_PENDING_FILE:
            remember_pending_file_task(sid, raw_msg)
            send_private_msg(ev["user_id"], "收到～请把要处理的文件或图片发给小狐，收到后会接着处理。")
            log.info(f"等待后续私聊附件：{raw_msg}", sid, "qq")
            return {"status": "waiting_for_file", "session": sid}
    elif ev.get("mentioned", False):
        sid = f"grp_{ev['group_id']}"
        has_recent_group_image = bool(get_group_user_image(ev["group_id"], ev["user_id"]))
        decision = classify_media_intent(MediaIntentInput(
            raw_msg,
            has_image=bool(image_info),
            has_file=bool(file_info),
            has_recent_image=has_recent_group_image,
        ))
        log.info(f"媒体意图路由：intent={decision.intent}, action={decision.action}, confidence={decision.confidence:.2f}, reason={decision.reason}", sid, "intent")
        if not image_info and not file_info and has_recent_group_image and decision.action in {ACTION_CALL_VISION_DIRECT, ACTION_SET_PENDING_IMAGE_QUESTION}:
            log.info(f"命中群用户最近图片，直接进入识图：{raw_msg}", sid, "qq")
        elif not image_info and not file_info and decision.action == ACTION_SET_PENDING_FILE:
            remember_pending_file_task(sid, raw_msg)
            mark_pending_file(ev["group_id"], ev["user_id"])
        elif not image_info and not file_info and decision.action == ACTION_SET_PENDING_IMAGE_DOC:
            remember_pending_image_doc_task(sid, raw_msg)
            mark_pending_file(ev["group_id"], ev["user_id"])
            send_group_msg(ev["group_id"], f"[CQ:at,qq={ev['user_id']}] 收到～请把要整理成 Word 的图片发到群里，小狐拿到图片后会自动生成文档。")
            log.info(f"等待后续群图片用于生成Word：{raw_msg}", sid, "qq")
            return {"status": "waiting_for_image_doc", "session": sid}
        elif not image_info and not file_info and decision.action == ACTION_SET_PENDING_IMAGE_QUESTION:
            remember_pending_image_question(ev["group_id"], ev["user_id"], raw_msg)
            mark_pending_file(ev["group_id"], ev["user_id"])
            log.info(f"等待后续群图片用于识图：{raw_msg}", sid, "qq")
            return {"status": "waiting_for_image", "session": sid}
        elif not image_info and not file_info and decision.action == ACTION_ASK_CLARIFY:
            options = "、".join(decision.clarify_options) or "识别图片内容、整理成文档、参考图片生成新图"
            send_group_msg(ev["group_id"], f"[CQ:at,qq={ev['user_id']}] 小狐不确定你想做哪一种：{options}。请补充说明一下～")
            return {"status": "clarify", "session": sid}
    elif (file_info or image_info) and check_pending_file(ev["group_id"], ev["user_id"]):
        sid = f"grp_{ev['group_id']}"
        pending_file_task = pop_pending_file_task(sid)
        if pending_file_task and raw_msg.startswith("[收到文件:"):
            raw_msg = pending_file_task
    elif ev["type"] == "group" and image_info:
        sid = f"grp_{ev['group_id']}"
        silent_group_image = True
    else:
        return {"status": "not_mentioned"}

    log.qq_event(sid, ev["type"], ev["user_id"], group_id=ev.get("group_id", 0))

    file_context = ""
    if image_info:
        image_as_file = dict(image_info)
        image_as_file["name"] = safe_upload_filename(image_as_file.get("name", "image.png"))
        if not safe_is_image_file(image_as_file["name"]):
            image_as_file["name"] += ".png"
        file_info = image_as_file
    if file_info:
        raw_fname = file_info.get("name", "unknown")
        fname = safe_upload_filename(raw_fname)
        furl = file_info.get("url", "")
        fsize = file_info.get("size", 0)

        max_bytes = file_max_size_mb * 1024 * 1024
        if fsize > max_bytes:
            size_mb = fsize / (1024 * 1024)
            reject_ack = (
                f"[CQ:at,qq={ev['user_id']}] 文件「{fname}」太大了（{size_mb:.1f} MB），"
                f"小狐的灵力书库只能收纳 {file_max_size_mb} MB 以内的文件…"
                f"可以压缩一下或者分段发送吗？"
            )
            if ev["type"] == "private":
                send_private_msg(ev["user_id"], reject_ack)
            else:
                send_group_msg(ev["group_id"], reject_ack)
            return {"status": "file_too_large", "file": fname, "size": fsize}

        if not furl:
            file_id = file_info.get("file_id", "")
            if file_id:
                log.info(f"QQ文件缺少下载URL，尝试通过get_file获取：{file_id}", sid, "qq")
                resolved = extract_napcat_file_data(get_file(file_id))
                furl = resolved.get("url", "") or resolved.get("file", "") or resolved.get("path", "")
                if furl:
                    file_info["url"] = furl
                    log.info(f"get_file已返回QQ文件路径/URL：{furl}", sid, "qq")

        if not furl:
            log.warning(f"QQ文件缺少下载URL：{file_info}", sid, "qq")
            no_url_ack = (
                f"[CQ:at,qq={ev['user_id']}] 收到文件「{fname}」，"
                f"但 NapCat 没有提供可下载链接，小狐暂时无法保存。"
                f"可以尝试重新发送，或检查 NapCat 是否开启文件URL上报。"
            )
            if ev["type"] == "private":
                send_private_msg(ev["user_id"], no_url_ack)
            else:
                send_group_msg(ev["group_id"], no_url_ack)
            return {"status": "no_url", "file": fname}

        session_files_dir = os.path.join(files_dir, sid)
        os.makedirs(session_files_dir, exist_ok=True)
        save_path = os.path.join(session_files_dir, fname)
        log.info(f"准备下载QQ文件：{fname} -> {save_path}", sid, "qq")
        if re.match(r"^https?://", str(furl), flags=re.I):
            success = download_file(furl, save_path)
        elif os.path.isfile(furl):
            try:
                shutil.copyfile(furl, save_path)
                success = True
                log.info(f"已从NapCat本地路径复制QQ文件：{furl} -> {save_path}", sid, "qq")
            except Exception as e:
                success = False
                log.error(f"复制NapCat本地文件失败：{furl} -> {save_path}: {e}", sid, "qq")
        else:
            success = False
            log.warning(f"QQ文件路径/URL不可用：{furl}", sid, "qq")

        if success:
            log.info(f"QQ文件已保存：{save_path}", sid, "qq")
            actual_size = os.path.getsize(save_path)
            size_kb = fsize / 1024
            if image_info:
                bot = manager.get(sid)
                bot.last_input_image = save_path
                if ev["type"] == "group":
                    remember_group_user_image(ev["group_id"], ev["user_id"], save_path)
                log.info(f"已记录QQ参考图片：{save_path}", sid, "qq")

            doc_hint = ""
            if is_extractable_document(fname):
                ext = os.path.splitext(fname)[1].lower()
                if ext in {".docx", ".xlsx", ".xls", ".pdf"}:
                    doc_hint = (
                        f"此文件是 {ext} 文档；如果当前任务需要依据文件内容回答或生成代码/文档，"
                        f"必须先调用 read_file_parallel(filepath=\"{fname}\", task=\"...用户的实际需求...\")，"
                        f"工具会自动提取文本后再分段阅读。没有读取完成前不要判断文档内容。"
                    )
                else:
                    doc_hint = "此文件可直接用 open() 或 read_file_parallel 读取。"

            chunk_limit = file_chunk_threshold_kb * 1024
            if fsize > chunk_limit:
                ack = (
                    f"[CQ:at,qq={ev['user_id']}] 收到文件「{fname}」({size_kb:.0f} KB)，"
                    f"已保存至小狐的灵力书库～文件较大，小狐会分段读取处理哦！"
                )
                file_context = (
                    f"\n\n（用户刚才发送了一个文件「{fname}」"
                    f"({actual_size:,} 字节，约 {size_kb:.0f}KB)，"
                    f"已保存至 {save_path}。"
                    f"⚠️ 此文件较大（>{file_chunk_threshold_kb}KB），"
                    f"必须用 read_file_parallel 工具并行阅读，不要用 open() 串行 read()。"
                    f"调用方式：read_file_parallel(filepath=\"{fname}\", task=\"...用户的实际需求...\", "
                    f"max_workers=4)。"
                    f"{doc_hint}）"
                )
            else:
                ack = (
                    f"[CQ:at,qq={ev['user_id']}] 收到文件「{fname}」({size_kb:.0f} KB)，"
                    f"已保存至小狐的灵力书库～需要小狐怎么处理这个文件呢？"
                )
                file_context = (
                    f"\n\n（用户刚才发送了一个文件「{fname}」({actual_size:,} 字节)，"
                    f"已保存至路径 {save_path}。{doc_hint or '你可以用Python的open()函数读取这个文件的内容，'}"
                    f"如果用户已提出处理要求，必须先读取文件内容，再按用户要求进行分析、修改或重新生成。）"
                )

            if image_info:
                pending_doc_task = pop_pending_image_doc_task(sid)
                if pending_doc_task and raw_msg == "[收到图片]":
                    raw_msg = pending_doc_task
                    log.info(f"已合并待处理图片转Word任务：{raw_msg}", sid, "qq")
                pending_q = ""
                if ev["type"] == "group":
                    pending_q = pop_pending_image_question(ev["group_id"], ev["user_id"])
                merged_image_text = pending_q or raw_msg
                image_decision = classify_media_intent(MediaIntentInput(
                    merged_image_text,
                    has_image=True,
                    has_file=False,
                    file_name=fname,
                    has_recent_image=True,
                ))
                log.info(f"媒体意图路由：intent={image_decision.intent}, action={image_decision.action}, confidence={image_decision.confidence:.2f}, reason={image_decision.reason}", sid, "intent")
                should_analyze = image_decision.action == ACTION_CALL_VISION_DIRECT

            if not (silent_group_image or (image_info and should_analyze)):
                if ev["type"] == "private":
                    send_private_msg(ev["user_id"], ack)
                else:
                    send_group_msg(ev["group_id"], ack)

            if image_info:
                if silent_group_image:
                    log.info(f"静默记录群用户图片：{save_path}", sid, "qq")
                    return {"status": "image_recorded", "session": sid}
                if should_analyze:
                    q = merged_image_text if merged_image_text != "[收到图片]" else "你看见了什么？"
                    vr = analyze_doubao_image(save_path, q)
                    if vr.get("error"):
                        vision_reply = f"[CQ:at,qq={ev['user_id']}] 呜……小狐识图失败了：{vr['error']}"
                    else:
                        vision_reply = f"[CQ:at,qq={ev['user_id']}] 小狐看到了：\n{vr.get('text', '')}"
                    if ev["type"] == "private":
                        send_private_msg(ev["user_id"], vision_reply.replace(f"[CQ:at,qq={ev['user_id']}] ", "", 1))
                    else:
                        send_group_msg(ev["group_id"], vision_reply)
                    return {"status": "image_analyzed", "session": sid}
        else:
            err_ack = (
                f"[CQ:at,qq={ev['user_id']}] 呜……小狐没能下载文件「{fname}」，"
                f"链接可能已过期，可以重新发送一次吗？"
            )
            if ev["type"] == "private":
                send_private_msg(ev["user_id"], err_ack)
            else:
                send_group_msg(ev["group_id"], err_ack)
            return {"status": "download_failed", "file": fname}

    bot = manager.get(sid)
    if ev["type"] == "group":
        user_image = get_group_user_image(ev["group_id"], ev["user_id"])
        if user_image:
            bot.last_input_image = user_image
            log.info(f"使用群用户最近图片：{user_image}", sid, "qq")
            if not image_info and not file_info:
                file_context = (
                    f"\n\n（用户刚才 @ 小狐，并引用/要求处理自己最近发送的图片；"
                    f"该图片已保存至路径 {user_image}。"
                    f"如果用户要求提取/识别/读取图片内容，必须先调用 analyze_image，并把 image_path 参数设为这个路径。"
                    f"不要要求用户重新发送图片。）"
                )
    if image_info and 'save_path' in locals() and os.path.isfile(save_path):
        bot.last_input_image = save_path
        log.info(f"设置当前输入图片：{save_path}", sid, "qq")
        if ev["type"] == "group":
            remember_group_user_image(ev["group_id"], ev["user_id"], save_path)
        file_context = (
            f"\n\n（用户刚才发送了一张图片「{fname}」，已保存至路径 {save_path}。"
            f"如果用户要求提取/识别/读取图片内容，必须先调用 analyze_image，并把 image_path 参数设为这个路径。"
            f"如果用户要求输出为 Word/docx/文档，识图后必须继续调用 run_python + python-docx 生成 .docx 文件，"
            f"不要只回复识图文字。"
            f"如果用户要求提取图片题目、试题、试卷并给出解答/答案/解析，"
            f"这是理工科 Word 文档生成任务：必须遵循理工科 Word 文档生成规范；"
            f"inline 公式写成 \\( ... \\)，独立公式写成 \\[ ... \\]，复杂推导拆成独立公式段，"
            f"不要把 e^x、f_x、∫_0^x、x²、√x 这类线性公式直接混在普通中文句子里。"
            f"如果用户要求参考这张图生成、图生图、改成某种风格、照着这张图画，"
            f"必须调用 generate_image，并把 image 参数设为这个路径。）"
        )

    sender_nick = ""
    if ev["type"] == "group":
        sender_nick = get_member_name(ev["group_id"], ev["user_id"])

    was_cancelled = cancel_execution(sid)
    if was_cancelled:
        time.sleep(0.1)

    try:
        wrapped = wrap_message(
            ev["user_id"], raw_msg + file_context, master_qq, master_nick, sender_nick,
            bot.character.user_reference, bot.character.friend_reference,
        )
    except Exception:
        wrapped = raw_msg + file_context

    gen = next_gen(sid)
    chat_result = [None]
    chat_exception = [None]
    if ev["type"] == "private":
        def _progress_reporter(msg: str):
            send_private_msg(ev["user_id"], msg)
    else:
        def _progress_reporter(msg: str):
            send_group_msg(ev["group_id"], f"[CQ:at,qq={ev['user_id']}] {msg}")
    bot.set_progress_reporter(_progress_reporter)

    chat_done = threading.Event()
    with gen_lock:
        old_done = session_chat_done.pop(sid, None)
        session_chat_done[sid] = chat_done
    if old_done is not None:
        old_done.wait(timeout=10)

    docx_formula_warnings = []

    def _run_chat(my_gen: int):
        try:
            with bot._history_lock:
                hist_len = len(bot.history)
            if ev["type"] == "private":
                parts = []
                for token in bot.chat_stream(wrapped, user_id=ev["user_id"]):
                    if current_gen(sid) != my_gen:
                        with bot._history_lock:
                            while len(bot.history) > hist_len:
                                bot.history.pop()
                        return
                    parts.append(token)
                if current_gen(sid) != my_gen:
                    with bot._history_lock:
                        while len(bot.history) > hist_len:
                            bot.history.pop()
                    return
                chat_result[0] = "".join(parts)
                log.info(f"聊天完成，待处理文件：{bot.last_files}", sid, "qq")
                for fp in bot.last_files:
                    status = convert_docx_formula_paragraphs(fp)
                    if isinstance(status, dict) and status.get("remaining", 0):
                        docx_formula_warnings.append((os.path.basename(fp), status["remaining"]))
                    elif status is not None and not isinstance(status, dict):
                        log.warning(f"Word公式转换器返回旧格式结果：{status}", sid, "word")
                if wants_image_document_task(wrapped) and not bot.last_files and bot.last_input_image:
                    fallback = image_to_word_fallback(bot, wrapped)
                    if fallback:
                        chat_result[0] = (chat_result[0].rstrip() + "\n" + fallback).strip()
            else:
                reply = bot.chat(wrapped, user_id=ev["user_id"])
                if current_gen(sid) != my_gen:
                    with bot._history_lock:
                        while len(bot.history) > hist_len:
                            bot.history.pop()
                    return
                log.info(f"聊天完成，待处理文件：{bot.last_files}", sid, "qq")
                for fp in bot.last_files:
                    status = convert_docx_formula_paragraphs(fp)
                    if isinstance(status, dict) and status.get("remaining", 0):
                        docx_formula_warnings.append((os.path.basename(fp), status["remaining"]))
                    elif status is not None and not isinstance(status, dict):
                        log.warning(f"Word公式转换器返回旧格式结果：{status}", sid, "word")
                if wants_image_document_task(wrapped) and not bot.last_files and bot.last_input_image:
                    fallback = image_to_word_fallback(bot, wrapped)
                    if fallback:
                        reply = (reply.rstrip() + "\n" + fallback).strip()
                chat_result[0] = reply
        except Exception as e:
            chat_exception[0] = e
        finally:
            chat_done.set()
            with gen_lock:
                if session_chat_done.get(sid) is chat_done:
                    del session_chat_done[sid]

    chat_start = time.time()
    chat_thread = threading.Thread(target=_run_chat, args=(gen,), daemon=True)
    chat_thread.start()

    slow_notify_sec = 10
    progress_interval = 60

    if not chat_done.wait(timeout=slow_notify_sec):
        if current_gen(sid) == gen:
            busy_msg = "（小狐正在运转灵力处理中，请稍等…）"
            if ev["type"] == "private":
                send_private_msg(ev["user_id"], busy_msg)
            else:
                send_group_msg(ev["group_id"], f"[CQ:at,qq={ev['user_id']}] {busy_msg}")

        while not chat_done.wait(timeout=progress_interval):
            if current_gen(sid) != gen:
                break
            elapsed = int(time.time() - chat_start)
            progress_msg = f"⏳ 灵力运转中… 已运行 {elapsed} 秒"
            if ev["type"] == "private":
                send_private_msg(ev["user_id"], progress_msg)
            else:
                send_group_msg(ev["group_id"], f"[CQ:at,qq={ev['user_id']}] {progress_msg}")

    if current_gen(sid) != gen:
        return {"status": "overridden", "session": sid}

    if chat_exception[0]:
        reply = f"呜……小狐的灵力突然不稳定了…({chat_exception[0]})"
    elif chat_result[0]:
        reply = chat_result[0]
    else:
        reply = "（小狐愣了一下，什么也没说出来…）"

    if was_cancelled:
        reply = "（已覆盖上一个命令～）\n" + reply

    if docx_formula_warnings:
        warning_text = "；".join(
            f"{name} 仍有 {remaining} 段疑似未转换公式"
            for name, remaining in docx_formula_warnings
        )
        reply += f"\n[Word格式自检] {warning_text}，文档已上传但建议复查公式格式，必要时重新生成。"

    reply += build_image_cq_codes(bot.last_images)

    for fp in bot.last_files:
        if not os.path.isfile(fp):
            continue
        fname = os.path.basename(fp)
        if ev["type"] == "private":
            result = upload_private_file(ev["user_id"], fp, name=fname)
        else:
            result = upload_group_file(ev["group_id"], fp, name=fname)
        if result is not None:
            log.info(f"QQ文件上传成功：{fp}", sid, "qq")
            reply += f"\n[文件已上传] {fname}"
        else:
            log.warning(f"QQ文件上传失败，使用CQ文件回退：{fp}", sid, "qq")
            reply += build_file_cq_codes([fp])

    bot.set_progress_reporter(None)

    has_output = bool(bot.last_images or bot.last_files)
    if ev["type"] == "private":
        send_private_msg(ev["user_id"], reply)
        if has_output:
            send_private_msg(ev["user_id"], "（灵力运转完毕～）")
    else:
        send_group_msg(ev["group_id"], f"[CQ:at,qq={ev['user_id']}] {reply}")
        if has_output:
            send_group_msg(ev["group_id"], f"[CQ:at,qq={ev['user_id']}] （灵力运转完毕～）")

    return {"status": "ok", "session": sid, "overrode": was_cancelled}
