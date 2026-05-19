import os
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import qq_adapter
import qq_routes
from qq_routes import _qq_webhook_impl
from qq_service import get_group_user_image


class DummyBot:
    def __init__(self):
        self.last_input_image = ""
        self.last_files = []
        self.last_images = []
        self.last_user_input = ""
        self.history = []
        self._history_lock = threading.Lock()

    def set_progress_reporter(self, _reporter):
        pass

    def chat(self, user_input, user_id=0):
        self.last_user_input = user_input
        return "ok"


class DummyManager:
    def __init__(self):
        self.bot = DummyBot()

    def get(self, _sid):
        return self.bot


def call_webhook(data, manager, files_dir):
    return _qq_webhook_impl(
        data,
        manager,
        str(files_dir),
        10,
        512,
        0,
        "",
        lambda _sid: 1,
        lambda _sid: 1,
        threading.Lock(),
        {},
        lambda path: None,
        lambda bot, text: "",
    )


def test_group_image_without_mention_is_silently_recorded(tmp_path, monkeypatch):
    source = tmp_path / "source.jpg"
    source.write_bytes(b"image")

    monkeypatch.setattr(qq_routes, "get_file", lambda _file_id: {})
    monkeypatch.setattr(qq_routes, "download_file", lambda _url, save_path: False)

    result = call_webhook(
        {
            "post_type": "message",
            "message_type": "group",
            "group_id": 123,
            "user_id": 456,
            "raw_message": f"[CQ:image,file={source}]",
        },
        DummyManager(),
        tmp_path / "files",
    )

    assert result["status"] == "image_recorded"
    image_path = get_group_user_image(123, 456)
    assert image_path
    assert os.path.isfile(image_path)


def test_group_mention_uses_recent_image_without_asking_to_resend(tmp_path, monkeypatch):
    messages = []
    source = tmp_path / "recent.jpg"
    source.write_bytes(b"image")
    manager = DummyManager()

    monkeypatch.setattr(qq_routes, "get_file", lambda _file_id: {})
    monkeypatch.setattr(qq_routes, "download_file", lambda _url, save_path: False)
    monkeypatch.setattr(qq_routes, "send_group_msg", lambda group_id, message: messages.append(message))
    monkeypatch.setattr(qq_adapter, "_bot_self_id", 999)

    call_webhook(
        {
            "post_type": "message",
            "message_type": "group",
            "group_id": 789,
            "user_id": 456,
            "raw_message": f"[CQ:image,file={source}]",
        },
        manager,
        tmp_path / "files",
    )
    result = call_webhook(
        {
            "post_type": "message",
            "message_type": "group",
            "group_id": 789,
            "user_id": 456,
            "raw_message": "[CQ:at,qq=999] 提取图片文字",
        },
        manager,
        tmp_path / "files",
    )

    assert result["status"] == "ok"
    assert manager.bot.last_input_image == get_group_user_image(789, 456)
    assert "不要要求用户重新发送图片" in manager.bot.last_user_input
    assert not any("请把图片发" in message for message in messages)
