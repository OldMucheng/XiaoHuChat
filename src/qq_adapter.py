"""OneBot v11 adapter — receives QQ messages and sends responses back via NapCatQQ HTTP API."""

import os
import re
import httpx
import logging
import time
import threading

from config import NAPCAT_URL

logger = logging.getLogger("qq_adapter")

# ---- Group member name cache ----
# Key: (group_id, user_id) -> {"nickname": str, "card": str, "ts": float}
# Protected by _name_cache_lock — FastAPI runs sync endpoints in a threadpool,
# so the dict is touched concurrently.
_name_cache: dict[tuple[int, int], dict] = {}
_name_cache_lock = threading.Lock()
_NAME_CACHE_TTL = 600  # 10 minutes


def get_member_name(group_id: int, user_id: int) -> str:
    """Get a group member's display name (card > nickname > QQ号).

    Results are cached for 10 minutes to avoid hitting the API on every message.
    """
    cache_key = (group_id, user_id)
    with _name_cache_lock:
        cached = _name_cache.get(cache_key)
        if cached and time.time() - cached.get("ts", 0) < _NAME_CACHE_TTL:
            return cached.get("display", str(user_id))

    try:
        resp = httpx.get(
            f"{NAPCAT_URL}/get_group_member_info",
            params={"group_id": group_id, "user_id": user_id},
            timeout=5,
        )
        resp.raise_for_status()
        data = resp.json().get("data", {})
        card = data.get("card", "").strip()
        nickname = data.get("nickname", "").strip()
        display = card or nickname or str(user_id)
        with _name_cache_lock:
            _name_cache[cache_key] = {
                "nickname": nickname,
                "card": card,
                "display": display,
                "ts": time.time(),
            }
        if display != str(user_id):
            logger.debug(f"Resolved name: {user_id} -> {display}")
        return display
    except Exception as e:
        logger.warning(f"Failed to get member info for {user_id} in group {group_id}: {e}")
        # Cache the failure briefly to avoid hammering the API
        with _name_cache_lock:
            _name_cache[cache_key] = {"nickname": "", "card": "", "display": str(user_id), "ts": time.time()}
        return str(user_id)


def get_group_member_list(group_id: int) -> list[dict]:
    """Get all members of a group. Returns list of {user_id, nickname, card}."""
    try:
        resp = httpx.get(
            f"{NAPCAT_URL}/get_group_member_list",
            params={"group_id": group_id},
            timeout=10,
        )
        resp.raise_for_status()
        members = resp.json().get("data", [])
        result = []
        for m in members:
            uid = m.get("user_id", 0)
            card = m.get("card", "").strip()
            nickname = m.get("nickname", "").strip()
            display = card or nickname or str(uid)
            result.append({
                "user_id": uid,
                "nickname": nickname,
                "card": card,
                "display": display,
            })
            # Warm cache
            with _name_cache_lock:
                _name_cache[(group_id, uid)] = {
                    "nickname": nickname,
                    "card": card,
                    "display": display,
                    "ts": time.time(),
                }
        logger.info(f"Loaded {len(result)} members from group {group_id}")
        return result
    except Exception as e:
        logger.error(f"Failed to get member list for group {group_id}: {e}")
        return []


def clear_name_cache():
    """Clear the name cache."""
    with _name_cache_lock:
        _name_cache.clear()

_bot_self_id: int = 0

# Track pending file requests: key "grp_{group_id}_{user_id}" -> timestamp
# When a user @mentions the bot, they have 90s to send a file without re-@mentioning.
# Protected by _pending_lock — touched concurrently by webhook handlers.
_pending_file_requests: dict[str, float] = {}
_pending_lock = threading.Lock()


def get_self_id() -> int:
    """Get the bot's own QQ ID from NapCat API (cached)."""
    global _bot_self_id
    if _bot_self_id:
        return _bot_self_id
    try:
        resp = httpx.get(f"{NAPCAT_URL}/get_login_info", timeout=5)
        resp.raise_for_status()
        data = resp.json()
        _bot_self_id = data.get("data", {}).get("user_id", 0) or 0
        if _bot_self_id:
            logger.info(f"Bot self_id resolved: {_bot_self_id}")
    except Exception as e:
        logger.warning(f"Failed to get self_id from NapCat: {e}")
    return _bot_self_id


def _summarize_message(message: str) -> str:
    text = str(message or "")
    text = re.sub(r"\[CQ:image,[^\]]+\]", "[CQ:image,...]", text)
    text = re.sub(r"\[CQ:file,[^\]]+\]", "[CQ:file,...]", text)
    return text[:300]


def _napcat(action: str, params: dict) -> dict | None:
    """Call NapCatQQ OneBot v11 HTTP API."""
    try:
        resp = httpx.post(f"{NAPCAT_URL}/{action}", json=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        status = data.get("status")
        retcode = data.get("retcode")
        if status not in (None, "ok") or retcode not in (None, 0):
            safe_params = dict(params)
            if "message" in safe_params:
                safe_params["message"] = _summarize_message(safe_params["message"])
            logger.warning(f"NapCat API returned failure: {action} {safe_params} -> {data}")
        return data
    except Exception as e:
        safe_params = dict(params)
        if "message" in safe_params:
            safe_params["message"] = _summarize_message(safe_params["message"])
        logger.error(f"NapCat API call failed: {action} {safe_params} -> {e}")
        return None


def _napcat_ok(data: dict | None) -> bool:
    if not isinstance(data, dict):
        return False
    return data.get("status") in (None, "ok") and data.get("retcode") in (None, 0)


def send_private_msg(user_id: int, message: str):
    result = _napcat("send_private_msg", {"user_id": user_id, "message": message})
    if _napcat_ok(result):
        logger.info(f"Sent private message to {user_id}: {_summarize_message(message)}")
    else:
        logger.warning(f"Failed to send private message to {user_id}: {_summarize_message(message)} -> {result}")
    return result


def send_group_msg(group_id: int, message: str):
    result = _napcat("send_group_msg", {"group_id": group_id, "message": message})
    if _napcat_ok(result):
        logger.info(f"Sent group message to {group_id}: {_summarize_message(message)}")
    else:
        logger.warning(f"Failed to send group message to {group_id}: {_summarize_message(message)} -> {result}")
    return result


def upload_group_file(group_id: int, file_path: str, name: str = "") -> dict | None:
    """Upload a local file to a group via NapCatQQ upload_group_file API.
    The file appears in the group's file list for members to download.
    """
    if not name:
        name = os.path.basename(file_path)
    return _napcat("upload_group_file", {
        "group_id": group_id,
        "file": file_path,
        "name": name,
    })


def upload_private_file(user_id: int, file_path: str, name: str = "") -> dict | None:
    """Upload a local file to a private chat via NapCatQQ upload_private_file API."""
    if not name:
        name = os.path.basename(file_path)
    return _napcat("upload_private_file", {
        "user_id": user_id,
        "file": file_path,
        "name": name,
    })


def get_file(file_id: str) -> dict | None:
    """Resolve a OneBot file_id through NapCat get_file."""
    if not file_id:
        return None
    return _napcat("get_file", {"file_id": file_id})


def _file_info_from_data(d: dict) -> dict:
    return {
        "name": d.get("name") or d.get("file") or d.get("filename") or "unknown",
        "url": d.get("url", ""),
        "size": int(d.get("file_size") or d.get("size") or 0),
        "file_id": d.get("file_id") or d.get("file") or d.get("id") or "",
    }


def _image_info_from_data(d: dict) -> dict:
    return {
        "name": d.get("name") or d.get("file") or d.get("filename") or "image.png",
        "url": d.get("url") or d.get("file") or "",
        "size": int(d.get("file_size") or d.get("size") or 0),
        "file_id": d.get("file_id") or d.get("file") or d.get("id") or "",
    }


def extract_file_info(data: dict) -> dict | None:
    """Extract file info from a OneBot v11 message event.

    Handles both array format (message is a list of segments) and
    string format (raw_message contains CQ codes).

    Returns {name, url, size, file_id} or None if no file found.
    """
    # NapCat may send file notices as message events without a file segment.
    if isinstance(data.get("file"), dict):
        return _file_info_from_data(data["file"])

    # Array format: message is a list of segment dicts
    message = data.get("message", [])
    if isinstance(message, list):
        for seg in message:
            if isinstance(seg, dict) and seg.get("type") == "file":
                return _file_info_from_data(seg.get("data", {}))

    # String format: parse [CQ:file,...] from raw_message
    raw = str(data.get("raw_message", ""))
    match = re.search(r"\[CQ:file,([^\]]+)\]", raw)
    if match:
        pairs = {}
        for kv in match.group(1).split(","):
            kv = kv.strip()
            if "=" in kv:
                k, v = kv.split("=", 1)
                pairs[k.strip()] = v.strip()
        if pairs:
            return _file_info_from_data(pairs)

def extract_image_info(data: dict) -> dict | None:
    message = data.get("message", [])
    if isinstance(message, list):
        for seg in message:
            if isinstance(seg, dict) and seg.get("type") == "image":
                return _image_info_from_data(seg.get("data", {}))

    raw = str(data.get("raw_message", ""))
    match = re.search(r"\[CQ:image,([^\]]+)\]", raw)
    if match:
        pairs = {}
        for kv in match.group(1).split(","):
            kv = kv.strip()
            if "=" in kv:
                k, v = kv.split("=", 1)
                pairs[k.strip()] = v.strip()
        if pairs:
            return _image_info_from_data(pairs)

    return None


def download_file(url: str, save_path: str, timeout: int = 60) -> bool:
    """Download a file from URL to local path. Returns True on success."""
    try:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with httpx.stream("GET", url, timeout=timeout, follow_redirects=True) as resp:
            resp.raise_for_status()
            with open(save_path, "wb") as f:
                for chunk in resp.iter_bytes(8192):
                    f.write(chunk)
        logger.info(f"Downloaded file ({os.path.getsize(save_path)} bytes) to {save_path}")
        return True
    except Exception as e:
        logger.error(f"Failed to download file from {url}: {e}")
        return False


def mark_pending_file(group_id: int, user_id: int):
    """Mark that a user in a group may send a follow-up file."""
    key = f"grp_{group_id}_{user_id}"
    now = time.time()
    with _pending_lock:
        _pending_file_requests[key] = now
        # Cleanup stale entries (older than 120s) — done under lock
        stale = [k for k, t in _pending_file_requests.items() if now - t > 120]
        for k in stale:
            del _pending_file_requests[k]


def check_pending_file(group_id: int, user_id: int) -> bool:
    """Check if a user has a pending file request within the last 90s."""
    key = f"grp_{group_id}_{user_id}"
    with _pending_lock:
        ts = _pending_file_requests.get(key, 0)
        if time.time() - ts < 90:
            del _pending_file_requests[key]  # one-shot: consume the flag
            return True
        return False


def parse_event(data: dict) -> dict | None:
    """Parse a OneBot v11 event into a simplified internal format.
    Returns None for events that should be ignored (e.g. non-message posts).
    """
    post_type = data.get("post_type")
    if post_type != "message":
        return None

    msg_type = data.get("message_type", "")
    if msg_type not in ("private", "group"):
        return None

    user_id = data.get("user_id", 0)

    # Ignore the bot's own messages to prevent infinite self-reply loops
    sid = get_self_id()
    if sid and user_id == sid:
        return None

    raw_msg = data.get("raw_message", "").strip()

    # Extract file/image info BEFORE stripping CQ codes (otherwise URLs are lost)
    file_info = extract_file_info(data)
    image_info = extract_image_info(data)

    # Strip CQ codes (e.g. [CQ:at,qq=xxx]) from the text
    raw = re.sub(r"\[CQ:[^\]]+\]", "", raw_msg).strip()

    # If no text AND no file/image, ignore
    if not raw and not file_info and not image_info:
        return None

    # For media-only messages, use a placeholder so downstream code has context
    if not raw and file_info:
        fn = file_info.get("name", "未知文件")
        raw = f"[收到文件: {fn}]"
    elif not raw and image_info:
        raw = "[收到图片]"

    result = {
        "type": msg_type,
        "user_id": user_id,
        "message": raw,
    }

    if file_info:
        result["file"] = file_info
    if image_info:
        result["image"] = image_info

    if msg_type == "group":
        group_id = data.get("group_id", 0)
        result["group_id"] = group_id

        # Check if bot was @mentioned
        raw_check = str(data.get("raw_message", "") or data.get("message", ""))
        sid = get_self_id()
        if sid:
            at_pattern = rf"\[CQ:at,qq={sid}\]"
        else:
            # Fallback: any @mention matches (self_id not yet known)
            at_pattern = r"\[CQ:at,qq=\d+\]"
        result["mentioned"] = bool(re.search(at_pattern, raw_check))

    return result
