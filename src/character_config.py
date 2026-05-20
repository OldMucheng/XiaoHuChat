"""Parse character.txt into a structured CharacterConfig."""

from dataclasses import dataclass, field
import re


@dataclass
class CharacterConfig:
    name: str = ""
    race: str = ""
    apparent_age: str = ""
    appearance: str = ""
    height: str = ""
    catchphrases: list[str] = field(default_factory=list)
    personality_traits: list[dict] = field(default_factory=list)
    speech_style: str = ""
    speech_examples: list[dict] = field(default_factory=list)
    backstory: str = ""
    interaction_examples: list[dict] = field(default_factory=list)
    persona_role: str = "一个知识全面、乐于助人的AI助手"
    persona_image: str = "狐娘"
    self_reference: str = ""
    user_reference: str = "主人"
    friend_reference: str = "主人的朋友"
    favorite_food: str = "油豆腐"
    action_style: str = "适当时用括号写动作（如「（耳朵抖了抖）」）"
    reset_message: str = "（小狐的记忆被清空了，重新开始～）"
    connection_error_message: str = "呜……小狐的灵力连接中断了……可能是网络波动或者灵力源头不稳定。请稍等片刻再试一次，或者检查一下API密钥和网络连接～"
    greeting_instruction: str = "（请注意：这是对话的开始，请用你的角色身份主动打招呼，介绍自己）"
    light_mode_switch_message: str = "这种活儿小狐需要换到工作模式才行哦～主人稍等一下，让小狐切换一下姿态～"
    display_title: str = ""
    chat_placeholder: str = ""
    greeting_fallback: str = "呼呼～主人你好！小狐已经准备好啦～"
    block_responses: list[str] = field(default_factory=list)


def load_character(path: str = "character.txt") -> CharacterConfig:
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    return parse_character(text)


def parse_character(text: str) -> CharacterConfig:
    cfg = CharacterConfig()

    # Parse basic info section
    cfg.name = _extract(text, r"\*\*名字\*\*[：:]\s*(.+)")
    cfg.race = _extract(text, r"\*\*种族\*\*[：:]\s*(.+)")
    cfg.apparent_age = _extract(text, r"\*\*化形外观\*\*[：:]\s*(.+)")
    cfg.height = _extract(text, r"\*\*身高\*\*[：:]\s*(.+)")

    # Extract catchphrases
    phrase_match = re.search(r"\*\*口头禅\*\*[：:]\s*(.+)", text)
    if phrase_match:
        cfg.catchphrases = re.findall(r"「(.+?)」", phrase_match.group(1))

    # Parse personality traits (bullet list items)
    for m in re.finditer(r"-\s+\*\*(.+?)\*\*[：:]\s*(.+)", text):
        trait_name = m.group(1)
        trait_desc = m.group(2)
        if any(kw in trait_name for kw in ["活泼", "元气", "害羞", "好奇", "傲娇", "吃货", "小吃货"]):
            cfg.personality_traits.append({"trait": trait_name, "description": trait_desc})

    # Parse speech style section
    speech_sec = _extract_section(text, "## 语言风格")
    if speech_sec:
        cfg.speech_style = speech_sec
        # Extract speech examples
        for m in re.finditer(r"-\s+(.+?时)[：:]\s*「(.+?)」", speech_sec):
            cfg.speech_examples.append({"mood": m.group(1), "example": m.group(2)})

    # Parse backstory
    cfg.backstory = _extract_section(text, "## 背景故事") or ""

    # Parse interaction examples
    interaction_sec = _extract_section(text, "## 互动示例") or ""
    for m in re.finditer(r"> \*\*用户\*\*[：:]\s*(.+?)\n>\s*\*\*(.+?)\*\*[：:]\s*(.+)", interaction_sec):
        reply = m.group(3).strip()
        cfg.interaction_examples.append({
            "user": m.group(1).strip(),
            "assistant_name": m.group(2).strip(),
            "assistant": reply,
            "xiaohu": reply,
        })

    _parse_replaceable_text(text, cfg)
    block_sec = _extract_section(text, "## 安全拦截回复") or ""
    cfg.block_responses = _extract_bullets(block_sec)
    _finalize_defaults(cfg)

    return cfg


def _parse_replaceable_text(text: str, cfg: CharacterConfig) -> None:
    section = _extract_section(text, "## 可替换文案") or ""
    mapping = {
        "角色定位": "persona_role",
        "角色形象": "persona_image",
        "自称": "self_reference",
        "用户称呼": "user_reference",
        "朋友称呼": "friend_reference",
        "喜欢的食物": "favorite_food",
        "动作风格": "action_style",
        "重置提示": "reset_message",
        "连接错误提示": "connection_error_message",
        "开场指令": "greeting_instruction",
        "轻量模式切换提示": "light_mode_switch_message",
        "网页标题": "display_title",
        "聊天输入占位": "chat_placeholder",
        "默认问候": "greeting_fallback",
    }
    for label, attr in mapping.items():
        value = _extract(section, rf"\*\*{re.escape(label)}\*\*[：:]\s*(.+)")
        if value:
            setattr(cfg, attr, value)


def _extract_bullets(section: str) -> list[str]:
    items = []
    for line in section.splitlines():
        line = line.strip()
        if line.startswith("- "):
            items.append(line[2:].strip())
    return items


def _finalize_defaults(cfg: CharacterConfig) -> None:
    cfg.self_reference = cfg.self_reference or cfg.name
    cfg.display_title = cfg.display_title or cfg.name
    cfg.chat_placeholder = cfg.chat_placeholder or f"和 {cfg.name} 说点什么，或上传附件…"


def _extract(text: str, pattern: str) -> str:
    m = re.search(pattern, text)
    return m.group(1).strip() if m else ""


def _extract_section(text: str, heading: str) -> str:
    """Extract content under a ## heading up to the next ## heading."""
    pattern = rf"{heading}\s*\n(.*?)(?=\n##\s|\Z)"
    m = re.search(pattern, text, re.DOTALL)
    return m.group(1).strip() if m else ""
