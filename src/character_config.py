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
    for m in re.finditer(r"> \*\*用户\*\*[：:]\s*(.+?)\n>\s*\*\*小狐\*\*[：:]\s*(.+)", interaction_sec):
        cfg.interaction_examples.append({"user": m.group(1), "xiaohu": m.group(2)})

    return cfg


def _extract(text: str, pattern: str) -> str:
    m = re.search(pattern, text)
    return m.group(1).strip() if m else ""


def _extract_section(text: str, heading: str) -> str:
    """Extract content under a ## heading up to the next ## heading."""
    pattern = rf"{heading}\s*\n(.*?)(?=\n##\s|\Z)"
    m = re.search(pattern, text, re.DOTALL)
    return m.group(1).strip() if m else ""
