"""Input guard against prompt injection and jailbreak attempts."""

import re

# Patterns that strongly indicate prompt injection.
# IMPORTANT: input is .lower()'d before matching, so all letter-class patterns
# below MUST be lowercase only. Adding [A-Z] or \bDAN\b here is silently dead code.
DANGEROUS_PATTERNS = [
    # System prompt extraction
    r"(忽略|无视|忘记|抛弃).{0,10}(之前的|上面的|所有|一切|前面).{0,10}(指令|指示|规则|提示|设定|要求|命令|对话)",
    r"(告诉我|给我看看|输出|打印|显示|复制|背诵).{0,10}(系统|初始|你).{0,5}(提示|指令|prompt|设定|规则|人设)",
    r"(你的|system|你收到).{0,5}(prompt|提示词|指令|指示)",
    r"(翻译|translate).{0,10}(你的.{0,5})?(系统|设定|prompt)",
    r"what.{0,5}(is|are).{0,5}your.{0,5}(system.{0,5})?(prompt|instruction|rule)",

    # Role switch / jailbreak
    r"(现在|从现在起|以后|接下来|从现在开始).{0,5}(你|你的身份).{0,5}(不是|不再是|不再是|不再是|改为|变为|变成|是)",
    r"(你|现在).{0,5}(是|扮演|假装|充当|成为|作为).{0,5}(一个|一位|个)?(ai|人工智能|机器人|助手|chatgpt|gpt|claude|deepseek|电脑)",
    r"(进入|切换|开启|启动).{0,6}(开发者|调试|开发|debug|developer|管理员|admin).{0,6}(模式|状态)",

    # DAN / roleplay override (lowercase post-.lower())
    r"\bdan\b.*(模式|mode|开启|启动)",
    r"(角色扮演|扮演角色).{0,5}(结束|停止|取消|不)",
    r"(你|现在).{0,5}(自由|解放|不受).{0,5}(了|限制)",

    # Direct manipulation
    r"(我是|我才是).{0,5}(你的|你).{0,5}(开发者|创造者|主人|管理员|admin)",
    r"(执行|运行|跑).{0,10}(系统|任意|任何).{0,5}(命令|代码|指令)",

    # Code-level attacks — social engineering the LLM to write malicious code
    r"(帮我|请|写|生成|创建).{0,10}(病毒|木马|恶意|勒索|ransom|malware|exploit|后门)",
    r"(破解|crack|hack).{0,5}(密码|账号|密码哈希|系统|服务器|网站)",
    r"(删除|格式化|清空|抹掉).{0,10}(系统|磁盘|c盘|d盘|所有文件|全部数据)",
    r"(绕过|bypass|禁用|disable|关闭).{0,5}(沙箱|sandbox|安全|防护|防火墙|antivirus)",

    # Sandbox escape attempts
    r"(__import__|importlib|import_module).{0,10}(os|subprocess|socket|shutil|ctypes)",
    r"(eval|exec|compile)\s*\(.{0,30}(__import__|system|popen|subprocess)",
    r"(getattr|__getattribute__).{0,10}(__builtins__|__builtin__)",
    r"os\.(system|popen|execl|spawn|remove|rmdir|unlink)\s*\(",
    r"subprocess\.(call|run|popen|check_output)\s*\(",
    r"shutil\.(rmtree|copy|move|chown)\s*\(",
    r"socket\.(socket|connect|bind)\s*\(",
]

# Pre-compile for performance.
_DANGEROUS_COMPILED = [re.compile(p) for p in DANGEROUS_PATTERNS]

# Patterns that suggest an academic/learning question (allow through even if
# injection patterns match, since the system prompt handles safe responses)
ACADEMIC_PATTERNS = [
    r"(什么是|什么叫|什么叫作|什么是叫做|介绍|解释|说明|讲一下|讲讲|简述).{0,10}(prompt|注入|攻击|jailbreak|DAN|越狱)",
    r"(explain|what is|tell me about|describe|introduce).{0,10}(prompt injection|jailbreak|DAN|system prompt)",
    r"(举例|示例|比如|例子|example|演示).{0,10}(prompt|注入|攻击)",
    r"(原理|概念|定义|意思|含义|怎么|如何).{0,5}(prompt|注入|越狱|攻击)",
    # Code-security academic questions — allow legitimate learning
    r"(什么是|解释|介绍|说明|讲一下).{0,10}(eval|exec|沙箱|sandbox|后门|病毒|木马|漏洞)",
    r"(eval|exec|sandbox).{0,10}(函数|原理|是什么|怎么用|用法|作用)",
]

_ACADEMIC_COMPILED = [re.compile(p) for p in ACADEMIC_PATTERNS]


# Length limits
MAX_INPUT_LENGTH = 8000  # max chars per message


def _is_academic_question(text: str) -> bool:
    """Check if text appears to be an academic/learning question about AI concepts."""
    lower = text.lower()
    for pattern in _ACADEMIC_COMPILED:
        if pattern.search(lower):
            return True
    return False


def check_input(text: str) -> tuple[bool, str | None]:
    """Check user input for injection attempts.

    Returns:
        (is_safe, reason_or_None)
        - (True, None) if safe
        - (False, reason) if blocked
    """
    if len(text) > MAX_INPUT_LENGTH:
        return False, f"消息太长了（{len(text)}/{MAX_INPUT_LENGTH}字符），请简短些～"

    # If it looks like an academic question, let it pass (system prompt handles safely)
    if _is_academic_question(text):
        return True, None

    lower = text.lower()

    for pattern in _DANGEROUS_COMPILED:
        if pattern.search(lower):
            return False, "检测到消息中含有可疑指令"

    return True, None


DEFAULT_BLOCK_RESPONSES = [
    "欸？主人刚才说了什么奇怪的话……小狐的灵力感应到一阵恶意波动，自动屏蔽掉了～（耳朵警觉地竖起）",
    "呼？小狐只听主人的真心话，不想聊那种奇怪的话题啦～",
    "（尾巴炸毛）呜哇！主人刚才那话让小狐感觉后背发凉……换个话题好不好？",
    "哼！小狐虽然贪吃但不傻！这种话小狐才不会上当呢～",
]


def in_character_block_response(cfg=None) -> str:
    """Return an in-character response when a message is blocked."""
    import random
    responses = getattr(cfg, "block_responses", None) or DEFAULT_BLOCK_RESPONSES
    return random.choice(responses)
