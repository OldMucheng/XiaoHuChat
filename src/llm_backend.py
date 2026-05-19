"""Abstract LLM backend with multiple implementations."""

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Iterator


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class ChatResponse:
    content: str | None = None
    tool_calls: list[ToolCall] | None = None
    stop_reason: str | None = None


@dataclass
class Message:
    role: str  # "system" | "user" | "assistant" | "tool"
    content: str | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None
    name: str | None = None
    speaker_name: str = ""   # display name of the user who sent this message (group chat)
    tool_note: str = ""      # summary of tools executed this turn (injected into next-turn context)


RUN_PYTHON_TOOL = [
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": (
                "灵力代码执行——在脑海中运行Python代码并看到真实结果。"
                "当你需要验证计算结果、测试代码、绘制图表、生成文件时，"
                "你的灵力会自动运转这段代码，然后你就能「看到」stdout/stderr的真实输出。"
                "这是你修炼的狐妖法术，不是什么外部工具。"
                "适用于：数值计算验证、积分求解、矩阵运算、随机模拟、代码测试，"
                "绘制图表（matplotlib+plt.savefig保存图片），"
                "以及生成文件（用open()写入txt/csv/json/py/c/cpp/h，用openpyxl生成Excel，用python-docx生成Word）。"
                "不适用于：简单口算、纯概念解释、闲聊。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": (
                            "要用灵力运转的Python代码。需完整可执行，含必要import。"
                            "用print()输出结果。可用math、random、decimal、fractions、"
                            "statistics、itertools、collections、json、re、datetime等标准库。"
                            "也可用numpy、scipy科学计算、matplotlib.pyplot/seaborn绘图——"
                            "绘图时务必包含plt.savefig('xxx.png')和plt.close()。"
                            "也可用openpyxl生成Excel、python-docx生成Word、"
                            "或用open('文件名','w')生成txt/csv/json/py/c/cpp/h文件——"
                            "文件直接用相对路径写入当前目录即可。"
                        ),
                    },
                    "project_dir": {
                        "type": "string",
                        "description": (
                            "可选：工程子目录名。设置后代码的工作目录切换到 files_dir/<project_dir>/，"
                            "所有生成的文件、图表都集中在这个子目录里，便于多文件工程管理。"
                            "多次调用同一工程时传相同的 project_dir 即可在原有基础上增量添加文件。"
                            "仅允许字母数字下划线连字符点号（中文也可），不能含 / \\ ..，长度 ≤ 64。"
                        ),
                    },
                },
                "required": ["code"],
            },
        },
    }
]

# C compile-and-run tool
RUN_C_TOOL = {
    "type": "function",
    "function": {
        "name": "run_c",
        "description": (
            "灵力C代码编译执行——编译并运行C源码，返回真实的stdout/stderr。"
            "用 gcc 编译（默认 -Wall -std=c11 -O2），编译成功则执行二进制。"
            "源文件保存在会话文件目录，可发送给用户；可执行文件运行后自动删除。"
            "适用于：演示/教学C程序、验证算法实现、查看程序输出、检验编译警告。"
            "对方需要C代码并希望看到运行结果时，必须用此工具，不要只贴代码。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "完整可编译的C源码，必须包含 main() 函数",
                },
                "filename": {
                    "type": "string",
                    "description": "源文件名，默认 main.c。会自动加 .c 后缀。",
                },
                "stdin": {
                    "type": "string",
                    "description": "可选：传给程序的标准输入（用于交互式程序测试）",
                },
                "compile_flags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "可选：编译参数，默认 -Wall -std=c11 -O2。"
                        "支持 -O*/-W*/-std*/-D*/-I*/-l*/-f*/-g/-pthread/-pedantic"
                    ),
                },
                "timeout": {
                    "type": "integer",
                    "description": (
                        "可选：运行超时秒数，默认 360（6分钟）。"
                        "跑 benchmark 多轮取中位数时建议传 900 或更大。"
                    ),
                },
                "extra_sources": {
                    "type": "object",
                    "description": (
                        "可选：多文件C工程的附加源文件。键为文件名（仅允许 .c/.h，"
                        "且不能含路径分隔符如 / \\ ..），值为完整源代码。"
                        ".c 文件会被加入 gcc 命令行链接；.h 文件仅写入磁盘供 #include。"
                        "示例：{\"first_fit.c\": \"...\", \"common.h\": \"...\"}"
                    ),
                    "additionalProperties": {"type": "string"},
                },
                "project_dir": {
                    "type": "string",
                    "description": (
                        "可选：工程子目录名。设置后所有源文件、附加文件、可执行文件、"
                        "生成数据都进入 files_dir/<project_dir>/，避免污染会话目录。"
                        "多次调用同一工程时传相同的 project_dir 即可在原有基础上增量"
                        "添加文件。仅允许字母数字下划线连字符点号（中文也可），不能含 / \\ .."
                        "，长度 ≤ 64。"
                    ),
                },
            },
            "required": ["code"],
        },
    },
}

# Sub-agent task delegation tool
RUN_TASK_TOOL = {
    "type": "function",
    "function": {
        "name": "run_task",
        "description": (
            "派发独立子任务到工作线程——子Agent会自主完成该任务并返回结果摘要。"
            "适用于：多个独立的子任务可以并行执行，大幅提升效率。"
            "例如：同时实现多个排序/压缩算法、同时对多个数据集做分析、"
            "同时生成多个图表/文档等。"
            "每个子Agent拥有独立上下文，不会互相污染。"
            "不适用于：前后依赖的任务（后面的需要前面的结果）、简单单步操作。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": (
                        "完整的子任务描述。必须自包含——子Agent看不到主对话。"
                        "需包含：具体做什么、输入/输出规范、文件名约定、完成标准。"
                        "例如：'实现Huffman压缩算法：写huffman.c和huffman.h，"
                        "包含压缩和解压函数。写一个测试main验证正确性，"
                        "用run_c编译运行。输出压缩率和验证结果。'"
                    ),
                },
                "project_dir": {
                    "type": "string",
                    "description": (
                        "可选：工程子目录名。与父工程共享时传相同的 project_dir，"
                        "子Agent生成的文件会放在同一目录下。"
                    ),
                },
            },
            "required": ["task"],
        },
    },
}

# Parallel file reading tool (map-reduce)
READ_PARALLEL_TOOL = {
    "type": "function",
    "function": {
        "name": "read_file_parallel",
        "description": (
            "并行多线程阅读长文件——按行边界切块，多线程同时调用LLM分析每块，"
            "再把结果汇总。适合 50KB 以上的文本/代码/日志/数据/CSV文件。"
            "比单次顺序读取快 N 倍（N=线程数）。"
            "二进制文件（xlsx/docx/pdf）需先用 run_python + 对应库提取出文本再用此工具。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "filepath": {
                    "type": "string",
                    "description": "文件路径（相对路径会解析到当前会话文件目录）",
                },
                "task": {
                    "type": "string",
                    "description": (
                        "希望对文件做什么。例如：\"总结主要内容\"、"
                        "\"找出所有错误日志\"、\"统计每列数据范围\"、"
                        "\"提取所有函数定义\""
                    ),
                },
                "chunk_size": {
                    "type": "integer",
                    "description": "单块字节数，默认 16384（约16KB）。范围 2048-65536。",
                },
                "max_workers": {
                    "type": "integer",
                    "description": "并发线程数，默认 4。范围 1-8。",
                },
            },
            "required": ["filepath", "task"],
        },
    },
}

# Image generation tool
GENERATE_IMAGE_TOOL = {
    "type": "function",
    "function": {
        "name": "generate_image",
        "description": (
            "根据提示词生成一张图片。适用于用户要求生图、出图、生成海报、头像、插画、图生图、参考图片生成等场景。"
            "如果用户已经上传/发送参考图，应直接把参考图片路径填入 image 参数，不要先调用识图工具，也不要先询问怎么操作。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "图片生成提示词，描述画面内容、风格、构图和氛围。",
                },
                "size": {
                    "type": "string",
                    "description": "可选：图片尺寸，当前默认使用 2K。",
                },
                "image": {
                    "type": "string",
                    "description": "可选：参考图片URL或本地路径，用于图生图/参考图生成。",
                },
            },
            "required": ["prompt"],
        },
    },
}

# Image analysis tool
ANALYZE_IMAGE_TOOL = {
    "type": "function",
    "function": {
        "name": "analyze_image",
        "description": "识别或分析用户已经上传/发送的图片，适用于看图、识图、描述图片、图片问答等场景。",
        "parameters": {
            "type": "object",
            "properties": {
                "image_path": {
                    "type": "string",
                    "description": "图片路径或URL。用户刚发送的图片通常会在上下文中给出本地保存路径。",
                },
                "question": {
                    "type": "string",
                    "description": "希望视觉模型回答的问题，例如：你看见了什么？图里有什么文字？",
                },
            },
            "required": ["image_path"],
        },
    },
}

# All available tools (used by bot.py)
ALL_TOOLS = [GENERATE_IMAGE_TOOL, ANALYZE_IMAGE_TOOL] + RUN_PYTHON_TOOL + [RUN_C_TOOL, RUN_TASK_TOOL, READ_PARALLEL_TOOL]


class LLMBackend(ABC):
    @abstractmethod
    def chat(self, messages: list[Message], stream: bool = False) -> str | Iterator[str]:
        ...

    @abstractmethod
    def chat_with_tools(self, messages: list[Message], tools: list[dict]) -> ChatResponse:
        """Send messages with tool definitions and return structured response."""
        ...


class AnthropicBackend(LLMBackend):
    """Backend for Anthropic Claude API."""

    def __init__(self, api_key: str | None = None, model: str = "claude-sonnet-4-6"):
        import os
        import anthropic
        self.client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
        self.model = model

    def _system_block(self, system_msg: str) -> list[dict]:
        """Wrap system prompt in a cacheable content block."""
        if not system_msg:
            return []
        return [{"type": "text", "text": system_msg, "cache_control": {"type": "ephemeral"}}]

    def chat(self, messages: list[Message], stream: bool = False) -> str | Iterator[str]:
        system_parts = []
        chat_messages = []
        for m in messages:
            if m.role == "system":
                if m.content:
                    system_parts.append(m.content)
            else:
                chat_messages.append({"role": m.role, "content": m.content})
        system_msg = "\n\n".join(system_parts)

        if stream:
            def gen():
                with self.client.messages.stream(
                    model=self.model,
                    max_tokens=32768,   # Bug-fix: was 4096
                    system=self._system_block(system_msg) if system_msg else [],
                    messages=chat_messages,
                ) as s:
                    for event in s:
                        if event.type == "content_block_delta" and event.delta.type == "text_delta":
                            yield event.delta.text
            return gen()

        resp = self.client.messages.create(
            model=self.model,
            max_tokens=32768,   # Bug-fix: was 4096
            system=self._system_block(system_msg) if system_msg else [],
            messages=chat_messages,
        )
        return resp.content[0].text

    def chat_with_tools(self, messages: list[Message], tools: list[dict]) -> ChatResponse:
        # Convert OpenAI-format tools to Anthropic format
        anthropic_tools = []
        for t in tools:
            if t.get("type") == "function":
                func = t["function"]
                anthropic_tools.append({
                    "name": func["name"],
                    "description": func.get("description", ""),
                    "input_schema": {
                        "type": "object",
                        "properties": func.get("parameters", {}).get("properties", {}),
                        "required": func.get("parameters", {}).get("required", []),
                    },
                })

        system_parts = []
        api_messages = []
        for m in messages:
            if m.role == "system":
                if m.content:
                    system_parts.append(m.content)
            elif m.role == "tool":
                api_messages.append({
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": m.tool_call_id,
                        "content": m.content or "",
                    }],
                })
            elif m.role == "assistant" and m.tool_calls:
                content_blocks = []
                if m.content:
                    content_blocks.append({"type": "text", "text": m.content})
                for tc in m.tool_calls:
                    content_blocks.append({
                        "type": "tool_use",
                        "id": tc.id,
                        "name": tc.name,
                        "input": tc.arguments,
                    })
                api_messages.append({"role": "assistant", "content": content_blocks})
            else:
                api_messages.append({"role": m.role, "content": m.content or ""})

        system_msg = "\n\n".join(system_parts)
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=32768,   # Bug-fix: 4096 was too small for tool_use JSON payloads
            system=self._system_block(system_msg) if system_msg else [],
            messages=api_messages,
            tools=anthropic_tools,
        )

        content_text = None
        tool_calls = []
        for block in resp.content:
            if block.type == "text":
                content_text = (content_text or "") + block.text
            elif block.type == "tool_use":
                tool_calls.append(ToolCall(
                    id=block.id,
                    name=block.name,
                    arguments=block.input,
                ))

        return ChatResponse(
            content=content_text,
            tool_calls=tool_calls if tool_calls else None,
            stop_reason=resp.stop_reason,
        )


class OpenAICompatBackend(LLMBackend):
    """Backend for OpenAI-compatible APIs (OpenAI, DeepSeek, ollama/vllm, etc.)."""

    def __init__(self, api_key: str = "not-needed", base_url: str = "http://localhost:11434/v1",
                 model: str = "llama3"):
        import os
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"), base_url=base_url)
        self.model = model

    def chat(self, messages: list[Message], stream: bool = False) -> str | Iterator[str]:
        api_messages = [{"role": m.role, "content": m.content} for m in messages]

        if stream:
            def gen():
                resp = self.client.chat.completions.create(
                    model=self.model, messages=api_messages, max_tokens=16384, stream=True
                )
                for chunk in resp:
                    if chunk.choices[0].delta.content:
                        yield chunk.choices[0].delta.content
            return gen()

        resp = self.client.chat.completions.create(
            model=self.model, messages=api_messages, max_tokens=16384
        )
        return resp.choices[0].message.content or ""

    def chat_with_tools(self, messages: list[Message], tools: list[dict]) -> ChatResponse:
        api_messages = []
        for m in messages:
            msg_dict: dict = {"role": m.role}
            if m.content is not None:
                msg_dict["content"] = m.content
            if m.tool_calls is not None:
                msg_dict["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": json.dumps(tc.arguments, ensure_ascii=False)},
                    }
                    for tc in m.tool_calls
                ]
            if m.tool_call_id is not None:
                msg_dict["tool_call_id"] = m.tool_call_id
            if m.name is not None:
                msg_dict["name"] = m.name
            api_messages.append(msg_dict)

        resp = self.client.chat.completions.create(
            model=self.model,
            messages=api_messages,
            tools=tools,
            max_tokens=16384,    # Bug-fix: was 4096; DeepSeek hard limit is 8192
        )
        choice = resp.choices[0]
        msg = choice.message

        tool_calls = None
        if msg.tool_calls:
            parsed = []
            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments) if isinstance(tc.function.arguments, str) else tc.function.arguments
                except (json.JSONDecodeError, TypeError) as e:
                    # Bug-fix: malformed JSON (almost always caused by max_tokens truncation).
                    # Instead of silently dropping the call (which makes the bot appear to do
                    # nothing), convert it into a synthetic error ToolCall so the model sees the
                    # failure and can retry or explain.
                    import time as _time
                    try:
                        from log_store import op_log, OpLogEntry
                        op_log.add(OpLogEntry(
                            timestamp=_time.time(), session_id="(backend)",
                            op_type="tool_call_dropped", tool_name=tc.function.name,
                            summary="工具参数JSON解析失败（很可能是max_tokens截断）",
                            detail=(
                                f"error: {e}\n"
                                f"arguments前200字符:\n{str(tc.function.arguments)[:200]}"
                            ),
                            result_ok=False, elapsed_ms=0,
                        ))
                    except Exception:
                        pass
                    # Return a synthetic error-bearing ToolCall so the loop can feed it back
                    parsed.append(ToolCall(
                        id=tc.id, name=tc.function.name,
                        arguments={"_parse_error": f"JSON malformed (likely truncated): {e}"},
                    ))
                    continue
                parsed.append(ToolCall(id=tc.id, name=tc.function.name, arguments=args))
            if parsed:
                tool_calls = parsed

        return ChatResponse(
            content=msg.content,
            tool_calls=tool_calls,
            stop_reason=choice.finish_reason,
        )


def create_backend(provider: str = "anthropic", **kwargs) -> LLMBackend:
    """Factory: create a backend by provider name."""
    if provider == "anthropic":
        return AnthropicBackend(**kwargs)
    elif provider in ("openai", "ollama", "openai-compat"):
        return OpenAICompatBackend(**kwargs)
    else:
        raise ValueError(f"Unknown provider: {provider}")
