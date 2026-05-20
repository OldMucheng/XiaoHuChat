#!/usr/bin/env python3
"""CLI entry point for the 小狐 chatbot."""

import argparse
import os
import sys

from config import CHARACTER_PATH
from bot import ChatBot


def main():
    parser = argparse.ArgumentParser(description="可配置人设对话机器人")
    parser.add_argument("--character", default=CHARACTER_PATH, help="角色配置文件路径")
    parser.add_argument("--provider", default="openai", choices=["anthropic", "openai", "ollama"],
                        help="LLM 后端 (default: openai)")
    parser.add_argument("--model", default=None, help="模型名称")
    parser.add_argument("--base-url", default=None, help="API 地址 (OpenAI-compatible)")
    parser.add_argument("--api-key", default=None, help="API Key")
    parser.add_argument("--no-stream", action="store_true", help="禁用流式输出")
    args = parser.parse_args()

    # Build backend kwargs
    backend_kwargs = {}
    if args.model:
        backend_kwargs["model"] = args.model
    if args.base_url:
        backend_kwargs["base_url"] = args.base_url
    if args.api_key:
        backend_kwargs["api_key"] = args.api_key

    # Default model if not specified
    if not backend_kwargs.get("model"):
        if args.provider == "anthropic":
            backend_kwargs["model"] = "claude-sonnet-4-6"
        else:
            backend_kwargs["model"] = "gpt-4o-mini"

    # Default base_url for ollama
    if args.provider == "ollama" and "base_url" not in backend_kwargs:
        backend_kwargs["base_url"] = "http://localhost:11434/v1"

    # Check API key
    if args.provider == "anthropic":
        env_key = os.environ.get("ANTHROPIC_API_KEY")
        if not args.api_key and not env_key:
            print("错误：请设置 ANTHROPIC_API_KEY 环境变量或使用 --api-key 参数")
            sys.exit(1)
    elif args.provider == "openai" and not args.api_key:
        env_key = os.environ.get("OPENAI_API_KEY")
        if not env_key:
            print("错误：请设置 OPENAI_API_KEY 环境变量或使用 --api-key 参数")
            sys.exit(1)

    # Create bot
    bot = ChatBot(
        character_path=args.character,
        provider=args.provider,
        **backend_kwargs,
    )

    print(f"\n{'='*50}")
    print(f"  {bot.character.name} 已就绪～")
    print(f"  模型：{backend_kwargs['model']}")
    print(f"  输入 /reset 重置对话，/exit 退出")
    print(f"{'='*50}\n")

    # Greeting
    print(f"🐾 {bot.character.name}: ", end="", flush=True)
    stream = not args.no_stream
    if stream:
        for token in bot.chat_stream(
            bot.character.greeting_instruction
        ):
            print(token, end="", flush=True)
        print()
    else:
        greeting = bot.chat(bot.character.greeting_instruction)
        print(greeting)
    print()

    # Main loop
    while True:
        try:
            user_input = input("💬 你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print(f"\n呼呼～{bot.character.user_reference}下次再来找{bot.character.self_reference}玩哦～")
            break

        if not user_input:
            continue

        if user_input == "/exit":
            print(f"呼呼～{bot.character.user_reference}拜拜！下次记得带{bot.character.favorite_food}来看{bot.character.self_reference}～")
            break

        if user_input == "/reset":
            bot.reset()
            print(f"{bot.character.reset_message}\n")
            continue

        print(f"🐾 {bot.character.name}: ", end="", flush=True)
        try:
            if stream:
                for token in bot.chat_stream(user_input):
                    print(token, end="", flush=True)
                print()
            else:
                response = bot.chat(user_input)
                print(response)
        except Exception as e:
            print(f"\n（{bot.character.self_reference}的灵力突然不稳定了……错误：{e}）")
        print()


if __name__ == "__main__":
    main()
