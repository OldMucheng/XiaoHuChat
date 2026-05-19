"""One-click launcher for NapCatQQ + Bot Server."""

import os
import sys
import time
import subprocess

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(ROOT, "src")
LOCAL_ENV_DIR = os.environ.get(
    "XIAOHU_LOCAL_ENV_DIR",
    os.path.join(ROOT, "XiaoHu_local_env"),
)
NAPCAT_DIR = os.environ.get(
    "NAPCAT_DIR",
    os.path.join(LOCAL_ENV_DIR, "NapCat.Shell.Windows.OneKey", "NapCat.Shell"),
)

def run_detached(cmd, cwd=None, env=None, title=""):
    """Launch a process in a new console window."""
    kwargs = {}
    if cwd:
        kwargs["cwd"] = cwd
    if env:
        kwargs["env"] = env
    if sys.platform == "win32":
        # CREATE_NEW_CONSOLE opens a separate window
        kwargs["creationflags"] = subprocess.CREATE_NEW_CONSOLE
    return subprocess.Popen(cmd, **kwargs)


def mask_qq_number(value: str) -> str:
    qq = str(value or "").strip()
    if len(qq) <= 4:
        return "已配置"
    return f"{qq[:3]}****{qq[-3:]}"


def main():
    # Load .env for QQ_NUMBER
    qq_number = ""
    env_path = os.path.join(LOCAL_ENV_DIR, ".env")
    if not os.path.exists(env_path):
        fallback_env = os.path.join(ROOT, ".env")
        if os.path.exists(fallback_env):
            env_path = fallback_env
    if os.path.exists(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith("QQ_NUMBER="):
                    qq_number = line.split("=", 1)[1].strip()

    print()
    print("  ========================================")
    print("       小狐 ChatBot 一键启动")
    print("  ========================================")
    print()

    # ---- Check Python ----
    print("[1/4] 检查环境...")

    # ---- Install deps ----
    print("[2/4] 安装依赖...")
    req = os.path.join(ROOT, "requirements.txt")
    subprocess.run([sys.executable, "-m", "pip", "install", "-r", req, "-q"])

    env = os.environ.copy()
    env.setdefault("XIAOHU_LOCAL_ENV_DIR", LOCAL_ENV_DIR)

    # ---- Start Bot Server ----
    print("[3/4] 启动 Bot 服务...")
    run_detached([sys.executable, "server.py"], cwd=SRC_DIR, env=env, title="BotServer")
    print("      端口 8000")

    # ---- Start NapCatQQ ----
    print("[4/4] 启动 NapCatQQ...")
    launcher = os.path.join(NAPCAT_DIR, "launcher.bat")
    if os.path.exists(launcher):
        napcat_cmd = ["cmd", "/c", "launcher.bat"]
        if qq_number:
            napcat_cmd.append("-q")
            napcat_cmd.append(qq_number)
            print(f"      快速登录 QQ {mask_qq_number(qq_number)}")
        else:
            print("      NapCatQQ 启动中 (需扫码登录)")
        run_detached(napcat_cmd, cwd=NAPCAT_DIR, title="NapCatQQ")
    else:
        print(f"      [警告] 未找到: {launcher}")

    # ---- Wait ----
    time.sleep(2)
    print()
    print("  ========================================")
    print("        启动完成")
    print("  ========================================")
    print()
    print("   Bot 服务:   http://localhost:8000")
    print("   NapCat:     http://localhost:6099")
    if qq_number:
        print(f"   QQ 快速登录: {mask_qq_number(qq_number)}")
    print()
    print("  ========================================")
    print()

    # Open browser
    import webbrowser
    webbrowser.open("http://localhost:8000")

    input("按 Enter 退出...")


if __name__ == "__main__":
    main()
