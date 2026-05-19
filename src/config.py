"""Shared path and environment configuration for XiaoHuChat."""

from __future__ import annotations

import os

from dotenv import load_dotenv

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(ROOT_DIR, "src")
WEB_DIR = os.path.join(ROOT_DIR, "web")
LOCAL_ENV_DIR = os.environ.get("XIAOHU_LOCAL_ENV_DIR", os.path.join(ROOT_DIR, "XiaoHu_local_env"))

load_dotenv(os.path.join(LOCAL_ENV_DIR, ".env"))
load_dotenv(os.path.join(ROOT_DIR, ".env"), override=False)


def env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "")
    if raw == "":
        return default
    return int(raw)


def env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "")
    if raw == "":
        return default
    return float(raw)


IMAGES_DIR = os.environ.get("IMAGES_DIR", os.path.join(LOCAL_ENV_DIR, "images"))
FILES_DIR = os.environ.get("FILES_DIR", os.path.join(LOCAL_ENV_DIR, "files"))
LOG_DIR = os.environ.get("LOG_DIR", os.path.join(LOCAL_ENV_DIR, "logs"))
PUBLIC_URL = os.environ.get("PUBLIC_URL", "http://localhost:8000")
NAPCAT_DIR = os.environ.get(
    "NAPCAT_DIR",
    os.path.join(LOCAL_ENV_DIR, "NapCat.Shell.Windows.OneKey", "NapCat.Shell"),
)
CHARACTER_PATH = os.path.join(ROOT_DIR, "character.txt")
STEM_DOCX_GUIDELINES_PATH = os.path.join(ROOT_DIR, "stem_docx_guidelines.md")

ALLOWED_ORIGINS = [
    o.strip()
    for o in os.environ.get(
        "ALLOWED_ORIGINS",
        "http://localhost:8000,http://127.0.0.1:8000",
    ).split(",")
    if o.strip()
]

IMAGE_MAX_AGE_HOURS = env_int("IMAGE_MAX_AGE_HOURS", 24)
IMAGE_MAX_COUNT = env_int("IMAGE_MAX_COUNT", 0)
IMAGE_CLEANUP_INTERVAL = env_int("IMAGE_CLEANUP_INTERVAL", 3600)
FILE_MAX_SIZE_MB = env_int("FILE_MAX_SIZE_MB", 10)
FILE_CHUNK_THRESHOLD_KB = env_int("FILE_CHUNK_THRESHOLD_KB", 700)

MASTER_QQ = env_int("MASTER_QQ", 0)
MASTER_NICK = os.environ.get("MASTER_NICK", "")

PROVIDER = os.environ.get("PROVIDER", "openai")
MODEL = os.environ.get("MODEL", "")
BASE_URL = os.environ.get("BASE_URL", "")
API_KEY = os.environ.get("API_KEY", "")

NAPCAT_URL = os.environ.get("NAPCAT_URL", "http://localhost:3000")
CQ_IMAGE_MODE = os.environ.get("CQ_IMAGE_MODE", "url").strip().lower()

ARK_API_KEY = os.environ.get("ARK_API_KEY", "")
DOUBAO_IMAGE_MODEL = os.environ.get("DOUBAO_IMAGE_MODEL", "")
DOUBAO_VISION_MODEL = os.environ.get("DOUBAO_VISION_MODEL", "")

SANDBOX_WORKERS = env_int("SANDBOX_WORKERS", 3)
SANDBOX_MAX_TASKS_PER_WORKER = env_int("SANDBOX_MAX_TASKS_PER_WORKER", 20)
SANDBOX_READY_TIMEOUT = env_float("SANDBOX_READY_TIMEOUT", 30.0)
