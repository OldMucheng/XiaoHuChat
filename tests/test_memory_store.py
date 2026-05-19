import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from memory_store import MemoryStore


def test_sqlite_persistence_recalls_fact(tmp_path):
    db_path = tmp_path / "memory.sqlite3"
    store = MemoryStore(path=str(db_path), namespace="user:1")
    store.add("user", "我叫张三")

    restored = MemoryStore(path=str(db_path), namespace="user:1")
    results = restored.search("我叫什么", exclude_last=0)

    assert any("张三" in item["content"] for item in results)


def test_fact_queries_recall_name_and_birthday(tmp_path):
    db_path = tmp_path / "memory.sqlite3"
    store = MemoryStore(path=str(db_path), namespace="user:1")
    store.add("user", "我叫张三")
    store.add("user", "我的生日是5月20日")

    name_results = store.search("我叫什么", exclude_last=6)
    birthday_results = store.search("你记得我的生日吗", exclude_last=6)

    assert any("张三" in item["content"] for item in name_results)
    assert any("5月20日" in item["content"] for item in birthday_results)


def test_clear_only_current_namespace(tmp_path):
    db_path = tmp_path / "memory.sqlite3"
    first = MemoryStore(path=str(db_path), namespace="user:1")
    second = MemoryStore(path=str(db_path), namespace="user:2")
    first.add("user", "我叫张三")
    second.add("user", "我叫李四")

    first.clear()

    reloaded_first = MemoryStore(path=str(db_path), namespace="user:1")
    reloaded_second = MemoryStore(path=str(db_path), namespace="user:2")

    assert reloaded_first.search("我叫什么", exclude_last=0) == []
    assert any("李四" in item["content"] for item in reloaded_second.search("我叫什么", exclude_last=0))
