"""Fail if data files, upload calls, keys or personal paths enter the repository."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP = {".git", "__pycache__", ".pytest_cache", ".venv", "build"}
BLOCKED = {".csv", ".jsonl", ".parquet", ".wav", ".ogg", ".mp3", ".jpg", ".png", ".db", ".sqlite", ".env"}
BAD = re.compile("|".join([
    "push_to" + "_hub", "upload" + "_folder", "Hf" + r"Api\(",
    r"[A-Z]:\\Users\\", r"\b\d{8,10}:[A-Za-z0-9_-]{35}\b", r"AIza[\w-]{30,}", r"gh[pousr]_\w{30,}",
    r"BEGIN [A-Z ]*PRIVATE KEY", r"(?:\+251|\b09)\d{8}\b",
]))


def test_repository_is_clean():
    problems = []
    for path in ROOT.rglob("*"):
        parts = path.relative_to(ROOT).parts
        if not path.is_file() or any(p in SKIP or p.endswith(".egg-info") for p in parts):
            continue
        if path.suffix.lower() in BLOCKED or path.name == ".env" or path.stat().st_size > 1_000_000:
            problems.append(f"blocked file: {path.name}")
        elif match := BAD.search(path.read_text(encoding="utf-8", errors="replace")):
            problems.append(f"{path.name}: {match.group()[:20]}")
    assert not problems, problems
