"""Read the restricted AgriDialogue tables in place. No data ships with this repository."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path


csv.field_size_limit(10**9)


def read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_studio(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def norm(text: str) -> str:
    return " ".join((text or "").lower().split())


def opener(record: dict) -> str:
    turns = record.get("turns") or []
    return (turns[0].get("text") or "") if turns else ""


def training_dialogues(studio: list[dict], bench_dialogues: list[dict], bench_turns: list[dict]) -> list[dict]:
    """Drop every bench record, and any dialogue whose opening question matches a bench opening."""
    ids = {row["dialogue_id"] for row in bench_dialogues}
    openings = {norm(t["text"]) for t in bench_turns if t["role"] == "user" and t["stage"] == "S1"}
    openings |= {norm(row["problem_in_own_words"]) for row in bench_dialogues}
    return [
        r for r in studio
        if r.get("kind") == "farmer_case"
        and r.get("id") not in ids
        and opener(r)
        and norm(opener(r)) not in openings
        and norm((r.get("farmerLayer") or {}).get("problem_in_own_words", "")) not in openings
    ]


SPEAKER = re.compile(r"\b(Expert|Farmer|Unclear)\s*:", re.I)


def speaker_turns(text: str) -> list[tuple[str, str]]:
    parts = SPEAKER.split(text or "")
    return [(parts[i].lower(), parts[i + 1].strip()) for i in range(1, len(parts) - 1, 2)]


def questions(text: str) -> list[str]:
    return [q.strip() for q in re.findall(r"[^.?!\n]+\?", text)]


def field_conversations(reviews: list[dict], cases: list[dict]) -> list[dict]:
    """Reviewed interviews that have English text. Nearly all still await approval, so trust is recorded."""
    types = {c["release_id"]: c for c in cases}
    out = []
    for row in reviews:
        text = row["english_conversation"].strip()
        case = types.get(row["release_id"])
        if not text or not case or not case["decision_type"]:
            continue
        turns = speaker_turns(text)
        expert = [q for who, said in turns if who == "expert" for q in questions(said)]
        farmer = [q for who, said in turns if who == "farmer" for q in questions(said)]
        rules = set(row["failed_rules"].split("|"))
        out.append({
            "id": row["release_id"], "text": text, "crop": case["crop"], "decision_type": case["decision_type"],
            "trust": "field_approved" if row["verdict"] == "approve" else "not_approved",
            "expert_questions": expert,
            # Speaker labels are sometimes swapped by the transcriber, so the expert must ask more than the farmer.
            "good_for_questions": len(expert) > len(farmer) and not rules & {"reads_question", "no_probing"},
        })
    return out
