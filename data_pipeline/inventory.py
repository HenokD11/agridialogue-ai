"""Count AgriDialogue field cases, studio dialogues, and sent-back reviews in place."""

from __future__ import annotations

import argparse
import csv
import json
import tempfile
from collections import Counter
from pathlib import Path

# Longer prefixes first so removed_conversation_audio is not counted as conversation audio.
ITEM_KINDS = (
    "removed_conversation_audio",
    "conversation_audio",
    "debrief_audio",
    "photo",
    "video",
    "document",
)


def default_data_root() -> Path:
    return Path(__file__).resolve().parent.parent / "data"


def item_kind(filename: str) -> str:
    for kind in ITEM_KINDS:
        if filename.startswith(kind):
            return kind
    return "other"


def _counter(counts: Counter[str]) -> dict[str, int]:
    return dict(counts.most_common())


def inventory_field_cases(field_cases: Path) -> dict:
    """ponytail: one directory level per case; files nested further are ignored."""
    summary = {
        "cases": 0,
        "test_cases": 0,
        "files": {},
        "by_prefix": {},
        "with_conversation_debrief_and_photos": 0,
        "missing_conversation_audio": 0,
        "missing_debrief_audio": 0,
        "missing_photo_bundle": 0,
    }
    if not field_cases.is_dir():
        summary["missing"] = True
        return summary

    files: Counter[str] = Counter()
    prefixes: Counter[str] = Counter()
    for case_dir in field_cases.iterdir():
        if not case_dir.is_dir():
            continue
        summary["cases"] += 1
        prefix = case_dir.name.split("-", 1)[0]
        prefixes[prefix] += 1
        if prefix.upper() == "TEST":
            summary["test_cases"] += 1
        kinds: Counter[str] = Counter()
        for path in case_dir.iterdir():
            if path.is_file():
                kind = item_kind(path.name)
                kinds[kind] += 1
                files[kind] += 1
        has_conversation = kinds["conversation_audio"] > 0
        has_debrief = kinds["debrief_audio"] > 0
        photos_ok = kinds["photo"] >= 2 or (kinds["photo"] >= 1 and kinds["video"] >= 1)
        if has_conversation and has_debrief and photos_ok:
            summary["with_conversation_debrief_and_photos"] += 1
        if not has_conversation:
            summary["missing_conversation_audio"] += 1
        if not has_debrief:
            summary["missing_debrief_audio"] += 1
        if not photos_ok:
            summary["missing_photo_bundle"] += 1
    summary["files"] = _counter(files)
    summary["by_prefix"] = _counter(prefixes)
    return summary


def _latest_studio_file(cases_dir: Path) -> Path | None:
    if not cases_dir.is_dir():
        return None
    files = sorted(cases_dir.glob("decision-studio-cases-*.jsonl"))
    return files[-1] if files else None


def inventory_studio(cases_dir: Path) -> dict:
    path = _latest_studio_file(cases_dir)
    summary = {
        "file": path.name if path else None,
        "cases": 0,
        "unreadable_lines": 0,
        "by_kind": {},
        "by_status": {},
        "by_crop": {},
        "clarify_turns": 0,
        "advise_turns": 0,
        "cases_with_clarify": 0,
        "cases_with_unsafe_advice": 0,
    }
    if path is None:
        summary["missing"] = True
        return summary

    by_kind: Counter[str] = Counter()
    by_status: Counter[str] = Counter()
    by_crop: Counter[str] = Counter()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                summary["unreadable_lines"] += 1
                continue
            summary["cases"] += 1
            by_kind[str(row.get("kind") or "(unset)")] += 1
            by_status[str(row.get("status") or "(unset)")] += 1
            crop = str((row.get("metadata") or {}).get("crop") or "").strip()
            by_crop[crop or "(unset)"] += 1
            unsafe = str((row.get("expertLayer") or {}).get("unsafeRecommendations") or "").strip()
            if unsafe:
                summary["cases_with_unsafe_advice"] += 1
            saw_clarify = False
            for turn in row.get("turns") or []:
                if turn.get("role") != "assistant":
                    continue
                intent = turn.get("intent")
                if intent == "clarify":
                    summary["clarify_turns"] += 1
                    saw_clarify = True
                elif intent == "advise":
                    summary["advise_turns"] += 1
            if saw_clarify:
                summary["cases_with_clarify"] += 1
    summary["by_kind"] = _counter(by_kind)
    summary["by_status"] = _counter(by_status)
    summary["by_crop"] = _counter(by_crop)
    return summary


def inventory_reviews(reviews_dir: Path) -> dict:
    """Count review verdicts from reviews.csv. Does not keep farmer text."""
    path = reviews_dir / "reviews.csv"
    summary = {
        "file": None,
        "cases": 0,
        "sent_back": 0,
        "by_verdict": {},
        "by_status": {},
        "failed_rules": {},
    }
    if not path.is_file():
        summary["missing"] = True
        return summary

    summary["file"] = path.name
    verdicts: Counter[str] = Counter()
    statuses: Counter[str] = Counter()
    rules: Counter[str] = Counter()
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            summary["cases"] += 1
            verdict = (row.get("verdict") or "").strip() or "(unset)"
            status = (row.get("status") or "").strip() or "(unset)"
            verdicts[verdict] += 1
            statuses[status] += 1
            if verdict != "send_back":
                continue
            for rule in (row.get("failed_rules") or "").split(";"):
                rule = rule.strip()
                if rule:
                    rules[rule] += 1
    summary["by_verdict"] = _counter(verdicts)
    summary["by_status"] = _counter(statuses)
    summary["sent_back"] = verdicts["send_back"]
    summary["failed_rules"] = _counter(rules)
    return summary


def build_inventory(data_root: Path) -> dict:
    data_root = data_root.resolve()
    return {
        "data_root": str(data_root),
        "found": data_root.is_dir(),
        "field_cases": inventory_field_cases(data_root / "field-cases"),
        "studio": inventory_studio(data_root / "cases"),
        "reviews": inventory_reviews(data_root / "case-reviews"),
    }


def _pairs(counts: dict[str, int]) -> str:
    if not counts:
        return "none"
    return ", ".join(f"{name} {count}" for name, count in counts.items())


def format_report(report: dict) -> str:
    field = report["field_cases"]
    studio = report["studio"]
    reviews = report["reviews"]
    lines = [f"Data: {report['data_root']}", ""]
    if not report["found"]:
        lines.append("Data directory was not found.")
        return "\n".join(lines)

    lines.append("Field cases")
    lines.append(f"  folders: {field['cases']} ({field['test_cases']} test)")
    lines.append(f"  files: {_pairs(field['files'])}")
    lines.append(
        "  with conversation, debrief, and photos: "
        f"{field['with_conversation_debrief_and_photos']}"
    )
    lines.append(f"  missing conversation audio: {field['missing_conversation_audio']}")
    lines.append(f"  missing debrief audio: {field['missing_debrief_audio']}")
    lines.append(f"  missing photo bundle: {field['missing_photo_bundle']}")
    lines.append("  by prefix:")
    for prefix, count in field["by_prefix"].items():
        lines.append(f"    {prefix} {count}")

    lines.extend(["", "Studio dialogues"])
    if studio.get("missing"):
        lines.append("  no decision-studio-cases jsonl")
    else:
        lines.append(f"  file: {studio['file']}")
        lines.append(f"  cases: {studio['cases']}")
        if studio["unreadable_lines"]:
            lines.append(f"  unreadable lines: {studio['unreadable_lines']}")
        lines.append(f"  by kind: {_pairs(studio['by_kind'])}")
        lines.append(f"  by status: {_pairs(studio['by_status'])}")
        lines.append(f"  by crop: {_pairs(studio['by_crop'])}")
        lines.append(
            f"  clarify turns: {studio['clarify_turns']} in {studio['cases_with_clarify']} cases"
        )
        lines.append(f"  advise turns: {studio['advise_turns']}")
        lines.append(f"  cases with unsafe advice noted: {studio['cases_with_unsafe_advice']}")

    lines.extend(["", "Sent back"])
    if reviews.get("missing"):
        lines.append("  no case-reviews/reviews.csv")
    else:
        lines.append(f"  file: {reviews['file']}")
        lines.append(f"  review verdict send back: {reviews['sent_back']} of {reviews['cases']}")
        lines.append(f"  by verdict: {_pairs(reviews['by_verdict'])}")
        lines.append(f"  by workflow status: {_pairs(reviews['by_status'])}")
        lines.append("  failed rules on send-back cases:")
        for rule, count in reviews["failed_rules"].items():
            lines.append(f"    {rule} {count}")
    return "\n".join(lines)


def _self_check() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        complete = root / "field-cases" / "TEST-AA-001"
        complete.mkdir(parents=True)
        (complete / "conversation_audio-1-x.oga").write_bytes(b"a")
        (complete / "removed_conversation_audio-1-x.oga").write_bytes(b"a")
        (complete / "debrief_audio-1-x.oga").write_bytes(b"a")
        (complete / "photo-1-x.jpg").write_bytes(b"a")
        (complete / "photo-2-x.jpg").write_bytes(b"a")
        thin = root / "field-cases" / "SEK-AB-002"
        thin.mkdir()
        (thin / "photo-1-x.jpg").write_bytes(b"a")
        (thin / "notes.txt").write_text("x", encoding="utf-8")

        studio = root / "cases"
        studio.mkdir()
        row = {
            "kind": "h_bench",
            "status": "l2_agreed",
            "metadata": {"crop": "teff"},
            "expertLayer": {"unsafeRecommendations": "do not apply"},
            "turns": [
                {"role": "user", "text": "rate?"},
                {"role": "assistant", "intent": "clarify", "text": "labelled?"},
                {"role": "assistant", "intent": "advise", "text": "do not apply"},
            ],
        }
        (studio / "decision-studio-cases-2026-01-01.jsonl").write_text(
            json.dumps(row) + "\nnot json\n",
            encoding="utf-8",
        )
        reviews = root / "case-reviews"
        reviews.mkdir()
        (reviews / "reviews.csv").write_text(
            "case_code,expert,status,verdict,failed_rules,farmer_name,what_happened\n"
            "WEL-AM-001,Ada,submitted,send_back,too_short; split_sitting,Secret Farmer,private story\n"
            "WEL-AM-002,Ada,sent_back,send_back,too_short,Other Farmer,private story\n"
            "WEL-AM-003,Ada,submitted,approve,,Third Farmer,private story\n",
            encoding="utf-8",
        )

        report = build_inventory(root)
        field = report["field_cases"]
        assert field["cases"] == 2
        assert field["test_cases"] == 1
        assert field["files"]["conversation_audio"] == 1
        assert field["files"]["removed_conversation_audio"] == 1
        assert field["files"]["other"] == 1
        assert field["with_conversation_debrief_and_photos"] == 1
        assert field["missing_conversation_audio"] == 1
        assert report["studio"]["cases"] == 1
        assert report["studio"]["unreadable_lines"] == 1
        assert report["studio"]["clarify_turns"] == 1
        assert report["studio"]["cases_with_clarify"] == 1
        assert report["studio"]["advise_turns"] == 1
        assert report["studio"]["cases_with_unsafe_advice"] == 1
        assert report["studio"]["by_crop"]["teff"] == 1
        assert report["reviews"]["cases"] == 3
        assert report["reviews"]["sent_back"] == 2
        assert report["reviews"]["by_status"]["sent_back"] == 1
        assert report["reviews"]["failed_rules"]["too_short"] == 2
        assert report["reviews"]["failed_rules"]["split_sitting"] == 1
        text = format_report(report)
        assert "TEST 1" in text
        assert "send back: 2 of 3" in text
        assert "do not apply" not in text
        assert "Secret Farmer" not in text
        assert "private story" not in text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inventory AgriDialogue data in place.")
    parser.add_argument("--data", type=Path, default=default_data_root())
    parser.add_argument("--json", action="store_true", help="Print the inventory as JSON.")
    parser.add_argument("--check", action="store_true", help="Run the fixture check and exit.")
    args = parser.parse_args(argv)
    if args.check:
        _self_check()
        print("check ok")
        return 0
    report = build_inventory(args.data)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
