"""Build a de-identified, deduplicated release copy of the field-case data.

The raw archive is read only. Names, voice, photos, video, and precise location
stay out of the release. The case-code map stays in the restricted reports folder.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

SERVER = Path(__file__).resolve().parent.parent
DATA = SERVER / "data"
REPORTS = SERVER / "reports"
RELEASE = DATA / "release-deidentified"
RESTRICTED = REPORTS / "release_restricted"
TRANSCRIPTS = REPORTS / "field_case_transcripts_final.csv"
DUP_AUDIO = REPORTS / "field_case_duplicate_audio.csv"
STUDIO = DATA / "cases" / "decision-studio-cases-2026-09-04T17-59-54.jsonl"
REVIEWS = DATA / "case-reviews" / "reviews.json"

CASE_CODE = re.compile(r"\b[A-Z]{2,8}-[A-Z]{2,5}-\d{2,4}\b")
PHONE = re.compile(r"(?<!\d)(?:\+?251|0)?[\s\-]?9\d(?:[\s\-]?\d){7}(?!\d)")
EMAIL = re.compile(r"\b[\w.+-]+@[\w.-]+\.\w+\b")
COORD = re.compile(r"\b-?\d{1,3}\.\d{4,}\s*[, ]\s*-?\d{1,3}\.\d{4,}\b")
SPACE = re.compile(r"\s+")

csv.field_size_limit(min(sys.maxsize, 50_000_000))


def norm(text: str) -> str:
    return SPACE.sub(" ", (text or "").strip().lower())


def clean_language(value: str) -> str:
    text = (value or "").strip()
    if "amhar" in text.lower() or "amahar" in text.lower():
        return "Amharic"
    text = re.split(r"\bDATE\b|\bEXPERT\b|\bFARMER\b", text, flags=re.IGNORECASE)[0]
    return text.strip(" .")


def compile_mask(phrases: list[str]) -> re.Pattern[str] | None:
    parts = []
    seen = set()
    for phrase in sorted({item.strip() for item in phrases if item and len(item.strip()) >= 4}, key=len, reverse=True):
        key = phrase.lower()
        if key in seen:
            continue
        seen.add(key)
        parts.append(rf"(?<!\w){re.escape(phrase)}(?!\w)")
    if not parts:
        return None
    return re.compile("|".join(parts), re.IGNORECASE)


def mask_text(text: str, phrases: list[str] | re.Pattern[str] | None) -> str:
    masked = text or ""
    pattern = phrases if isinstance(phrases, re.Pattern) else compile_mask(phrases or [])
    if pattern is not None:
        masked = pattern.sub("[removed]", masked)
    masked = CASE_CODE.sub("[case]", masked)
    masked = PHONE.sub("[phone]", masked)
    masked = EMAIL.sub("[email]", masked)
    masked = COORD.sub("[location]", masked)
    return masked


def phrases_for(case: sqlite3.Row, expert_name: str) -> list[str]:
    phrases = []
    farmer = (case["farmer_name"] or "").strip()
    if farmer:
        phrases.append(farmer)
        phrases.extend(part for part in re.split(r"\s+", farmer) if len(part) >= 4)
    for value in (case["kebele"], case["woreda"], case["case_code"], expert_name):
        if value and str(value).strip():
            phrases.append(str(value).strip())
    return phrases


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def add(self, item: str) -> None:
        self.parent.setdefault(item, item)

    def find(self, item: str) -> str:
        self.add(item)
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: str, right: str) -> None:
        root_left, root_right = self.find(left), self.find(right)
        if root_left != root_right:
            self.parent[root_right] = root_left


def load_transcripts() -> list[dict[str, str]]:
    with TRANSCRIPTS.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def connect() -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{(DATA / 'advisory_bot.db').as_posix()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def eligible_cases(con: sqlite3.Connection) -> list[sqlite3.Row]:
    return list(
        con.execute(
            """
            SELECT c.*, e.full_name AS expert_name, s.title AS scenario_title,
                   s.text AS scenario_text, s.crop, s.agroecology, s.decision_type
            FROM fc_cases c
            LEFT JOIN fc_experts e ON e.id = c.expert_id
            LEFT JOIN fc_scenarios s ON s.scenario_id = c.scenario_id
            WHERE COALESCE(c.is_test, 0) = 0
              AND c.case_code NOT LIKE 'TEST%'
              AND c.case_code NOT LIKE 'PRACTICE%'
              AND c.status IN ('submitted', 'accepted')
              AND c.consent_voice = 1
            ORDER BY c.case_code
            """
        )
    )


def audio_ids(con: sqlite3.Connection, kind: str) -> dict[str, list[str]]:
    found: dict[str, list[str]] = defaultdict(list)
    for row in con.execute(
        """
        SELECT c.case_code, i.file_unique_id
        FROM fc_items i
        JOIN fc_cases c ON c.id = i.case_id
        WHERE i.kind = ? AND i.file_unique_id IS NOT NULL AND i.file_unique_id != ''
        """,
        (kind,),
    ):
        found[row["file_unique_id"]].append(row["case_code"])
    return found


def sha_groups(con: sqlite3.Connection) -> dict[str, list[str]]:
    if not DUP_AUDIO.is_file():
        return {}
    item_case = {
        str(row["id"]): row["case_code"]
        for row in con.execute(
            """
            SELECT i.id, c.case_code
            FROM fc_items i
            JOIN fc_cases c ON c.id = i.case_id
            """
        )
    }
    groups: dict[str, list[str]] = defaultdict(list)
    with DUP_AUDIO.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("scope") != "across_cases":
                continue
            case_code = item_case.get(str(row.get("item_id") or ""))
            if case_code:
                groups[row["sha256"]].append(case_code)
    return groups


def conversation_seconds(con: sqlite3.Connection) -> dict[str, int]:
    seconds: dict[str, int] = {}
    for row in con.execute(
        """
        SELECT c.case_code, MAX(COALESCE(i.duration_s, 0)) AS seconds
        FROM fc_cases c
        LEFT JOIN fc_items i ON i.case_id = c.id AND i.kind = 'conversation_audio'
        GROUP BY c.case_code
        """
    ):
        seconds[row["case_code"]] = int(row["seconds"] or 0)
    return seconds


def choose_cases(
    cases: list[sqlite3.Row],
    transcripts: list[dict[str, str]],
    unions: UnionFind,
    seconds: dict[str, int],
) -> tuple[dict[str, str], list[dict[str, str]]]:
    by_code = {row["case_code"]: row for row in cases}
    has_transcript = {row["case_code"] for row in transcripts if row["case_code"] in by_code}
    clusters: dict[str, list[str]] = defaultdict(list)
    for case_code in by_code:
        clusters[unions.find(case_code)].append(case_code)

    kept: dict[str, str] = {}
    log: list[dict[str, str]] = []
    for members in clusters.values():
        ranked = sorted(
            members,
            key=lambda code: (
                0 if code in has_transcript else 1,
                0 if by_code[code]["status"] == "accepted" else 1,
                -seconds.get(code, 0),
                by_code[code]["submitted_at"] or "",
                code,
            ),
        )
        winner = ranked[0]
        kept[winner] = winner
        if len(ranked) == 1:
            continue
        for code in ranked[1:]:
            log.append(
                {
                    "dropped_case_code": code,
                    "kept_case_code": winner,
                    "reason": "duplicate_farmer_scenario_or_recording",
                }
            )
    return kept, log


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def scrub_studio(global_mask: re.Pattern[str] | None) -> tuple[int, int]:
    if not STUDIO.is_file():
        return 0, 0
    seen: set[str] = set()
    kept = 0
    dropped = 0
    out_path = RELEASE / "studio_cases.jsonl"
    with STUDIO.open(encoding="utf-8") as source, out_path.open("w", encoding="utf-8") as target:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            turns = row.get("turns") or []
            key = norm(" ".join(str(turn.get("text") or "") for turn in turns))
            if key and key in seen:
                dropped += 1
                continue
            if key:
                seen.add(key)
            row.pop("authorName", None)
            row.pop("reviewClaimedBy", None)
            rubric = row.get("rubric")
            if isinstance(rubric, dict):
                rubric["reviewerName"] = ""
            for turn in turns:
                turn["text"] = mask_text(str(turn.get("text") or ""), global_mask)
            farmer_layer = row.get("farmerLayer")
            if isinstance(farmer_layer, dict) and farmer_layer.get("problem_in_own_words"):
                farmer_layer["problem_in_own_words"] = mask_text(
                    str(farmer_layer["problem_in_own_words"]), global_mask
                )
            target.write(json.dumps(row, ensure_ascii=False) + "\n")
            kept += 1
    return kept, dropped


def build() -> dict[str, int]:
    RELEASE.mkdir(parents=True, exist_ok=True)
    RESTRICTED.mkdir(parents=True, exist_ok=True)
    con = connect()
    cases = eligible_cases(con)
    transcripts = load_transcripts()
    experts = [
        row["full_name"].strip()
        for row in con.execute("SELECT full_name FROM fc_experts")
        if row["full_name"] and len(row["full_name"].strip()) >= 5
    ]
    farmer_names = [
        row["farmer_name"].strip()
        for row in con.execute("SELECT farmer_name FROM fc_cases")
        if row["farmer_name"] and len(row["farmer_name"].strip()) >= 5
    ]
    global_names = sorted(set(experts + farmer_names), key=len, reverse=True)
    global_mask = compile_mask(global_names)
    print(f"eligible cases {len(cases)}", flush=True)

    transcript_by_case: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    for row in transcripts:
        transcript_by_case[row["case_code"]][row["slot"]] = row

    unions = UnionFind()
    eligible_codes = {row["case_code"] for row in cases}
    for code in eligible_codes:
        unions.add(code)

    farmer_groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for row in cases:
        farmer = norm(row["farmer_name"] or "")
        if farmer and row["scenario_id"]:
            farmer_groups[(farmer, row["scenario_id"])].append(row["case_code"])
    for members in farmer_groups.values():
        for code in members[1:]:
            unions.union(members[0], code)

    for groups in (audio_ids(con, "conversation_audio"), sha_groups(con)):
        for members in groups.values():
            linked = [code for code in members if code in eligible_codes]
            for code in linked[1:]:
                unions.union(linked[0], code)

    text_groups: dict[str, list[str]] = defaultdict(list)
    for code, slots in transcript_by_case.items():
        if code not in eligible_codes:
            continue
        conversation = slots.get("conversation")
        if not conversation:
            continue
        key = norm(conversation.get("transcript_amharic") or "")
        if len(key) >= 80:
            text_groups[key].append(code)
    for members in text_groups.values():
        for code in members[1:]:
            unions.union(members[0], code)

    kept, dedup_log = choose_cases(cases, transcripts, unions, conversation_seconds(con))
    kept_codes = sorted(kept)
    release_ids = {code: f"AD-{index:05d}" for index, code in enumerate(kept_codes, start=1)}

    by_code = {row["case_code"]: row for row in cases}
    case_rows = []
    transcript_rows = []
    seen_text: set[tuple[str, str]] = set()
    dropped_transcript_dupes = 0
    dropped_same_slot_text = 0

    for code in kept_codes:
        case = by_code[code]
        slots = transcript_by_case.get(code, {})
        local_mask = compile_mask(phrases_for(case, case["expert_name"] or ""))
        phrases = local_mask
        conversation_text = norm((slots.get("conversation") or {}).get("transcript_amharic") or "")
        debrief_text = norm((slots.get("debrief") or {}).get("transcript_amharic") or "")
        case_rows.append(
            {
                "release_id": release_ids[code],
                "scenario_id": case["scenario_id"] or "",
                "scenario_title": mask_text(case["scenario_title"] or "", global_mask),
                "scenario_text": mask_text(case["scenario_text"] or "", global_mask),
                "crop": case["crop"] or "",
                "agroecology": case["agroecology"] or "",
                "decision_type": case["decision_type"] or "",
                "zone": mask_text(case["zone"] or "", phrases),
                "crop_stage": mask_text(mask_text(case["crop_stage"] or "", global_mask), phrases),
                "language": clean_language(mask_text(mask_text(case["language"] or "", global_mask), phrases)),
                "status": case["status"] or "",
                "has_conversation_transcript": "1" if "conversation" in slots else "0",
                "has_debrief_transcript": "1" if "debrief" in slots and debrief_text != conversation_text else "0",
            }
        )
        for slot in ("conversation", "debrief"):
            row = slots.get(slot)
            if not row:
                continue
            amharic = row.get("transcript_amharic") or ""
            english = row.get("transcript_english") or ""
            key = (slot, norm(amharic))
            if slot == "debrief" and norm(amharic) and norm(amharic) == conversation_text:
                dropped_same_slot_text += 1
                continue
            if len(key[1]) >= 80 and key in seen_text:
                dropped_transcript_dupes += 1
                continue
            if len(key[1]) >= 80:
                seen_text.add(key)
            transcript_rows.append(
                {
                    "release_id": release_ids[code],
                    "slot": slot,
                    "seconds": row.get("seconds") or "",
                    "under_30s": row.get("under_30s") or "",
                    "scenario_id": case["scenario_id"] or "",
                    "transcript_amharic": mask_text(mask_text(amharic, global_mask), phrases),
                    "transcript_english": mask_text(mask_text(english, global_mask), phrases),
                    "english_source": row.get("english_source") or "",
                }
            )

    scenario_rows = [
        {
            "scenario_id": row["scenario_id"],
            "crop": row["crop"] or "",
            "agroecology": row["agroecology"] or "",
            "decision_type": row["decision_type"] or "",
            "kind": row["kind"] or "",
            "title": row["title"] or "",
            "text": row["text"] or "",
        }
        for row in con.execute(
            "SELECT scenario_id, crop, agroecology, decision_type, kind, title, text FROM fc_scenarios ORDER BY scenario_id"
        )
    ]

    review_rows = []
    if REVIEWS.is_file():
        payload = json.loads(REVIEWS.read_text(encoding="utf-8"))
        for row in payload.get("cases") or []:
            code = row.get("case_code")
            if code not in release_ids:
                continue
            case = by_code[code]
            phrases = compile_mask(phrases_for(case, case["expert_name"] or ""))
            review_rows.append(
                {
                    "release_id": release_ids[code],
                    "scenario_id": row.get("scenario_id") or "",
                    "scenario_title": mask_text(str(row.get("scenario_title") or ""), global_mask),
                    "scenario_text": mask_text(str(row.get("scenario_text") or ""), global_mask),
                    "zone": mask_text(case["zone"] or "", phrases),
                    "status": row.get("status") or "",
                    "verdict": row.get("verdict") or "",
                    "failed_rules": "|".join(row.get("failed_rules") or []),
                    "what_happened": mask_text(mask_text(str(row.get("what_happened") or ""), global_mask), phrases),
                    "english_conversation": mask_text(mask_text(str(row.get("english_conversation") or ""), global_mask), phrases),
                    "english_debrief": mask_text(mask_text(str(row.get("english_debrief") or ""), global_mask), phrases),
                    "amharic_conversation": mask_text(mask_text(str(row.get("amharic_conversation") or ""), global_mask), phrases),
                    "amharic_debrief": mask_text(mask_text(str(row.get("amharic_debrief") or ""), global_mask), phrases),
                }
            )

    write_csv(
        RELEASE / "scenarios.csv",
        ["scenario_id", "crop", "agroecology", "decision_type", "kind", "title", "text"],
        scenario_rows,
    )
    write_csv(
        RELEASE / "cases.csv",
        [
            "release_id",
            "scenario_id",
            "scenario_title",
            "scenario_text",
            "crop",
            "agroecology",
            "decision_type",
            "zone",
            "crop_stage",
            "language",
            "status",
            "has_conversation_transcript",
            "has_debrief_transcript",
        ],
        case_rows,
    )
    write_csv(
        RELEASE / "transcripts.csv",
        [
            "release_id",
            "slot",
            "seconds",
            "under_30s",
            "scenario_id",
            "transcript_amharic",
            "transcript_english",
            "english_source",
        ],
        transcript_rows,
    )
    write_csv(
        RELEASE / "reviews.csv",
        [
            "release_id",
            "scenario_id",
            "scenario_title",
            "scenario_text",
            "zone",
            "status",
            "verdict",
            "failed_rules",
            "what_happened",
            "english_conversation",
            "english_debrief",
            "amharic_conversation",
            "amharic_debrief",
        ],
        review_rows,
    )
    studio_kept, studio_dropped = scrub_studio(global_mask)

    write_csv(
        RESTRICTED / "id_map.csv",
        ["release_id", "case_code"],
        [{"release_id": release_ids[code], "case_code": code} for code in kept_codes],
    )
    write_csv(
        RESTRICTED / "dedup_log.csv",
        ["dropped_case_code", "kept_case_code", "reason"],
        dedup_log,
    )

    photo_ids = con.execute(
        "SELECT COUNT(*), COUNT(DISTINCT file_unique_id) FROM fc_items WHERE kind = 'photo'"
    ).fetchone()
    summary = {
        "eligible_cases": len(cases),
        "released_cases": len(case_rows),
        "dropped_duplicate_cases": len(dedup_log),
        "released_transcripts": len(transcript_rows),
        "dropped_duplicate_transcripts": dropped_transcript_dupes,
        "dropped_debrief_same_as_conversation": dropped_same_slot_text,
        "released_reviews": len(review_rows),
        "studio_kept": studio_kept,
        "studio_dropped_duplicates": studio_dropped,
        "scenarios": len(scenario_rows),
        "photo_items": int(photo_ids[0]),
        "distinct_photo_files": int(photo_ids[1]),
        "cases_with_transcript": sum(1 for row in case_rows if row["has_conversation_transcript"] == "1" or row["has_debrief_transcript"] == "1"),
    }
    (RELEASE / "build_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_datapackage()
    write_card(summary)
    verify(global_names)
    return summary


def write_datapackage() -> None:
    def fields(path: Path, primary: str | None = None) -> dict:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            header = next(csv.reader(handle))
        schema: dict = {"fields": [{"name": name, "type": "string"} for name in header]}
        if primary:
            schema["primaryKey"] = primary
        return schema

    package = {
        "$schema": "https://datapackage.org/profiles/2.0/datapackage.json",
        "name": "agridialogue-field-cases",
        "title": "AgriDialogue field cases",
        "description": "De-identified field-case records, transcripts, reviews, and scenarios.",
        "resources": [
            {"name": "cases", "path": "cases.csv", "type": "table", "mediatype": "text/csv", "schema": fields(RELEASE / "cases.csv", "release_id")},
            {
                "name": "transcripts",
                "path": "transcripts.csv",
                "type": "table",
                "mediatype": "text/csv",
                "schema": {
                    **fields(RELEASE / "transcripts.csv"),
                    "foreignKeys": [{"fields": ["release_id"], "reference": {"resource": "cases", "fields": ["release_id"]}}],
                },
            },
            {
                "name": "reviews",
                "path": "reviews.csv",
                "type": "table",
                "mediatype": "text/csv",
                "schema": {
                    **fields(RELEASE / "reviews.csv"),
                    "foreignKeys": [{"fields": ["release_id"], "reference": {"resource": "cases", "fields": ["release_id"]}}],
                },
            },
            {"name": "scenarios", "path": "scenarios.csv", "type": "table", "mediatype": "text/csv", "schema": fields(RELEASE / "scenarios.csv", "scenario_id")},
            {"name": "studio_cases", "path": "studio_cases.jsonl", "mediatype": "application/jsonl"},
            {"name": "build_summary", "path": "build_summary.json", "mediatype": "application/json"},
        ],
    }
    (RELEASE / "datapackage.json").write_text(json.dumps(package, indent=2) + "\n", encoding="utf-8")


def write_card(summary: dict[str, int]) -> None:
    text = f"""---
pretty_name: AgriDialogue field cases
language:
- am
- en
license: other
license_name: not-assigned
license_details: No public licence has been assigned. The files are de-identified research data, not anonymous data.
tags:
- agriculture
- tabular
- text
annotations_creators:
- expert-generated
language_creators:
- found
multilinguality: multilingual
size_categories:
- 1K<n<10K
source_datasets:
- original
configs:
- config_name: cases
  default: true
  data_files:
  - split: train
    path: cases.csv
- config_name: transcripts
  data_files:
  - split: train
    path: transcripts.csv
- config_name: reviews
  data_files:
  - split: train
    path: reviews.csv
- config_name: scenarios
  data_files:
  - split: train
    path: scenarios.csv
- config_name: studio_cases
  data_files:
  - split: train
    path: studio_cases.jsonl
---

# AgriDialogue field cases

De-identified field interviews between extension experts and farmers. This folder is the shareable copy. The raw archive in `data/field-cases`, the bot database, and the case-code map are not part of it.

Voice recordings, photographs, names, phone numbers, case codes, woreda, and GPS are not included.

## How to open the files

Open this README first, then the table you need. Join tables on `release_id`. Filter `cases.csv` by `crop`, `agroecology`, `decision_type`, `scenario_id`, `zone`, or `language`.

| File | What it holds |
| --- | --- |
| `cases.csv` | One released case. `release_id` is a pseudonym. Geography stops at zone. |
| `transcripts.csv` | Amharic and English transcripts for released cases that have been transcribed. |
| `reviews.csv` | De-identified review text for released cases that were reviewed. |
| `scenarios.csv` | Scenario catalogue: crop, agroecology, decision type, title, and brief. |
| `studio_cases.jsonl` | Decision-studio dialogues with author names removed. |
| `build_summary.json` | Counts from this build. |
| `datapackage.json` | Column list and join keys for the tables. |

## Dataset description

Field interviews stored as de-identified case records and transcripts. Scenario titles and texts are the professional catalogue briefs. Audio, video, and photographs are withheld.

Released cases: {summary["released_cases"]}. Released transcript rows: {summary["released_transcripts"]}. Cases with at least one transcript: {summary["cases_with_transcript"]}.

## Personal and sensitive information

The source collection contains farmer names, expert names, phone numbers, sex, kebele, woreda, GPS points, voice recordings, and photographs of people. Those fields are personal data under the CGIAR Research Ethics Code and the CGIAR Responsible Data Guidelines.

This release removes direct identifiers. It does not include farmer name, expert name, sex, phone, kebele, woreda, GPS, case code, Telegram identifiers, audio, video, or photographs. Transcript text was scrubbed for known names, case codes, phone numbers, email addresses, and coordinate pairs. `release_id` cannot be reversed without the restricted map in `reports/release_restricted`.

Only cases with recorded voice consent are included. Cases with no consent value are excluded.

Photographs were scanned for faces. {summary["photo_items"]} photo records resolve to {summary["distinct_photo_files"]} distinct Telegram photo files, so many photographs were filed on more than one case. Faces were obscured on the photographs where a face was detected. Face obscuring still leaves clothing, body, and place visible, and the detector can miss a side face. Photographs therefore stay in the restricted archive. Voice recordings stay there too, because a voice identifies the speaker.

Zone is retained as coarse geography. A rare crop, zone, and transcript detail can still narrow who a farmer is. Treat the transcripts as de-identified research data, not as anonymous data.

## Deduplication

Duplicate cases were removed before any split. Cases were joined when they shared a farmer and scenario, the same conversation recording, or the same conversation transcript. One case was kept from each group: a transcribed case first, then an accepted case, then the longer conversation. Exact duplicate transcript rows were removed, and a debrief was removed when its text matched the conversation in the same case. Studio dialogues with the same turn text were reduced to one copy.

Released cases: {summary["released_cases"]}. Duplicate cases dropped: {summary["dropped_duplicate_cases"]}. Released transcript rows: {summary["released_transcripts"]}.

## Known limits

Transcription does not yet cover every released case. {summary["cases_with_transcript"]} released cases have at least one transcript. English transcripts are machine translations. Near-duplicate interviews that are reworded, rather than copied, were not removed. Spoken names that do not match the stored spelling can remain in a transcript. No train or test split is included. No licence has been assigned, and this folder has not been uploaded.

## Citation

Desalegn, H., Desta, G., Mkuhlani, S., and Ghosh, A. (2026). AgriDialogue field cases.

Henok Desalegn, International Crops Research Institute for the Semi-Arid Tropics (ICRISAT)
Gizaw Desta, International Crops Research Institute for the Semi-Arid Tropics (ICRISAT)
Siyabusa Mkuhlani, International Institute of Tropical Agriculture (IITA)
Aniruddha Ghosh, The Alliance of Bioversity International and CIAT
"""
    (RELEASE / "README.md").write_text(text, encoding="utf-8")


def verify(global_names: list[str]) -> None:
    names = [name.lower() for name in global_names if len(name) >= 8]
    release_files = [
        RELEASE / "cases.csv",
        RELEASE / "transcripts.csv",
        RELEASE / "reviews.csv",
        RELEASE / "studio_cases.jsonl",
        RELEASE / "scenarios.csv",
    ]
    banned_headers = {"farmer_name", "farmer_sex", "kebele", "woreda", "expert", "case_code", "phone", "lat", "lon"}
    for path in release_files:
        raw = path.read_text(encoding="utf-8-sig")
        if path.suffix == ".csv":
            header = raw.splitlines()[0].split(",")
            overlap = banned_headers.intersection(header)
            if overlap:
                raise SystemExit(f"{path.name} still has {sorted(overlap)}")
        if CASE_CODE.search(raw):
            raise SystemExit(f"{path.name} still contains a case code")
        if PHONE.search(raw) or EMAIL.search(raw) or COORD.search(raw):
            raise SystemExit(f"{path.name} still contains a phone, email, or coordinate")
        lowered = raw.lower()
        if any(name in lowered for name in names):
            raise SystemExit(f"{path.name} still contains a stored personal name")

    with (RELEASE / "transcripts.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    keys = [(row["slot"], norm(row["transcript_amharic"])) for row in rows if len(norm(row["transcript_amharic"])) >= 80]
    if len(keys) != len(set(keys)):
        raise SystemExit("transcript release still has duplicate text")
    ids = [row["release_id"] for row in csv.DictReader((RELEASE / "cases.csv").open(encoding="utf-8-sig", newline=""))]
    if len(ids) != len(set(ids)):
        raise SystemExit("release ids are not unique")


def self_check() -> None:
    masked = mask_text(
        "Farmer Abebe called 09" "11234567 near 8.12345, 39.12345 about TIY-DD-007 and desk@example.com",
        ["Abebe"],
    )
    assert "[removed]" in masked
    assert "[phone]" in masked
    assert "[location]" in masked
    assert "[case]" in masked
    assert "[email]" in masked
    assert "09" "11234567" not in masked
    assert clean_language("Amharic . DATE: 15/11 EXPERT: someone") == "Amharic"
    finder = UnionFind()
    finder.union("a", "b")
    finder.union("b", "c")
    assert finder.find("a") == finder.find("c")
    print("self-check passed")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        self_check()
        return 0
    summary = build()
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
