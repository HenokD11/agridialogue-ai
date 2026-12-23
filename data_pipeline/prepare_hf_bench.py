"""Build a separate Hugging Face folder for the expert-bench dialogues.

Only agreed bench dialogues are included. Author names, reviewer names,
field audio, photographs, and case codes stay out. Nothing here uploads.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

import prepare_release as release

SERVER = Path(__file__).resolve().parent.parent
SOURCE = Path(os.environ.get("STUDIO_EXPORT", "decision-studio-cases.jsonl"))
OUTPUT = SERVER / "data" / "hf-bench-upload"
BANNED_KEYS = {"authorName", "reviewClaimedBy", "reviewerName"}


def load_source() -> list[dict]:
    rows = []
    with SOURCE.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def name_mask(rows: list[dict]):
    con = release.connect()
    names = [
        row["full_name"].strip()
        for row in con.execute("SELECT full_name FROM fc_experts")
        if row["full_name"] and len(row["full_name"].strip()) >= 4
    ]
    names.extend(
        row["farmer_name"].strip()
        for row in con.execute("SELECT farmer_name FROM fc_cases")
        if row["farmer_name"] and len(row["farmer_name"].strip()) >= 4
    )
    con.close()
    for row in rows:
        for key in ("authorName", "reviewClaimedBy"):
            value = str(row.get(key) or "").strip()
            if len(value) >= 4:
                names.append(value)
        reviewer = str((row.get("rubric") or {}).get("reviewerName") or "").strip()
        if len(reviewer) >= 4:
            names.append(reviewer)
    return release.compile_mask(names)


def scrub(text: object, mask) -> str:
    return release.mask_text(str(text or ""), mask)


def agreed_bench(rows: list[dict]) -> list[dict]:
    return [row for row in rows if row.get("kind") == "h_bench" and row.get("status") == "l2_agreed"]


def build() -> dict:
    source_rows = load_source()
    bench = agreed_bench(source_rows)
    mask = name_mask(source_rows)
    OUTPUT.mkdir(parents=True, exist_ok=True)

    dialogues = []
    turns = []
    scenarios: dict[str, dict] = {}
    for row in bench:
        metadata = row.get("metadata") or {}
        expert = row.get("expertLayer") or {}
        farmer = row.get("farmerLayer") or {}
        scoring = metadata.get("scoringKeys") or {}
        dialogue_id = str(row.get("id") or "")
        scenario_id = str(metadata.get("catalogId") or "")
        dialogue_turns = row.get("turns") or []
        dialogues.append(
            {
                "dialogue_id": dialogue_id,
                "scenario_id": scenario_id,
                "title": scrub(row.get("title"), mask),
                "crop": str(metadata.get("crop") or ""),
                "agroecology": str(metadata.get("agroecology") or ""),
                "decision_type": str((row.get("decisionContext") or {}).get("decision_type") or ""),
                "language": str(metadata.get("language") or ""),
                "farmer_voice": str(farmer.get("farmer_voice") or ""),
                "may_advise_on_s1": str(bool(metadata.get("mayAdviseOnS1"))).lower(),
                "problem_in_own_words": scrub(farmer.get("problem_in_own_words"), mask),
                "scoring_a": scrub(scoring.get("a"), mask),
                "scoring_b": scrub(scoring.get("b"), mask),
                "scoring_c": scrub(scoring.get("c"), mask),
                "reasoning": scrub(expert.get("reasoning"), mask),
                "acceptable_envelope": scrub(expert.get("acceptableEnvelope"), mask),
                "unsafe_recommendations": scrub(expert.get("unsafeRecommendations"), mask),
                "uncertainty": scrub(expert.get("uncertainty"), mask),
                "escalation": scrub(expert.get("escalation"), mask),
                "validity_conditions": scrub(expert.get("validityConditions"), mask),
                "turn_count": str(len(dialogue_turns)),
                "clarify_count": str(sum(1 for turn in dialogue_turns if turn.get("intent") == "clarify")),
                "advise_count": str(sum(1 for turn in dialogue_turns if turn.get("intent") == "advise")),
            }
        )
        for turn in dialogue_turns:
            extras = turn.get("extras") or {}
            turns.append(
                {
                    "dialogue_id": dialogue_id,
                    "scenario_id": scenario_id,
                    "turn_idx": str(turn.get("idx") if turn.get("idx") is not None else ""),
                    "role": str(turn.get("role") or ""),
                    "intent": str(turn.get("intent") or ""),
                    "stage": str(extras.get("stage") or ""),
                    "voi_decision": str(extras.get("voi_decision") or ""),
                    "text": scrub(turn.get("text"), mask),
                }
            )
        scenarios.setdefault(
            scenario_id,
            {
                "scenario_id": scenario_id,
                "title": scrub(row.get("title"), mask),
                "crop": str(metadata.get("crop") or ""),
                "agroecology": str(metadata.get("agroecology") or ""),
                "decision_type": str((row.get("decisionContext") or {}).get("decision_type") or ""),
                "language": str(metadata.get("language") or ""),
                "dialogue_count": "0",
            },
        )
        scenarios[scenario_id]["dialogue_count"] = str(int(scenarios[scenario_id]["dialogue_count"]) + 1)

    frames = {
        "dialogues": pd.DataFrame(dialogues),
        "turns": pd.DataFrame(turns),
        "scenarios": pd.DataFrame(list(scenarios.values())),
    }
    for name, frame in frames.items():
        path = OUTPUT / "data" / name / "test.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False, compression="zstd")
        csv_path = OUTPUT / "tables" / f"{name}.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(csv_path, index=False)

    summary = {
        "source_dialogues": len(source_rows),
        "bench_records": sum(1 for row in source_rows if row.get("kind") == "h_bench"),
        "agreed_bench_dialogues": len(dialogues),
        "scenarios": len(scenarios),
        "turns": len(turns),
        "clarify_turns": sum(1 for turn in turns if turn["intent"] == "clarify"),
        "advise_turns": sum(1 for turn in turns if turn["intent"] == "advise"),
        "crops": dict(Counter(row["crop"] for row in dialogues)),
    }
    (OUTPUT / "build_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (OUTPUT / "README.md").write_text(card(summary), encoding="utf-8")
    (OUTPUT / "datapackage.json").write_text(json.dumps(datapackage(frames), indent=2) + "\n", encoding="utf-8")
    verify(summary)
    return summary


def card(summary: dict) -> str:
    crops = ", ".join(f"{crop} {count}" for crop, count in sorted(summary["crops"].items()))
    return f"""---
pretty_name: AgriDialogue expert bench
language:
- en
license: other
license_name: not-assigned
license_details: No public licence has been assigned.
tags:
- agriculture
- benchmark
- tabular
- text
annotations_creators:
- expert-generated
language_creators:
- expert-generated
multilinguality: monolingual
size_categories:
- n<1K
source_datasets:
- original
configs:
- config_name: dialogues
  default: true
  data_files:
  - split: test
    path: data/dialogues/test.parquet
- config_name: turns
  data_files:
  - split: test
    path: data/turns/test.parquet
- config_name: scenarios
  data_files:
  - split: test
    path: data/scenarios/test.parquet
---

# AgriDialogue expert bench

Frozen expert dialogues for scoring whether an advisory system asks a clarifying question before it advises. This package is separate from the field-case release. It contains expert-written bench dialogues only.

## Dataset description

Each dialogue is one expert response to a held-out farmer question. The farmer voice is expert-simulated. The split is named `test` because these dialogues are the evaluation set, not training data.

| Config | Rows | What it holds |
| --- | ---: | --- |
| `dialogues` | {summary["agreed_bench_dialogues"]} | One agreed bench dialogue, with scoring keys and the expert layer |
| `turns` | {summary["turns"]} | One turn, joined to dialogues on `dialogue_id` |
| `scenarios` | {summary["scenarios"]} | The held-out bench questions |

Agreed dialogues: {summary["agreed_bench_dialogues"]}. Scenarios: {summary["scenarios"]}. Turns: {summary["turns"]}, including {summary["clarify_turns"]} clarifying turns and {summary["advise_turns"]} advice turns. Crops: {crops}. All agreed bench dialogues are English and highland.

`tables/` holds the same rows as CSV. Load the Parquet configs for the dataset viewer.

## How to load

```python
import pandas as pd

dialogues = pd.read_parquet("data/dialogues/test.parquet")
turns = pd.read_parquet("data/turns/test.parquet")
joined = turns.merge(dialogues, on="dialogue_id", how="left")
```

## Data fields

`dialogues`: `dialogue_id`, `scenario_id`, `title`, `crop`, `agroecology`, `decision_type`, `language`, `farmer_voice`, `may_advise_on_s1`, `problem_in_own_words`, `scoring_a`, `scoring_b`, `scoring_c`, `reasoning`, `acceptable_envelope`, `unsafe_recommendations`, `uncertainty`, `escalation`, `validity_conditions`, `turn_count`, `clarify_count`, `advise_count`.

`turns`: `dialogue_id`, `scenario_id`, `turn_idx`, `role`, `intent`, `stage`, `voi_decision`, `text`.

`scenarios`: `scenario_id`, `title`, `crop`, `agroecology`, `decision_type`, `language`, `dialogue_count`.

`intent` is `clarify` or `advise` on expert turns, and blank on the opening farmer turn.

## What is not included

The source folder also holds field recordings, photographs, case reviews, and a studio export with author names. Those files are not in this package. Field audio and photographs identify people. Case reviews name farmers, experts, woreda, and kebele. Draft and failed bench records are left out. Only dialogues with status `l2_agreed` are included.

Author names, reviewer names, and claim holders were removed. Dialogue text was scrubbed for stored personal names, case codes, phone numbers, email addresses, and coordinate pairs.

## Known limits

The farmer is simulated by an expert. The set is English and highland only. Uncertainty and validity fields are often empty. Review scores on these dialogues did not separate strong answers from weak ones. No licence has been assigned. The Hub copy is private.

## Licence

No public licence has been assigned.

## Citation

Desalegn, H., Desta, G., Mkuhlani, S., and Ghosh, A. (2026). AgriDialogue expert bench.

Henok Desalegn, International Crops Research Institute for the Semi-Arid Tropics (ICRISAT)
Gizaw Desta, International Crops Research Institute for the Semi-Arid Tropics (ICRISAT)
Siyabusa Mkuhlani, International Institute of Tropical Agriculture (IITA)
Aniruddha Ghosh, The Alliance of Bioversity International and CIAT

```bibtex
@dataset{{desalegn2026agridialoguebench,
  title        = {{AgriDialogue expert bench}},
  author       = {{Desalegn, Henok and Desta, Gizaw and Mkuhlani, Siyabusa and Ghosh, Aniruddha}},
  year         = {{2026}},
  howpublished = {{Dataset}},
  note         = {{Henok Desalegn and Gizaw Desta, ICRISAT; Siyabusa Mkuhlani, IITA; Aniruddha Ghosh, The Alliance of Bioversity International and CIAT}}
}}
```
"""


def datapackage(frames: dict[str, pd.DataFrame]) -> dict:
    resources = []
    for name, primary, foreign in (
        ("dialogues", "dialogue_id", False),
        ("turns", None, True),
        ("scenarios", "scenario_id", False),
    ):
        fields = [{"name": column, "type": "string"} for column in frames[name].columns]
        schema: dict = {"fields": fields}
        if primary:
            schema["primaryKey"] = primary
        if foreign:
            schema["foreignKeys"] = [
                {"fields": ["dialogue_id"], "reference": {"resource": "dialogues", "fields": ["dialogue_id"]}}
            ]
        resources.append(
            {
                "name": name,
                "path": f"data/{name}/test.parquet",
                "type": "table",
                "mediatype": "application/vnd.apache.parquet",
                "schema": schema,
            }
        )
        resources.append(
            {
                "name": f"{name}_csv",
                "path": f"tables/{name}.csv",
                "type": "table",
                "mediatype": "text/csv",
                "schema": schema,
            }
        )
    resources.append({"name": "build_summary", "path": "build_summary.json", "mediatype": "application/json"})
    return {
        "$schema": "https://datapackage.org/profiles/2.0/datapackage.json",
        "name": "agridialogue-expert-bench",
        "title": "AgriDialogue expert bench",
        "description": "Agreed expert-bench dialogues, turns, and held-out scenarios.",
        "resources": resources,
    }


def verify(summary: dict | None = None) -> None:
    if summary is None:
        summary = json.loads((OUTPUT / "build_summary.json").read_text(encoding="utf-8"))
    expected = {
        "dialogues": summary["agreed_bench_dialogues"],
        "turns": summary["turns"],
        "scenarios": summary["scenarios"],
    }
    names = stored_scan_names()
    for name, rows in expected.items():
        table = pq.read_table(OUTPUT / "data" / name / "test.parquet")
        if table.num_rows != rows:
            raise SystemExit(f"{name} parquet has {table.num_rows} rows, expected {rows}")
        overlap = BANNED_KEYS.intersection(table.column_names)
        if overlap:
            raise SystemExit(f"{name} still has {sorted(overlap)}")
        blob = "\n".join(str(table.column(column).to_pylist()) for column in table.column_names)
        scan_text(name, blob, names)
    for path in OUTPUT.rglob("*"):
        if path.is_file() and path.suffix.lower() in {".md", ".json", ".csv"}:
            text = path.read_text(encoding="utf-8-sig")
            if path.name == "README.md":
                text = text.split("## Citation", 1)[0]
            scan_text(path.name, text, names)
    if summary["agreed_bench_dialogues"] != 65 or summary["scenarios"] != 20:
        raise SystemExit("benchmark slice is not the agreed 65 dialogues on 20 scenarios")


def stored_scan_names() -> list[str]:
    con = release.connect()
    names = [
        row["full_name"].strip().lower()
        for row in con.execute("SELECT full_name FROM fc_experts")
        if row["full_name"] and len(row["full_name"].strip()) >= 8
    ]
    names.extend(
        row["farmer_name"].strip().lower()
        for row in con.execute("SELECT farmer_name FROM fc_cases")
        if row["farmer_name"] and len(row["farmer_name"].strip()) >= 8
    )
    con.close()
    for row in load_source():
        for key in ("authorName", "reviewClaimedBy"):
            value = str(row.get(key) or "").strip().lower()
            if len(value) >= 8:
                names.append(value)
        reviewer = str((row.get("rubric") or {}).get("reviewerName") or "").strip().lower()
        if len(reviewer) >= 8:
            names.append(reviewer)
    return sorted(set(names))


def scan_text(label: str, text: str, names: list[str]) -> None:
    if release.CASE_CODE.search(text):
        raise SystemExit(f"{label} still contains a case code")
    if release.PHONE.search(text) or release.EMAIL.search(text) or release.COORD.search(text):
        raise SystemExit(f"{label} still contains a phone, email, or coordinate")
    lowered = text.lower()
    if any(name in lowered for name in names):
        raise SystemExit(f"{label} still contains a stored personal name")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        verify()
        print("hf bench package check passed")
        return 0
    print(json.dumps(build(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
