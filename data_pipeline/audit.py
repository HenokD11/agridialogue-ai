"""Audit the restricted tables. Prints and writes totals only; row IDs go to the private folder.

python data_pipeline/audit.py --data ../data --private ../private_artifacts --out docs/data_audit.json
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

from agridialogue_ai.data import opener, read_csv, read_studio
from agridialogue_ai.zones import UNKNOWN, clean_zone

SEED, FOLDS, SAME, HIDE = 20261223, 5, 0.5, 10
IDENTIFIERS = {
    "phone": r"(?<!\d)(?:\+?251[\s-]?|0)[79]\d(?:[\s-]?\d){7}(?!\d)",
    "email": r"[\w.+-]+@[\w-]+\.\w+",
    "social_handle": r"(?<!\w)@\w{4,}",
    "coordinates": r"(?<!\d)\d{1,2}\.\d{4,}",
    "long_number": r"(?<!\d)\d{7,}(?!\d)",
    "case_code_like": r"\b[A-Z]{2,6}[-_]\d{2,}\b",
    "states_own_name": r"\bmy name is\b|ስሜ\s",
    "title_then_name": r"\b(?:Ato|Obbo|W/ro|Weizero)\s+[A-Z]\w+|(?:አቶ|ወ/ሮ|ወይዘሮ)\s+\S+",
    "named_kebele_or_woreda": r"\b[A-Z]\w+\s+(?:[Kk]ebele|[Ww]oreda)\b",
}
SKIP = {"release_id", "scenario_id", "zone", "scenario_text", "scenario_title"}


def filled(row: dict, key: str) -> bool:
    return bool((row.get(key) or "").strip())


def norm(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", (text or "").lower()).split())


def shown(counts: Counter) -> dict:
    return {k: n if n >= HIDE else f"<{HIDE}" for k, n in counts.most_common()}


def trust(review: dict | None) -> str:
    if review is None or review["verdict"] == "unreviewed":
        return "unreviewed"
    return "field_approved" if review["verdict"] == "approve" else "reviewed_not_approved"


def groups(n: int, links: list[tuple[int, int]]) -> list[int]:
    parent = list(range(n))

    def root(i: int) -> int:
        while parent[i] != i:
            i = parent[i]
        return i
    for a, b in links:
        parent[root(a)] = root(b)
    return [root(i) for i in range(n)]


def run(data: Path, private: Path) -> dict:
    rel, bench = data / "release-deidentified", data / "hf-bench-upload/tables"
    cases, scripts = read_csv(rel / "cases.csv"), read_csv(rel / "transcripts.csv")
    reviews, scenarios = read_csv(rel / "reviews.csv"), read_csv(rel / "scenarios.csv")
    studio = read_studio(rel / "studio_cases.jsonl")
    dialogues, turns = read_csv(bench / "dialogues.csv"), read_csv(bench / "turns.csv")

    in_scripts = {r["release_id"] for r in scripts}
    amharic = {r["release_id"] for r in reviews if filled(r, "amharic_conversation") or filled(r, "amharic_debrief")}
    by_review = {r["release_id"]: r for r in reviews}

    ids, found = {}, {}
    sources = [("transcripts", [(r["release_id"], " ".join(v or "" for k, v in r.items() if k not in SKIP)) for r in scripts]),
               ("reviews", [(r["release_id"], " ".join(v or "" for k, v in r.items() if k not in SKIP)) for r in reviews]),
               ("studio", [(r["id"], " ".join(t.get("text") or "" for t in r["turns"])) for r in studio])]
    for name, rows in sources:
        found[name] = {}
        for kind, pattern in IDENTIFIERS.items():
            hits = sorted({i for i, text in rows if re.search(pattern, text)})
            ids[f"{name}/{kind}"], found[name][kind] = hits, len(hits)
    (private / "identifier_row_ids.json").write_text(json.dumps(ids, indent=1))

    bench_ids = {d["dialogue_id"] for d in dialogues}
    openings = [norm(t["text"]) for t in turns if t["role"] == "user" and t["stage"] == "S1"]
    openings += [norm(d["problem_in_own_words"]) for d in dialogues]
    pool = [r for r in studio if r["id"] not in bench_ids and r["kind"] == "farmer_case" and opener(r)]
    items = [("scenario", s["scenario_id"], norm(s["text"]), s["decision_type"]) for s in scenarios]
    items += [("studio", r["id"], norm(opener(r)), (r["decisionContext"] or {}).get("decision_type") or "none") for r in pool]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit([i[2] for i in items] + openings)
    X = vec.transform([i[2] for i in items])
    near = (X @ vec.transform(openings).T).toarray().max(1) >= SAME
    kept = [i for i, bad in zip(items, near) if not bad]
    X = X[~near]
    alike = np.argwhere(np.triu((X @ X.T).toarray() >= SAME, 1))
    where = {(k, i): n for n, (k, i, _, _) in enumerate(kept)}
    catalogue = {r["id"]: str((r["metadata"] or {}).get("catalogId") or "") for r in pool}
    links = [tuple(p) for p in alike] + [(n, where[("scenario", catalogue[i])]) for (k, i), n in where.items()
                                         if k == "studio" and ("scenario", catalogue[i]) in where]
    group = groups(len(kept), links)
    split = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=SEED)
    fold = {}
    for f, (_, test) in enumerate(split.split(X, [k[3] for k in kept], group)):
        fold.update({f"{kept[i][0]}:{kept[i][1]}": f for i in test})
    (private / "folds.json").write_text(json.dumps({
        "seed": SEED, "folds": FOLDS, "similarity": SAME, "fold": fold,
        "removed_near_bench": [f"{i[0]}:{i[1]}" for i, bad in zip(items, near) if bad]}, indent=1))

    verdicts = Counter(r["verdict"] for r in reviews)
    rules = Counter(x for r in reviews for x in set((r["failed_rules"] or "").split("|")) if x)
    only = [by_review[i] for i in amharic - in_scripts]
    both = [by_review[i] for i in amharic & in_scripts]
    share = lambda rows, rule: round(100 * sum(rule in (r["failed_rules"] or "").split("|") for r in rows) / len(rows))
    crop = {c["release_id"]: c["crop"] for c in cases}
    trusts = Counter(trust(by_review.get(c["release_id"])) for c in cases)
    trusts["expert_agreed"] = sum(r["status"] == "l2_agreed" for r in pool)
    agreed_answers = [d["acceptable_envelope"].strip() for d in dialogues if filled(d, "acceptable_envelope")]
    return {
        "cases": len(cases), "cases_in_transcripts": len(in_scripts), "transcript_rows": len(scripts),
        "transcript_hours": round(sum(float(r["seconds"] or 0) for r in scripts) / 3600, 1),
        "cases_with_amharic": len(amharic | in_scripts), "reviews": len(reviews), "verdicts": dict(verdicts),
        "failed_rules": shown(rules), "studio": len(studio), "studio_usable": len(pool),
        "scenarios": len(scenarios), "scenarios_retired": sum(s["kind"] == "retired" for s in scenarios),
        "bench": {"dialogues": len(dialogues), "scenarios": len({d["scenario_id"] for d in dialogues}), "turns": len(turns),
                  "scenario_sizes": sorted(Counter(d["scenario_id"] for d in dialogues).values(), reverse=True),
                  "envelope_filled": len(agreed_answers), "envelope_over_2_characters": sum(len(a) > 2 for a in agreed_answers)},
        "amharic_only_in_reviews": {
            "cases": len(only), "crop": shown(Counter(crop[r["release_id"]] for r in only)),
            "transcript_missing_pct": share(only, "transcript_missing"), "too_short_pct": share(only, "too_short")},
        "amharic_in_both": {
            "cases": len(both), "crop": shown(Counter(crop[r["release_id"]] for r in both)),
            "transcript_missing_pct": share(both, "transcript_missing"), "too_short_pct": share(both, "too_short")},
        "accepted_status": {"cases": sum(c["status"] == "accepted" for c in cases),
                            "with_transcript": sum(c["status"] == "accepted" and c["release_id"] in in_scripts for c in cases)},
        "zones": shown(Counter(clean_zone(c["zone"]) for c in cases)),
        "zone_not_recognised": sum(filled(c, "zone") and clean_zone(c["zone"]) == UNKNOWN for c in cases),
        "rows_with_possible_identifiers": found,
        "training_removed": {"bench_records": len(bench_ids & {r["id"] for r in studio}),
                             "near_bench_studio": sum(near[len(scenarios):].tolist()), "near_bench_scenarios": sum(near[:len(scenarios)].tolist())},
        "trust": dict(trusts),
        "folds": {"seed": SEED, "items": len(kept), "groups": len(set(group)),
                  "items_per_fold": dict(sorted(Counter(fold.values()).items()))},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("--data", "--private", "--out"):
        p.add_argument(name, type=Path, required=True)
    a = p.parse_args()
    result = run(a.data, a.private)
    a.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=1))
