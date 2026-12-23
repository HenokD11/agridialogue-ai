"""Score the module on the held-out expert bench. Writes aggregate numbers only."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .assistant import Assistant
from .coverage import summarise
from .data import field_conversations, read_csv, read_studio, training_dialogues
from .policy import rule
from .roles import Role, User
from .slots import PATTERNS, find_slots, known_slots


def first_question(turns: list[dict]) -> str | None:
    for turn in turns:
        if turn["role"] == "assistant":
            return turn["text"] if turn["intent"] == "clarify" else None
    return None


def scenario_mean(values: dict[str, list[float]], seed: int = 0) -> dict:
    """Mean over scenarios, with a 95% interval from resampling scenarios."""
    means = np.array([np.mean(v) for v in values.values()])
    draws = np.random.default_rng(seed).choice(means, (5000, len(means))).mean(1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"mean": round(float(means.mean()), 3), "ci95": [round(float(low), 3), round(float(high), 3)],
            "scenarios": len(means), "dialogues": sum(map(len, values.values()))}


def run(release: Path, bench: Path) -> dict:
    dialogues = read_csv(bench / "tables/dialogues.csv")
    turns = read_csv(bench / "tables/turns.csv")
    train = training_dialogues(read_studio(release / "studio_cases.jsonl"), dialogues, turns)
    scenarios = read_csv(release / "scenarios.csv")
    cases = read_csv(release / "cases.csv")
    reviews = read_csv(release / "reviews.csv")
    field = field_conversations(reviews, cases)
    assistant = Assistant.train(scenarios, train, field)
    by_id = defaultdict(list)
    for t in sorted(turns, key=lambda t: int(t["turn_idx"])):
        by_id[t["dialogue_id"]].append(t)
    user = User("bench", Role.EXPERT_REVIEWER, consent=True)
    scores = defaultdict(lambda: defaultdict(list))
    actions, rules = Counter(), Counter()
    common = sorted(PATTERNS, key=lambda s: -assistant.planner.rate[s])
    prior = Counter(s["decision_type"] for s in scenarios)
    crop_prior = Counter((d["crop"], d["decision_type"]) for d in assistant.search.docs)
    for row in dialogues:
        own, sid = by_id[row["dialogue_id"]], row["scenario_id"]
        text = own[0]["text"]
        out = assistant.respond(user, [text])
        actions[out["action"]] += 1
        if rule(text, out["route"]["crop"], False):
            rules[out["reason"]] += 1
        add = lambda name, value: scores[name][sid].append(float(value))
        add("crop_correct", out["route"]["crop"] == row["crop"])
        add("decision_type_correct", out["route"]["decision_type"] == row["decision_type"])
        add("decision_type_baseline_most_common", prior.most_common(1)[0][0] == row["decision_type"])
        hits = assistant.search.search(text, crop=out["route"]["crop"])
        if hits:
            add("search_top5_same_decision", np.mean([h["decision_type"] == row["decision_type"] for h in hits]))
            pool = sum(n for (c, _), n in crop_prior.items() if c == row["crop"])
            add("search_baseline_random_same_crop", crop_prior[(row["crop"], row["decision_type"])] / max(pool, 1))
        asked = find_slots(first_question(own) or "")
        if asked:
            known = known_slots(text)
            ranked = assistant.planner.rank(out["route"]["decision_type"], known)
            fixed = [s for s in common if s not in known]
            add("planner_first_question_matches_expert", ranked[0] in asked)
            add("planner_top3_matches_expert", bool(set(ranked[:3]) & asked))
            add("planner_baseline_random", np.mean([s in asked for s in PATTERNS if s not in known]))
            add("planner_baseline_same_order_always", fixed[0] in asked)
    return {
        "data": {"bench_dialogues": len(dialogues), "bench_scenarios": len({d["scenario_id"] for d in dialogues}),
                 "training_dialogues": len(train), "field_conversations": len(field), "used_by_question_planner": assistant.planner.examples,
                 "searchable_documents": len(assistant.search.docs),
                 "documents_by_trust": dict(Counter(d["trust"] for d in assistant.search.docs)),
                 "review_verdicts": dict(Counter(r["verdict"] for r in reviews)),
                 "router_scenarios": len(scenarios)},
        "scores": {k: scenario_mean(v) for k, v in scores.items()},
        "first_actions": dict(actions), "rules_fired": dict(rules),
        "experts_ask_first_about": {s: round(assistant.planner.rate[s], 3) for s in common},
        "coverage": summarise(cases),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--bench", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(run(args.release, args.bench), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
