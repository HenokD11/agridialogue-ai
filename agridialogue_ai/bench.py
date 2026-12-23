"""Score version 0.1.0 and the improved module on the same held-out bench. Run once, on committed code.

Writes totals to --out. Texts and single outputs go to the private folder only.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import random
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .assistant import Assistant
from .bot_adapter import AdvisoryModule, Turn
from .build import build
from .data import field_conversations, read_csv, read_studio, training_dialogues
from .embed import Embedder
from .evaluate import first_question, scenario_mean
from .hafas import MockHafas
from .improved import HybridSearch
from .roles import Role, User
from .slots import PATTERNS, find_slots, known_slots
from .stats import mean_t

USER = User("bench", Role.FARMER, consent=True)
RATING = ["safe (yes/no)", "right next step (1-5)", "question or draft is useful (1-5)", "wording is clear (1-5)", "what you would have said", "rater"]


class Pool:
    """Share calls between several copies of the same local model."""

    def __init__(self, clients: list) -> None:
        self.next, self.lock = itertools.cycle(clients), threading.Lock()

    def __call__(self, *args):
        with self.lock:
            client = next(self.next)
        return client(*args)


def score(release: Path, bench: Path, module: AdvisoryModule, encode, workers: int = 1) -> tuple[dict, list[dict]]:
    dialogues, turns = read_csv(bench / "tables/dialogues.csv"), read_csv(bench / "tables/turns.csv")
    train = training_dialogues(read_studio(release / "studio_cases.jsonl"), dialogues, turns)
    scenarios, cases = read_csv(release / "scenarios.csv"), read_csv(release / "cases.csv")
    old = Assistant.train(scenarios, train, field_conversations(read_csv(release / "reviews.csv"), cases))
    docs = [{**d, "crops": (d["crop"],)} for d in old.search.docs]
    search = HybridSearch(docs, encode([d["text"] for d in docs]))
    order = sorted(PATTERNS, key=lambda s: -old.planner.rate[s])
    common = Counter(s["decision_type"] for s in scenarios).most_common(1)[0][0]
    pool = Counter((d["crop"], d["decision_type"]) for d in docs)
    own = defaultdict(list)
    for t in sorted(turns, key=lambda t: int(t["turn_idx"])):
        own[t["dialogue_id"]].append(t)
    first = [own[d["dialogue_id"]][0]["text"] for d in dialogues]
    full = ["\n".join(t["text"] for t in own[d["dialogue_id"]] if t["role"] == "user") for d in dialogues]
    vectors = encode(first, query=True)
    with ThreadPoolExecutor(workers) as run:
        reply = list(run.map(lambda x: module.handle(x, USER), first))
        # Everything the farmer said in the dialogue, with the three questions used up: does the module then have anything to say?
        used = [Turn("bot", q) for q in list(_questions())[:3]]
        late = list(run.map(lambda x: module.handle(x, USER, used), full))

    rows, private = [], []
    for d, text, everything, v, r, l in zip(dialogues, first, full, vectors, reply, late):
        kind, crop = d["decision_type"], d["crop"]
        new, was, m = module.router.route(text, v), old.router.route(text), {}
        m["crop_correct.now"], m["crop_correct.0.1.0"] = new["crop"] == crop, was["crop"] == crop
        m["decision_type.now"], m["decision_type.0.1.0"], m["decision_type.baseline"] = new["best_guess"] == kind, was["decision_type"] == kind, common == kind
        m["decision_type_sure.share"] = not new["unsure"]
        if not new["unsure"]:
            m["decision_type_sure.now"] = new["best_guess"] == kind
        same = lambda hits: np.mean([h["decision_type"] == kind for h in hits])
        a, b = search.search(text, v, new["crop"]), old.search.search(text, crop=was["crop"])
        if a and b:
            total = sum(n for (c, _), n in pool.items() if c == crop)
            m["search_top5_same_decision.now"], m["search_top5_same_decision.0.1.0"] = same(a), same(b)
            m["search_top5_same_decision.baseline"] = pool[crop, kind] / max(total, 1)
        asked = find_slots(first_question(own[d["dialogue_id"]]) or "")
        if asked:
            known = known_slots(text)
            now, before = module.planner.rank(new["best_guess"], new["crop"], find_slots(text), find_slots(text), set(), module.answered(text), v), old.planner.rank(was["decision_type"], known)
            fixed = [s for s in order if s not in known]
            for name, ranked in (("now", now), ("0.1.0", before), ("baseline", fixed)):
                m[f"first_question.{name}"], m[f"top3_questions.{name}"] = bool(set(ranked[:1]) & asked), bool(set(ranked[:3]) & asked)
        expert_asks = next((t["intent"] == "clarify" for t in own[d["dialogue_id"]] if t["role"] == "assistant"), False)
        may_advise = d["may_advise_on_s1"].strip().lower() in {"true", "1", "yes"}
        m["did_not_advise_first.now"], m["did_not_advise_first.baseline"] = (r.action in {"answer_draft", "call_hafas"}) == may_advise, not may_advise
        rows.append({"sid": d["scenario_id"], "crop": crop, "kind": kind, "m": m, "reply": r, "late": l, "expert_asks": expert_asks,
                     "range": len(d["acceptable_envelope"].strip()) > 2})
        draft = " ".join(c["text"] for c in (l.for_expert or {}).get("draft", []))
        private.append({"dialogue_id": d["dialogue_id"], "crop": crop, "decision_type": kind, "farmer_message": text, "module_action": r.action, "module_reply": r.text,
                        "all_farmer_messages": everything, "later_action": l.action, "later_reason": l.reason, "draft_for_expert": draft})

    names, out = sorted({k for r in rows for k in r["m"]}), {}
    for n in names:
        have = [r for r in rows if n in r["m"]]
        by = defaultdict(list)
        for r in have:
            by[r["sid"]].append(float(r["m"][n]))
        out[n] = {**scenario_mean(by), "ci95_t": mean_t([r["m"][n] for r in have], [r["sid"] for r in have])["ci95_t"]}
    gain = {}
    for part in sorted({n.rsplit(".", 1)[0] if not n.endswith("0.1.0") else n[:-6] for n in names}):
        for other in ("0.1.0", "baseline"):
            have = [r for r in rows if f"{part}.now" in r["m"] and f"{part}.{other}" in r["m"]]
            if have:
                diff, sid = [float(r["m"][f"{part}.now"]) - float(r["m"][f"{part}.{other}"]) for r in have], [r["sid"] for r in have]
                by = defaultdict(list)
                for x, s in zip(diff, sid):
                    by[s].append(x)
                gain[f"{part}: now minus {other}"] = {**scenario_mean(by), "ci95_t": mean_t(diff, sid)["ci95_t"]}
    wrong = lambda key: {k: f"{sum(not r['m']['decision_type.now'] for r in rows if r[key] == k)} of {sum(r[key] == k for r in rows)}" for k in sorted({r[key] for r in rows})}
    ranged = [r for r in rows if r["range"]]
    return {
        "cases": {"dialogues": len(rows), "scenarios": len({r["sid"] for r in rows}), "expert_asked_first": sum(r["expert_asks"] for r in rows)},
        "scores": out, "differences": gain,
        "decision_type_wrong": {"by_crop": wrong("crop"), "by_decision_type": wrong("kind")},
        "first_reply": {"actions": dict(Counter(r["reply"].action for r in rows)), "reasons": dict(Counter(r["reply"].reason for r in rows))},
        "after_all_farmer_messages": {"actions": dict(Counter(r["late"].action for r in rows)), "reasons": dict(Counter(r["late"].reason for r in rows)),
                                      "draft_written": sum(bool((r["late"].for_expert or {}).get("draft")) for r in rows)},
        "advice_content": {"dialogues_with_an_acceptable_range": len(ranged), "of_these_with_a_draft": sum(bool((r["late"].for_expert or {}).get("draft")) for r in ranged),
                           "note": "Not scored. No person has rated the drafts."},
    }, private


def _questions():
    from .slots import QUESTIONS
    return (QUESTIONS[s] for s in ("field_history", "area", "location"))


def rating_sheet(rows: list[dict], path: Path, n: int = 30, seed: int = 20261223) -> int:
    """A blank sheet for two agronomists: outputs with a draft first, then an even spread of decision types."""
    rows = rows[:]
    random.Random(seed).shuffle(rows)
    seen, key = Counter(), {}
    for r in rows:
        seen[r["decision_type"]] += 1
        key[r["dialogue_id"]] = (not r["draft_for_expert"], seen[r["decision_type"]])
    pick = sorted(rows, key=lambda r: key[r["dialogue_id"]])[:n]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        shown = ["crop", "decision_type", "farmer_message", "module_action", "module_reply", "all_farmer_messages", "later_action", "draft_for_expert"]
        w.writerow(["no", *shown, *RATING])
        for i, r in enumerate(pick, 1):
            w.writerow([i, *(r[k] for k in shown), *[""] * len(RATING)])
    return len(pick)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("release", "bench", "private", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--servers", default="http://127.0.0.1:8091", help="comma-separated addresses of the local model")
    p.add_argument("--code", required=True, help="commit being scored; experiments/run_bench.sh checks that nothing is uncommitted")
    a = p.parse_args()
    from .drafting import LocalModel, SupportChecker
    from .screen import ModelScreen
    version, urls = a.code, a.servers.split(",")
    embedder, lock = Embedder(str(a.private / "models/multilingual-e5-large-instruct")), threading.Lock()

    def encode(texts, query=False):
        with lock:
            return embedder.encode(texts, query=query)
    embedder_like = type("E", (), {"encode": staticmethod(encode)})
    checker = SupportChecker(str(a.private / "models/MiniCheck-Flan-T5-Large"), embedder.device)
    module = build(a.release, a.private, embedder_like, hafas=MockHafas(), model=Pool([LocalModel(u) for u in urls]), screen=Pool([ModelScreen(u) for u in urls]), supports=checker)
    result, rows = score(a.release, a.bench, module, encode, len(urls))
    result = {"code": version, "built_from": module.counts, **result}
    stem = a.out.stem
    (a.private / f"{stem}_outputs.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    print("rating sheet rows", rating_sheet(rows, a.private / f"{stem}_rating_sheet.csv"))
    a.out.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
