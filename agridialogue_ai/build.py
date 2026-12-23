"""Train the module from the restricted tables, in place. The result holds farmer text and stays in the private folder."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .bot_adapter import AdvisoryModule, ApprovedAnswer
from .data import field_conversations, opener, questions, read_csv, read_studio, speaker_turns
from .embed import Embedder
from .improved import EmbeddingRouter, HybridSearch, LearnedPlanner
from .knowledge import Document, split_passages
from .slots import find_slots, known_slots

MODEL = "multilingual-e5-large-instruct"


def build(release: Path, private: Path, embedder: Embedder | None = None, **options) -> AdvisoryModule:
    embedder = embedder or Embedder(str(private / "models" / MODEL))
    embed = embedder.encode
    fold = json.loads((private / "folds.json").read_text())["fold"]  # bench records and near copies are already out
    scenarios = {s["scenario_id"]: s for s in read_csv(release / "scenarios.csv") if f"scenario:{s['scenario_id']}" in fold}
    studio = [r for r in read_studio(release / "studio_cases.jsonl") if f"studio:{r['id']}" in fold]
    kind = lambda r: (r.get("decisionContext") or {}).get("decision_type")
    texts = [f"{s['title']} {s['text']}" for s in scenarios.values()] + [opener(r) for r in studio if kind(r)]
    labels = [s["decision_type"] for s in scenarios.values()] + [kind(r) for r in studio if kind(r)]
    router = EmbeddingRouter().fit(embed(texts, query=True), labels)

    cases = {c["release_id"]: c for c in read_csv(release / "cases.csv")}
    rows = []
    for f in field_conversations(read_csv(release / "reviews.csv"), list(cases.values())):
        sid, before, first = cases[f["id"]]["scenario_id"], [], ""
        if not f["good_for_questions"] or sid not in scenarios:
            continue
        for who, said in speaker_turns(f["text"]):
            if who == "expert" and questions(said):
                first = questions(said)[0]
                break
            if who == "farmer":
                before.append(said)
        if find_slots(first):
            brief = scenarios[sid]["text"]
            rows.append((f["decision_type"], f["crop"], known_slots(brief) | known_slots(" ".join(before)), sid, find_slots(first)))
    ids = sorted({r[3] for r in rows})
    vector = dict(zip(ids, embed([scenarios[i]["text"] for i in ids], query=True)))
    planner = LearnedPlanner().fit([r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], [vector[r[3]] for r in rows], [r[4] for r in rows])

    approved = [ApprovedAnswer(r["id"], opener(r), " ".join(t["text"] for t in r["turns"] if t.get("intent") == "advise" and (t.get("text") or "").strip()),
                               r["metadata"]["crop"]) for r in studio if r["status"] == "l2_agreed"]
    documents = []
    listing = private / "kb" / "documents.json"
    for d in json.loads(listing.read_text()) if listing.exists() else []:
        pages = json.loads((private / "kb" / d.pop("pages")).read_text())
        kept, dropped = split_passages(Document(**{**d, "crops": tuple(d["crops"])}), pages)
        documents += [{"id": p.id, "text": p.text, "crops": p.document.crops, "trust": "licensed_document", "citation": p.citation()} for p in kept]
        print(d["id"], "passages kept", len(kept), "left out", dropped)
    search = HybridSearch(documents, embed([d["text"] for d in documents])) if documents else None
    module = AdvisoryModule(embed, router, planner, search, [a for a in approved if a.answer.strip()], **options)
    module.counts = {"router_examples": len(texts), "planner_examples": len(rows), "approved_answers": len(module.approved), "passages": len(documents)}
    return module


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--release", type=Path, required=True)
    p.add_argument("--private", type=Path, required=True)
    a = p.parse_args()
    print(build(a.release, a.private).counts)
