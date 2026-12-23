"""Train the module from the restricted tables, in place. The result holds farmer text and stays in the private folder."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .bot_adapter import AdvisoryModule, ApprovedAnswer
from .data import opener, read_csv, read_studio
from .embed import Embedder
from .improved import SLOTS, EmbeddingRouter, HybridSearch, NextDetailPlanner
from .knowledge import Document, split_passages

MODEL = "multilingual-e5-large-instruct"
PLANNER_ROWS = "full/planner/training_rows.npz"
AMHARIC_ROWS = "full/amharic/training_rows.npz"


def build(release: Path, private: Path, embedder: Embedder | None = None, **options) -> AdvisoryModule:
    embedder = embedder or Embedder(str(private / "models" / MODEL))
    embed = embedder.encode
    fold = json.loads((private / "folds.json").read_text())["fold"]  # bench records and near copies are already out
    scenarios = {s["scenario_id"]: s for s in read_csv(release / "scenarios.csv") if f"scenario:{s['scenario_id']}" in fold}
    studio = [r for r in read_studio(release / "studio_cases.jsonl") if f"studio:{r['id']}" in fold]
    kind = lambda r: (r.get("decisionContext") or {}).get("decision_type")
    texts = [f"{s['title']} {s['text']}" for s in scenarios.values()] + [opener(r) for r in studio if kind(r)]
    labels = [s["decision_type"] for s in scenarios.values()] + [kind(r) for r in studio if kind(r)]
    with np.load(private / AMHARIC_ROWS) as z:  # Amharic interview texts, written by experiments/amharic_all.py rows
        amharic = z["vector"], z["label"].tolist()
    router = EmbeddingRouter().fit(embed(texts, query=True), labels, amharic)

    with np.load(private / PLANNER_ROWS) as z:  # one row per expert question, written by experiments/train_planner_all.py rows
        r = {k: z[k] for k in z.files}
    assert r["details"].tolist() == SLOTS, "The planner rows were made with another list of details. Write them again."
    sets = lambda key: [{s for s, on in zip(SLOTS, row) if on} for row in r[key]]
    planner = NextDetailPlanner().fit(r["kind"].tolist(), r["crop"].tolist(), sets("mentioned"), sets("last"), sets("asked"), r["count"], r["vector"], r["target"].tolist())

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
    module.counts = {"router_examples": len(texts), "amharic_router_examples": len(amharic[1]), "planner_examples": len(r["target"]), "approved_answers": len(module.approved), "passages": len(documents)}
    return module


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--release", type=Path, required=True)
    p.add_argument("--private", type=Path, required=True)
    a = p.parse_args()
    print(build(a.release, a.private).counts)
