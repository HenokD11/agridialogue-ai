"""E5 embeddings of the interview text, on one small GPU. python experiments/embed_all.py <private>"""
import json, sys
from pathlib import Path
import numpy as np
from agridialogue_ai.embed import Embedder
private = Path(sys.argv[1]); rows = json.loads((private / "full/interviews.json").read_text()); S = json.loads((private / "sets.json").read_text())
e = Embedder(str(private / "models/multilingual-e5-large-instruct")); far = lambda r, n: " ".join(r["said"]["farmer"][:n])[:2000]
np.savez(private / "full/emb.npz", items=e.encode([i["text"] for i in S["items"]], query=True), summary=e.encode([r["summary"][:2000] for r in rows], query=True),
         **{f"farmer{n}": e.encode([far(r, n) for r in rows], query=True) for n in (1, 3, 100)},
         queries=e.encode([q["text"] for q in S["queries"]], query=True))
# What the farmer had said before each expert question, for the planner.
keys = [(i, a["farmer_before"]) for i, r in enumerate(rows) for a in r["asked"][:24]]; uniq = sorted(set(k for k in keys if k[1]))
np.savez(private / "full/emb_before.npz", keys=np.array(uniq), vec=e.encode([" ".join(rows[i]["said"]["farmer"][:n])[-2000:] for i, n in uniq], query=True))
print("texts embedded", len(uniq) + 5 * len(rows))
