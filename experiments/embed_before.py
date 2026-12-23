"""Embed only what the farmer said before the expert's first question."""
import json, sys
from pathlib import Path
import numpy as np, torch
from agridialogue_ai.embed import Embedder
torch.set_num_threads(20); private = Path(sys.argv[1]); F = json.loads((private / "sets.json").read_text())["field"]
m = Embedder(str(private / "models/multilingual-e5-large-instruct"), "cpu")
idx = [n for n, x in enumerate(F) if x["good"] and x["before"].strip()]
out = np.zeros((len(F), 1024), np.float32); out[idx] = m.encode([F[n]["before"][:1200] for n in idx], query=True, batch=16)
np.save(private / "emb_before.npy", out); print("with text before the question:", len(idx), "of", sum(x["good"] for x in F))
