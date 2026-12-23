"""Embed the private comparison sets with one model. Run on a GPU node."""
import json, sys, time
from pathlib import Path
import numpy as np
from agridialogue_ai.embed import Embedder

private, name = Path(sys.argv[1]), sys.argv[2]
s = json.loads((private / "sets.json").read_text()); m = Embedder(str(private / "models" / name)); t = time.time(); out = {}
out["items"] = m.encode([x["text"] for x in s["items"]], query=True)
out["field_open"] = m.encode([x["opening"] or " " for x in s["field"]], query=True)
out["field_doc"] = m.encode([x["text"] for x in s["field"]])
out["queries"] = m.encode([x["text"] for x in s["queries"]], query=True)
for k in ("am_q", "en_q"):
    out[k] = m.encode([x[k] for x in s["pairs"]], query=True)
for k in ("am_d", "en_d"):
    out[k] = m.encode([x[k] for x in s["pairs"]])
np.savez(private / f"emb_{name}.npz", **out)
print(name, m.device, round(time.time() - t, 1), "s", {k: v.shape for k, v in out.items()})
