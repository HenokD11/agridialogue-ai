"""Train the decision-type router on written questions and all interviews, on the fixed folds.

python experiments/train_router_all.py <private> [out.json]. The bench is not used. Totals only.
"""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from agridialogue_ai.stats import mean_t

private = Path(sys.argv[1]); S = json.loads((private / "sets.json").read_text()); R = json.loads((private / "full/interviews.json").read_text())
E = dict(np.load(private / "full/emb.npz")); I = S["items"]
y, f = np.array([i["label"] for i in I]), np.array([i["fold"] for i in I]); fy, ff, sc = np.array([r["label"] for r in R]), np.array([r["fold"] for r in R]), [r["scenario"] for r in R]
seen, g = {}, [None] * len(I)
for n, i in enumerate(I):  # identical openings and their scenario count as one group
    g[n] = seen.setdefault(" ".join(i["text"].lower().split()[-12:]), n)
text = {"summary": [r["summary"] for r in R], **{f"farmer{n}": [" ".join(r["said"]["farmer"][:n]) for r in R] for n in (1, 3, 100)}}
has = {k: np.array([len(t) > 15 for t in v]) for k, v in text.items()}; labels = sorted(set(y))
SETS = {"written only (current)": ((), 0), "plus farmer's first turn": (("farmer1",), .25), "plus first three farmer turns": (("farmer3",), .25), "plus all farmer turns": (("farmer100",), .25),
        "plus summaries": (("summary",), .25), "plus three turns and summaries": (("farmer3", "summary"), .25), "plus everything": (("farmer1", "farmer3", "farmer100", "summary"), .15),
        "plus everything, full weight": (("farmer1", "farmer3", "farmer100", "summary"), 1.0), "interviews only": (("farmer1", "farmer3", "farmer100", "summary"), None)}


def job(a):
    (name, (views, w)), C, k = a
    X, Y, W = [E["items"][f != k]], [y[f != k]], [np.full((f != k).sum(), 1.0 if w is not None else 1e-6)]
    for v in views:
        t = (ff != k) & has[v]; X.append(E[v][t]); Y.append(fy[t]); W.append(np.full(t.sum(), w or 1.0))
    m = LogisticRegression(C=C, class_weight="balanced", max_iter=1500).fit(np.vstack(X), np.concatenate(Y), sample_weight=np.concatenate(W))
    return name, C, k, {"items": m.predict_proba(E["items"][f == k]), **{v: m.predict_proba(E[v][ff == k]) for v in text}}


jobs = [(s, C, k) for s in SETS.items() for C in (3, 30) for k in range(5)]
with ThreadPoolExecutor(10) as run: done = list(run.map(job, jobs))
P = {}
for name, C, k, r in done:
    for v, p in r.items():
        P.setdefault((name, C), {}).setdefault(v, np.zeros((len(I) if v == "items" else len(R), len(labels))))[(f if v == "items" else ff) == k] = p
L, out, right = np.array(labels), {"interviews": len(R), "written items": len(I)}, {}
for key, r in P.items():
    right[key] = {v: (L[p.argmax(1)] == (y if v == "items" else fy)) for v, p in r.items()}
sets = {"items": (np.ones(len(I), bool), g), **{v: (has[v], sc) for v in text}}
score = lambda q, v: mean_t(q[v][sets[v][0]], [s for s, h in zip(sets[v][1], sets[v][0]) if h])
base = right["written only (current)", 30]
for (name, C), q in right.items():
    out[f"{name}, C={C}"] = {**{v: score(q, v) for v in sets}, "gain": {v: score({v: q[v].astype(float) - base[v]}, v) for v in sets}}
    m = {v: score(q, v)["mean"] for v in sets}; out[f"{name}, C={C}"]["selection score"] = round((m["items"] + m["farmer3"]) / 2, 3)
    print(f"{name:34} C={C:<3}", *(f"{v}={x:.3f}" for v, x in m.items()), "select", out[f"{name}, C={C}"]["selection score"])
common = {v: max(np.mean([a == l for a, h in zip(y if v == "items" else fy, sets[v][0]) if h]) for l in labels) for v in sets}; out["always most common"] = {k: round(float(x), 3) for k, x in common.items()}; print("always most common", out["always most common"])
np.savez(private / "full/router_oof.npz", **{f"{n}|{C}|{v}": p for (n, C), r in P.items() for v, p in r.items()})
if len(sys.argv) > 2: Path(sys.argv[2]).write_text(json.dumps(out, indent=1) + "\n")
