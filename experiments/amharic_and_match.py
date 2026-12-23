"""1) Does a router trained on English questions work on Amharic text? 2) Where should the approved-answer match floor sit?"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from agridialogue_ai.stats import mean_t
private = Path(sys.argv[1]); S = json.loads((private / "sets.json").read_text()); E = np.load(private / "emb_multilingual-e5-large-instruct.npz")
I, P = S["items"], S["pairs"]; y, f = np.array([i["label"] for i in I]), np.array([i["fold"] for i in I])
kind = {q["id"]: q["label"] for q in S["queries"]}; use = [n for n, p in enumerate(P) if p["scenario"] in kind]
py, pf, g = np.array([kind[P[n]["scenario"]] for n in use]), np.array([P[n]["fold"] for n in use]), [P[n]["scenario"] for n in use]
ok = {}; out = {}
for lang in ("en_q", "am_q"):
    X, r, c = E[lang][use], np.zeros(len(use), bool), np.zeros(len(use))
    for k in range(5):
        m = LogisticRegression(C=30, class_weight="balanced", max_iter=2000).fit(E["items"][f != k], y[f != k]); q = m.predict_proba(X[pf == k])
        r[pf == k], c[pf == k] = m.classes_[q.argmax(1)] == py[pf == k], q.max(1)
    ok[lang] = r; out["decision type from interview summaries, " + lang] = {**mean_t(r, g), "sure": round(float((c >= .5).mean()), 2), "right_when_sure": round(float(r[c >= .5].mean()), 2)}
out["amharic minus english"] = mean_t(ok["am_q"].astype(float) - ok["en_q"], g)
out["always most common"] = mean_t(py == max(set(y), key=list(y).count), g)
sim = E["items"] @ E["items"].T; other = f[:, None] != f[None]  # different fold means different problem
top = np.where(other, sim, -1).max(1)
out["closest question about a different problem, percentiles 50 90 99 100"] = [round(float(v), 3) for v in np.percentile(top, [50, 90, 99, 100])]
docs = E["queries"] @ E["field_doc"].T; same = np.array([[q["id"] == d["scenario"] for d in S["field"]] for q in S["queries"]])
out["passage similarity same problem, percentiles 5 25 50"] = [round(float(v), 3) for v in np.percentile(docs[same], [5, 25, 50])]
out["passage similarity other problem, percentiles 50 95 99"] = [round(float(v), 3) for v in np.percentile(docs[~same], [50, 95, 99])]
(private / "amharic_and_match.json").write_text(json.dumps(out, indent=1))
for k, v in out.items(): print(k, v)
