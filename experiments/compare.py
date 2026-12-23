"""Compare the simple and improved parts on the fixed folds. python experiments/compare.py router|planner|search <private>"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from agridialogue_ai.improved import CHECKLIST
from agridialogue_ai.planner import QuestionPlanner
from agridialogue_ai.router import Router
from agridialogue_ai.search import DialogueSearch
from agridialogue_ai.slots import PATTERNS, find_slots, known_slots
from agridialogue_ai.stats import mean_t

part, private = sys.argv[1], Path(sys.argv[2])
S = json.loads((private / "sets.json").read_text())
MODELS = {"afrie5": "AfriE5-Large-instruct", "me5": "multilingual-e5-large-instruct"}
E = {k: dict(np.load(private / f"emb_{v}.npz")) for k, v in MODELS.items()}
out = {}


def report(name, score, groups, base=None):
    out[name] = mean_t(score, groups)
    if base is not None:
        out[name]["minus_simple"] = mean_t(np.array(score, float) - np.array(base, float), groups)


def router():
    I, F = S["items"], S["field"]
    y, f = np.array([i["label"] for i in I]), np.array([i["fold"] for i in I])
    fy, ff = np.array([x["label"] for x in F]), np.array([x["fold"] for x in F])
    has = np.array([len(x["opening"]) > 15 for x in F])
    # Identical openings and their scenario count as one group.
    seen, g = {}, [None] * len(I)
    for n, i in enumerate(I):
        g[n] = seen.setdefault(" ".join(i["text"].lower().split()[-12:]), n)
    labels = sorted(set(y)); P = {}
    texts, opens = [i["text"] for i in I], [x["opening"] for x in F]
    for name in ("tfidf", "tfidf+field", "afrie5", "me5", "afrie5+field", "me5+field"):
        P[name], P[name + "|field"] = np.zeros((len(I), len(labels))), np.zeros((len(F), len(labels)))
        for k in range(5):
            tr, te, ftr, fte = f != k, f == k, (ff != k) & has, ff == k
            use = "field" in name
            yy = np.concatenate([y[tr], fy[ftr]]) if use else y[tr]
            w = np.concatenate([np.ones(tr.sum()), np.full(ftr.sum(), 0.25)]) if use else None
            if name.startswith("tfidf"):
                X = [t for t, a in zip(texts, tr) if a] + ([t for t, a in zip(opens, ftr) if a] if use else [])
                m = Router().model
                m.fit(X, yy, **({"logisticregression__sample_weight": w} if use else {}))
                a, b = m.predict_proba([t for t, q in zip(texts, te) if q]), m.predict_proba([t or " " for t, q in zip(opens, fte) if q])
            else:
                e = E[name.split("+")[0]]
                X = np.concatenate([e["items"][tr], e["field_open"][ftr]]) if use else e["items"][tr]
                m = LogisticRegression(C=30, class_weight="balanced", max_iter=2000).fit(X, yy, sample_weight=w)
                a, b = m.predict_proba(e["items"][te]), m.predict_proba(e["field_open"][fte])
            cols = [labels.index(c) for c in m.classes_]
            P[name][np.ix_(te, cols)], P[name + "|field"][np.ix_(fte, cols)] = a, b
    for e in MODELS:
        for s in ("", "|field"):
            P[f"tfidf+field & {e}+field" + s] = (P["tfidf+field" + s] + P[f"{e}+field" + s]) / 2
    L = np.array(labels); sg = [x["scenario"] for x in F]
    top = max(labels, key=lambda c: (y == c).sum())
    report("questions: always most common", y == top, g); report("farmer turns: always most common", fy == top, sg)
    for n in [n for n in P if "|field" not in n]:
        report("questions: " + n, L[P[n].argmax(1)] == y, g, L[P["tfidf"].argmax(1)] == y)
        q = n + "|field"
        report("farmer turns: " + n, L[P[q].argmax(1)] == fy, sg, L[P["tfidf|field"].argmax(1)] == fy)
        c, ok = P[n].max(1), L[P[n].argmax(1)] == y
        bins = np.clip((c * 10).astype(int), 0, 9)
        out["questions: " + n]["calibration_error"] = round(float(sum((bins == b).mean() * abs(c[bins == b].mean() - ok[bins == b].mean()) for b in set(bins))), 3)
        out["questions: " + n]["accuracy_when_confidence_over"] = {str(t): [round(float(ok[c >= t].mean()), 2), round(float((c >= t).mean()), 2)] for t in (.4, .5, .6, .7) if (c >= t).any()}


def planner():
    F = [(n, x) for n, x in enumerate(S["field"]) if x["good"] and find_slots(x["first"])]
    names = list(PATTERNS); fold = np.array([x["fold"] for _, x in F]); g = [x["scenario"] for _, x in F]
    text = {q["id"]: q["text"] for q in S["queries"]}
    # The bot sees the farmer's problem first, so details in the brief count as already given.
    known = [known_slots(x["before"]) | known_slots(text[x["scenario"]]) for _, x in F]; asked = [find_slots(x["first"]) for _, x in F]
    A = np.array([[s in a for s in names] for a in [find_slots(" ".join(x["asked"])) for _, x in F]])
    A1 = np.array([[s in a for s in names] for a in asked])
    K = np.array([[s in k for s in names] for k in known], float)
    lab, crop = [x["label"] for _, x in F], [x["crop"] for _, x in F]
    hot = lambda v: np.array([[a == b for b in sorted(set(v))] for a in v], float)
    # Only text from before the question: the farmer's first turn can come after it and give the answer away.
    before = np.load(private / "emb_before.npy")[[n for n, _ in F]]
    brief = E["me5"]["queries"][[[q["id"] for q in S["queries"]].index(s) for s in g]]
    R = {k: np.zeros(A.shape) for k in ("same order every time", "by decision type (0.1.0)", "by type, first question only", "by type and crop", "regression: type, crop, known", "regression: plus text before the question", "regression: plus scenario brief")}
    for k in range(5):
        tr, te = fold != k, np.where(fold == k)[0]
        ex = lambda M, key: [(key[i], M[i]) for i in np.where(tr)[0]]
        def shrunk(M, key, strength=10.0):
            overall = M[tr].mean(0); res = np.zeros((len(te), len(names)))
            for r, i in enumerate(te):
                same = [j for j in np.where(tr)[0] if key[j] == key[i]]
                res[r] = (M[same].sum(0) + strength * overall) / (len(same) + strength)
            return res
        R["same order every time"][te] = A[tr].mean(0)
        R["by decision type (0.1.0)"][te] = shrunk(A, lab)
        R["by type, first question only"][te] = shrunk(A1, lab)
        R["by type and crop"][te] = shrunk(A1, list(zip(lab, crop)))
        for name, X in (("regression: type, crop, known", np.hstack([hot(lab), hot(crop), K])), ("regression: plus text before the question", np.hstack([hot(lab), hot(crop), K, 3 * before])), ("regression: plus scenario brief", np.hstack([hot(lab), hot(crop), K, 3 * brief]))):
            for j in range(len(names)):
                R[name][te, j] = LogisticRegression(C=0.3, max_iter=1000).fit(X[tr], A1[tr, j]).predict_proba(X[te])[:, 1] if A1[tr, j].sum() > 4 else 0
    # As the bot runs it: the decision type is the router's own guess, made without seeing this fold.
    I = S["items"]; iy, jf = np.array([i["label"] for i in I]), np.array([i["fold"] for i in I]); guess = np.array(lab, dtype=object)
    for k in range(5):
        guess[fold == k] = LogisticRegression(C=30, class_weight="balanced", max_iter=2000).fit(E["me5"]["items"][jf != k], iy[jf != k]).predict(brief[fold == k])
    kinds = sorted(set(lab)); one = lambda v: np.array([[a == b for b in kinds] for a in v], float); G = np.zeros(A.shape)
    for k in range(5):
        tr, te = fold != k, np.where(fold == k)[0]; X, Z = (np.hstack([one(v), hot(crop), K, 3 * brief]) for v in (lab, guess))
        for j in range(len(names)):
            if A1[tr, j].sum() > 4: G[te, j] = LogisticRegression(C=0.3, max_iter=1000).fit(X[tr], A1[tr, j]).predict_proba(Z[te])[:, 1]
    allowed = np.array([[s in CHECKLIST[g_] for s in names] for g_ in guess])
    R["as the bot runs it, no checklist"] = G
    R["as the bot runs it, with checklist (kept)"] = np.where(allowed, G, -0.5)
    out["router right about the decision type here"] = mean_t(guess == np.array(lab, dtype=object), g)
    out["share of experts' first questions outside the checklist"] = mean_t([not (a & CHECKLIST[l]) for a, l in zip(asked, lab)], g)
    hit = {}
    for name, M in R.items():
        M = np.where(K > 0, -1, M); order = np.argsort(-M, axis=1, kind="stable")
        hit[name] = [names[o[0]] in a for o, a in zip(order, asked)]
        report(name, hit[name], g, hit["same order every time"])
        out[name]["top3"] = mean_t([bool({names[i] for i in o[:3]} & a) for o, a in zip(order, asked)], g)["mean"]
    b010 = hit["by decision type (0.1.0)"]
    for name in hit: out[name]["minus_0.1.0"] = mean_t(np.array(hit[name], float) - np.array(b010, float), g)
    out["random"] = mean_t([np.mean([s in a for s in names if s not in k]) for a, k in zip(asked, known)], g)


FOLD = str.maketrans("ሐኀኸሠፀዐሃሓኃኻኣዓ", "ሀሀሀሰጸአሀሀሀሀአአ")


def bm25(docs, queries, analyzer="word", ngram=(1, 1), k1=1.2, b=0.75):
    v = CountVectorizer(analyzer=analyzer, ngram_range=ngram, token_pattern=r"(?u)\b\w+\b")
    D = v.fit_transform([d.translate(FOLD) for d in docs]).tocsr().astype(float); Q = (v.transform([q.translate(FOLD) for q in queries]) > 0).astype(float)
    n = np.asarray(D.sum(1)).ravel(); df = np.asarray((D > 0).sum(0)).ravel(); idf = np.log(1 + (len(docs) - df + .5) / (df + .5))
    rows = np.repeat(np.arange(D.shape[0]), np.diff(D.indptr))
    D.data = D.data * (k1 + 1) / (D.data + k1 * (1 - b + b * n[rows] / n.mean())) * idf[D.indices]
    return np.asarray((Q @ D.T).todense())


def search():
    z = lambda M: (M - M.mean(1, keepdims=True)) / (M.std(1, keepdims=True) + 1e-9)
    F, Q, P = S["field"], S["queries"], S["pairs"]
    sims = {}
    rel = np.array([[q["id"] == d["scenario"] for d in F] for q in Q]); same_type = np.array([[q["label"] == d["label"] for d in F] for q in Q]); same_crop = np.array([[q["crop"] == d["crop"] for d in F] for q in Q])
    old = DialogueSearch().fit([{"id": str(i), "text": d["text"], "crop": d["crop"]} for i, d in enumerate(F)])
    base = np.full(rel.shape, -1e9)
    for r, q in enumerate(Q):
        for pos, h in enumerate(old.search(q["text"], k=len(F))): base[r, int(h["id"])] = -pos
    sets = {"scenario brief to interviews, English": (rel, [q["fold"] for q in Q], [q["id"] for q in Q],
             {"word and character search (0.1.0)": base, "bm25": bm25([d["text"] for d in F], [q["text"] for q in Q]), **{m: E[m]["queries"] @ E[m]["field_doc"].T for m in E}})}
    for a, d, label in (("en", "en", "summary to its own interview, English"), ("am", "am", "summary to its own interview, Amharic"), ("am", "en", "Amharic summary to English interview"), ("en", "am", "English summary to Amharic interview")):
        qs, ds = [p[a + "_q"] for p in P], [p[d + "_d"] for p in P]
        c = {"bm25": bm25(ds, qs), **{m: E[m][a + "_q"] @ E[m][d + "_d"].T for m in E}}
        if a == d: c["bm25 characters"] = bm25(ds, qs, "char_wb", (3, 4))
        sets[label] = (np.eye(len(P), dtype=bool), [p["fold"] for p in P], [p["scenario"] for p in P], c)
    for label, (R, fold, g, c) in sets.items():
        fold = np.array(fold)
        def rr(M):
            rank = np.argsort(-M, axis=1, kind="stable")[:, :10]; h = np.take_along_axis(R, rank, 1)
            return np.where(h.any(1), 1 / (h.argmax(1) + 1), 0), h[:, :5].any(1)
        lex = max((k for k in c if "bm25" in k), key=lambda k: rr(c[k])[0].mean())
        for m in E:  # weight chosen on the other folds
            mixed, picks = np.zeros_like(c[m]), []
            grid = {w: w * z(c[m]) + (1 - w) * z(c[lex]) for w in (.3, .4, .5, .6, .7, .8, .9)}
            score = {w: rr(M)[0] for w, M in grid.items()}
            for k in range(5):
                w = max(grid, key=lambda w: score[w][fold != k].mean()); picks.append(w); mixed[fold == k] = grid[w][fold == k]
            c[f"{lex} + {m}"] = mixed; out[f"{label} | {lex} + {m} weights"] = picks
        first = next(iter(c)); b, _ = rr(c[first])
        for name, M in c.items():
            r, h = rr(M); report(f"{label} | {name}", r, g, b); out[f"{label} | {name}"]["found_in_top5"] = mean_t(h, g)["mean"]
            if R is rel:
                M5 = np.argsort(-np.where(same_crop, M, -1e12), axis=1)[:, :5]; out[f"{label} | {name}"]["top5_same_decision_same_crop"] = mean_t(np.take_along_axis(same_type, M5, 1).mean(1), g)["mean"]


{"router": router, "planner": planner, "search": search}[part]()
(private / f"compare_{part}.json").write_text(json.dumps(out, indent=1))
for k, v in out.items(): print(k, json.dumps(v) if isinstance(v, (dict, list)) else v)
