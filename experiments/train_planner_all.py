"""Which detail will an expert ask about next? Trained on every usable expert question, on the fixed folds.

python experiments/train_planner_all.py <private> [out.json]          train, pick settings, score
python experiments/train_planner_all.py kept <private> [out.json]   held-out score of the one setting the module uses
python experiments/train_planner_all.py rows <private>       final training rows, all folds, for agridialogue_ai.build
python experiments/train_planner_all.py embed <private>              vectors this script needs beyond embed_all.py (GPU, torch)
python experiments/train_planner_all.py label-rest <private> <urls> <parallel>   Gemma labels for questions past the 24th
python experiments/train_planner_all.py answered <private> <urls> <parallel>     what Gemma says the farmer had answered

The input is only what the farmer had said before the question, and which details the expert had asked by then.
The crop is the one the farmer's words name, if they name exactly one.
The main score is the next question about a new detail after the farmer speaks. It is often not the expert's first question,
so true first questions are scored apart. The right answer is Gemma's label of the question, and the word rules' label as a
second view. Settings are picked inside the training folds and the held-out folds are scored once. The bench is not used.
Totals only are printed and saved.

Needs, under <private>/full: interviews.json (build_all.py), emb.npz, emb_before.npz (embed_all.py), questions_*.json
(annotate_all.py) and planner/emb_extra.npz. planner/labels_rest.json and planner/gemma_answered.json are used if present.
"""
import copy, json, sys, threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations, product
from pathlib import Path
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from agridialogue_ai.annotate import MAX_QUESTIONS_READ, Annotator
from agridialogue_ai.data import questions
from agridialogue_ai.details import DetailReader
from agridialogue_ai.improved import CHECKLIST, LearnedPlanner
from agridialogue_ai.slots import COMPILED, FOLLOW_UPS, PATTERNS, answered_slots, find_crops, find_slots
from agridialogue_ai.stats import mean_t

names = list(PATTERNS); at = {n: j for j, n in enumerate(names)}; D = len(names); SIDE = ("farmer", "expert")
TRAIN = ("next question", "every question", "every question, next one counted 4 times", "every question and repeats", "unflagged, every question")
MAIN = "next question after the farmer speaks"
ALPHAS, CHECKS = (0, .5, 1, 2, 4), (True, False)
table = lambda sets: np.array([[n in s for n in names] for s in sets], float)
hot = lambda values, among: np.array([[v == a for a in among] for v in values], float)


class Data:
    """One row per expert question about a detail, asked after the farmer had spoken."""

    def __init__(self, private: Path):
        R = json.loads((private / "full/interviews.json").read_text()); S = json.loads((private / "sets.json").read_text())
        lab = {k: v for f in sorted((private / "full").glob("questions_*.json")) for k, v in json.loads(f.read_text()).items()}
        rest = json.loads(p.read_text()) if (p := private / "full/planner/labels_rest.json").exists() else {}
        full, before, extra = np.load(private / "full/emb.npz"), np.load(private / "full/emb_before.npz"), np.load(private / "full/planner/emb_extra.npz")
        vector = {(i, 0, n): v for (i, n), v in zip(before["keys"].tolist(), before["vec"])}
        vector.update({tuple(k): v for k, v in zip(extra["keys"].tolist(), extra["vec"])})
        assert extra["names"].tolist() == names
        count, asked, rows, repeated_first = Counter(), Counter(), [], set()
        for i, r in enumerate(R):
            a = lab.get(r["id"])
            count["interviews"] += 1
            if not r["asked"]:
                count["left out: no question in it"] += 1; continue
            if not a or "labels" not in a:
                count["left out: Gemma gave no labels"] += 1; continue
            n = Counter(q["who"] for q in r["asked"])
            # The adviser is the one who asks more. Gemma reads the opening for swapped names. Keep the interview only if both agree.
            if a["swapped"] and n["farmer"] >= n["expert"]:
                side = 1; count["used with speaker names swapped back"] += 1
            elif not a["swapped"] and n["expert"] >= n["farmer"]:
                side = 0
            else:
                count["left out: speakers unclear (Gemma and question counts disagree)"] += 1; continue
            adviser, farmer = SIDE[1 - side], SIDE[side]
            labels = a["labels"] + rest.get(r["id"], [])
            done, k = [], 0
            for number, q in enumerate(r["asked"]):
                if q["who"] != adviser: continue
                asked["adviser questions"] += 1
                if number >= len(labels):
                    asked["not labelled"] += 1; continue
                d = labels[number]
                if d not in at:
                    asked["about the crop name" if d == "crop" else "greeting, consent or other"] += 1; continue
                before_n = q[f"{farmer}_before"]; turns = r["said"][farmer][:before_n]; text = " ".join(turns)
                repeat = d in done
                if len(text) <= 15:
                    asked["about a detail, asked before the farmer had spoken (no row)"] += 1
                else:
                    asked["about a detail, repeat of an earlier one (training only)" if repeat else "about a detail, first time (row)"] += 1
                    rows.append({"i": i, "swapped": side, "k": k, "repeat": repeat, "want": at[d], "words": find_slots(q["q"]), "done": list(done), "text": text,
                                 "last": turns[-1], "v": vector[i, side, before_n], "asks_it": any(d in find_slots(q_) for q_ in questions(text))})
                    if repeat and not k: repeated_first.add(i)
                    k += not repeat
                if not repeat: done.append(d)
        used = {x["i"] for x in rows}
        count["left out: no question about a detail after the farmer spoke"] = count["interviews"] - len(used) - sum(v for k, v in count.items() if k.startswith("left out"))
        count["interviews used"] = len(used)
        scored = {x["i"] for x in rows if not x["repeat"] and not x["k"]}
        self.funnel = {"interviews": dict(count), "questions": dict(asked),
                       "scored interviews where the first question after the farmer spoke repeated an earlier one (next new one scored)": len(repeated_first & scored)}
        col = lambda f: np.array([f(R[x["i"]]) for x in rows])
        self.N = len(rows); self.R = R; self.S = S
        self.fold, self.case_crop, self.g, self.kind = col(lambda r: r["fold"]), col(lambda r: r["crop"]), col(lambda r: r["scenario"]), col(lambda r: r["label"])
        self.rid = col(lambda r: r["id"]); self.quality = col(lambda r: not {"reads_question", "no_probing"} & set(r["rules"]))
        self.want = np.array([x["want"] for x in rows]); self.step = np.array([x["k"] for x in rows]); self.new = np.array([not x["repeat"] for x in rows])
        self.swapped = np.array([x["swapped"] == 1 for x in rows])
        self.text = [x["text"] for x in rows]; self.asks_it = np.array([x["asks_it"] for x in rows])
        self.V = np.array([x["v"] for x in rows], np.float32)
        self.named = table([find_slots(t) for t in self.text]); self.last = table([find_slots(x["last"]) for x in rows])
        self.mentions = np.log1p(np.array([[len(COMPILED[n].findall(t)) for n in names] for t in self.text], float))
        self.given = table([answered_slots(t) for t in self.text]) > 0; self.done = table([x["done"] for x in rows])
        self.skip = self.given | (self.done > 0)  # the same for every method
        self.gold = table([x["words"] for x in rows]) > 0
        self.sim = self.V @ extra["details"].T
        self.crop = np.array([c[0] if len(c := find_crops(t)) == 1 else "" for t in self.text])  # as the bot finds it
        self.kinds, self.crops = sorted(set(self.kind)), sorted(set(self.case_crop))
        brief = {q["id"]: q for q in S["queries"]}; qid = [q["id"] for q in S["queries"]]
        self.brief = [brief[s]["text"] for s in self.g]; self.BV = full["queries"][[qid.index(s) for s in self.g]]
        self.queries = full["queries"]; self.qid = qid
        self.items = full["items"], np.array([x["label"] for x in S["items"]]), np.array([x["fold"] for x in S["items"]])
        self.folds = sorted(set(self.fold.tolist()))
        main = self.new & (self.step == 0)
        first, later, worded = main & ~self.done.any(1), self.new & np.isin(self.step, (1, 2)), self.gold.any(1)
        self.sets = {MAIN: main, "next question, unflagged interviews": main & self.quality,
                     "next question, word-rule labels": main & worded, "next question, Gemma label on the word-rule rows": main & worded,
                     "true first detail question": first, "true first detail question, word-rule labels": first & worded,
                     "second and third questions after the farmer speaks": later, "second and third, word-rule labels": later & worded}
        self.masks = {TRAIN[0]: (main, 1), TRAIN[1]: (self.new, 1), TRAIN[2]: (self.new, np.where(main, 4., 1.)),
                      TRAIN[3]: (np.ones(self.N, bool), 1), TRAIN[4]: (self.new & self.quality, 1)}


def once(method):
    """Remember results, and let threads that ask for the same one wait for it."""
    lock = threading.Lock()

    def get(self, *key):
        with lock:
            slot = self.__dict__.setdefault("box", {}).setdefault((method.__name__, *key), [threading.Lock(), None])
        with slot[0]:
            if slot[1] is None: slot[1] = method(self, *key)
        return slot[1]
    return get


class Study:
    """Everything here takes the set E of folds that must not be learned from."""

    def __init__(self, d: Data):
        self.d = d

    @once
    def guesses(self, E):
        """Decision type from the farmer's words, as the bot guesses it. A row's own fold and the folds in E are never used."""
        d = self.d; items, y, f = d.items; guess = np.empty(d.N, object)
        for fold in d.folds:
            out = list(E | {fold})
            model = LogisticRegression(C=30, class_weight="balanced", max_iter=1500).fit(items[~np.isin(f, out)], y[~np.isin(f, out)])
            guess[d.fold == fold] = model.predict(d.V[d.fold == fold])
        return guess

    def training(self, E, train):
        mask, weight = self.d.masks[train]
        use = mask & ~np.isin(self.d.fold, list(E))
        return use, np.broadcast_to(weight, self.d.N)[use]

    def test(self, E):
        return np.isin(self.d.fold, list(E))

    @once
    def fit(self, kind, train, C, vec, E):
        """Scores (rows x details) for the rows in folds E, from a model that never saw them."""
        d = self.d; tr, w = self.training(E, train); te = self.test(E)
        out = np.full((d.N, D), np.nan)
        X = np.hstack([hot(self.guesses(E), d.kinds), hot(d.crop, d.crops), d.named, d.last, d.done, np.minimum(d.step, 5)[:, None] / 5]).astype(np.float32)
        if vec == "tfidf":
            words = TfidfVectorizer(min_df=3, ngram_range=(1, 2), sublinear_tf=True).fit([t for t, u in zip(d.text, tr) if u])
            X = sparse.hstack([sparse.csr_matrix(X), words.transform(d.text)]).tocsr()
        elif vec:
            X = np.hstack([X, vec * d.V])
        if kind == "multi":
            m = LogisticRegression(C=C, max_iter=1000).fit(X[tr], d.want[tr], sample_weight=w)
            P = np.zeros((te.sum(), D)); P[:, m.classes_] = m.predict_proba(X[te])
        else:  # one model per detail, the form LearnedPlanner has
            P = np.zeros((te.sum(), D))
            for j in range(D):
                y = d.want[tr] == j
                if y.sum() > 4: P[:, j] = LogisticRegression(C=C, max_iter=1000).fit(X[tr], y, sample_weight=w).predict_proba(X[te])[:, 1]
        out[te] = P
        return out

    def pair_features(self, E, rows, base):
        """rows x details x features, with "the farmer mentioned this detail" as a feature of its own, shared by all details."""
        d = self.d; n = rows.sum(); one = np.broadcast_to(np.eye(D, dtype=np.float32), (n, D, D))
        m, last, mentions, sim = (x[rows][:, :, None] for x in (d.named, d.last, d.mentions, d.sim))
        cross = lambda cols: (one[:, :, :, None] * cols[:, None, None, :]).reshape(n, D, -1)
        parts = [one, m, one * m, last, mentions, m / np.maximum(d.named[rows].sum(1), 1)[:, None, None], 5 * (sim - sim.mean(1, keepdims=True)),
                 cross(hot(self.guesses(E)[rows], d.kinds)), cross(hot(d.crop[rows], d.crops)), cross(np.minimum(d.step, 5)[rows][:, None] / 5),
                 np.broadcast_to(d.done[rows].sum(1)[:, None, None] / 5, (n, D, 1))]
        if base is not None: parts.append(np.log(base[rows] + 1e-3)[:, :, None])
        return np.concatenate(parts, 2).astype(np.float32)

    @once
    def pair(self, train, C, stack, E):
        d = self.d; tr, w = self.training(E, train); te = self.test(E)
        base = None
        if stack:  # the stacked score of a training row comes from a model that did not see its fold either
            base = np.full((d.N, D), np.nan)
            for fold in d.folds:
                if fold not in E:
                    rows = tr & (d.fold == fold); base[rows] = self.fit("multi", train, .05, 3, E | {fold})[rows]
            base[te] = self.fit("multi", train, .05, 3, E)[te]
        y = (np.arange(D)[None] == d.want[tr][:, None])
        X, keep = self.pair_features(E, tr, base), ~d.skip[tr] | y  # a repeated question keeps its own answer
        m = LogisticRegression(C=C, max_iter=1500).fit(X[keep], y[keep], sample_weight=np.repeat(w[:, None], D, 1)[keep])
        score = m.decision_function(self.pair_features(E, te, base).reshape(te.sum() * D, -1)).reshape(-1, D)
        p = np.exp(score - score.max(1, keepdims=True))
        out = np.full((d.N, D), np.nan); out[te] = p / p.sum(1, keepdims=True)
        return out

    def scores(self, config, E):
        return self.pair(*config[1:], E) if config[0] == "pair" else self.fit(*config, E)

    # From scores to questions
    def rank(self, score, E, check, alpha=0):
        """(order of details, whether there is a question to ask at all). Skipped and unlisted details are removed, as the bot does."""
        d = self.d; M = np.log(np.nan_to_num(score) + 1e-9) + alpha * d.named
        M = np.where(d.skip, -np.inf, M)
        if check:
            guess = self.guesses(E)
            M = np.where(table([CHECKLIST[t] for t in guess]) > 0, M, -np.inf)
        order = np.argsort(-M, 1, kind="stable")
        return order, np.isfinite(np.take_along_axis(M, order, 1))

    def hits(self, order, valid):
        d = self.d; top = order[:, 0]
        return {"top1": (top == d.want) & valid[:, 0], "word": d.gold[np.arange(d.N), top] & valid[:, 0],
                "top3": ((order[:, :3] == d.want[:, None]) & valid[:, :3]).any(1)}


def label(config, check, alpha):
    if config[0] == "pair":
        text = f"pair model, C={config[2]}{', stacked on embedding model' if config[3] else ''}"
    else:
        text = f"{'softmax' if config[0] == 'multi' else 'one model per detail'}, C={config[2]}, text={ {0: 'none', 'tfidf': 'tf-idf'}.get(config[3], f'E5 x{config[3]}') }"
    return f"{text}; rows: {config[1]}; mention weight {alpha}; {'with' if check else 'no'} checklist"


def summary(study, hit):
    """Mean over scenarios, with 95% interval, for each scoring set."""
    d = study.d; out = {}
    for s, use in d.sets.items():
        out[s] = mean_t(hit[key_of(s)][use], d.g[use])
    out["top 3, next question"] = mean_t(hit["top3"][d.sets[MAIN]], d.g[d.sets[MAIN]])
    return out


def key_of(scoring_set):
    return "word" if scoring_set.endswith("word-rule labels") else "top1"


def difference(study, a, b):
    d = study.d; out = {}
    for s, use in (*d.sets.items(), ("top 3, next question", d.sets[MAIN])):
        key = "top3" if s.startswith("top 3") else key_of(s)
        out[s] = mean_t((a[key].astype(float) - b[key])[use], d.g[use])
    return out


def group_mean(values, groups):
    box = defaultdict(list)
    for v, g in zip(values, groups): box[g].append(v)
    return float(np.mean([np.mean(v) for v in box.values()]))


def current_designs(study):
    """The LearnedPlanner form (word-rule or Gemma labels, C=0.3, E5 x3), scored as the bot runs it."""
    d = study.d; S = d.S
    brief = {q["id"]: n for n, q in enumerate(S["queries"])}; sets_of = lambda M: [{n for n, v in zip(names, row) if v} for row in M]
    old = [x for x in S["field"] if x["good"] and find_slots(x["first"])]  # as build.py builds it
    old_fold = np.array([x["fold"] for x in old])
    old_mentioned = [find_slots(S["queries"][brief[x["scenario"]]]["text"] + "\n" + x["before"]) for x in old]
    scenario_named = [find_slots(b + "\n" + t) for b, t in zip(d.brief, d.text)]
    designs = {}
    for kind in ("farmer's words", "scenario text"):
        T = (d.kind, scenario_named, d.BV, d.case_crop) if kind == "scenario text" else None
        for rows in TRAIN[:2]:
            designs[f"current design, all interviews, {rows}, trained on {kind}"] = (rows, T)
    designs = {BASE: None, **designs}
    named_now = sets_of(d.named); out = {}

    def run(job):
        name, fold = job; te = d.fold == fold; E = frozenset([fold]); guess = study.guesses(E)
        if designs[name] is None:
            tr = np.where(old_fold != fold)[0]
            fit = ([old[i]["label"] for i in tr], [old[i]["crop"] for i in tr], [old_mentioned[i] for i in tr],
                   d.queries[[brief[old[i]["scenario"]] for i in tr]], [find_slots(old[i]["first"]) for i in tr])
        else:
            rows, source = designs[name]; tr = np.where(study.training(E, rows)[0])[0]
            kind, mentioned, vec, crop = source if source else (guess, named_now, d.V, d.crop)
            fit = (list(kind[tr]), list(crop[tr]), [mentioned[i] for i in tr], vec[tr], [{names[d.want[i]]} for i in tr])
        model = LearnedPlanner().fit(*fit)
        def predict(kinds, mentioned, vectors):
            X = model._x(list(kinds), list(d.crop[te]), mentioned, vectors); P = np.zeros((te.sum(), D))
            for n, m in model.models.items(): P[:, at[n]] = m.predict_proba(X)[:, 1]
            return P
        where = np.where(te)[0]
        return name, fold, predict(guess[te], [named_now[i] for i in where], d.V[te]), predict(guess[te], [scenario_named[i] for i in where], d.BV[te])

    P = {(n, t): np.zeros((d.N, D)) for n in designs for t in (0, 1)}
    with ThreadPoolExecutor(10) as pool:
        for name, fold, a, b in pool.map(run, [(n, f) for n in designs for f in d.folds]):
            P[name, 0][d.fold == fold], P[name, 1][d.fold == fold] = a, b
    for (name, test), score in P.items():
        if test and "scenario text" not in name: continue
        for check in CHECKS:
            # each fold's rows use that fold's router
            orders = [study.rank(score, frozenset([f]), check) for f in d.folds]
            order, valid = (np.zeros_like(orders[0][n]) for n in (0, 1))
            for f, (o, v) in zip(d.folds, orders): order[d.fold == f], valid[d.fold == f] = o[d.fold == f], v[d.fold == f]
            key = name + (" | tested on scenario text (reference)" if test else "") + ("" if check else " | no checklist")
            out[key] = study.hits(order, valid)
    return out


def baselines(study):
    """Same order every time, and: a mentioned detail first, commonest first."""
    d = study.d; rate = np.zeros((d.N, D))
    for fold in d.folds:  # how common each detail is, counted apart for first and for later questions
        for now, seen in ((d.step == 0, d.step == 0), (d.step > 0, d.step > 0)):
            tr = (d.fold != fold) & d.new & seen
            rate[(d.fold == fold) & now] = np.bincount(d.want[tr], minlength=D) / tr.sum()
    scenario_named = table([find_slots(b + "\n" + t) for b, t in zip(d.brief, d.text)])
    out = {}
    for name, score in (("same order every time", rate), ("simple rule: ask about a mentioned detail", rate + d.named),
                        ("simple rule | tested on scenario text (reference)", rate + scenario_named)):
        M = np.where(d.skip, -np.inf, score); order = np.argsort(-M, 1, kind="stable")
        out[name] = study.hits(order, np.isfinite(np.take_along_axis(M, order, 1)))
    return out


HEADLINE, RULE = "nested: best of all settings (headline)", "simple rule: ask about a mentioned detail"
BASE = "current planner: 605 interviews, first question, scenario text"


def configs():
    yield from (("multi", t, C, v) for t, C, v in product(TRAIN, (.01, .05, .3), (0, 1, 3, "tfidf")))
    yield from (("ovr", t, C, 3) for t, C in product(TRAIN, (.03, .3)))
    yield from (("pair", t, C, s) for t, C, s in product(TRAIN, (.1, 1, 10), (False, True)))


def nested(study):
    """For each outer fold, score every setting on the other folds (one inner fold held out at a time) and take the best."""
    d = study.d; every = list(configs()); main = d.sets[MAIN]
    singles = [frozenset([f]) for f in d.folds]; couples = [frozenset(c) for c in combinations(d.folds, 2)]
    plain = [c for c in every if c[0] != "pair"]
    with ThreadPoolExecutor(10) as pool:
        list(pool.map(lambda j: study.scores(*j), [(c, E) for E in singles + couples for c in plain]))
        print("softmax and per-detail models fitted", flush=True)
        list(pool.map(lambda j: study.scores(*j), [(c, E) for E in singles + couples for c in every if c[0] == "pair"]))
        print("pair models fitted", flush=True)
    candidates = [(c, check, alpha) for c in every for check in CHECKS for alpha in ((0,) if c[0] == "pair" else ALPHAS)]
    inner = {}  # (outer fold, candidate) -> score on the training folds only
    listed = {E: table([CHECKLIST[t] for t in study.guesses(E)]) > 0 for E in couples + singles}
    for c in every:
        ranked = {}
        for E in couples + singles:
            te = study.test(E) & main; score = study.scores(c, E)
            L = np.log(np.nan_to_num(score[te]) + 1e-9)
            for check, alpha in product(CHECKS, (0,) if c[0] == "pair" else ALPHAS):
                M = np.where(d.skip[te], -np.inf, L + alpha * d.named[te])
                if check: M = np.where(listed[E][te], M, -np.inf)
                top = M.argmax(1); ok = np.zeros(d.N, bool); ok[te] = (top == d.want[te]) & np.isfinite(M[np.arange(len(top)), top])
                ranked[E, check, alpha] = ok
        for check, alpha in product(CHECKS, (0,) if c[0] == "pair" else ALPHAS):
            for k in d.folds:
                pooled = np.zeros(d.N, bool)
                for j in d.folds:
                    if j != k: rows = d.fold == j; pooled[rows] = ranked[frozenset([k, j]), check, alpha][rows]
                use = main & (d.fold != k)
                inner[k, (c, check, alpha)] = group_mean(pooled[use], d.g[use])
            pooled = np.zeros(d.N, bool)  # out-of-fold over all folds, used only to name the final setting
            for k in d.folds: pooled[d.fold == k] = ranked[frozenset([k]), check, alpha][d.fold == k]
            inner["all", (c, check, alpha)] = group_mean(pooled[main], d.g[main])
    families = {
        "nested: trained model alone (softmax or per detail)": lambda c, check, alpha: c[0] != "pair" and alpha == 0,
        "nested: trained model plus a mention weight": lambda c, check, alpha: c[0] != "pair" and alpha > 0,
        "nested: pair model with mentioned as a feature": lambda c, check, alpha: c[0] == "pair",
        HEADLINE: lambda c, check, alpha: True,
        "nested: best of all settings, with checklist": lambda c, check, alpha: check,
        "nested: best of all settings, no checklist": lambda c, check, alpha: not check,
    }
    out, picks, used = {}, {}, {}
    for name, allow in families.items():
        pool_ = [x for x in candidates if allow(*x)]
        order, valid = np.zeros((d.N, D), int), np.zeros((d.N, D), bool); chosen = []
        for k in d.folds:
            c, check, alpha = max(pool_, key=lambda x: inner[k, x]); used[name, k] = c, check, alpha
            o, v = study.rank(study.scores(c, frozenset([k])), frozenset([k]), check, alpha)
            order[d.fold == k], valid[d.fold == k] = o[d.fold == k], v[d.fold == k]
            chosen.append({"fold": k, "setting": label(c, check, alpha), "inner score": round(inner[k, (c, check, alpha)], 3)})
        out[name] = study.hits(order, valid)
        final = max(pool_, key=lambda x: inner["all", x])
        picks[name] = {"picked per held-out fold": chosen, "picked on all folds": label(*final),
                       "its out-of-fold score (optimistic, chosen on it)": round(inner["all", final], 3), "config": [*final[0], final[1], final[2]]}
    return out, picks, used, len(candidates)


def ceiling(d):
    """How often do two interviews on the same scenario ask the same detail? The release does not say who the expert was."""
    out = {}
    for name, use in (("next question", d.sets[MAIN]), ("next question, unflagged", d.sets["next question, unflagged interviews"]),
                      ("true first detail question", d.sets["true first detail question"])):
        box = defaultdict(list)
        for s, w in zip(d.g[use], d.want[use]): box[s].append(int(w))
        pair, mode = {}, {}
        for s, w in box.items():
            if len(w) < 2: continue
            pair[s] = np.mean([a == b for a, b in combinations(w, 2)])
            got = []
            for n, x in enumerate(w):  # the commonest first detail of the other interviews on this scenario; ties share the credit
                c = Counter(w[:n] + w[n + 1:]); best = [k for k, v in c.items() if v == max(c.values())]
                got.append((x in best) / len(best))
            mode[s] = got
        out[name] = {"two interviews on one scenario ask the same detail here": mean_t(list(pair.values()), list(pair)),
                     "predicting the commonest such detail of the other interviews on the scenario": mean_t(
                         [x for v in mode.values() for x in v], [s for s, v in mode.items() for _ in v])}
    return out


def sensitivity(private, d, used, hit):
    """The settings picked in the folds, under two changes to what the planner is given."""
    main_rows = d.sets[MAIN]; out = {}

    def refit(study):
        got = np.zeros(d.N, bool)
        for k in d.folds:
            c, check, alpha = used[HEADLINE, k]; E = frozenset([k])
            got[d.fold == k] = study.hits(*study.rank(study.scores(c, E), E, check, alpha))["top1"][d.fold == k]
        return got

    score = lambda h, use=main_rows: mean_t(h[use], d.g[use])
    minus = lambda a, b, use=main_rows: mean_t((a.astype(float) - b)[use], d.g[use])
    other = copy.copy(d); other.crop = d.case_crop; study = Study(other); got = refit(study)
    current = current_designs(study)[BASE]["top1"]
    out["case crop given instead of the crop in the farmer's words"] = {
        "headline": score(got), "current planner": score(current),
        "headline: farmer's words minus case crop": minus(hit[HEADLINE]["top1"], got),
        "current planner: farmer's words minus case crop": minus(hit[BASE]["top1"], current),
        "headline minus simple rule": minus(got, hit[RULE]["top1"])}
    if (p := private / "full/planner/gemma_answered.json").exists():  # the bot also skips what Gemma says is answered
        answered = json.loads(p.read_text()); rows = np.array([i for i in np.where(main_rows)[0] if d.rid[i] in answered])
        other = copy.copy(d); other.skip = d.skip.copy()
        other.skip[rows] |= table([answered[d.rid[i]] for i in rows]) > 0
        got = refit(Study(other)); rule = baselines(Study(other))[RULE]["top1"]
        use = np.zeros(d.N, bool); use[rows] = True  # only the rows Gemma was asked about
        out["also skip details Gemma says are answered"] = {"rows checked": len(rows),
            "rows where the right detail is then skipped": int(other.skip[rows, d.want[rows]].sum()),
            "headline": score(got, use), "simple rule": score(rule, use), "headline minus simple rule": minus(got, rule, use),
            "headline without this skip, same rows": score(hit[HEADLINE]["top1"], use)}
    return out


def embed(private):
    """Vectors emb_before.npz lacks: the other speaker's words (for swapped names), farmer words past question 24, the detail questions."""
    from agridialogue_ai.embed import Embedder
    R = json.loads((private / "full/interviews.json").read_text())
    have = {tuple(k) for k in np.load(private / "full/emb_before.npz")["keys"].tolist()}
    keys = sorted({(i, side, a[f"{who}_before"]) for i, r in enumerate(R) for a in r["asked"] for side, who in enumerate(SIDE)
                   if a[f"{who}_before"] and (side or (i, a["farmer_before"]) not in have)})
    model = Embedder(str(private / "models/multilingual-e5-large-instruct"))
    vec = model.encode([" ".join(R[i]["said"][SIDE[side]][:n])[-2000:] for i, side, n in keys], query=True)
    (private / "full/planner").mkdir(exist_ok=True)
    np.savez(private / "full/planner/emb_extra.npz", keys=np.array(keys), vec=vec, names=np.array(names),
             details=model.encode([FOLLOW_UPS[n] for n in names], query=True))
    print("vectors", len(keys))


def ask_all(jobs, urls, parallel, make):
    """Run each job on one of the local models, three tries each. Returns the results in order and a count of failures."""
    models = [make(u) for u in urls.split(",")]; failed = Counter()

    def run(a):
        n, job = a
        for _ in range(3):
            try: return job(models[n % len(models)])
            except Exception as e: err = type(e).__name__
        failed[err] += 1

    with ThreadPoolExecutor(parallel) as pool: return list(pool.map(run, enumerate(jobs))), failed


def label_rest(private, urls, parallel):
    """The questions annotate_all.py left out, same prompt, 12 a request to stay inside the context."""
    todo = [(r["id"], r["start"], [a["q"] for a in r["asked"][at:at + 12]]) for r in json.loads((private / "full/interviews.json").read_text())
            for at in range(MAX_QUESTIONS_READ, len(r["asked"]), 12)]
    got, failed = ask_all([lambda m, s=start, q=asked: m.questions(s, q)["labels"] for _, start, asked in todo], urls, parallel,
                          lambda u: Annotator(u))
    out = {}
    for (key, _, asked), labels in zip(todo, got): out.setdefault(key, []).extend(labels or ["other"] * len(asked))
    (private / "full/planner/labels_rest.json").write_text(json.dumps(out))
    print("interviews", len(out), "questions", sum(map(len, out.values())), "failed requests", dict(failed))


def answered(private, urls, parallel):
    """What the bot's detail reader says the farmer had answered before the scored next question. It is slow, so rows are
    taken in a random order and saved every 100: a stopped run leaves a random sample."""
    d = Data(private); rows = np.random.default_rng(0).permutation(d.sets[MAIN].nonzero()[0]); out = {}; failures = Counter()
    for start in range(0, len(rows), 100):
        part = rows[start:start + 100]
        got, failed = ask_all([lambda m, t=d.text[i][-3000:]: sorted(m(t)) for i in part], urls, parallel, lambda u: DetailReader(u, timeout=300))
        out.update({d.rid[i]: v for i, v in zip(part, got) if v is not None}); failures.update(failed)
        (private / "full/planner/gemma_answered.json").write_text(json.dumps(out))
        print("rows", len(out), "of", len(rows), "failed", dict(failures), "details marked answered", sum(map(len, out.values())), flush=True)


def main():
    private = Path(sys.argv[1]); d = Data(private); study = Study(d)
    out = {"funnel": d.funnel, "rows": {"all": d.N, "first time a detail is asked": int(d.new.sum()), **{s: int(u.sum()) for s, u in d.sets.items()}}}
    main_rows = d.sets[MAIN]
    out["crop in the farmer's words, next-question rows"] = {"exactly one named": int((d.crop[main_rows] != "").sum()),
                                                           "and it is the case's crop": int((d.crop[main_rows] == d.case_crop[main_rows]).sum())}
    out["next-question rows with another detail asked before the farmer spoke"] = int(d.done[main_rows].any(1).sum())
    print(json.dumps(out, indent=1), flush=True)
    listed = {f: table([CHECKLIST[t] for t in study.guesses(frozenset([f]))]) > 0 for f in d.folds}
    allowed = np.zeros((d.N, D), bool)
    for f in d.folds: allowed[d.fold == f] = listed[f][d.fold == f]
    out["rows no method can get right"] = {s: {"of": int(u.sum()), "detail already answered in the farmer's words (skipped by all)": int(d.skip[u, d.want[u]].sum()),
                                               "detail not in the checklist for the guessed type": int((~allowed[u, d.want[u]]).sum())} for s, u in d.sets.items()}
    out["word rules against Gemma's label"] = {"same detail": round(float(d.gold[d.new, d.want[d.new]].mean()), 3), "word rules find nothing": round(float((~d.gold[d.new].any(1)).mean()), 3)}
    out["ceiling estimate"] = ceiling(d); print(json.dumps({k: out[k] for k in list(out)[2:]}, indent=1), flush=True)

    hit = {**baselines(study), **current_designs(study)}
    print("fixed designs done", flush=True)
    chosen, picks, used, tried = nested(study); hit.update(chosen)
    out["settings tried"] = tried; out["picks"] = picks
    base, rule, headline = BASE, RULE, HEADLINE
    out["results"] = {k: summary(study, v) for k, v in hit.items()}
    out["differences"] = {f"{k} minus {b.split(':')[0]}": difference(study, v, hit[b]) for k, v in hit.items() for b in (base, rule) if k != b}

    parts = {"the farmer had mentioned a detail": main_rows & (d.named.sum(1) > 0), "the farmer had mentioned none": main_rows & (d.named.sum(1) == 0),
             "farmer's words did not already ask about the target detail": main_rows & ~d.asks_it,
             "interviews with speaker names as recorded": main_rows & ~d.swapped}
    out["next question, parts"] = {p: {k: mean_t(hit[k]["top1"][u], d.g[u]) for k in (headline, rule, base)} |
                                    {"headline minus simple rule": mean_t((hit[headline]["top1"].astype(float) - hit[rule]["top1"])[u], d.g[u])} for p, u in parts.items()}
    out["sensitivity, next question"] = sensitivity(private, d, used, hit)
    print(json.dumps(out["sensitivity, next question"], indent=1))
    for k, v in out["results"].items():
        print(f"{k:100}", *(f"{x['mean']:.3f}" for x in v.values()))
    print("columns:", list(next(iter(out["results"].values()))))
    print(json.dumps(picks, indent=1))
    if len(sys.argv) > 2: Path(sys.argv[2]).write_text(json.dumps(out, indent=1) + "\n")


def kept(private, path=None):
    """The setting of improved.NextDetailPlanner. It was chosen after seeing the folds, so main() has the cautious (nested) figure."""
    d = Data(private); study = Study(d); order, valid = np.zeros((d.N, D), int), np.zeros((d.N, D), bool); u = d.sets[MAIN]
    for fold in d.folds:
        E = frozenset([fold]); o, v = study.rank(study.scores(("ovr", TRAIN[1], .3, 3), E), E, False, 1); at_ = d.fold == fold
        order[at_], valid[at_] = o[at_], v[at_]
    hit = {"kept planner": study.hits(order, valid), **{k: v for k, v in {**baselines(study), **current_designs(study)}.items() if k in (RULE, BASE, "same order every time")}}
    listed = table([CHECKLIST[k] for k in d.kind]) > 0; row = np.arange(d.N)
    out = {"results": {k: summary(study, v) for k, v in hit.items()},
           "differences": {f"kept planner minus {b.split(':')[0]}": difference(study, hit["kept planner"], hit[b]) for b in (RULE, BASE)},
           "outside the old checklist for the case's decision type": {"rows": int(u.sum()), "expert": int((~listed[row, d.want])[u].sum()), "kept planner": int((~listed[row, order[:, 0]])[u].sum())},
           "next-question rows where the expert had asked about a detail before the farmer spoke": int(d.done[u].any(1).sum())}
    print(json.dumps({k: v if k != "results" else {n: {s: x["mean"] for s, x in r.items()} for n, r in v.items()} for k, v in out.items()}, indent=1))
    if path: Path(path).write_text(json.dumps(out, indent=1) + "\n")


def write_rows(private):
    """The rows build.py trains the final planner on. The decision type of a row is guessed without its own fold."""
    d = Data(private); u = d.new; path = private / "full/planner/training_rows.npz"
    np.savez(path, details=names, kind=Study(d).guesses(frozenset())[u].astype(str), crop=d.crop[u], mentioned=d.named[u] > 0, last=d.last[u] > 0,
             asked=d.done[u] > 0, count=d.step[u], vector=d.V[u], target=np.array(names)[d.want[u]])
    path.chmod(0o600); print("rows", int(u.sum()), "interviews", len(set(d.rid[u])), "scenarios", len(set(d.g[u])))


if __name__ == "__main__":
    step = {"rows": write_rows, "kept": kept, "embed": embed, "label-rest": label_rest, "answered": answered}.get(sys.argv[1])
    if step:
        step(Path(sys.argv[2]), *(sys.argv[3:4]), *map(int, sys.argv[4:5]))
    else:
        main()
