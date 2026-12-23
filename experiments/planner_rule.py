"""Score the planner with the old rule (named = known) and the new one (only answered details are skipped), on the fixed folds.

python experiments/planner_rule.py <private> [out.json]. Prints and saves totals only. Every rule is scored on all 605 interviews.
"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from agridialogue_ai.improved import CHECKLIST
from agridialogue_ai.slots import PATTERNS, answered_slots, find_slots, known_slots
from agridialogue_ai.stats import mean_t

private = Path(sys.argv[1]); S = json.loads((private / "sets.json").read_text()); names = list(PATTERNS)
E = np.load(private / "emb_multilingual-e5-large-instruct.npz")
F = [x for x in S["field"] if x["good"] and find_slots(x["first"])]
qid = [q["id"] for q in S["queries"]]; brief = {q["id"]: q["text"] for q in S["queries"]}
fold, g = np.array([x["fold"] for x in F]), [x["scenario"] for x in F]
vec = E["queries"][[qid.index(s) for s in g]]; lab, crop = [x["label"] for x in F], [x["crop"] for x in F]
table = lambda sets: np.array([[n in s for n in names] for s in sets])
first, opening3 = table([find_slots(x["first"]) for x in F]), table([find_slots(" ".join(x["asked"])) for x in F])
said = [brief[x["scenario"]] + "\n" + x["before"] for x in F]
old = table([known_slots(x["before"]) | known_slots(brief[x["scenario"]]) for x in F])
named, answered = table([find_slots(t) for t in said]), table([answered_slots(t) for t in said])
gem = json.loads((private / "gemma_state.json").read_text()) if (private / "gemma_state.json").exists() else None
judged = table([{n for n in names if gem[t][n] == "answered"} for t in said]) if gem else None

# The decision type is the router's own guess, made without seeing this fold, as when the bot runs.
I = S["items"]; iy, jf = np.array([i["label"] for i in I]), np.array([i["fold"] for i in I]); guess = np.array(lab, dtype=object)
for k in range(5):
    guess[fold == k] = LogisticRegression(C=30, class_weight="balanced", max_iter=2000).fit(E["items"][jf != k], iy[jf != k]).predict(vec[fold == k])
allowed = np.array([[n in CHECKLIST[t] for n in names] for t in guess])
one = lambda v, kinds: np.array([[a == b for b in kinds] for a in v], float)


def learned(features):
    out = np.zeros(first.shape); kinds, crops = sorted(set(lab)), sorted(set(crop))
    X, Z = (np.hstack([one(v, kinds), one(crop, crops), *[f.astype(float) for f in features], 3 * vec]) for v in (lab, guess))
    for k in range(5):
        tr, te = fold != k, fold == k
        for j in range(len(names)):
            if first[tr, j].sum() > 4:
                out[te, j] = LogisticRegression(C=0.3, max_iter=1000).fit(X[tr], first[tr, j]).predict_proba(Z[te])[:, 1]
    return out


fixed = np.zeros(first.shape)
for k in range(5):
    fixed[fold == k] = opening3[fold != k].mean(0)
was, now, nothing = learned([old]), learned([named]), np.zeros_like(old)
runs = {
    "old rule: planner": (was, old, allowed), "old rule: same order every time": (fixed, old, None),
    "new rule, plain facts only: planner": (now, answered, allowed), "new rule, plain facts only: same order every time": (fixed, answered, None),
    "nothing skipped: planner": (now, nothing, allowed)}
if gem:
    given = judged | answered  # what the module skips when the local model is on
    runs |= {"new rule, with Gemma: planner": (now, given, allowed), "new rule, with Gemma: planner, no checklist": (now, given, None),
             "new rule, with Gemma: same order every time": (fixed, given, None)}
runs["simple check: ask about a mentioned detail, commonest first"] = (fixed + named, given if gem else answered, None)
could = ~(first & ~old).any(1); out, hits = {"interviews": len(F), "scenarios": len(set(g))}, {}
for name, (score, skip, ok) in runs.items():
    M = np.where(skip, -1.0, score if ok is None else np.where(ok, score, -0.5)); order = np.argsort(-M, axis=1, kind="stable")
    at = lambda gold, n: np.take_along_axis(gold & ~skip, order[:, :n], 1).any(1)
    hits[name] = at(first, 1)
    out[name] = {"first_question": mean_t(hits[name], g), "first_question_top3": mean_t(at(first, 3), g),
                 "in_first_three_expert_questions": mean_t(at(opening3, 1), g),
                 "can_never_match": int((~(first & ~skip).any(1)).sum()),
                 "right_among_interviews_the_old_rule_could_match": mean_t(hits[name][~could], [s for s, c in zip(g, could) if not c]),
                 "right_among_interviews_the_old_rule_blocked": mean_t(hits[name][could], [s for s, c in zip(g, could) if c])}
    if gem:
        out[name]["asks_what_gemma_says_is_answered"] = mean_t(judged[np.arange(len(F)), order[:, 0]], g)
for rule, skip in (("old", old), ("new", given if gem else answered)):
    out[f"{rule} rule: random choice"] = mean_t([(f & ~s).sum() / max((~s).sum(), 1) for f, s in zip(first, skip)], g)
diff = lambda a, b: mean_t(hits[a].astype(float) - hits[b], g)
# Closer to real use: the module sees only what the farmer said before the question, not the scenario text it was trained on.
before = np.load(private / "emb_before.npy"); where = [n for n, x in enumerate(S["field"]) if x["good"] and find_slots(x["first"])]
use = np.array([len(x["before"]) > 15 for x in F]); spoken = table([find_slots(x["before"]) for x in F]); facts = table([answered_slots(x["before"]) for x in F])
kinds, crops = sorted(set(lab)), sorted(set(crop)); real, heard = np.zeros(first.shape), np.empty(len(F), dtype=object)
for k in range(5):
    tr, te = fold != k, (fold == k) & use
    if te.any():
        heard[te] = LogisticRegression(C=30, class_weight="balanced", max_iter=2000).fit(E["items"][jf != k], iy[jf != k]).predict(before[where][te])
        X = np.hstack([one(lab, kinds), one(crop, crops), named.astype(float), 3 * vec])[tr]
        Z = np.hstack([one(heard[te], kinds), one([c for c, t in zip(crop, te) if t], crops), spoken[te].astype(float), 3 * before[where][te]])
        for j in range(len(names)):
            if first[tr, j].sum() > 4:
                real[te, j] = LogisticRegression(C=0.3, max_iter=1000).fit(X, first[tr, j]).predict_proba(Z)[:, 1]
ok = np.array([[n in CHECKLIST.get(t, names) for n in names] for t in heard]); gu = [s for s, u in zip(g, use) if u]; res = {}
old_spoken = table([known_slots(x["before"]) for x in F])
for name, skip, score in (("new rule: planner", facts, np.where(ok, real, -0.5)), ("old rule: planner", old_spoken, np.where(ok, real, -0.5)), ("same order every time", facts, fixed), ("simple check", facts, fixed + spoken)):
    top = np.argsort(-np.where(skip, -1.0, score), axis=1, kind="stable")[:, 0]; res[name] = (first & ~skip)[np.arange(len(F)), top][use]
out["only the farmer's own words before the question"] = {"interviews": int(use.sum()), **{k: mean_t(v, gu) for k, v in res.items()},
    "new minus old": mean_t(res["new rule: planner"].astype(float) - res["old rule: planner"], gu), "new minus same order": mean_t(res["new rule: planner"].astype(float) - res["same order every time"], gu)}
old_ok = ~could; out["on the interviews the old rule could match, new minus old"] = mean_t((hits[("new rule, with Gemma" if gem else "new rule, plain facts only") + ": planner"].astype(float) - hits["old rule: planner"])[old_ok], [s for s, o in zip(g, old_ok) if o])
best = "new rule, with Gemma: " if gem else "new rule, plain facts only: "
pairs = [(best + "planner", "old rule: planner"), (best + "planner", "simple check: ask about a mentioned detail, commonest first"), (best + "planner", best + "same order every time")]
if gem:
    pairs += [(best + "planner, no checklist", best + "planner"), (best + "planner", "new rule, plain facts only: planner")]
out["differences"] = {f"{a} minus {b}": diff(a, b) for a, b in pairs}
if gem:
    blocked = first & old
    state = [gem[t][n] for t, row in zip(said, blocked) for n, b in zip(names, row) if b]
    out["details the old rule blocked, as Gemma sees them"] = {s: state.count(s) for s in ("missing", "mentioned", "answered")}
    out["new rule against Gemma, answered details over all interviews"] = {"both": int((answered & judged).sum()), "only_rule": int((answered & ~judged).sum()), "only_gemma": int((judged & ~answered).sum())}
if len(sys.argv) > 2:
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1) + "\n")
for k, v in out.items():
    if isinstance(v, dict) and "first_question" in v:
        print(f"{k:42}", *(f"{m}={x['mean'] if isinstance(x, dict) else x}" for m, x in v.items()), v["first_question"]["ci95_t"])
    else:
        print(k, v)
