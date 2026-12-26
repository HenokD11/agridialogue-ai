"""Master set v2: exact case links from stt/recording_map.csv (no guessed pairs), several recordings of a case kept together, split by scenario, bench scenarios out.
Prints counts only. Writes master/{recordings.jsonl,conversations.csv,debriefs.csv,cases.jsonl,summary.json}. Private: farmer text."""
import collections, csv, hashlib, json, os, re
csv.field_size_limit(10**9); os.umask(0o077); A = os.environ["AGRI_ROOT"] + "/"; P = A + "private_artifacts/"; D = A + "data/release-deidentified/"; O = P + "textllm/master/"; cnt = collections.Counter
rd = lambda p: list(csv.DictReader(open(p, encoding="utf-8-sig"))); C = {c["release_id"]: c for c in rd(D + "cases.csv")}; fold = {k[9:] for k in json.load(open(P + "folds.json"))["fold"] if k.startswith("scenario:")}; MAP = {r["item_id"]: r for r in rd(P + "stt/recording_map.csv")}
BAD = {"debrief": {"debrief_repeats_conversation", "debrief_empty_or_nothing", "wrong_slot", "duplicate_audio", "placeholder_form"}, "conversation": {"wrong_slot", "duplicate_audio", "placeholder_form"}}; MIN = dict(conversation=40, debrief=12); REC = []
def put(rid, kind, half, case, am, en, flags, item=None, seconds=None, clear=None):
    c = C.get(case, {}); REC.append(dict(record_id=rid, kind=kind, half=half, case_id=case, item_id=item, amharic=am.strip(), english=en.strip(), words=len(am.split()), flags=flags, seconds=seconds, clear=clear, **{k: c.get(k, "") for k in ("scenario_id", "crop", "decision_type", "zone", "agroecology", "crop_stage")}))
CAT = {x["scenario_id"]: x for x in rd(D + "scenarios.csv")}; aud = rd(P + "stt/manifest.csv"); have = cnt((MAP[r["item_id"]]["case_id"], r["slot"]) for r in aud); mapped = collections.defaultdict(list); audio_items = {r["item_id"] for r in aud}
for r in MAP.values(): mapped[r["case_id"], r["kind"].replace("_audio", "")].append(r["item_id"])
old = {}
for r in rd(D + "reviews.csv"):
    f = {x.strip() for x in re.split(r"[|,;]", r["failed_rules"] or "")}
    for k in ("conversation", "debrief"):
        if (r["amharic_" + k] or r["english_" + k] or "").strip(): old[r["release_id"], k] = [r["amharic_" + k] or "", r["english_" + k] or "", sorted(f & BAD[k])]
for r in rd(D + "transcripts.csv"):
    k = r["release_id"], r["slot"]
    if k not in old or not old[k][0].strip(): old[k] = [r["transcript_amharic"] or "", r["transcript_english"] or "", old[k][2] if k in old else []]
for (case, k), (am, en, f) in old.items():
    rest = [i for i in mapped[case, k] if i not in audio_items]; put(f"{k}:{case}", k, "older", case, am, en, f, item=int(rest[0]) if len(rest) == 1 else None)
for r in aud:
    d = json.load(open(P + "stt_audit/repair/runs/final/clean/" + r["file"] + ".json")); H = [x for x in d.get("held_out", []) if x.get("reason") != "silence"]; held = {x["segment"] for x in H}
    S = sorted((s for s in d["segments"] if s["amharic"] and s["english"]), key=lambda s: s["segment"]); a, b = sum(s["end_s"] - s["start_s"] for s in S), sum(x["end_s"] - x["start_s"] for x in H); am, en, last = [], [], None
    for s in S:
        if last is not None and any(last < q < s["segment"] for q in held): am.append("…"); en.append("…")
        am.append(s["amharic"].strip()); en.append(s["english"].strip()); last = s["segment"]
    put(f"{r['slot']}:audio:{r['file']}", r["slot"], "audio", MAP[r["item_id"]]["case_id"], " ".join(am), " ".join(en), ["duplicate_recording"] if d.get("duplicate_of") else [], item=int(r["item_id"]), seconds=float(r["seconds"] or 0), clear=round(a / (a + b), 3) if a + b else 0.)
def sh(t): w = re.sub(r"[^\w\s]", " ", t).split(); return {tuple(w[i:i + 4]) for i in range(len(w) - 3)}
REC.sort(key=lambda r: (r["case_id"], r["kind"], r["item_id"] or 0)); seen, near = {}, collections.defaultdict(list)
for r in REC:
    t = re.sub(r"\W+", "", r["amharic"]); g = sh(r["amharic"]); twin = any(g and h and len(g & h) / min(len(g), len(h)) > .6 for h in near[r["case_id"], r["kind"]]); same = near[r["case_id"], "conversation"] if r["kind"] == "debrief" else []
    if r["case_id"] not in C: u, w = "no", "case not released (consent, not submitted, or excluded)"
    elif not r["amharic"]: u, w = ("hold", "English only, no Amharic") if r["english"] else ("no", "no usable text")
    elif r["flags"]: u, w = "no", "flagged: " + r["flags"][0]
    elif t in seen: u, w = "no", "same text as another"
    elif r["words"] < MIN[r["kind"]]: u, w = "no", "too short"
    elif twin: u, w = "no", "repeats another recording of the same case"
    elif g and any(len(g & h) / len(g) > .6 for h in same if h): u, w = "no", "debrief repeats the conversation"
    elif r["half"] == "audio" and r["clear"] < .5:  # owner decision 2026-12-25: keep the clear parts of recordings with 30-50% clear speech, labelled partial
        part = r["clear"] >= .3 and r["words"] >= dict(conversation=80, debrief=30)[r["kind"]]; u, w = ("use", "") if part else ("hold", "too little clear speech")
    else: u, w = "use", ""
    r["use"], r["reason"] = u, w; r["partial"] = u == "use" and r["half"] == "audio" and r["clear"] < .5; r["near_bench"] = r["case_id"] in C and r["scenario_id"] not in fold  # owner decision 2026-12-25: include these field cases, in training only, labelled
    if t and r["case_id"] in C: seen.setdefault(t, r["record_id"]); near[r["case_id"], r["kind"]].append(g)
from sklearn.feature_extraction.text import TfidfVectorizer
ids = sorted(CAT); X = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit_transform([" ".join(CAT[i]["text"].lower().split()) for i in ids]); Z = (X @ X.T).toarray(); root = {i: i for i in ids}
def top(i):
    while root.get(i, i) != i: i = root[i]
    return i
for a in range(len(ids)):
    for b in range(a): 
        if Z[a, b] >= .5: root[top(ids[a])] = top(ids[b])
print("groups of near-identical scenarios", sum(v > 1 for v in cnt(map(top, ids)).values()), "holding", sum(v for v in cnt(map(top, ids)).values() if v > 1))
# split by scenario: fixed hash order, fill test to ~8% and val to ~4% of ready cases
ready = collections.defaultdict(set); [ready[top(r["scenario_id"])].add(r["case_id"]) for r in REC if r["use"] == "use" and not r["near_bench"] and not r["partial"]]; N = sum(map(len, ready.values())); split, k = {}, 0
for s in sorted(ready, key=lambda s: hashlib.sha1(("split2:" + s).encode()).hexdigest()): split[s] = "test" if k < .08 * N else "val" if k < .12 * N else "train"; k += len(ready[s])
for r in REC:
    if (r["near_bench"] or r["partial"]) and r["use"] == "use": split.setdefault(top(r["scenario_id"]), "train")
for r in REC: r["split"] = split.get(top(r["scenario_id"]), "") if r["use"] == "use" else ""
cols = ["record_id", "case_id", "kind", "half", "use", "reason", "split", "near_bench", "partial", "clear", "words", "seconds", "item_id", "scenario_id", "crop", "decision_type", "zone", "agroecology", "crop_stage", "amharic", "english"]
with open(O + "recordings.jsonl", "w", encoding="utf-8") as f: [f.write(json.dumps(r, ensure_ascii=False) + "\n") for r in REC]
for k in ("conversation", "debrief"):
    with open(O + k + "s.csv", "w", encoding="utf-8-sig", newline="") as f: w = csv.DictWriter(f, cols, extrasaction="ignore"); w.writeheader(); w.writerows(r for r in REC if r["kind"] == k)
by = collections.defaultdict(lambda: dict(conversation=[], debrief=[])); [by[r["case_id"]][r["kind"]].append(r) for r in REC if r["use"] == "use"]
with open(O + "cases.jsonl", "w", encoding="utf-8") as f:
    for i, v in by.items(): f.write(json.dumps(dict(case_id=i, near_bench=C[i]["scenario_id"] not in fold, split=split[top(C[i]["scenario_id"])], **{k: C[i][k] for k in ("scenario_id", "crop", "decision_type", "zone", "agroecology", "crop_stage")}, **{k: [dict(record_id=r["record_id"], amharic=r["amharic"], english=r["english"], clear=r["clear"], partial=r["partial"]) for r in v[k]] for k in v}), ensure_ascii=False) + "\n")
def cases(L, name): c, d = ({r["case_id"] for r in L if r["kind"] == k} for k in ("conversation", "debrief")); print(f"{name}: recordings {len(L)} (conv {sum(r['kind'] == 'conversation' for r in L)}, deb {sum(r['kind'] == 'debrief' for r in L)}) | cases with conv {len(c)}, deb {len(d)}, both {len(c & d)}, either {len(c | d)}")
cases([r for r in REC if r["amharic"]], "Amharic text, all"); cases([r for r in REC if r["amharic"] and r["case_id"] in C], "Amharic text, released cases"); cases([r for r in REC if r["use"] == "use"], "READY"); print("released cases with neither text", len(C) - len({r["case_id"] for r in REC if r["amharic"]} & C.keys()))
n = cnt((r["kind"], r["use"], r["reason"]) for r in REC); [print("  ", *k, "|", v) for k, v in sorted(n.items())]
for s in ("train", "val", "test"): cases([r for r in REC if r["split"] == s], s + f" ({len({r['scenario_id'] for r in REC if r['split'] == s})} scenarios)")
print("ready cases with several recordings of one kind", {k: sum(len(v[k]) > 1 for v in by.values()) for k in ("conversation", "debrief")}, "| words", sum(r["words"] for r in REC if r["use"] == "use")); json.dump({" / ".join(k): v for k, v in n.items()}, open(O + "summary.json", "w"), indent=1)
S = collections.defaultdict(set); [S[r["scenario_id"]].add(r["split"]) for r in REC if r["split"]]; print("CHECK scenarios in two splits", sum(len(v) > 1 for v in S.values()), "| near-bench ready, by split", dict(cnt(r["split"] for r in REC if r["near_bench"] and r["use"] == "use")), "| ready not released", sum(r["use"] == "use" and MAP.get(str(r["item_id"]), {}).get("in_release", "1") != "1" for r in REC))
# how good were the guessed pairs?
it = {r["file"]: r["item_id"] for r in aud}; case = lambda f: MAP[it[f]]["case_id"]
for name, L in (("v1 pairs used", [(x["conversation"].split("audio:")[1], x["debrief"].split("audio:")[1], x["link"]) for x in map(json.loads, open(O + "old_guessed/cases.jsonl", encoding="utf-8")) if x["link"] in ("order only", "order and similarity")]), ("similarity file", [(c, d, "all") for d, c in json.load(open(P + "stt/recheck/pairs.json")).items()])):
    for t in sorted({x[2] for x in L}): X = [x for x in L if x[2] == t]; print("guessed,", name, t, len(X), "wrong", sum(case(c) != case(d) for c, d, _ in X))
