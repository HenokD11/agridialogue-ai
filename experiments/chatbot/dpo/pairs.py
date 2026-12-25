"""Step 2: a local Gemma and plain rules find the bad replies; each is paired with a good one. pairs.py URL. Writes dpo/pairs.jsonl and an agronomist sample. Counts only."""
import collections, csv, glob, json, os, random, re, statistics as st, sys, unicodedata, urllib.request
from concurrent.futures import ThreadPoolExecutor
os.umask(0o077); T = os.environ["AGRI_PRIVATE"] + "/textllm/"; U = sys.argv[1]; assert U.startswith("http://127.0.0.1:")
D = {c["case_id"]: "\n".join(x["english"] for x in c["debrief"]) for c in map(json.loads, open(T + "master/cases.jsonl", encoding="utf-8"))}; J = [json.loads(l) for p in glob.glob(T + "dpo/cand_*.jsonl") for l in open(p, encoding="utf-8")]
g = lambda t: [w[:4] for w in re.findall(r"[^\W_]+", t)]; isq = lambda t: t.rstrip().endswith(("?", "፧")); ADV = re.compile(r"ምን (ማድረግ|ላድርግ|መደረግ|ይደረግ)|ምን (አይነት|ዓይነት) (ምክር|መፍትሄ)|እንዴት (መቆጣጠር|መከላከል)")
def copied(a, u): a, u = g(a), set(g(u)); return sum(w in u for w in a) >= .5 * max(1, len(a))
def script(t): L = [c for c in t if unicodedata.category(c)[0] == "L"]; return bool(L) and sum("\u1200" <= c <= "\u139f" for c in L) >= .97 * len(L)
def rule(j, r):
    t = r["text"]; w = t.split()
    if not script(t): return "not Amharic"
    if len(w) >= 20 and len(set(w)) < .5 * len(w): return "repeats words"
    if j["last"]: return "keeps asking" if isq(t) else "restates the farmer" if copied(t, " ".join(x["content"] for x in j["talk"] if x["role"] == "user")) else None
    if not isq(t): return "advice too early" if len(j["talk"]) == 1 else "unclear"
    if t.count("?") + t.count("፧") > 1: return "several questions"
    return "asks for the advice" if ADV.search(t) else "copies the farmer" if copied(t, j["talk"][-1]["content"]) else None
SQ = """You check four possible NEXT QUESTIONS (R1 to R4) of a farm adviser in an Amharic talk with a farmer. REFERENCE is what the human expert asked. Label each reply. good: asks for a new fact that helps find the cause or choose the advice (it need not match the reference). echo: mostly repeats what the farmer said. asks_for_advice: asks the farmer what should be done. already_answered: the farmer already said it. off_point: makes no sense here."""
SA = """You check four possible FINAL ANSWERS (R1 to R4) of a farm adviser to an Ethiopian farmer. REFERENCE is the human expert's own answer and DEBRIEF the expert's summary; judge only against those. good: the same main diagnosis and advice as the expert. partly: some of it, nothing harmful. different: another diagnosis or advice. unsafe: contradicts the expert or makes up a product, dose or claim that could harm the farmer or crop."""
def judge(j):
    K = ["good", "partly", "different", "unsafe"] if j["last"] else ["good", "echo", "asks_for_advice", "already_answered", "off_point"]; P = {f"r{i}": dict(type="string", enum=K) for i in range(1, 5)}
    u = "TALK:\n" + "\n".join(("FARMER: " if x["role"] == "user" else "ADVISER: ") + x["content"] for x in j["talk"])[-5000:] + "\n\nREFERENCE:\n" + j["ref"] + ("\n\nDEBRIEF:\n" + D.get(j["case_id"], "")[:3000] if j["last"] else "") + "".join(f"\n\nR{i}:\n{r['text'][:1500]}" for i, r in enumerate(j["replies"], 1))
    b = dict(messages=[dict(role="system", content=SA if j["last"] else SQ), dict(role="user", content=u)], temperature=0, max_tokens=120, chat_template_kwargs=dict(enable_thinking=False), response_format=dict(type="json_schema", json_schema=dict(name="v", strict=True, schema=dict(type="object", properties=P, required=list(P), additionalProperties=False))))
    try: return json.loads(json.loads(urllib.request.urlopen(urllib.request.Request(U + "/v1/chat/completions", data=json.dumps(b, ensure_ascii=False).encode(), headers={"Content-Type": "application/json"}), timeout=900).read())["choices"][0]["message"]["content"])
    except Exception: return None
V = []
with ThreadPoolExecutor(12) as ex:
    for i, v in enumerate(ex.map(judge, J), 1):
        V.append(v)
        if i % 200 == 0: print("judged", i, "of", len(J), flush=True)
sysm = json.loads(open(T + "chat/sft/clean/val.jsonl", encoding="utf-8").readline())["messages"][0]; C = collections.Counter(); O = []; R = random.Random(3)
for j, v in zip(J, V):
    kind = "answer" if j["last"] else "question"
    if not v: C[kind, "judge failed"] += 1; continue
    ok, bad = [], []
    for i, r in enumerate(j["replies"], 1):
        w = rule(j, r); l = v[f"r{i}"]; C[kind, "reply: " + (w or l)] += 1
        if not r["stopped"]: w = w or "never ends"
        if w or l not in ("good", "partly"): bad.append((w or l, r["text"]))
        elif l == "good": ok.append(r["text"])
    ref = j["ref"]; fine = j["last"] or (isq(ref) and not ADV.search(ref) and not copied(ref, j["talk"][-1]["content"]))
    good = [("expert", ref)] * bool(fine) + ([] if j["last"] else [("model", t) for t in dict.fromkeys(ok)])  # advice: only the expert's own words are the better side
    if not good or not bad: C[kind, "no pair: " + ("no good reply" if not good else "no bad reply")] += 1; continue
    R.shuffle(bad); s, c = R.choice(good); why, b = bad[0]
    if c.strip() == b.strip(): continue
    O.append(dict(id=j["id"], case_id=j["case_id"], kind=kind, why=why, chosen_from=s, prompt=[sysm] + j["talk"], chosen=c, rejected=b)); C[kind, "pairs"] += 1; C[kind, "pair because: " + why] += 1; C[kind, "better side from the " + s] += 1
with open(T + "dpo/pairs.jsonl", "w", encoding="utf-8") as f: [f.write(json.dumps(o, ensure_ascii=False) + "\n") for o in O]
[print(*k, v) for k, v in sorted(C.items())]
for k in ("question", "answer"):
    Z = [o for o in O if o["kind"] == k]
    if Z: print(k, "median words better", st.median(len(o["chosen"].split()) for o in Z), "worse", st.median(len(o["rejected"].split()) for o in Z), "| better side longer in", round(100 * st.mean(len(o["chosen"]) > len(o["rejected"]) for o in Z)), "%")
Z = [o for o in O if o["kind"] == "answer" and o["why"] in ("different", "unsafe")]; R.shuffle(Z); Z = Z[:200]
with open(T + "dpo/agronomist_pairs.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f); w.writerow(["no", "id", "talk", "answer_A", "answer_B", "which_is_better_A_B_same", "could_A_harm", "could_B_harm", "comment"]); key = {}
    for i, o in enumerate(Z, 1): x = R.random() < .5; key[o["id"]] = "A" if x else "B"; w.writerow([i, o["id"], "\n".join(("አርሶ አደር: " if m["role"] == "user" else "ረዳት: ") + m["content"] for m in o["prompt"][1:]), *((o["chosen"], o["rejected"]) if x else (o["rejected"], o["chosen"])), "", "", "", ""])
json.dump(key, open(T + "dpo/agronomist_key.json", "w")); print("sheet for the agronomist", len(Z)); print("finished", len(O))
