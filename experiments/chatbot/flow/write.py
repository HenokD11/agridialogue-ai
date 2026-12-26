"""Write good-flow training chats from the experts' own conversations and debriefs, with a local writer model on 127.0.0.1. Counts only. Finished cases are skipped.
write.py URL OUT CLAIMS [--pilot N] [--workers 10]. Train and val cases only, never test."""
import argparse, collections, hashlib, json, os, re, sys, time, unicodedata, urllib.request
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.environ["AGRI_PRIVATE"] + "/stt_audit/repair"); from amh import am_numbers
A = argparse.ArgumentParser(); A.add_argument("url"); A.add_argument("out"); A.add_argument("claims"); A.add_argument("--pilot", type=int, default=0); A.add_argument("--workers", type=int, default=10); a = A.parse_args(); os.umask(0o077); assert a.url.startswith("http://127.0.0.1:")
T = os.environ["AGRI_PRIVATE"] + "/textllm/"; OUT, CL = T + a.out, T + a.claims; os.makedirs(OUT, exist_ok=True); os.makedirs(CL, exist_ok=True)
C_ = "\u1200-\u1366\u1368-\u137c0-9 .,%/:()-"
def S(lo, hi, end=""): return dict(type="string", pattern=f"^[{C_}]{{{lo},{hi}}}{end}$")
FAR, FASK, Q, ANS, LONG = dict(type="string", pattern=f"^[{C_}?]{{2,300}}$"), S(4, 200, "[?]"), S(8, 160, "[?]"), S(30, 600), S(60, 900)
# (field, who, pattern, what it is)
END = [("more", "farmer", FASK, "the farmer asks for more: what else, when, how, how often, or says one part was not clear and asks about it"), ("more_answer", "assistant", ANS, "answers exactly that with something NEW from the material. Never repeat the advice already given"), ("last", "farmer", FASK, "another short practical question about carrying out the advice"), ("last_answer", "assistant", ANS, "a direct, new answer from the material; if the material does not say, say you are not sure and send the farmer to the local agricultural expert")]
SHAPE = dict(
  ask=[("open", "farmer", FAR, "the problem in the farmer's own words, short, one important fact missing"), ("q1", "assistant", Q, "the ONE question whose answer would change the advice most"), ("a1", "farmer", FAR, "the real answer"), ("q2", "assistant", Q, "a second useful question about something not yet said"), ("a2", "farmer", FAR, "the real answer, and in about half of the chats also: what do you advise?"), ("advice", "assistant", LONG, "what the problem most likely is, why, and what to do, step by step")] + END,
  direct=[("open", "farmer", FASK, "the farmer gives the crop, the problem and the important facts, and asks what to do"), ("advice", "assistant", LONG, "the advice at once, without any question: what it most likely is, why, and what to do")] + END,
  explain=[("open", "farmer", FASK, "a plain knowledge question about the main weed, disease, pest, input or practice in the material: what it is, what it does, or how it is done"), ("explain", "assistant", ANS, "a direct explanation in 2 or 3 short sentences"), ("own", "farmer", FAR, "the farmer says this concerns their own field and what they see"), ("q1", "assistant", Q, "the ONE question whose answer would change the advice most"), ("a1", "farmer", FASK, "the real answer, and asks what you advise"), ("advice", "assistant", LONG, "what to do and why, adding to the explanation, not repeating it")] + END[:2])
SYS = """You write one model chat in Amharic between an Ethiopian farmer and a farm ADVISER, to train a chatbot. The material is a field conversation with an agricultural expert and/or the expert's own debrief of it. The Amharic is a machine transcript with mistakes; the English is a rough translation. The original is an interview: do NOT copy its flow. Write the chat a very good adviser would have, using the facts and the advice in the material.
Rules for the adviser:
- Never repeat the farmer's words back as a question. Never ask what the farmer already said. Never ask the farmer what the solution is.
- Ask only what is needed for the advice. When the farmer asks for advice, give it at once.
- Every answer brings something new. Do not retell what the farmer said, and do not say the same advice twice.
- Use ONLY facts, numbers, products and advice from the material. Leave out what is unclear. Never add your own farming knowledge.
- If the expert spoke of a pesticide, herbicide or other chemical, do not recommend it yourself: say that the local agricultural expert (ባለሙያ) must decide that.
Style: natural, simple, correct everyday Amharic with punctuation. Short sentences. The adviser is polite and to the point. No names of people, villages or phone numbers. Farmers write short, the way people type.
Set usable to false if the material has no clear problem or no clear advice.
"qa": two short questions any farmer could ask that the material answers clearly, each understandable alone, with a direct answer in 1 to 3 sentences. They must differ from the chat."""
def user(r):
    out = []
    for name, L, a_, e_ in (("CONVERSATION", r["conversation"], 6500, 7500), ("DEBRIEF", r["debrief"], 3500, 4000)):
        if L: out.append(f"{name}, AMHARIC:\n" + "\n(next recording)\n".join(x["amharic"] for x in L)[:a_] + "\n\nENGLISH:\n" + "\n(next recording)\n".join(x["english"] for x in L)[:e_])
    return "\n\n".join(out)
def words(t): return [w for w in "".join(c if unicodedata.category(c)[0] in "LNM" else " " for c in t).split()]
g = lambda t: [w[:4] for w in words(t)]
def share(x, y): x, y = g(x), set(g(y)); return sum(w in y for w in x) / max(1, len(x))
ADV = re.compile("ምን (ማድረግ|ላድርግ|መደረግ|ይደረግ)|ምን (አይነት|ዓይነት) (ምክር|መፍትሄ)"); CHEM = re.compile("ኬሚካል|ፀረ|ጸረ|መድኃኒት|መድሃኒት|መድሀኒት|ርጭት")
def check(shape, o, r):
    full = " ".join(x[k] for q in ("conversation", "debrief") for x in r[q] for k in ("amharic", "english")); have = {round(float(n), 3) for n in re.findall(r"\d+", full)}; bad = []
    for x in am_numbers(full): have |= {round(x["v"], 3)} | {round(q, 3) for q in x["parts"]}
    stems = {w[:3] for w in words(full)}
    def facts(t):
        if any(round(float(n), 3) not in have for n in re.findall(r"\d+", t)): bad.append("number not in source")
        w = words(t)
        if len(w) >= 20 and len(set(w)) < .5 * len(w): bad.append("repeats words")
        if CHEM.search(t) and "ባለሙያ" not in t: bad.append("chemical without the expert")
    far, said, last = "", "", ""; mine = []
    for f, who, _, _ in SHAPE[shape]:
        t = o[f].strip(); mine += words(t)
        if len(words(t)) < 1: bad.append("empty turn")
        if who == "farmer": far += " " + t; last = t; continue
        facts(t)
        if f[0] == "q":
            if share(t, last) >= .5: bad.append("question copies the farmer")
            if ADV.search(t): bad.append("asks for the advice")
        else:
            if share(t, far) >= .5: bad.append("answer retells the farmer")
            if said and share(t, said) >= .5: bad.append("answer repeats earlier advice")
            said += " " + t
    if sum(w[:3] in stems for w in mine) < .5 * len(mine): bad.append("far from source")
    return sorted(set(bad))
def qa_ok(x, r):
    full = " ".join(y[k] for q in ("conversation", "debrief") for y in r[q] for k in ("amharic", "english")); have = {float(n) for n in re.findall(r"\d+", full)}
    for y in am_numbers(full): have |= {round(y["v"], 3)} | {round(q, 3) for q in y["parts"]}
    st = {w[:3] for w in words(full)}; w = words(x["answer"]); return len(w) >= 4 and share(x["answer"], x["question"]) < .6 and sum(v[:3] in st for v in w) >= .5 * len(w) and all(float(n) in have for n in re.findall(r"\d+", x["answer"])) and not (CHEM.search(x["answer"]) and "ባለሙያ" not in x["answer"])
def one(r):
    h = hashlib.sha1(r["case_id"].encode()).hexdigest(); p = f"{OUT}/{h[:16]}.json"
    if os.path.exists(p): return "done before"
    try: os.close(os.open(f"{CL}/{h[:16]}", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError: return "taken by another writer"
    v = int(h[-4:], 16) % 100; shape = "ask" if v < 45 else "direct" if v < 70 else "explain"; F = SHAPE[shape]
    sch = dict(type="object", properties=dict(usable=dict(type="boolean"), **{f: pat for f, _, pat, _ in F}, qa=dict(type="array", minItems=2, maxItems=2, items=dict(type="object", properties=dict(question=FASK, answer=ANS), required=["question", "answer"], additionalProperties=False)))); sch.update(required=list(sch["properties"]), additionalProperties=False)
    sys_ = SYS + "\nThe chat has exactly these turns:\n" + "\n".join(f"- {f} ({who.upper().replace('ASSISTANT', 'ADVISER')}): {d}" for f, who, _, d in F); note = ""; t0 = time.time(); best = None
    for k in (0, 1):
        b = dict(messages=[dict(role="system", content=sys_), dict(role="user", content=user(r) + note)], temperature=.7 * k, seed=k, max_tokens=2800, chat_template_kwargs=dict(enable_thinking=False), response_format=dict(type="json_schema", json_schema=dict(name="chat", strict=True, schema=sch)))
        try: o = json.loads(json.loads(urllib.request.urlopen(urllib.request.Request(a.url + "/v1/chat/completions", data=json.dumps(b, ensure_ascii=False).encode(), headers={"Content-Type": "application/json"}), timeout=1500).read())["choices"][0]["message"]["content"])
        except Exception as e: best = best or dict(error=type(e).__name__); continue
        bad = check(shape, o, r) if o["usable"] else ["not usable"]; new = dict(turns=[dict(role=w, field=f, text=o[f].strip()) for f, w, _, _ in F], problems=bad, qa=[x for x in o["qa"] if o["usable"] and qa_ok(x, r)], tries=k + 1)
        if not best or "error" in best or len(bad) < len(best["problems"]): best = new
        if not bad or bad == ["not usable"]: break
        note = "\n\nYour last version was refused for: " + "; ".join(bad) + ". Write a better one."
    if "error" in best: os.remove(f"{CL}/{h[:16]}"); return "failed " + best["error"]  # so that a later run can try it again
    json.dump(dict(id=r["case_id"], split=r["split"], shape=shape, seconds=round(time.time() - t0, 1), **best), open(p + ".tmp", "w"), ensure_ascii=False); os.replace(p + ".tmp", p); return "clean" if not best["problems"] else "refused"
R = [r for r in map(json.loads, open(T + "master/cases.jsonl", encoding="utf-8")) if r["split"] in ("train", "val")]; R.sort(key=lambda r: hashlib.sha1(("flow:" + r["case_id"]).encode()).hexdigest()); R = [r for r in R if r["split"] == "val"] + [r for r in R if r["split"] == "train"] if not a.pilot else [r for r in R if r["split"] == "train"][:a.pilot]; c = collections.Counter(); t0 = time.time()
with ThreadPoolExecutor(a.workers) as ex:
    for j, x in enumerate(ex.map(one, R), 1):
        c[x] += 1
        if j % 10 == 0 or j == len(R): print(j, "of", len(R), dict(c), round(time.time() - t0), "s", flush=True)
print("finished", dict(c))
