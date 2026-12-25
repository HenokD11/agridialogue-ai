"""Rewrite each transcript as clean Amharic farmer/assistant chats with a local model on 127.0.0.1. Prints counts only. Output OUT/<hash>.json (private); finished ones are skipped.
Usage: make_chats.py URL OUT [--pilot] [--shard 0/1] [--workers 8]"""
import argparse, collections, hashlib, json, os, re, time, unicodedata, urllib.request
from concurrent.futures import ThreadPoolExecutor
import sys; sys.path.insert(0, os.environ["AGRI_PRIVATE"] + "/stt_audit/repair"); from amh import am_numbers  # tested Amharic number reader
A = argparse.ArgumentParser(); A.add_argument("url"); A.add_argument("out"); A.add_argument("--pilot", action="store_true"); A.add_argument("--reverse", action="store_true"); A.add_argument("--claims", default="", help="folder shared by all writers of one round: a case is taken by whoever claims it first"); A.add_argument("--part", default="all", choices=["all", "main", "main+test", "test100+main"]); A.add_argument("--shard", default="0/1"); A.add_argument("--workers", type=int, default=8)
a = A.parse_args(); os.umask(0o077); os.makedirs(a.out, exist_ok=True); assert a.url.startswith("http://127.0.0.1:")
T = os.environ["AGRI_PRIVATE"] + "/textllm/"
RULES = """How the chat must go:
- It is a multi-turn talk. The farmer opens with the problem, usually short and incomplete, in their own words. The assistant does NOT answer yet: it asks the expert's probing questions, ONE question per turn, and the farmer answers each. Only when enough is known does the assistant give the final answer.
- Keep every useful probing question the expert really asked, in the order asked, with the farmer's real answer. Drop greetings, repeats and small talk.
- The last turn is the assistant's final answer: what the problem most likely is, why, given what the farmer said, and what to do.
Rules:
- Write natural, clear, everyday Amharic with correct punctuation (። ፣ ?). Reuse the words of the transcript wherever they make sense; fix only obvious speech-recognition mistakes.
- Use ONLY facts, numbers, products and advice that are in the material given. Never add your own farming knowledge. Leave out anything unclear or cut off ('…' marks missing speech).
- No names of people, phone numbers or village names.
- "farmer" writes in the first person. "assistant" is the agricultural expert: polite, clear, to the point. Turns alternate, starting with the farmer and ending with the assistant.
- If there is too little clear content for a sensible chat, return an empty list of exchanges.\n- Output "exchanges": each has what the farmer says and then what the assistant says next. In every exchange but the last, the assistant asks one probing question; in the last, it gives the final answer."""
IN = "You turn field recordings of Ethiopian farmers and agricultural experts into one clean Amharic chat for training a farm chatbot. The Amharic is a machine transcript without punctuation or speaker names; the English is a rough translation. "
RULES = RULES.split("- If there is too little")[0] + """- Output: "probes" is the talk before the answer, in order; each has what the farmer says and then the ONE probing question the assistant asks next. "farmer_last" is the farmer's reply to the last question. "final_answer" is the assistant's complete answer, with no question in it.
- Set usable to false if there is too little clear content for a sensible chat with at least one probing question and a real answer."""
IN = "You turn field recordings of Ethiopian farmers and agricultural experts into one clean Amharic chat for training a farm chatbot. The Amharic is a machine transcript without punctuation or speaker names; the English is a rough translation. "
SYS = dict(pair=IN + "You get the CONVERSATION between the farmer and the expert, and the DEBRIEF: the expert's own summary of that same conversation, recorded right afterwards. Build the chat from the conversation, and use the debrief to understand it and to make the final answer complete.\n" + RULES,
           conversation=IN + "You get only the CONVERSATION. Work out who is speaking.\n" + RULES,
           debrief=IN + "You get only the DEBRIEF: the expert's own summary of the conversation they just had with a farmer. Rebuild that conversation: turn the facts the expert says they learned from the farmer into the probing questions that would uncover them, one at a time, with the farmer's answers.\n" + RULES)
C_ = "\u1200-\u1366\u1368-\u137c0-9 .,%/:()-"
AM, ASK = dict(type="string", pattern=f"^[{C_}?]{{2,700}}$"), dict(type="string", pattern=f"^[{C_}]{{4,300}}[?]$")  # Amharic only; a probing turn holds exactly one question
END = dict(type="string", pattern=f"^[{C_}]{{2,1200}}$")
SCHEMA = dict(type="object", properties=dict(usable=dict(type="boolean"), probes=dict(type="array", maxItems=8, items=dict(type="object", properties=dict(farmer=AM, question=ASK), required=["farmer", "question"], additionalProperties=False)), farmer_last=AM, final_answer=END), required=["usable", "probes", "farmer_last", "final_answer"], additionalProperties=False)
def user(r):
    out = []
    for name, L, a_, e_ in (("CONVERSATION", r["conversation"], 6500, 7500), ("DEBRIEF", r["debrief"], 3500, 4000)):
        if L: out.append(f"{name}, AMHARIC:\n" + "\n(next recording)\n".join(x["amharic"] for x in L)[:a_] + "\n\nENGLISH:\n" + "\n(next recording)\n".join(x["english"] for x in L)[:e_])
    return "\n\n".join(out)
def words(t): return [w for w in "".join(c if unicodedata.category(c)[0] in "LNM" else " " for c in t).split()]
def check(c, r):
    t = c["turns"]; bad = []; full = " ".join(x[k] for q in ("conversation", "debrief") for x in r[q] for k in ("amharic", "english")); src = set(re.findall(r"\d+", full)); W = words(full); stems = {w[:3] for w in W}; mine = [w for x in t for w in words(x["text"])]
    if t[0]["role"] != "farmer" or t[-1]["role"] != "assistant" or any(x["role"] == y["role"] for x, y in zip(t, t[1:])): bad.append("turn order")
    if any(not words(x["text"]) for x in t): bad.append("empty turn")
    q = [x["text"].count("?") + x["text"].count("፧") for x in t if x["role"] == "assistant"]; c["probes"] = sum(n > 0 for n in q[:-1])
    if not c["probes"]: bad.append("no probing question")
    if q and any(n > 1 for n in q[:-1]): bad.append("two questions in one turn")
    if q and t[-1]["text"].rstrip().endswith(("?", "፧")): bad.append("ends with a question")
    have = {round(float(n), 3) for n in src}
    for x in am_numbers(full): have |= {round(x["v"], 3)} | {round(q, 3) for q in x["parts"]}
    if any(round(float(n.replace(",", "")), 3) not in have and not all(round(float(z), 3) in have for z in re.findall(r"\d+", n)) for x in t for n in re.findall(r"\d[\d,]*(?:\.\d+)?", x["text"])): bad.append("number not in source")  # spoken numbers count as well as digits
    L = [ch for x in t for ch in x["text"] if unicodedata.category(ch).startswith("L")]
    if sum("\u1200" <= ch <= "\u139f" for ch in L) < .97 * len(L): bad.append("not Amharic script")
    c["overlap"] = round(sum(w[:3] in stems for w in mine) / max(1, len(mine)), 3)
    if c["overlap"] < .55: bad.append("far from source")
    c["problems"] = bad; return c
def one(r):
    p = f"{a.out}/{hashlib.sha1(r['case_id'].encode()).hexdigest()[:16]}.json"
    if os.path.exists(p): return "done before"
    if a.claims:
        try: os.close(os.open(f"{a.claims}/{os.path.basename(p)}", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError: return "taken by another writer"
    body = dict(messages=[dict(role="system", content=SYS[r["kind"]]), dict(role="user", content=user(r))], temperature=0, max_tokens=2600, chat_template_kwargs=dict(enable_thinking=False), response_format=dict(type="json_schema", json_schema=dict(name="chats", schema=SCHEMA, strict=True)))
    t = time.time()
    try:
        q = urllib.request.Request(a.url + "/v1/chat/completions", data=json.dumps(body, ensure_ascii=False).encode(), headers={"Content-Type": "application/json"}); o = json.loads(urllib.request.urlopen(q, timeout=1500).read()); C = json.loads(o["choices"][0]["message"]["content"]); C["turns"] = [dict(role=k, text=t.strip()) for x in C["probes"] for k, t in (("farmer", x["farmer"]), ("assistant", x["question"]))] + [dict(role="farmer", text=C["farmer_last"].strip()), dict(role="assistant", text=C["final_answer"].strip())] if C["usable"] else []
    except Exception as e: return "failed " + type(e).__name__
    json.dump(dict(id=r["case_id"], kind=r["kind"], scenario_id=r["scenario_id"], split=r["split"], partial=any(x["partial"] for q in ("conversation", "debrief") for x in r[q]), near_bench=r["near_bench"], chats=[check(dict(turns=C["turns"]), r)] if C["turns"] else [], seconds=round(time.time() - t, 1), tokens=o["usage"]["completion_tokens"]), open(p + ".tmp", "w"), ensure_ascii=False); os.replace(p + ".tmp", p); return "ok"
R = [json.loads(l) for l in open(T + "master/cases.jsonl", encoding="utf-8")]
for r in R: r["kind"] = "pair" if r["conversation"] and r["debrief"] else "conversation" if r["conversation"] else "debrief"
R.sort(key=lambda r: hashlib.sha1(("order:" + r["case_id"]).encode()).hexdigest())
if a.claims: os.makedirs(a.claims, exist_ok=True)
Q = R
if a.part != "all": R = [r for r in R if r["kind"] != "debrief" and r["split"] != "test"] + [r for r in R if a.part == "main+test" and r["kind"] == "pair" and r["split"] == "test"]
if a.part == "test100+main": R = [r for r in Q if r["kind"] == "pair" and r["split"] == "test" and not any(x["partial"] for k_ in ("conversation", "debrief") for x in r[k_])][:100] + R
if a.pilot: R = [r for r in R if r["split"] == "train"]; R = [x for t in zip(*[[r for r in R if r["kind"] == g][m::1][:8] for g, m in (("pair", 0), ("pair", 8), ("conversation", 0), ("debrief", 0))]) for x in t]
i, k = map(int, a.shard.split("/")); R = R[i::k]; R = R[::-1] if a.reverse else R; c = collections.Counter(); t0 = time.time()
with ThreadPoolExecutor(a.workers) as ex:
    for j, x in enumerate(ex.map(one, R), 1):
        c[x] += 1
        if j % 16 == 0 or j == len(R): print(j, "of", len(R), dict(c), round(time.time() - t0), "s", flush=True)
