"""Rebuild the training chats without bad questions. build.py OUT. A bad question is taken out and the farmer's two messages around it are joined, so no fact is lost. Test chats are copied unchanged. Counts only."""
import collections, hashlib, json, os, random, re, shutil, sys
os.umask(0o077); T = os.environ["AGRI_PRIVATE"] + "/textllm/"; O = T + f"chat/sft/{sys.argv[1]}/"; os.makedirs(O, exist_ok=True)
g = lambda t: [w[:4] for w in re.findall(r"[^\W_]+", t)]; ADV = re.compile(r"ምን (ማድረግ|ላድርግ|መደረግ|ይደረግ)|ምን አይነት (ምክር|መፍትሄ)|ምን ዓይነት (ምክር|መፍትሄ)|እንዴት (መቆጣጠር|መከላከል)")
def bad(q, before, label):
    a, u = g(q), set(g(before)); return label != "good" or bool(ADV.search(q)) or sum(w in u for w in a) >= .5 * max(1, len(a))
ASK = ["ምን ላድርግ?", "ታዲያ ምን ይሻላል?", "መፍትሄው ምንድን ነው?", "ምን ትመክረኛለህ?", "እባክህ ምን ማድረግ እንዳለብኝ ንገረኝ።"]
SMALL = [z for z in json.load(open(T + "clean/smalltalk.json"))]; HELLO = [z for z in SMALL if z["topic"] in ("greeting", "how_are_you", "vague", "who", "can")]; C = collections.Counter()
for s in ("train", "val"):
    out = []; seen = 0
    for l in open(T + f"chat/sft/full/{s}.jsonl", encoding="utf-8"):
        r = json.loads(l); X = r["messages"]; p = T + "clean/labels/" + hashlib.sha1(json.dumps(X, ensure_ascii=False).encode()).hexdigest()[:20] + ".json"; seen += 1
        if not os.path.exists(p): C[s, "chat without labels, left out"] += 1; continue
        L = json.load(open(p)); Y = [X[0], dict(X[1])]; k = 0
        for i in range(2, len(X) - 1, 2):
            q, f = X[i], X[i + 1]; C[s, "questions"] += 1; C[s, "label " + L[k]] += 1
            if bad(q["content"], X[i - 1]["content"], L[k]): C[s, "questions taken out"] += 1; Y[-1]["content"] += ("" if Y[-1]["content"].rstrip().endswith(("።", "?", "!", ".")) else "።") + " " + f["content"]
            else: Y += [dict(q), dict(f)]
            k += 1
        Y.append(X[-1]); n = (len(Y) - 3) // 2; C[s, f"chats with {min(n, 5)}{'+' if n >= 5 else ''} questions left"] += 1
        if n == 0 and len(X) > 3 and random.Random(r["case_id"]).random() < .5: C[s, "chat with no question left, half are dropped"] += 1; continue
        R = random.Random("x" + r["case_id"])
        if s == "train":
            if R.random() < .35 and not Y[-2]["content"].rstrip().endswith("?"): Y[-2]["content"] += " " + R.choice(ASK); C[s, "farmer asks for the advice"] += 1
            if R.random() < .25: z = R.choice(HELLO); Y[1:1] = [dict(role="user", content=z["farmer"]), dict(role="assistant", content=z["assistant"])]; C[s, "starts with small talk"] += 1
        assert all(m["role"] == ("user", "assistant")[i % 2] for i, m in enumerate(Y[1:])) and Y[-1]["role"] == "assistant"; r["messages"] = Y; out.append(r)
    sysm = out[0]["messages"][0]
    if s == "train":
        for i, z in enumerate(SMALL): out.append(dict(case_id=f"smalltalk-{i}", partial=False, kind="smalltalk", messages=[sysm, dict(role="user", content=z["farmer"]), dict(role="assistant", content=z["assistant"])])); C[s, "small talk alone"] += 1
        random.Random(1).shuffle(out)
    with open(O + s + ".jsonl", "w", encoding="utf-8") as f: [f.write(json.dumps(r, ensure_ascii=False) + "\n") for r in out]
    C[s, "chats written"] = len(out); C[s, "chats read"] = seen
shutil.copy(T + "chat/sft/full/test.jsonl", O + "test.jsonl"); [print(*k, v) for k, v in sorted(C.items())]
tr = {json.loads(l)["case_id"] for l in open(O + "train.jsonl")}; te = {json.loads(l)["case_id"] for s in ("val", "test") for l in open(O + s + ".jsonl")}; print("cases in train and also in val or test", len(tr & te)); sys.exit(1 if tr & te or C["train", "chat without labels, left out"] > 100 else 0)
