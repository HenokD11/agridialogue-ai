"""Clean the training chats: a local Gemma labels every adviser question; also writes invented small talk. label.py URL SHARD SHARDS. Counts only. Never touches the test chats."""
import collections, hashlib, json, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
os.umask(0o077); T = os.environ["AGRI_PRIVATE"] + "/textllm/"; U, k, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); assert U.startswith("http://127.0.0.1:")
def call(sys_, user, schema, mx, temp=0, seed=0):
    b = dict(messages=[dict(role="system", content=sys_), dict(role="user", content=user)], temperature=temp, seed=seed, max_tokens=mx, chat_template_kwargs=dict(enable_thinking=False), response_format=dict(type="json_schema", json_schema=dict(name="v", strict=True, schema=schema)))
    return json.loads(json.loads(urllib.request.urlopen(urllib.request.Request(U + "/v1/chat/completions", data=json.dumps(b, ensure_ascii=False).encode(), headers={"Content-Type": "application/json"}), timeout=900).read())["choices"][0]["message"]["content"])
KINDS = ["good", "echo", "asks_for_advice", "already_answered", "off_point"]
SYS = """You check the ADVISER's questions in Amharic talks between a farm adviser and a farmer. For each numbered question give one label.
good: asks for a new fact that helps find the cause or choose the advice.
echo: mostly repeats what the farmer just said, or only checks it.
asks_for_advice: asks the farmer what should be done, what the solution or the right input is, which is the adviser's own job. (Asking what the farmer has already done is good.)
already_answered: the farmer already said it earlier in the talk.
off_point: does not make sense here or has nothing to do with the problem."""
def label(r):
    p = T + "clean/labels/" + hashlib.sha1(json.dumps(r["messages"], ensure_ascii=False).encode()).hexdigest()[:20] + ".json"
    if os.path.exists(p): return "before"
    X = r["messages"][1:-1]; q = 0; L = []
    for m in X: q += m["role"] == "assistant"; L.append("FARMER: " + m["content"] if m["role"] == "user" else f"ADVISER question {q}: " + m["content"])
    if not q: V = {}
    else:
        try: V = call(SYS, "\n".join(L), dict(type="object", properties={f"q{i}": dict(type="string", enum=KINDS) for i in range(1, q + 1)}, required=[f"q{i}" for i in range(1, q + 1)], additionalProperties=False), 40 * q)
        except Exception as e: return "failed " + type(e).__name__
    json.dump([V[f"q{i}"] for i in range(1, q + 1)], open(p + ".tmp", "w")); os.replace(p + ".tmp", p); return "done"
TOPICS = dict(greeting="the farmer only greets (vary time of day, region, formality)", how_are_you="the farmer greets and asks how you are", who="the farmer asks who or what you are, or whether you are a person; you say you are a computer farm assistant and not a person", can="the farmer asks what you can help with", vague="the farmer says they have a question or a problem but not what it is; you ask which crop or what the problem is", thanks="the farmer thanks you or says goodbye", offtopic="the farmer asks about something that is not farming; you say politely that you help with farming only", unclear="the farmer's message is unclear or a fragment; you ask them kindly to say it again with the crop and the problem", latin="the farmer writes a greeting or a short farm question in Amharic using LATIN letters; you reply in Amharic script and ask one useful question")
AM = "^[\u1200-\u1366\u1368-\u137c0-9 .,()?!-]{4,220}$"
def talk(a):
    t, seed = a; far = dict(type="string", pattern="^[A-Za-z .,?!']{4,160}$" if t == "latin" else AM); it = dict(type="object", properties=dict(farmer=far, assistant=dict(type="string", pattern=AM)), required=["farmer", "assistant"], additionalProperties=False)
    try: return [dict(topic=t, **x) for x in call("You write short, natural Amharic exchanges between an Ethiopian farmer and a farm chatbot. The chatbot replies in one or two short, warm sentences. Every exchange must differ from the others.", f"Write 10 exchanges. Situation: {TOPICS[t]}. Variation number {seed}.", dict(type="object", properties=dict(items=dict(type="array", minItems=10, maxItems=10, items=it)), required=["items"], additionalProperties=False), 3500, 0.9, seed)["items"]]
    except Exception as e: print("small talk failed:", t, type(e).__name__, flush=True); return []
t0 = time.time(); os.makedirs(T + "clean/labels", exist_ok=True)
if k == 0 and not os.path.exists(T + "clean/smalltalk.json"):
    with ThreadPoolExecutor(12) as ex: Z = sum(ex.map(talk, [(t, s) for t in TOPICS for s in range(1, 6)]), [])
    Z = list({z["farmer"].strip(): z for z in Z}.values()); assert {z["topic"] for z in Z} == set(TOPICS), "some small talk is missing: run again"; json.dump(Z, open(T + "clean/smalltalk.json", "w"), ensure_ascii=False); print("small talk", len(Z), dict(collections.Counter(z["topic"] for z in Z)), round(time.time() - t0), "s", flush=True)
R = [json.loads(l) for s in ("val", "train") for l in open(T + f"chat/sft/full/{s}.jsonl", encoding="utf-8")][k::n]; c = collections.Counter()
with ThreadPoolExecutor(12) as ex:
    for i, v in enumerate(ex.map(label, R), 1):
        c[v] += 1
        if i % 100 == 0: print(i, "of", len(R), dict(c), round(time.time() - t0), "s", flush=True)
print("finished", len(R), dict(c))
