"""Find expert debriefs that resemble a farmer's case. Local only. Index = usable debriefs of training cases (never test or progress-check cases). Private: farmer text.
search.py build [MODEL] | search.py eval   (prints counts only)"""
import collections, json, math, os, sys, unicodedata
import numpy as np, torch
os.umask(0o077); P = os.environ["AGRI_PRIVATE"] + "/"; T = P + "textllm/"; TASK = "Given an Ethiopian farmer's description of a farm problem, retrieve the expert's summary of a similar case"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
def words(t): return "".join(c if unicodedata.category(c)[0] in "LN" else " " for c in t).split()
def grams(t): return [w[:4] for w in words(t)]  # Amharic adds endings: the first four letters stand for the word
class Enc:
    def __init__(s, name):
        from transformers import AutoModel, AutoTokenizer; s.t = AutoTokenizer.from_pretrained(P + "models/" + name); s.m = AutoModel.from_pretrained(P + "models/" + name, dtype=torch.float16 if DEV == "cuda" else torch.float32).to(DEV).eval()
    @torch.inference_mode()
    def __call__(s, L, query=False):
        out = []; L = [f"Instruct: {TASK}\nQuery: {x}" for x in L] if query else L
        for i in range(0, len(L), 32):
            b = s.t(L[i:i + 32], padding=True, truncation=True, max_length=512, return_tensors="pt").to(DEV); h = s.m(**b).last_hidden_state; k = b["attention_mask"][..., None]; out.append(torch.nn.functional.normalize(((h * k).sum(1) / k.sum(1)).float(), dim=-1).cpu().numpy())
        return np.concatenate(out)
class BM25:
    def __init__(s, D):
        s.p = collections.defaultdict(list); s.n = np.array([len(d) for d in D], float); s.N = len(D)
        for i, d in enumerate(D):
            for w, c in collections.Counter(d).items(): s.p[w].append((i, c))
    def __call__(s, q):
        r = np.zeros(s.N); a = s.n.mean()
        for w in set(q):
            if w in s.p:
                idf = math.log(1 + (s.N - len(s.p[w]) + .5) / (len(s.p[w]) + .5))
                for i, c in s.p[w]: r[i] += idf * c * 2.2 / (c + 1.2 * (.25 + .75 * s.n[i] / a))
        return r
def rrf(*S):
    r = 0
    for x in S: o = np.empty(len(x)); o[np.argsort(-x)] = np.arange(len(x)); r = r + 1 / (60 + o)
    return r
def load(splits):
    out = []
    for c in map(json.loads, open(T + "master/cases.jsonl", encoding="utf-8")):
        if c["split"] in splits and c["debrief"]: out.append(dict(case_id=c["case_id"], crop=c["crop"], decision_type=c["decision_type"], agroecology=c["agroecology"], partial=any(x["partial"] for x in c["debrief"]), amharic="\n".join(x["amharic"] for x in c["debrief"]), english="\n".join(x["english"] for x in c["debrief"])))
    return out
CROPS = dict(teff=("ጤፍ",), wheat=("ስንዴ",), maize=("በቆሎ",), sorghum=("ማሽላ",), barley=("ገብስ",))
def crops(t): return {c for c, W in CROPS.items() if any(w in x for x in words(t) for w in W)}
def boost(r, q, D):
    """The farmer named a crop: cases about that crop first."""
    c = crops(q); return r * np.array([1. if d["crop"] in c else .6 for d in D]) if len(c) == 1 else r
class Search:
    def __init__(s, name="multilingual-e5-large-instruct"): s.D = [json.loads(l) for l in open(T + "rag/index.jsonl", encoding="utf-8")]; s.V = np.load(T + "rag/index.npy"); s.e = Enc(name); s.b = BM25([grams(d["amharic"]) for d in s.D])
    def __call__(s, q, k=3): v = s.V @ s.e([q], True)[0]; r = boost(rrf(v, s.b(grams(q))), q, s.D); return [dict(s.D[i], similarity=round(float(v[i]), 3)) for i in np.argsort(-r)[:k]]
if __name__ == "__main__":
    if sys.argv[1] == "build":
        name = sys.argv[2] if len(sys.argv) > 2 else "multilingual-e5-large-instruct"; os.makedirs(T + "rag", exist_ok=True); D = load({"train"}); V = Enc(name)([d["amharic"] for d in D]); np.save(T + "rag/index.npy", V); f = open(T + "rag/index.jsonl", "w", encoding="utf-8"); [f.write(json.dumps(d, ensure_ascii=False) + "\n") for d in D]; f.close(); print("debriefs in the index", len(D), V.shape)
        S = Search(name); O = {}; hit = []
        C = {c["case_id"]: c for c in map(json.loads, open(T + "master/cases.jsonl", encoding="utf-8"))}
        for l in open(T + "chat/sft/full/val.jsonl", encoding="utf-8"):
            r = json.loads(l); q = " ".join(m["content"] for m in r["messages"] if m["role"] == "user"); F = S(q); c = C[r["case_id"]]; O[r["case_id"]] = [" ".join(d["amharic"].split()[:130]) for d in F]; hit += [(d["crop"] == c["crop"], d["crop"] == c["crop"] and d["decision_type"] == c["decision_type"]) for d in F]
        json.dump(O, open(T + "rag/val_cases.json", "w"), ensure_ascii=False); print("with crop filter: same crop %.2f, same crop and decision type %.2f" % tuple(np.mean(hit, 0)))
    else:
        D = load({"train", "val"}); at = {d["case_id"]: i for i, d in enumerate(D)}; B = BM25([grams(d["amharic"]) for d in D]); Q = []
        for l in open(T + "chat/sft/full/val.jsonl", encoding="utf-8"):
            r = json.loads(l); u = [m["content"] for m in r["messages"] if m["role"] == "user"]
            if r["case_id"] in at: Q.append((at[r["case_id"]], u[0], " ".join(u)))
        print("questions", len(Q), "debriefs", len(D)); E = {n: Enc(n) for n in ("AfriE5-Large-instruct", "multilingual-e5-large-instruct")}; V = {n: e([d["amharic"] for d in D]) for n, e in E.items()}
        same = lambda i, j: D[i]["crop"] == D[j]["crop"] and D[i]["decision_type"] == D[j]["decision_type"]
        for w, k in (("first message only", 1), ("whole talk", 2)):
            S = {"words": np.array([B(grams(q[k])) for q in Q])}
            for n, e in E.items(): S[n] = e([q[k] for q in Q], True) @ V[n].T
            for n in E: S["words + " + n] = np.array([rrf(a, b) for a, b in zip(S["words"], S[n])])
            for n, s in S.items():
                o = np.argsort(-s, 1); rank = np.array([list(x).index(q[0]) for x, q in zip(o, Q)]); oth = np.mean([np.mean([same(q[0], j) for j in [j for j in x[:6] if j != q[0]][:3]]) for x, q in zip(o, Q)]); print(f"{w} | {n}: own debrief first {np.mean(rank < 1):.2f}, in top 3 {np.mean(rank < 3):.2f}, top 10 {np.mean(rank < 10):.2f} | other cases found with the same crop and decision type {oth:.2f}", flush=True)
