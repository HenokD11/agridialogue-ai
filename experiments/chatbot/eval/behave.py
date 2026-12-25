"""Behaviour counts for the models on the 108 test chats. Counts only."""
import json,glob,re,statistics as st
g=lambda t:[w[:4] for w in re.findall(r"[^\W_]+",t)]; ADV=re.compile(r"ምን (ማድረግ|ላድርግ|መደረግ|ይደረግ)|ምን (አይነት|ዓይነት) (ምክር|መፍትሄ)|እንዴት (መቆጣጠር|መከላከል)"); isq=lambda t:t.rstrip().endswith(("?","፧"))
def half(a,u): a,u=g(a),set(g(u)); return sum(w in u for w in a)>=.5*max(1,len(a))
H={r["case_id"]:r["messages"] for r in map(json.loads,open("chat/sft/full/test.jsonl"))}
for w,n in (("base","untrained"),("tuned","first training"),("clean","retrained")):
    D=[r for p in glob.glob(f"eval/chat_test/{w}/*.json") for r in json.load(open(p))]; P=[r for r in D if not r["last"]]; A=[r for r in D if r["last"]]; Q=[r for r in D if isq(r["text"])]; F=[r for r in P if r["first"]] if P and "first" in P[0] else []
    if not D: print(n,"no replies yet"); continue
    pc=lambda L:f"{sum(L)}/{len(L)} = {100*sum(L)/max(1,len(L)):.0f}%"; before=lambda r:H[r["case_id"]][r["turn"]-1]["content"]
    print(n,"| replies",len(D),"| its questions that copy half or more",pc([half(r["text"],before(r)) for r in Q]),"| its questions that ask for the advice",pc([bool(ADV.search(r["text"])) for r in Q]),"| asks first",pc([isq(r["text"]) for r in F]),"| advises where the expert still asked",pc([not isq(r["text"]) for r in P]),"| advises where the expert did",pc([not isq(r["text"]) for r in A]),"| repeats words in the answer",pc([len(r["text"].split())>=20 and len(set(r["text"].split()))<.5*len(r["text"].split()) for r in A]),"| cut off",sum(not r["stopped"] for r in D))
