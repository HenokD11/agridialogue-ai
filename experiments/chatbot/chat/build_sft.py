"""Chats -> training files. build_sft.py CHAT_FOLDER OUT. One line per chat. Only chats that passed every check. Counts only."""
import collections, glob, json, os, sys
os.umask(0o077); T = os.environ["AGRI_PRIVATE"] + "/textllm/"; src, out = sys.argv[1:3]; NOPART = "--no-partial" in sys.argv
SYSTEM = "አንተ ለኢትዮጵያ አርሶ አደሮች በአማርኛ የምታግዝ የግብርና ረዳት ነህ። መልስ ከመስጠትህ በፊት የሚያስፈልግህን መረጃ አንድ በአንድ ጠይቅ። በቂ መረጃ ሲኖርህ ግልጽ ምክር ስጥ። እርግጠኛ ካልሆንክ አላውቅም በል እና ወደ ባለሙያ ምራ።"
F = {}; n = collections.Counter(); S = {c["case_id"]: c["split"] for c in map(json.loads, open(T + "master/cases.jsonl", encoding="utf-8"))}
for p in sorted(glob.glob(T + f"chat/{src}/*.json")):
    d = json.load(open(p, encoding="utf-8")); sp = S[d["id"]]
    if NOPART and d["partial"] and sp == "train": n[sp, "partial case left out"] += 1; continue
    for c in d["chats"]:
        if c["problems"]: n[sp, "chat rejected"] += 1; continue
        n[sp, "chat used"] += 1; msg = [dict(role="system", content=SYSTEM)]
        msg += [dict(role="user" if t["role"] == "farmer" else "assistant", content=t["text"]) for t in c["turns"]]
        if sp not in F: os.makedirs(T + f"chat/sft/{out}", exist_ok=True); F[sp] = open(T + f"chat/sft/{out}/{sp}.jsonl", "w", encoding="utf-8")
        F[sp].write(json.dumps(dict(case_id=d["id"], partial=d["partial"], kind=d["kind"], messages=msg), ensure_ascii=False) + "\n"); n[sp, "expert turns"] += len(msg) // 2
    if not d["chats"]: n[sp, "no usable chat"] += 1
[f.close() for f in F.values()]; [print(*k, v) for k, v in sorted(n.items())]
