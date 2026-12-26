"""Counts for folders of written chats. check_chats.py FOLDER [FOLDER ...]"""
import collections, glob, json, os, statistics as st, sys
for d in sys.argv[1:]:
    X = [json.load(open(p)) for p in glob.glob(os.environ["AGRI_PRIVATE"] + "/textllm/chat/" + d + "/*.json")]
    for k in ("pair", "conversation", "debrief"):
        Y = [x for x in X if x["kind"] == k]; C = [c for x in Y for c in x["chats"]]
        if C: print(d, k, "sources", len(Y), "| no chat", sum(not x["chats"] for x in Y), "| chats", len(C), "clean", sum(not c["problems"] for c in C), dict(collections.Counter(b for c in C for b in c["problems"])), "| turns", st.mean(len(c["turns"]) for c in C), "probing questions", round(st.mean(c.get("probes", 0) for c in C), 1), "| words shared with source", round(st.median(c["overlap"] for c in C), 2), "| median s", st.median(x["seconds"] for x in Y), "tokens", st.median(x["tokens"] for x in Y))
