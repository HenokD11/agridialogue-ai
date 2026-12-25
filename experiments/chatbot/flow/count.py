"""Counts for a folder of flow chats. count.py FOLDER"""
import collections,glob,json,statistics as st,sys
D=[json.load(open(p)) for p in glob.glob(sys.argv[1]+"/*.json")]; c=collections.Counter()
for d in D: c[d["shape"],"clean" if not d["problems"] else "refused"]+=1
print(len(D),"chats",{" ".join(k):v for k,v in sorted(c.items())},"| refused for",dict(collections.Counter(x for d in D for x in d["problems"])),"| clean at the second try",sum(d["tries"]==2 and not d["problems"] for d in D),"| usable short questions",sum(len(d["qa"]) for d in D),"| median seconds",st.median(d["seconds"] for d in D),"| words per advice",round(st.mean(len(t["text"].split()) for d in D for t in d["turns"] if t["field"]=="advice")))
