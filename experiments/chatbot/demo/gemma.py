"""Test chat, Gemma side: replies from a local Gemma with similar expert cases beside it. gemma.py URL. Needs the key; keeps no chat text."""
import hmac, json, os, re, sys, threading, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
T = os.environ["AGRI_PRIVATE"] + "/textllm/"; sys.path.insert(0, T + "rag"); import search
U = sys.argv[1]; assert U.startswith("http://127.0.0.1:"); KEY = open(T + "demo/key").read().strip(); S = search.Search(); LOCK = threading.Lock()
SYS = """You are a farm adviser talking with an Ethiopian farmer in simple, natural Amharic. Reply to the farmer's last message. The farmer may write in English or in Latin letters; you still answer in Amharic script.
- FIRST decide what the last message is. A question about what something is, what it does or how something is done ("what is striga?", "what does urea do?", "how is compost made?") is a KNOWLEDGE QUESTION: answer it directly in 2 to 5 short sentences, from the expert cases and well-established farming knowledge. Do not greet, and do not ask about their problem before you have answered. If you do not know the word, say so and ask what they mean. Never give doses here.
- Only a greeting or small talk: answer in one short sentence and ask what they need. Greet only if the farmer's last message is a greeting.
- Words: እስትራጋ, ስትራይጋ and አቀንጭራ all mean striga, a parasitic weed that attaches to the roots of sorghum, maize and teff. ዋግ is rust of wheat. ጥቁር ማዳበሪያ is DAP.
- If you do not yet know enough to advise, ask ONE short question that helps find the cause. Never repeat the farmer's words back as a question. Never ask something already answered. Never ask the farmer what should be done: that is your job.
- When you know enough, or the farmer asks for the advice, give it: what the problem most likely is, why, and what to do, in 2 to 5 short sentences. If you already gave advice, do not repeat it: explain it more simply or add the next step.
- For advice on the farmer's own problem, take it only from the EXPERT CASES that really fit this crop and problem. Never give a dose, rate or product name that is not in a fitting case. If none fits, say you are not sure and send the farmer to the local agricultural expert.
- Never recommend a pesticide, herbicide, fungicide or any chemical spray, even if a case does: say that the local agricultural expert must decide that."""
ENOUGH = "\n\nYou have asked enough questions. Do not ask another: give the advice now."
GRAMMAR = 'root ::= [\u1200-\u1366\u1368-\u137c0-9 .,%/:()?!-]{4,1200}'
CHEM = re.compile("ኬሚካል|ርጭት|ፀረ|ጸረ|መድኃኒት|መድሃኒት|መድሀኒት"); NOTE = " ስለ ኬሚካል አጠቃቀም ከመወሰንዎ በፊት የአካባቢዎን የግብርና ባለሙያ ያማክሩ።"
def clean(X):
    X = [dict(role=x["role"], content=str(x["content"])[:4000]) for x in X][-40:]
    if not X or X[-1]["role"] != "user" or any(x["role"] != ("user", "assistant")[i % 2] for i, x in enumerate(X)): raise ValueError
    return X
def write(X, send):
    E = "\n\n".join(f"{n}. {' '.join(d['amharic'].split()[:130])}" for n, d in enumerate(S(" ".join(x["content"] for x in X if x["role"] == "user")), 1)); asked = sum(x["role"] == "assistant" and x["content"].rstrip().endswith(("?", "፧")) for x in X)
    b = dict(messages=[dict(role="system", content=SYS + (ENOUGH if asked >= 5 else "") + "\n\nEXPERT CASES:\n" + E)] + X, temperature=0, max_tokens=800, stream=True, chat_template_kwargs=dict(enable_thinking=False), grammar=GRAMMAR); out = ""
    with urllib.request.urlopen(urllib.request.Request(U + "/v1/chat/completions", data=json.dumps(b, ensure_ascii=False).encode(), headers={"Content-Type": "application/json"}), timeout=120) as r:
        for l in r:
            if l.startswith(b"data: {"):
                p = (json.loads(l[6:]).get("choices") or [{}])[0].get("delta", {}).get("content")
                if p: out += p; send(p)
    if CHEM.search(out) and not out.rstrip().endswith("?") and "ባለሙያ" not in out: send(NOTE)
class H(BaseHTTPRequestHandler):
    def log_message(s, *a): pass
    def do_POST(s):
        if not hmac.compare_digest(s.headers.get("X-Key", ""), KEY): return s.send_error(403)
        try: n = int(s.headers["Content-Length"]); assert n < 400000; X = clean(json.loads(s.rfile.read(n))["messages"])
        except Exception: return s.send_error(400)
        s.send_response(200); s.send_header("Content-Type", "text/plain; charset=utf-8"); s.end_headers()
        def send(p): s.wfile.write(p.encode()); s.wfile.flush()
        try:
            with LOCK:
                if s.path == "/chat": write(X, send)
                else: send(json.dumps([{k: d[k] for k in ("crop", "decision_type", "amharic", "english", "partial")} for d in S(" ".join(x["content"] for x in X if x["role"] == "user"))], ensure_ascii=False))
        except OSError as e: print("reply error", type(e).__name__, flush=True)
R = ThreadingHTTPServer((os.environ.get("BIND", "127.0.0.1"), 0), H); open(T + "demo/address_gemma.tmp", "w").write(f"{R.server_address[0]}:{R.server_address[1]}"); os.replace(T + "demo/address_gemma.tmp", T + "demo/address_gemma"); print("ready", flush=True); R.serve_forever()
