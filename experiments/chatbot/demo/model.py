"""Test chat, model side (one L4). Listens on the cluster's internal address; every request needs the key in demo/key. Keeps no chat text."""
import hmac, json, os, sys, threading, torch
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, TextIteratorStreamer, StoppingCriteria, StoppingCriteriaList
from peft import PeftModel
P = os.environ["AGRI_PRIVATE"] + "/"; T = P + "textllm/"; M = P + "models/AfriqueQwen3.5-9B-50Langs-Instruct-v1"; W = T + "chat/runs/clean/best"; sys.path.insert(0, T + "rag")
import search
KEY = open(T + "demo/key").read().strip(); SYSTEM = json.loads(open(T + "chat/sft/full/val.jsonl", encoding="utf-8").readline())["messages"][0]; assert SYSTEM["role"] == "system"
tok = AutoTokenizer.from_pretrained(M); tok.chat_template = open(W + "/chat_template.jinja").read(); END = tok.convert_tokens_to_ids("<|im_end|>")
m = AutoModelForCausalLM.from_pretrained(M, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16), dtype=torch.bfloat16, device_map={"": 0}); m = PeftModel.from_pretrained(m, W).eval()
S = search.Search(); LOCK = threading.Lock()
class Stop(StoppingCriteria):
    def __init__(s): s.now = False
    def __call__(s, ids, scores, **k): return torch.full((ids.shape[0],), s.now, device=ids.device)
def clean(X):
    X = [dict(role=x["role"], content=str(x["content"])[:4000]) for x in X][-40:]
    if not X or X[0]["role"] != "user" or X[-1]["role"] != "user" or any(x["role"] != ("user", "assistant")[i % 2] for i, x in enumerate(X)): raise ValueError
    return X
def write(X, send):
    x = tok(tok.apply_chat_template([SYSTEM] + X, tokenize=False, add_generation_prompt=True), return_tensors="pt", add_special_tokens=False).to(0)
    s = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True, timeout=120); stop = Stop()
    def run():
        try:
            with torch.inference_mode(): m.generate(**x, max_new_tokens=700, do_sample=False, no_repeat_ngram_size=16, eos_token_id=END, pad_token_id=tok.pad_token_id, streamer=s, stopping_criteria=StoppingCriteriaList([stop]))
        except Exception as e: print("generation error", type(e).__name__, flush=True); s.end()
    t = threading.Thread(target=run); t.start()
    try:
        for p in s:
            if p: send(p)
    finally: stop.now = True; t.join()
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
        except OSError: pass
R = ThreadingHTTPServer((os.environ["BIND"], 0), H); open(T + "demo/address.tmp", "w").write(f"{R.server_address[0]}:{R.server_address[1]}"); os.replace(T + "demo/address.tmp", T + "demo/address"); print("ready", flush=True); R.serve_forever()
