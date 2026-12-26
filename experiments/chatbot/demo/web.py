"""Test chat, page side. Listens on this machine only (127.0.0.1); opening it needs the key in the link."""
import datetime, hmac, http.client, json, os
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
os.umask(0o077); D = os.path.dirname(os.path.abspath(__file__)) + "/"; KEY = open(D + "key").read().strip(); PORT = 8765
class H(BaseHTTPRequestHandler):
    def log_message(s, *a): pass
    def out(s, code, body=b"", kind="text/plain; charset=utf-8", **h):
        s.send_response(code); s.send_header("Content-Type", kind); s.send_header("Cache-Control", "no-store"); s.send_header("Referrer-Policy", "no-referrer"); s.send_header("X-Frame-Options", "DENY"); [s.send_header(k.replace("_", "-"), v) for k, v in h.items()]; s.end_headers(); s.wfile.write(body)
    def ok(s): c = SimpleCookie(s.headers.get("Cookie", "")).get("chatkey"); return bool(c) and hmac.compare_digest(c.value, KEY)
    def do_GET(s):
        if s.path.startswith("/open/") and hmac.compare_digest(s.path[6:].encode(), KEY.encode()): return s.out(303, Location="/", Set_Cookie=f"chatkey={KEY}; HttpOnly; SameSite=Strict; Path=/; Max-Age=2592000")
        if s.path != "/": return s.out(404)
        if not s.ok(): return s.out(403, b"Open this page with the full link you were given.")
        s.out(200, open(D + "page.html", "rb").read(), "text/html; charset=utf-8", Content_Security_Policy="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'")
    def do_POST(s):
        if not s.ok() or s.headers.get("X-Chat") != "1": return s.out(403)
        n = int(s.headers.get("Content-Length") or 0)
        if not 0 < n < 400000: return s.out(400)
        b = s.rfile.read(n)
        if s.path == "/feedback":
            try: r = json.loads(b); r = {k: r.get(k) for k in ("model", "verdict", "note", "better", "messages")}
            except (ValueError, AttributeError): return s.out(400)
            f = open(D + "feedback.jsonl", "a", encoding="utf-8"); f.write(json.dumps(dict(time=datetime.datetime.now().isoformat(timespec="seconds"), **r), ensure_ascii=False) + "\n"); f.close(); return s.out(200, b"saved")
        if s.path not in ("/chat", "/cases"): return s.out(404)
        try: J = json.loads(b); F = ("address_gemma", "address") if J.get("model") == "gemma" else ("address", "address_gemma")
        except (ValueError, AttributeError): return s.out(400)
        if s.path == "/chat": F = F[:1]
        f = next((D + x for x in F if os.path.exists(D + x)), D + F[0])
        try: a, p = open(f).read().split(":"); c = http.client.HTTPConnection(a, int(p), timeout=180); c.request("POST", s.path, b, {"X-Key": KEY}); r = c.getresponse()
        except (OSError, ValueError): return s.out(503)
        if r.status != 200: return s.out(r.status)
        s.out(200)
        try:
            while p := r.read1(4096): s.wfile.write(p); s.wfile.flush()
        except OSError: pass
        finally: c.close()
ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
