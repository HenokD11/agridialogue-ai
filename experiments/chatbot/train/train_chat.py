"""QLoRA (NF4) chat training of AfriqueQwen3.5 on our farmer chats, one full copy per GPU (DDP). bf16 on L4 cards, fp16 on T4s.
Each chat is read once and all assistant turns are scored. OUT/best holds the chat template to serve with: every assistant turn, old or new, is written the same way. Resumes from OUT/last.pt, keeps the best adapter. Prints numbers only."""
import argparse, json, os, random, time, math, shutil, collections
import torch, torch.distributed as dist, torch.nn.functional as F
from datetime import timedelta
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model
A = argparse.ArgumentParser(); A.add_argument("--data", required=True); A.add_argument("--model", default="AfriqueQwen3.5-9B-50Langs-Instruct-v1"); A.add_argument("--out", required=True)
A.add_argument("--lr", type=float, default=1e-4); A.add_argument("--epochs", type=int, default=3); A.add_argument("--budget", type=int, default=4200); A.add_argument("--maxlen", type=int, default=4096)
A.add_argument("--evals-per-epoch", type=int, default=10); A.add_argument("--limit", type=int, default=0, help="rehearsal: train texts per task"); A.add_argument("--val", type=int, default=150)
A.add_argument("--stop-after", type=int, default=0, help="rehearsal: exit after this step, as if the job was killed"); a = A.parse_args(); os.umask(0o077)
DT = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
M = os.environ["AGRI_PRIVATE"] + "/models/" + a.model
R = int(os.environ["LOCAL_RANK"]); W = int(os.environ["WORLD_SIZE"]); torch.cuda.set_device(R); dist.init_process_group("nccl", timeout=timedelta(minutes=30)); os.makedirs(a.out, exist_ok=True)
def say(*x):
    if R == 0: print(*x, flush=True)
tok = AutoTokenizer.from_pretrained(M); pad = tok.pad_token_id
NOTHINK = "<think>\\n\\n</think>\\n\\n"
TEMPLATE = "{% for m in messages %}{{ '<|im_start|>' + m.role + '\\n' }}{% if m.role == 'assistant' %}{{ '" + NOTHINK + "' }}{% endif %}{{ m.content + '<|im_end|>\\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n" + NOTHINK + "' }}{% endif %}"
_probe = [dict(role="system", content="a"), dict(role="user", content="b")]; _own = tok.apply_chat_template(_probe, tokenize=False, add_generation_prompt=True, enable_thinking=False)
tok.chat_template = TEMPLATE; assert tok.apply_chat_template(_probe, tokenize=False, add_generation_prompt=True) == _own, "our template differs from the model's own first turn"
def enc(r, only=None):
    """only: None scores every assistant turn, 'probe' all but the last, 'answer' the last."""
    ids, lab = [], []; M_ = r["messages"]; last = len(M_) - 1
    for i, m_ in enumerate(M_):
        if m_["role"] != "assistant": x = tok(f"<|im_start|>{m_['role']}\n{m_['content']}<|im_end|>\n", add_special_tokens=False)["input_ids"]; ids += x; lab += [-100] * len(x); continue
        h = tok("<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)["input_ids"]; y = tok(m_["content"] + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
        ids += h + y; lab += [-100] * len(h) + (y if only is None or (only == "answer") == (i == last) else [-100] * len(y))
    if r is FIRST: assert tok.decode(ids) == tok.apply_chat_template(M_, tokenize=False), "token pieces do not add up to the template"
    return ids[:a.maxlen], lab[:a.maxlen]
FIRST = None
def load(sp, n=0, only=None):
    global FIRST
    L = [json.loads(l) for l in open(f"{a.data}/{sp}.jsonl", encoding="utf-8")]; FIRST = L[0]
    if n and n < len(L): L = random.Random(0).sample(L, n)
    return [e for e in (enc(r, only) for r in L) if any(y != -100 for y in e[1])]
def group(ex):  # length-grouped micro-batches: at most 8 texts and --budget padded tokens
    B, cur = [], []
    for e in sorted(ex, key=lambda e: len(e[0])):
        if cur and (len(cur) == 8 or len(e[0]) * (len(cur) + 1) > a.budget): B.append(cur); cur = []
        cur.append(e)
    return B + [cur]
TR = {"chats": load("train", a.limit)}
VA = {t: group(load("val", a.val, t)) for t in ("probe", "answer")}
def epoch(e):
    rng = random.Random(1000 + e); ex = [x for L in TR.values() for x in L]; rng.shuffle(ex); B = group(ex); rng.shuffle(B); k = len(B) // W; return [B[i * W + R] for i in range(k)], sum(len(x[0]) for x in ex)
plan = [epoch(e) for e in range(a.epochs)]; steps = [b for p, _ in plan for b in p]; N = len(steps); every = max(1, len(plan[0][0]) // a.evals_per_epoch); warm = max(1, round(0.03 * N))
say("train texts", {t: len(L) for t, L in TR.items()}, "| M tokens per epoch", round(plan[0][1] / 1e6, 2), "| steps", N, "| validate every", every, "| gpus", W, "|", DT, "| cut to max length", sum(len(x[0]) >= a.maxlen for L in TR.values() for x in L))
q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=DT)
m, info = AutoModelForCausalLM.from_pretrained(M, quantization_config=q, dtype=DT, device_map={"": R}, output_loading_info=True)
miss = [k for k in info.get("missing_keys", []) if "visual" not in k]; assert not miss, miss[:5]
m.config.use_cache = False
for p in m.parameters(): p.requires_grad_(False)
names = sorted({n.split(".")[-1] for n, x in m.named_modules() if isinstance(x, torch.nn.Linear) and ".layers." in n}); torch.manual_seed(0)
m = get_peft_model(m, LoraConfig(r=32, lora_alpha=32, lora_dropout=0.05, target_modules=names, task_type="CAUSAL_LM"))
for p in m.parameters():
    if p.requires_grad: p.data = p.data.float()
m.enable_input_require_grads(); m.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False)); m.train()
named = [(n, p) for n, p in m.named_parameters() if p.requires_grad]; tr = [p for _, p in named]
class Step(torch.nn.Module):
    def __init__(s): super().__init__(); s.m = m
    def forward(s, ids, mask, lab):  # returns the summed loss and the number of scored tokens; 256 tokens at a time so full logits are never held
        c = s.m.base_model.model; h = c.model(input_ids=ids, attention_mask=mask, use_cache=False)[0][:, :-1]; y = lab[:, 1:]; k = y != -100; h, y = h[k], y[k]
        part = lambda u, v: F.cross_entropy(c.lm_head(u).float(), v, reduction="sum")
        return sum(checkpoint(part, h[j:j + 256], y[j:j + 256], use_reentrant=False) for j in range(0, len(y), 256)), len(y)
core = Step(); net = torch.nn.parallel.DistributedDataParallel(core, device_ids=[R], broadcast_buffers=False, init_sync=False)
opt = torch.optim.AdamW(tr, lr=a.lr, weight_decay=0.0); sc = torch.amp.GradScaler("cuda", init_scale=128.0, growth_interval=500, enabled=DT == torch.float16)
def batch(b):
    n = max(len(x) for x, _ in b); T = lambda f, z: torch.tensor([f(e) + [z] * (n - len(e[0])) for e in b], device=R)
    return T(lambda e: e[0], pad), T(lambda e: [1] * len(e[0]), 0), T(lambda e: e[1], -100)
@torch.no_grad()
def validate():
    m.eval(); out = {}
    for t, B in VA.items():
        s = torch.zeros(2, device=R, dtype=torch.float64)
        for b in B[R::W]:
            with torch.autocast("cuda", dtype=DT): l, n = core(*batch(b))
            s += torch.tensor([float(l), n], device=R, dtype=torch.float64)
        dist.all_reduce(s); out[t] = round((s[0] / s[1]).item(), 4)
    m.train(); out["mean"] = round(sum(out.values()) / len(out), 4); return out
start, best, last = 0, None, a.out + "/last.pt"
if os.path.exists(last):
    st = torch.load(last, map_location=f"cuda:{R}", weights_only=True); assert st["N"] == N and st["W"] == W, "data or GPU count changed since the checkpoint"
    with torch.no_grad():
        for n, p in named: p.copy_(st["lora"][n])
    opt.load_state_dict(st["opt"]); sc.load_state_dict(st["scaler"]); start, best = st["step"], st["best"]; del st; torch.cuda.empty_cache(); say("continuing from step", start, "best", best)
def log(d):
    if R == 0:
        with open(a.out + "/log.jsonl", "a") as f: f.write(json.dumps(d) + "\n")
def save(step, v):
    global best
    better = best is None or v["mean"] < best["mean"]
    if better: best = dict(v, step=step)
    if R == 0:
        torch.save(dict(lora={n: p.detach().cpu() for n, p in named}, opt=opt.state_dict(), scaler=sc.state_dict(), step=step, best=best, N=N, W=W), last + ".tmp"); os.replace(last + ".tmp", last)
        if better:
            m.save_pretrained(a.out + "/best.tmp"); tok.save_pretrained(a.out + "/best.tmp"); shutil.rmtree(a.out + "/best", ignore_errors=True); os.replace(a.out + "/best.tmp", a.out + "/best"); json.dump(best, open(a.out + "/best.json", "w"))
    dist.barrier()
if start == 0: v = validate(); say("before training: val", v); log(dict(step=0, val=v))
skips = collections.deque(maxlen=200); t0 = time.time(); acc = torch.zeros(3, device=R, dtype=torch.float64)
for i in range(start, N):
    lr = a.lr * ((i + 1) / warm if i < warm else 0.5 * (1 + math.cos(math.pi * (i - warm) / max(1, N - warm))))
    for g in opt.param_groups: g["lr"] = lr
    ids, mask, lab = batch(steps[i])
    with torch.autocast("cuda", dtype=DT): l, n = net(ids, mask, lab); loss = l / n
    sc.scale(loss).backward(); sc.unscale_(opt); gn = torch.nn.utils.clip_grad_norm_(tr, 1.0); sc.step(opt); sc.update(); opt.zero_grad(set_to_none=True)
    skips.append(not math.isfinite(gn.item())); acc += torch.tensor([float(l.detach()), n, mask.sum().item()], device=R, dtype=torch.float64)
    if len(skips) >= 100 and sum(skips) > 0.2 * len(skips) or not math.isfinite(acc[0].item()): raise SystemExit(f"stopped at step {i+1}: {sum(skips)} of the last {len(skips)} steps skipped, or loss not finite")
    if (i + 1) % 20 == 0:
        dist.all_reduce(acc); dt = time.time() - t0; d = dict(step=i + 1, of=N, loss=round((acc[0] / acc[1]).item(), 4), lr=float(f"{lr:.3g}"), gnorm=round(gn.item(), 3), skipped_of_last_200=sum(skips), scale=sc.get_scale(), tokens_per_s=round(acc[2].item() / dt), hours_left=round((N - i - 1) * dt / 20 / 3600, 2))
        say(json.dumps(d)); log(d); acc.zero_(); t0 = time.time()
    if (i + 1) % every == 0 or i + 1 == N: v = validate(); save(i + 1, v); say("val at step", i + 1, v, "best step", best["step"]); log(dict(step=i + 1, val=v)); t0 = time.time(); acc.zero_()
    if a.stop_after and i + 1 == a.stop_after: say("rehearsal stop at", i + 1); break
say("DONE" if not a.stop_after else "STOPPED", "best", best, "peak GiB", round(torch.cuda.max_memory_reserved() / 2**30, 2)); dist.destroy_process_group()
