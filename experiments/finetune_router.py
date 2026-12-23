"""Does fine-tuning beat frozen E5 plus logistic regression as the decision-type router? Totals only are printed.

Run in this order (Torch steps on one GPU per worker, several workers may share the queue):
  prep   <private> <release>   private text table, with the Amharic text of the same interviews
  frozen <private>             baseline probabilities for every view, Amharic included
  check  <private>             can each model memorise 48 written items; time and memory
  search <private>             each setting, trained on three folds and scored on a fourth. The test fold is not read
  final  <private>             chosen setting per test fold, refitted on its four training folds, three seeds, scored once
  score  <private> [out.json]  held-out totals against the baseline
Every run is a file in <private>/full/finetune/runs, so an interrupted worker can be started again.
"""
import csv, gc, itertools, json, os, sys, time
from pathlib import Path
import numpy as np

MODELS = {"e5": "multilingual-e5-large-instruct", "afro": "afro-xlmr-large-76L"}
REVISIONS = {"e5": "274baa43b0e13e37fafa6428dbc7938e62e5c439", "afro": "14a5ee38911f7f9992cf7a1c5fcd1588d9d14319"}
SETS = {"A": (), "B": ("farmer1", "farmer3", "summary"), "C": ("farmer1", "farmer3", "summary", "am_opening", "am_summary")}
RATES, EPOCHS, SEEDS = (1e-5, 2e-5, 3e-5), 6, (0, 1, 2)
HEAD_RATE, BATCH, LENGTH, PER_SCENARIO, WARM, DECAY = 1e-3, 16, 256, 3, .1, .01
VIEWS = ("items", "farmer1", "farmer3", "summary", "am_opening", "am_summary")
TASK = "Given a farming question, retrieve advisory conversations about the same problem"  # same prefix as the frozen baseline
E5_PREFIX = f"Instruct: {TASK}\nQuery: "

private = Path(sys.argv[2]); home = private / "full/finetune"; runs = home / "runs"


def prep(release):
    csv.field_size_limit(10**9)
    from agridialogue_ai.data import SPEAKER, read_csv
    R = json.loads((private / "full/interviews.json").read_text()); S = json.loads((private / "sets.json").read_text())
    raw = {r["release_id"]: r for r in read_csv(release / "reviews.csv")}; rows = []
    for r in R:
        q = raw[r["id"]]; en, am = q["english_conversation"], q["amharic_conversation"].strip()
        # The Amharic transcript has no speaker marks. Cut it at the share of the conversation where the third
        # farmer turn ends in English. The expert's words in between therefore stay in.
        tags = list(SPEAKER.finditer(en)); ends = [tags[n + 1].start() if n + 1 < len(tags) else len(en) for n, t in enumerate(tags) if t[1].lower() == "farmer"]
        share = ends[:3][-1] / len(en) if ends else 0
        rows.append({"scenario": r["scenario"], "fold": r["fold"], "label": r["label"], "summary": r["summary"][:2000],
                     "farmer1": " ".join(r["said"]["farmer"][:1])[:2000], "farmer3": " ".join(r["said"]["farmer"][:3])[:2000],
                     "am_opening": am[:round(len(am) * share)][:2000], "am_summary": q["amharic_debrief"].strip()[:2000]})
    seen = {}; items = []
    for n, i in enumerate(S["items"]):  # same grouping of repeated openings as the baseline
        items.append({**{k: i[k] for k in ("id", "text", "label", "fold")}, "group": seen.setdefault(" ".join(i["text"].lower().split()[-12:]), n)})
    home.mkdir(parents=True, exist_ok=True); os.chmod(home, 0o700)
    (home / "texts.json").write_text(json.dumps({"items": items, "interviews": rows}, ensure_ascii=False))
    print({v: sum(len(r[v]) > 15 for r in rows) for v in VIEWS[1:]}, "median characters", {v: int(np.median([len(r[v]) for r in rows])) for v in VIEWS[1:]})


def load():
    D = json.loads((home / "texts.json").read_text()); I, R = D["items"], D["interviews"]
    labels = sorted({i["label"] for i in I}); at = {l: n for n, l in enumerate(labels)}
    text = {"items": [i["text"] for i in I], **{v: [r[v] for r in R] for v in VIEWS[1:]}}
    rows = lambda v: I if v == "items" else R
    y = {v: np.array([at[r["label"]] for r in rows(v)]) for v in VIEWS}; f = {v: np.array([r["fold"] for r in rows(v)]) for v in VIEWS}
    has = {v: np.ones(len(I), bool) if v == "items" else np.array([len(t) > 15 for t in text[v]]) for v in VIEWS}
    group = {v: [r["group"] if v == "items" else r["scenario"] for r in rows(v)] for v in VIEWS}
    return I, R, labels, text, y, f, has, group


def frozen():
    from sklearn.linear_model import LogisticRegression
    from agridialogue_ai.embed import Embedder
    I, R, labels, text, y, f, has, group = load(); E = dict(np.load(private / "full/emb.npz")); start = time.time()
    e = Embedder(str(private / "models" / MODELS["e5"])); X = {v: E[v] if v in E else e.encode(text[v], query=True) for v in VIEWS}; out = {}
    for v in VIEWS: out[v] = np.zeros((len(y[v]), len(labels)))
    for k in range(5):
        m = LogisticRegression(C=30, class_weight="balanced", max_iter=1500).fit(X["items"][f["items"] != k], y["items"][f["items"] != k])
        for v in VIEWS: out[v][f[v] == k] = m.predict_proba(X[v][f[v] == k])
    np.savez(home / "frozen_oof.npz", **out)
    for which in ("B", "C"):  # control: the same extra text without fine-tuning, at the weight train_router_all.py uses
        got = {v: np.zeros((len(y[v]), len(labels))) for v in VIEWS}
        for k in range(5):
            use = [(v, np.flatnonzero((f[v] != k) & has[v]), 1.0 if v == "items" else .25) for v in ("items", *SETS[which])]
            m = LogisticRegression(C=30, class_weight="balanced", max_iter=1500).fit(np.vstack([X[v][n] for v, n, _ in use]), np.concatenate([y[v][n] for v, n, _ in use]), sample_weight=np.concatenate([np.full(len(n), w) for _, n, w in use]))
            for v in VIEWS: got[v][f[v] == k] = m.predict_proba(X[v][f[v] == k])
        np.savez(home / f"frozen_{which}_oof.npz", **got)
    old = np.load(private / "full/router_oof.npz"); print("same choice as the recorded baseline", {v: round(float((out[v].argmax(1) == old[f"written only (current)|30|{v}"].argmax(1)).mean()), 4) for v in VIEWS[:4]}, "seconds", round(time.time() - start))


def selection(right, group):
    """The fixed main score: mean of the group-averaged accuracy on written items and on the first three farmer turns."""
    from agridialogue_ai.stats import by_group
    return float(np.mean([by_group(right[v], group[v]).mean() for v in ("items", "farmer3")]))


class Trainer:
    def __init__(self, name):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.t, self.name, folder = torch, name, str(private / "models" / MODELS[name])
        self.tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self.base = AutoModel.from_pretrained(folder, local_files_only=True, dtype=torch.float32, add_pooling_layer=False, use_kernels=False)  # no code fetched from the Hub

    def batch(self, texts):
        if self.name == "e5": texts = [E5_PREFIX + t for t in texts]
        return self.tok(texts, max_length=LENGTH, truncation=True, padding=True, return_tensors="pt").to("cuda")

    def logits(self, enc):
        h = self.model(**enc).last_hidden_state; m = enc["attention_mask"][..., None].to(h.dtype)
        return self.head(self.drop((h.float() * m).sum(1) / m.sum(1)))

    def predict(self, texts, size=64):
        t = self.t; order = np.argsort([-len(x) for x in texts]); out = np.zeros((len(texts), 6)); self.model.eval(); self.drop.eval()
        with t.inference_mode(), t.autocast("cuda", dtype=t.float16):
            for s in range(0, len(texts), size):
                pick = order[s:s + size]; out[pick] = self.logits(self.batch([texts[i] for i in pick])).float().softmax(1).cpu().numpy()
        return out

    def fit(self, draw, weight, rate, seed, epochs, stop, after):
        """draw(epoch) gives (texts, labels). The schedule always spans `epochs`; training ends after `stop` of them."""
        import copy
        t = self.t; self.model = self.drop = self.head = None; gc.collect(); t.cuda.empty_cache(); t.manual_seed(seed); rng = np.random.default_rng(seed)
        self.model = copy.deepcopy(self.base).cuda(); self.drop = t.nn.Dropout(.1); self.head = t.nn.Linear(self.model.config.hidden_size, 6).cuda()
        self.model.embeddings.word_embeddings.weight.requires_grad_(False)  # 256 of 560 million weights: saves about 3 GB
        body = [p for p in self.model.parameters() if p.requires_grad]
        opt = t.optim.AdamW([{"params": body, "lr": rate}, {"params": self.head.parameters(), "lr": HEAD_RATE}], weight_decay=DECAY)
        steps = epochs * -(-len(draw(0)[0]) // BATCH); warm = max(1, round(WARM * steps))
        plan = t.optim.lr_scheduler.LambdaLR(opt, lambda n: min((n + 1) / warm, max(0.0, (steps - n) / max(1, steps - warm))))
        scaler, loss_of = t.amp.GradScaler("cuda"), t.nn.CrossEntropyLoss(weight=t.tensor(weight, dtype=t.float32).cuda()); log = []
        for epoch in range(stop):
            texts, y = draw(epoch); self.model.train(); self.drop.train(); total, skipped = 0.0, 0; perm = rng.permutation(len(texts)); batches = []
            for s in range(0, len(perm), BATCH * 4):  # similar lengths together, inside small random pools
                pool = sorted(perm[s:s + BATCH * 4], key=lambda i: len(texts[i])); batches += [pool[b:b + BATCH] for b in range(0, len(pool), BATCH)]
            for b in rng.permutation(len(batches)):
                pick = batches[b]
                with t.autocast("cuda", dtype=t.float16): z = self.logits(self.batch([texts[i] for i in pick]))
                loss = loss_of(z.float(), t.tensor(y[pick]).cuda()); scaler.scale(loss).backward(); scaler.unscale_(opt)
                t.nn.utils.clip_grad_norm_([*body, *self.head.parameters()], 1.0); before = scaler.get_scale(); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
                if scaler.get_scale() >= before: plan.step()
                else: skipped += 1
                total += float(loss.detach()) * len(pick)
            log.append({"epoch": epoch + 1, "loss": round(total / len(texts), 4), "skipped steps": skipped, **after(epoch)})
        return log


def sampler(which, folds, seed, D):
    """Written items every epoch, plus PER_SCENARIO interview texts from each scenario, so interviews stay near half."""
    I, R, labels, text, y, f, has, group = D; keep = np.flatnonzero(np.isin(f["items"], folds)); own = {}
    if SETS[which]:
        for n in np.flatnonzero(np.isin(f["farmer3"], folds)): own.setdefault(R[n]["scenario"], []).append(n)
    english, amharic = [v for v in SETS[which] if v[:3] != "am_"], [v for v in SETS[which] if v[:3] == "am_"]

    def draw(epoch):
        rng = np.random.default_rng([seed, epoch]); T, Y = [text["items"][i] for i in keep], list(y["items"][keep])
        for ns in own.values():
            for _ in range(PER_SCENARIO):
                views = amharic if amharic and rng.random() < .5 else english
                options = [(n, v) for n in ns for v in views if has[v][n]]
                if options:
                    n, v = options[rng.integers(len(options))]; T.append(text[v][n]); Y.append(y[v][n])
        return T, np.array(Y)
    count = np.bincount(np.concatenate([draw(e)[1] for e in range(EPOCHS)]), minlength=6)
    return draw, count.sum() / (6 * count)


def claim(key):
    """One worker per run. True if this worker should do it."""
    if (runs / f"{key}.json").exists(): return False
    try: os.close(os.open(runs / f"{key}.lock", os.O_CREAT | os.O_EXCL)); return True
    except FileExistsError: return False


def search():
    import torch
    D = load(); I, R, labels, text, y, f, has, group = D; runs.mkdir(exist_ok=True); names = list(MODELS)
    if int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)) % 2: names.reverse()
    for name in names:
        T = None
        for k, which, rate in itertools.product(range(5), SETS, RATES):
            key = f"search_{name}_{which}_{rate:g}_{k}"
            if not claim(key): continue
            T = T or Trainer(name); held = (k + 1) % 5; start = time.time(); draw, weight = sampler(which, [x for x in range(5) if x not in (k, held)], 0, D)

            def after(epoch):
                right, G = {}, {}
                for v in ("items", "farmer3"):
                    n = np.flatnonzero((f[v] == held) & has[v]); right[v] = T.predict([text[v][i] for i in n]).argmax(1) == y[v][n]; G[v] = [group[v][i] for i in n]
                return {"held-out fold score": selection(right, G), **{v: float(np.mean(r)) for v, r in right.items()}}
            log = T.fit(draw, weight, rate, 0, EPOCHS, EPOCHS, after)
            (runs / f"{key}.json").write_text(json.dumps({"log": log, "seconds": time.time() - start, "gb": torch.cuda.max_memory_allocated() / 2**30}))
            print(key, "score by epoch", [round(e["held-out fold score"], 3) for e in log], "seconds", round(time.time() - start), flush=True)


def choice(k):
    """Best rate and epoch for each model and training set, from the fold held out beside test fold k."""
    out = {}
    for name, which in itertools.product(MODELS, SETS):
        out[name, which] = max(((e["held-out fold score"], -e["epoch"], -rate) for rate in RATES for e in json.loads((runs / f"search_{name}_{which}_{rate:g}_{k}.json").read_text())["log"]))
    return {key: {"score": s, "epoch": -e, "rate": -r} for key, (s, e, r) in out.items()}


def final():
    import torch
    D = load(); I, R, labels, text, y, f, has, group = D; names = list(MODELS)
    if int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)) % 2: names.reverse()
    for name in names:
        T = None
        for seed, k, which in itertools.product(SEEDS, range(5), SETS):
            key = f"final_{name}_{which}_{seed}_{k}"
            if not claim(key): continue
            c = choice(k)[name, which]; T = T or Trainer(name); start = time.time(); torch.cuda.reset_peak_memory_stats()
            draw, weight = sampler(which, [x for x in range(5) if x != k], seed, D); log = T.fit(draw, weight, c["rate"], seed, EPOCHS, c["epoch"], lambda e: {}); fit = time.time() - start
            np.savez(runs / f"{key}.npz", **{v: T.predict([text[v][i] for i in np.flatnonzero(f[v] == k)]) for v in VIEWS})
            (runs / f"{key}.json").write_text(json.dumps({"setting": c, "log": log, "fit seconds": fit, "gb": torch.cuda.max_memory_allocated() / 2**30}))
            print(key, "seconds", round(time.time() - start), flush=True)


def check():
    import torch
    D = load(); I, R, labels, text, y, f, has, group = D; out = {}
    for name in MODELS:
        T = Trainer(name); keep = np.flatnonzero(f["items"] >= 2)[:48]; few = [text["items"][i] for i in keep]; torch.cuda.reset_peak_memory_stats()
        log = T.fit(lambda e: (few, y["items"][keep]), np.ones(6), 3e-5, 0, 15, 15, lambda e: {})
        out[name] = {"memorised": float((T.predict(few).argmax(1) == y["items"][keep]).mean()), "loss first and last": [log[0]["loss"], log[-1]["loss"]], "skipped steps": sum(e["skipped steps"] for e in log)}
        draw, weight = sampler("B", [2, 3, 4], 0, D); start = time.time(); T.fit(draw, weight, 1e-5, 0, EPOCHS, 1, lambda e: {}); out[name] |= {"one epoch B": len(draw(0)[0]), "seconds": round(time.time() - start, 1), "training GB": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
        n = np.flatnonzero(has["farmer3"])[:400]; start = time.time(); T.predict([text["farmer3"][i] for i in n]); out[name]["texts per second"] = round(400 / (time.time() - start))
        torch.cuda.reset_peak_memory_stats(); T.predict(few[:1]); start = time.time(); [T.predict([t]) for t in few[:30]]; out[name] |= {"ms for one message": round((time.time() - start) / 30 * 1000), "running GB": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
        print(name, out[name], flush=True); del T; gc.collect(); torch.cuda.empty_cache()
    (home / "check.json").write_text(json.dumps(out))


def score(path):
    from scipy import stats
    from sklearn.metrics import f1_score
    from agridialogue_ai.stats import mean_t
    I, R, labels, text, y, f, has, group = load(); F = dict(np.load(home / "frozen_oof.npz")); T3 = range(len(SEEDS)); probs = {}
    for name, which in itertools.product(MODELS, SETS):
        probs[f"{name} {which}"] = [{v: np.zeros((len(y[v]), 6)) for v in VIEWS} for _ in T3]
        for s, k in itertools.product(T3, range(5)):
            z = np.load(runs / f"final_{name}_{which}_{SEEDS[s]}_{k}.npz")
            for v in VIEWS: probs[f"{name} {which}"][s][v][f[v] == k] = z[v]
    recorded = np.load(private / "full/router_oof.npz"); F |= {v: recorded[f"written only (current)|30|{v}"] for v in VIEWS[:4]}  # exactly the recorded baseline
    best = [max(choice(k).items(), key=lambda a: a[1]["score"]) for k in range(5)]  # one setup per test fold, chosen without it
    probs["chosen per fold"] = [{v: sum(probs[f"{b[0][0]} {b[0][1]}"][s][v] * (f[v] == k)[:, None] for k, b in enumerate(best)) for v in VIEWS} for s in T3]
    for n in list(probs): probs[n + " + frozen"] = [{v: (p[v] + F[v]) / 2 for v in VIEWS} for p in probs[n]]
    for w in ("B", "C"): probs[f"frozen E5 {w}, control"] = [dict(np.load(home / f"frozen_{w}_oof.npz"))]
    # A written item that is a scenario's own text shares a cluster with that scenario's interviews.
    link = {i["group"]: i["id"][9:] for i in I if i["id"].startswith("scenario:")}; cluster = {v: [link.get(g, g) for g in group[v]] if v == "items" else group[v] for v in VIEWS}

    def test(d, v): return mean_t(d[has[v]], [g for g, h in zip(group[v], has[v]) if h])

    def main(d):
        """Interval of the mean of two group means, allowing for scenarios that occur in both."""
        effect, mean, groups = {}, [], []
        for v in ("items", "farmer3"):
            box = {}
            for x, g, h in zip(d[v], cluster[v], has[v]):
                if h: box.setdefault(g, []).append(float(x))
            m = {g: np.mean(x) for g, x in box.items()}; mean.append(np.mean(list(m.values()))); groups.append(len(m))
            for g, x in m.items(): effect[g] = effect.get(g, 0) + .5 * (x - mean[-1]) / len(m)
        n = len(effect); half = stats.t.ppf(.975, min(groups) - 1) * np.sqrt(n / (n - 1) * sum(e * e for e in effect.values())); m = float(np.mean(mean))
        return {"mean": round(m, 3), "ci95_t": [round(float(m - half), 3), round(float(m + half), 3)]}
    right = lambda p: {v: (p[v].argmax(1) == y[v]).astype(float) for v in VIEWS}; f1 = lambda p, v: float(f1_score(y[v][has[v]], p[v][has[v]].argmax(1), average="macro"))
    base = right(F); out = {"baseline": {"main score": main(base), **{v: {**test(base[v], v), "macro-F1": round(f1(F, v), 3)} for v in VIEWS}}}; print("baseline", out["baseline"]["main score"], {v: out["baseline"][v]["mean"] for v in VIEWS})
    for n, ps in probs.items():
        rs = [right(p) for p in ps]; r = {v: np.mean([q[v] for q in rs], 0) for v in VIEWS}; gain = {v: r[v] - base[v] for v in VIEWS}
        out[n] = {"main score": main(r), "gain in main score": main(gain), "main score per seed": [main(q)["mean"] for q in rs],
                  **({} if "control" in n or "+" in n else {"gain over frozen E5 on the same text": {v: test(r[v] - right(probs[f"frozen E5 {n[-1]}, control"][0])[v], v) for v in VIEWS}} if n[-1] in "BC" else {}),
                  **{v: {**test(r[v], v), "gain": test(gain[v], v), "per seed": [test(q[v], v)["mean"] for q in rs], "macro-F1": round(np.mean([f1(p, v) for p in ps]), 3)} for v in VIEWS}}
        g = out[n]["gain in main score"]; print(f"{n:24} main {out[n]['main score']['mean']:.3f} gain {g['mean']:+.3f} {g['ci95_t']} seeds {out[n]['main score per seed']}", *(f"{v} {out[n][v]['mean']:.3f} ({out[n][v]['gain']['mean']:+.3f})" for v in VIEWS))
    logs = {p.stem: json.loads(p.read_text()) for p in runs.glob("*.json")}
    out["settings"] = {"searched per model and training set": {"learning rate": RATES, "stopping epoch": list(range(1, EPOCHS + 1))}, "search runs": sum(k.startswith("search") for k in logs), "final runs": sum(k.startswith("final") for k in logs),
        "chosen per test fold": {f"{n} {w}": [{"rate": c["rate"], "epoch": c["epoch"], "held-out fold score": round(c["score"], 3)} for c in (choice(k)[n, w] for k in range(5))] for n in MODELS for w in SETS}, "setup chosen per test fold": [" ".join(b[0]) for b in best],
        "fixed": {"head rate": HEAD_RATE, "batch": BATCH, "tokens": LENGTH, "interview texts per scenario per epoch": PER_SCENARIO, "warm-up": WARM, "weight decay": DECAY, "schedule epochs": EPOCHS, "pooling": "mean", "token embeddings": "frozen", "precision": "fp16 autocast, float32 weights"}, "revisions": REVISIONS}
    out["cost"] = {"check": json.loads((home / "check.json").read_text()), "GPU minutes": round(sum(l.get("seconds", l.get("fit seconds", 0)) for l in logs.values()) / 60), "training GB": round(max(l["gb"] for l in logs.values()), 1)}
    np.savez(home / "oof.npz", **{f"{n}|{s}|{v}": p[v] for n, ps in probs.items() if "+" not in n and "control" not in n for s, p in zip(SEEDS, ps) for v in VIEWS})
    if path: Path(path).write_text(json.dumps(out, indent=1) + "\n")


step = sys.argv[1]
if step == "prep": prep(Path(sys.argv[3]))
elif step == "score": score(sys.argv[3] if len(sys.argv) > 3 else None)
else: {"frozen": frozen, "check": check, "search": search, "final": final}[step]()
