"""Step 1 of the preference pairs: the retrained 9B writes 4 replies at turns of the TRAINING chats. gen.py SHARD SHARDS [TURNS]. Never the val or test chats. Counts only."""
import json, os, random, sys, time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
os.umask(0o077); k, n = int(sys.argv[1]), int(sys.argv[2]); N = int(sys.argv[3]) if len(sys.argv) > 3 else 3600; P = os.environ["AGRI_PRIVATE"] + "/"; T = P + "textllm/"; M = P + "models/AfriqueQwen3.5-9B-50Langs-Instruct-v1"; W = T + "chat/runs/clean/best"
tok = AutoTokenizer.from_pretrained(M); tok.padding_side = "left"; tok.chat_template = open(W + "/chat_template.jinja").read(); END = tok.convert_tokens_to_ids("<|im_end|>"); held = {json.loads(l)["case_id"] for s in ("val", "test") for l in open(T + f"chat/sft/clean/{s}.jsonl", encoding="utf-8")}
Q, A = [], []
for i, l in enumerate(open(T + "chat/sft/clean/train.jsonl", encoding="utf-8")):
    r = json.loads(l); X = r["messages"]; assert r["case_id"] not in held
    if r["kind"] == "smalltalk": continue
    for j, x in enumerate(X):
        if x["role"] == "assistant": (A if j == len(X) - 1 else Q).append((i, j, r["case_id"], X))
R = random.Random(7); R.shuffle(Q); R.shuffle(A); a = min(len(A), N // 3); J = [dict(id=f"{i}-{j}", case_id=c, last=l, talk=X[1:j], ref=X[j]["content"], prompt=tok.apply_chat_template(X[:j], tokenize=False, add_generation_prompt=True)) for l, Z in ((False, Q[:N - a]), (True, A[:a])) for i, j, c, X in Z][k::n]
p = T + f"dpo/cand_{k}.jsonl"; done = {json.loads(l)["id"] for l in open(p, encoding="utf-8")} if os.path.exists(p) else set(); J = sorted([j for j in J if j["id"] not in done], key=lambda j: (j["last"], len(j["prompt"])))
m = AutoModelForCausalLM.from_pretrained(M, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16), dtype=torch.bfloat16, device_map={"": 0}); m = PeftModel.from_pretrained(m, W).eval(); torch.manual_seed(k); t = time.time(); f = open(p, "a", encoding="utf-8"); c = 0
for last, B in ((False, 12), (True, 6)):
    L = [j for j in J if j["last"] == last]
    for b in range(0, len(L), B):
        x = tok([j["prompt"] for j in L[b:b + B]], return_tensors="pt", padding=True, add_special_tokens=False).to(0)
        with torch.inference_mode(): y = m.generate(**x, max_new_tokens=500 if last else 120, do_sample=True, temperature=0.9, top_p=0.95, num_return_sequences=4, no_repeat_ngram_size=16, eos_token_id=END, pad_token_id=tok.pad_token_id)[:, x["input_ids"].shape[1]:]
        for i, j in enumerate(L[b:b + B]): f.write(json.dumps({q: v for q, v in j.items() if q != "prompt"} | dict(replies=[dict(text=tok.decode(z, skip_special_tokens=True).strip(), stopped=bool((z == END).any())) for z in y[4 * i:4 * i + 4]]), ensure_ascii=False) + "\n"); c += 1
        f.flush(); print(c, "of", len(J), "answers" if last else "questions", round(time.time() - t), "s", flush=True)
print("finished", c)
