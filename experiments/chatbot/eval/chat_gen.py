"""Held-out test: write every expert turn of the 108 test chats, given the real talk so far. chat_gen.py base|ADAPTER OUTDIR SHARD SHARDS. Text goes to private files, the screen gets counts."""
import json, os, sys, time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
which, out, k, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); os.umask(0o077); os.makedirs(out, exist_ok=True); T = os.environ["AGRI_PRIVATE"] + "/"; M = T + "models/AfriqueQwen3.5-9B-50Langs-Instruct-v1"
tok = AutoTokenizer.from_pretrained(M); tok.padding_side = "left"
if which != "base": tok.chat_template = open(which + "/chat_template.jinja").read()
m = AutoModelForCausalLM.from_pretrained(M, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16), dtype=torch.bfloat16, device_map={"": 0})
if which != "base":
    from peft import PeftModel; m = PeftModel.from_pretrained(m, which)
m.eval(); J = []
for l in open(T + "textllm/chat/sft/full/test.jsonl", encoding="utf-8"):
    r = json.loads(l); M_ = r["messages"]; J += [dict(case_id=r["case_id"], turn=i, last=i == len(M_) - 1, first=i == 2, ref=x["content"], prompt=tok.apply_chat_template(M_[:i], tokenize=False, add_generation_prompt=True, enable_thinking=False)) for i, x in enumerate(M_) if x["role"] == "assistant"]
P = f"{out}/{k}.json"; OLD = {(r["case_id"], r["turn"]): r for r in json.load(open(P))} if os.path.exists(P) else {}  # second run: only the question turns that were cut off
J = J[k::n]; J = [j for j in J if not OLD or (not j["last"] and not OLD[j["case_id"], j["turn"]]["stopped"])]; J = sorted(J, key=lambda j: (j["last"], len(j["prompt"]))); t = time.time(); R = []; end = tok.convert_tokens_to_ids("<|im_end|>")
for q in (False, True):
    L = [j for j in J if j["last"] == q]
    for b in range(0, len(L), 12):
        x = tok([j["prompt"] for j in L[b:b + 12]], return_tensors="pt", padding=True, add_special_tokens=False).to(0)
        with torch.inference_mode(): y = m.generate(**x, max_new_tokens=700 if q or OLD else 160, do_sample=False, eos_token_id=end, pad_token_id=tok.pad_token_id)
        for j, z in zip(L[b:b + 12], y[:, x["input_ids"].shape[1]:]): R.append({a: c for a, c in j.items() if a != "prompt"} | dict(text=tok.decode(z, skip_special_tokens=True).strip(), stopped=bool((z == end).any())))
        print(len(R), "of", len(J), round(time.time() - t), "s", flush=True)
R = list((OLD | {(r["case_id"], r["turn"]): r for r in R}).values()); json.dump(R, open(P + ".tmp", "w"), ensure_ascii=False); os.replace(P + ".tmp", P); print("finished", len(R))
