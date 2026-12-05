import os
import sys, json, os, re, time, argparse, random
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from transformers import AutoTokenizer, AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--mode", choices=["gen", "rerank"], required=True)
ap.add_argument("--split", default="test")
ap.add_argument("--n", type=int, default=600)
ap.add_argument("--K", type=int, default=5)
ap.add_argument("--shots", type=int, default=3)
ap.add_argument("--cands", default=ROOT + "/out/candidates.json")
ap.add_argument("--reverse", action="store_true")
ap.add_argument("--adapter", default="")
ap.add_argument("--out", required=True)
a = ap.parse_args()
torch.set_num_threads(2)

kb = load_kb()
rows = load_single()
sp = doc_split(rows)
cands = json.load(open(a.cands))
idx = [i for i in sp[a.split]]
rnd = random.Random(7)
if a.n and a.n < len(idx):
    idx = sorted(rnd.sample(idx, a.n))

tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16)
if a.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, a.adapter)
model.eval()
letters = "ABCDEFGH"
letter_ids = [tok.encode(l, add_special_tokens=False)[0] for l in letters]

SYS = "You are a cyber threat intelligence analyst. You map sentences taken from threat reports to MITRE ATT&CK Enterprise techniques."


def prompt_rerank(i):
    c = cands[str(i)]
    order = c["cands"][: a.K]
    if a.reverse:
        order = order[::-1]
    lines = [f'{letters[j]}. {t} {kb[t]["name"]}: {kb[t]["short"]}' for j, t in enumerate(order)]
    u = f'Sentence from a threat report:\n"{rows[i]["text"]}"\n\n'
    if a.shots > 0:
        ex = c["exemplars"][: a.shots]
        u += "Labelled sentences from other reports that resemble it:\n"
        for j, lab in ex:
            u += f'- "{rows[j]["text"][:200]}" -> {lab} {kb[lab]["name"]}\n'
        u += "\n"
    u += "Candidate techniques:\n" + "\n".join(lines)
    u += "\n\nWhich candidate technique does the sentence describe? Answer with one letter."
    return u, order


def prompt_gen(i):
    u = (f'Sentence from a threat report:\n"{rows[i]["text"]}"\n\n'
         "Give the MITRE ATT&CK Enterprise technique ID (for example T1059.001) that this sentence describes. Answer with the ID only.")
    return u, None


done = set()
if os.path.exists(a.out):
    for l in open(a.out):
        done.add(json.loads(l)["i"])
fo = open(a.out, "a")
t0 = time.time()
n_done = 0
for i in idx:
    if i in done:
        continue
    u, order = (prompt_rerank if a.mode == "rerank" else prompt_gen)(i)
    msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": u}]
    enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    with torch.no_grad():
        if a.mode == "rerank":
            lg = model(**enc).logits[0, -1].float()
            sel = lg[letter_ids[: len(order)]]
            lp = torch.log_softmax(sel, 0).tolist()
            rec = {"i": i, "order": order, "logp": lp}
        else:
            g = model.generate(**enc, max_new_tokens=12, do_sample=False)
            txt = tok.decode(g[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            m = re.search(r"T\d{4}(?:\.\d{3})?", txt)
            rec = {"i": i, "raw": txt, "pred": m.group(0) if m else None}
    fo.write(json.dumps(rec) + "\n")
    fo.flush()
    n_done += 1
    if n_done % 25 == 0:
        print(n_done, len(idx), round((time.time() - t0) / n_done, 2), "s/item", flush=True)
print("finished", a.out, round(time.time() - t0), "s", flush=True)
