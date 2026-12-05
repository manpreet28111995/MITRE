import os
import sys, json, random, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

MODEL = sys.argv[1]
OUT = sys.argv[2]
N_TRAIN = int(sys.argv[3])
K, SHOTS = 5, 3
import os
SHUF = os.environ.get('SHUFFLE', '0') == '1'
torch.set_num_threads(2)
torch.manual_seed(13)
rnd = random.Random(13)

kb = load_kb()
ids = sorted(kb)
ix = {t: i for i, t in enumerate(ids)}
rows = load_single()
sp = doc_split(rows)
trn = sp["train"]
ZD, ZS = np.load(ROOT + "/out/emb_zs_docs.npy"), np.load(ROOT + "/out/emb_zs_sent.npy")
doc_of = [rows[i]["doc_title"] for i in range(len(rows))]
Etr = ZS[trn]
letters = "ABCDEFGH"
SYS = "You are a cyber threat intelligence analyst. You map sentences taken from threat reports to MITRE ATT&CK Enterprise techniques."

pick = rnd.sample(trn, min(N_TRAIN, len(trn)))
examples = []
for i in pick:
    q = ZS[i]
    sd = q @ ZD.T
    ss = Etr @ q
    order = np.argsort(-ss)
    nb = [trn[j] for j in order if doc_of[trn[j]] != doc_of[i]][:SHOTS]
    se = np.zeros(len(ids))
    for j in nb:
        se[ix[rows[j]["label"]]] += 1.0 / SHOTS
    sc = sd + 0.2 * se
    top = [ids[j] for j in np.argsort(-sc)[: K]]
    gold = rows[i]["label"]
    if gold not in top:
        top[rnd.randrange(K)] = gold
        top = list(dict.fromkeys(top))
        while len(top) < K:
            top.append(ids[int(np.argsort(-sc)[len(top)])])
    cand = top[:K]
    if SHUF:
        rnd.shuffle(cand)
    examples.append((i, cand, nb, cand.index(gold)))


def build(i, order, nb):
    u = f'Sentence from a threat report:\n"{rows[i]["text"]}"\n\n'
    u += "Labelled sentences from other reports that resemble it:\n"
    for j in nb:
        lab = rows[j]["label"]
        u += f'- "{rows[j]["text"][:200]}" -> {lab} {kb[lab]["name"]}\n'
    u += "\nCandidate techniques:\n" + "\n".join(f'{letters[k]}. {t} {kb[t]["name"]}: {kb[t]["short"]}' for k, t in enumerate(order))
    u += "\n\nWhich candidate technique does the sentence describe? Answer with one letter."
    return u


tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16)
cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM")
model = get_peft_model(model, cfg)
model.print_trainable_parameters()
for n, p in model.named_parameters():
    if p.requires_grad:
        p.data = p.data.float()
letter_ids = torch.tensor([tok.encode(l, add_special_tokens=False)[0] for l in letters[:K]])
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4, weight_decay=0.0)
steps = len(examples)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * max(0.05, 1 - s / steps))
model.train()
t0 = time.time()
acc = []
accum = 4
for s, (i, order, nb, g) in enumerate(examples):
    msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": build(i, order, nb)}]
    enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        lg = model(**enc).logits[0, -1].float()
    sel = lg[letter_ids]
    loss = torch.nn.functional.cross_entropy(sel[None], torch.tensor([g])) / accum
    loss.backward()
    acc.append(int(sel.argmax().item() == g))
    if (s + 1) % accum == 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad()
    sched.step()
    if (s + 1) % 50 == 0:
        print(s + 1, steps, "train-acc(last50)", round(float(np.mean(acc[-50:])), 3), round((time.time() - t0) / (s + 1), 2), "s/ex", flush=True)
model.save_pretrained(OUT)
print("saved", OUT, flush=True)
