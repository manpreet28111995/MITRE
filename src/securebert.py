import os
import sys, json, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import f1_score

torch.set_num_threads(2)
torch.manual_seed(13)
rows = load_single()
sp = doc_split(rows)
labels = sorted({r["label"] for r in rows})
li = {l: i for i, l in enumerate(labels)}
tok = AutoTokenizer.from_pretrained("ehsanaghaei/SecureBERT")
model = AutoModelForSequenceClassification.from_pretrained("ehsanaghaei/SecureBERT", num_labels=len(labels))
tr, va, te = sp["train"], sp["val"], sp["test"]


def batches(idx, bs, shuffle):
    idx = list(idx)
    if shuffle:
        np.random.RandomState(len(idx) + int(time.time()) % 7).shuffle(idx)
    for b in range(0, len(idx), bs):
        s = idx[b : b + bs]
        enc = tok([rows[i]["text"] for i in s], padding=True, truncation=True, max_length=64, return_tensors="pt")
        yield s, enc, torch.tensor([li[rows[i]["label"]] for i in s])


def predict(idx):
    model.eval()
    out = []
    with torch.no_grad():
        for s, enc, y in batches(idx, 64, False):
            out.append(torch.softmax(model(**enc).logits, -1).numpy())
    return np.concatenate(out)


EP = 5
opt = torch.optim.AdamW(model.parameters(), lr=4e-5, weight_decay=0.01)
total = EP * ((len(tr) + 31) // 32)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 40) * max(0.0, 1 - s / total))
best, best_state = -1, None
for ep in range(EP):
    model.train()
    t0 = time.time()
    for s, enc, y in batches(tr, 32, True):
        loss = torch.nn.functional.cross_entropy(model(**enc).logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    pv = predict(va)
    acc = float(np.mean(pv.argmax(1) == np.array([li[rows[i]["label"]] for i in va])))
    print("epoch", ep + 1, "val acc", round(acc, 4), round(time.time() - t0), "s", flush=True)
    if acc > best:
        best = acc
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
model.load_state_dict(best_state)
pt = predict(te)
y = np.array([li[rows[i]["label"]] for i in te])
res = {"acc": float(np.mean(pt.argmax(1) == y)), "macro_f1": float(f1_score(y, pt.argmax(1), average="macro")), "best_val_acc": best}
np.save(ROOT + "/out/securebert_test_proba.npy", pt)
json.dump(res, open(ROOT + "/out/securebert.json", "w"))
print("saved", res, flush=True)
