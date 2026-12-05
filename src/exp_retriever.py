import os
import sys, json, time, numpy as np, torch, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score
from scipy.sparse import hstack
from sentence_transformers import SentenceTransformer, losses, InputExample
from torch.utils.data import DataLoader
from sentence_transformers.datasets import NoDuplicatesDataLoader

torch.manual_seed(13)
np.random.seed(13)
kb = load_kb()
ids = sorted(kb)
docs = [kb_doc(kb[i], 400) for i in ids]
rows = load_single()
sp = doc_split(rows)
folds = group_folds(rows)
labels = sorted({r["label"] for r in rows})
lab_ix = {l: i for i, l in enumerate(labels)}
y = np.array([lab_ix[r["label"]] for r in rows])
texts = [r["text"] for r in rows]
out = {}

def tfidf_lr(tr, te):
    w = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, lowercase=True)
    c = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)
    Xtr = hstack([w.fit_transform([texts[i] for i in tr]), c.fit_transform([texts[i] for i in tr])]).tocsr()
    Xte = hstack([w.transform([texts[i] for i in te]), c.transform([texts[i] for i in te])]).tocsr()
    clf = LogisticRegression(C=20, max_iter=2000)
    clf.fit(Xtr, y[tr])
    return clf.predict_proba(Xte), clf.classes_

def metrics(p, classes, te):
    pred = classes[p.argmax(1)]
    return {"acc": accuracy_score(y[te], pred), "macro_f1": f1_score(y[te], pred, average="macro"), "micro_f1": f1_score(y[te], pred, average="micro")}

t0 = time.time()
cv = {"tfidf_lr": []}
for f in range(5):
    te = folds[f]
    tr = [i for g in range(5) if g != f for i in folds[g]]
    p, c = tfidf_lr(tr, te)
    cv["tfidf_lr"].append(metrics(p, c, te))
out["cv_tfidf"] = cv["tfidf_lr"]
p, c = tfidf_lr(sp["train"], sp["test"])
out["tfidf_lr_test"] = metrics(p, c, sp["test"])
np.save(ROOT + "/out/tfidf_test_proba.npy", p)
pv, c = tfidf_lr(sp["train"], sp["val"])
np.save(ROOT + "/out/tfidf_val_proba.npy", pv)
print("tfidf", out["tfidf_lr_test"], round(time.time() - t0), flush=True)

base = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
base.max_seq_length = 128
Eb = base.encode(texts, batch_size=128, normalize_embeddings=True)
cv["minilm_lr"] = []
for f in range(5):
    te = folds[f]
    tr = [i for g in range(5) if g != f for i in folds[g]]
    clf = LogisticRegression(C=20, max_iter=3000).fit(Eb[tr], y[tr])
    cv["minilm_lr"].append(metrics(clf.predict_proba(Eb[te]), clf.classes_, te))
out["cv_minilm_lr"] = cv["minilm_lr"]
clf = LogisticRegression(C=20, max_iter=3000).fit(Eb[sp["train"]], y[sp["train"]])
out["minilm_lr_test"] = metrics(clf.predict_proba(Eb[sp["test"]]), clf.classes_, sp["test"])
print("minilm_lr", out["minilm_lr_test"], flush=True)

def finetune(train_idx, epochs=3, tag="ft"):
    m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    m.max_seq_length = 128
    ex = [InputExample(texts=[texts[i], docs[ids.index(rows[i]["label"])]]) for i in train_idx]
    dl = NoDuplicatesDataLoader(ex, batch_size=32)
    loss = losses.MultipleNegativesRankingLoss(m, scale=30.0)
    m.fit(train_objectives=[(dl, loss)], epochs=epochs, warmup_steps=30, optimizer_params={"lr": 5e-5}, show_progress_bar=False)
    return m

t0 = time.time()
ft = finetune(sp["train"])
ft.save(ROOT + "/out/retriever_ft")
print("finetune done", round(time.time() - t0), flush=True)

def score_sets(model, qp=""):
    D = model.encode(docs, batch_size=32, normalize_embeddings=True)
    Et = model.encode(texts, batch_size=128, normalize_embeddings=True)
    return D, Et

for name, model in (("zs", base), ("ft", ft)):
    D, Et = score_sets(model)
    np.save(ROOT + f"/out/emb_{name}_docs.npy", D)
    np.save(ROOT + f"/out/emb_{name}_sent.npy", Et)

json.dump(out, open(ROOT + "/out/baselines_a.json", "w"), indent=1, default=float)
print("saved", flush=True)
