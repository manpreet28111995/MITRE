import os
import sys, json, time, random, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from scipy.sparse import hstack
from sentence_transformers import SentenceTransformer, losses, InputExample
from sentence_transformers.datasets import NoDuplicatesDataLoader

kb = load_kb()
ids = sorted(kb)
ix = {t: i for i, t in enumerate(ids)}
docs = [kb_doc(kb[i], 400) for i in ids]
rows = load_single()
sp = doc_split(rows)
texts = [r["text"] for r in rows]
gold = [r["label"] for r in rows]
PAR = {"k": 10, "tau": 0.1, "lam": 0.8}
torch.set_num_threads(2)


def finetune(train_idx, epochs=3, seed=13):
    torch.manual_seed(seed)
    random.seed(seed)
    m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    m.max_seq_length = 128
    ex = [InputExample(texts=[texts[i], docs[ix[gold[i]]]]) for i in train_idx]
    dl = NoDuplicatesDataLoader(ex, batch_size=32)
    m.fit(train_objectives=[(dl, losses.MultipleNegativesRankingLoss(m, scale=30.0))], epochs=epochs, warmup_steps=30, optimizer_params={"lr": 5e-5}, show_progress_bar=False)
    return m


def evaluate(model, train_idx, test_idx):
    D = model.encode(docs, batch_size=32, normalize_embeddings=True)
    Etr = model.encode([texts[i] for i in train_idx], batch_size=128, normalize_embeddings=True)
    Q = model.encode([texts[i] for i in test_idx], batch_size=128, normalize_embeddings=True)
    lab = np.array([ix[gold[i]] for i in train_idx])
    Sd = Q @ D.T
    sims = Q @ Etr.T
    Se = np.zeros_like(Sd)
    top = np.argsort(-sims, axis=1)[:, : PAR["k"]]
    for r in range(len(Q)):
        for j in top[r]:
            Se[r, lab[j]] += np.exp((sims[r, j] - 1.0) / PAR["tau"])
    Se = Se / (Se.sum(1, keepdims=True) + 1e-9)
    g = [gold[i] for i in test_idx]
    rk = lambda S: [[ids[j] for j in np.argsort(-s)[:10]] for s in S]
    return {"docs_only": recall_at(rk(Sd), g), "fused": recall_at(rk(Sd + PAR["lam"] * Se), g), "exemplar_only": recall_at(rk(Se + 1e-6 * Sd), g)}


def tfidf_acc(train_idx, test_idx):
    w = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    c = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)
    Xtr = hstack([w.fit_transform([texts[i] for i in train_idx]), c.fit_transform([texts[i] for i in train_idx])]).tocsr()
    Xte = hstack([w.transform([texts[i] for i in test_idx]), c.transform([texts[i] for i in test_idx])]).tocsr()
    clf = LogisticRegression(C=20, max_iter=2000).fit(Xtr, [gold[i] for i in train_idx])
    return float(np.mean(clf.predict(Xte) == np.array([gold[i] for i in test_idx])))


mode = sys.argv[1]
res = {}
if mode == "unseen":
    cnt = {}
    for i in sp["train"]:
        cnt[gold[i]] = cnt.get(gold[i], 0) + 1
    pool = sorted([t for t, c in cnt.items() if 40 <= c <= 400])
    held = sorted(random.Random(5).sample(pool, 10))
    tr = [i for i in sp["train"] if gold[i] not in held]
    te = [i for i in sp["test"] + sp["val"] if gold[i] in held]
    print("held-out", held, "n_test", len(te), "n_train", len(tr), flush=True)
    base = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    base.max_seq_length = 128
    res["held"] = held
    res["n_test"] = len(te)
    res["zero-shot"] = evaluate(base, tr, te)
    res["supervised_tfidf_acc"] = tfidf_acc(tr, te)
    ft = finetune(tr)
    res["fine-tuned"] = evaluate(ft, tr, te)
    res["per_class_n"] = {t: sum(gold[i] == t for i in te) for t in held}
elif mode == "lowres":
    docs_tr = sorted({rows[i]["doc_title"] for i in sp["train"]})
    random.Random(21).shuffle(docs_tr)
    base = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    base.max_seq_length = 128
    for frac in (0.1, 0.25, 0.5):
        keep = set(docs_tr[: max(2, int(round(frac * len(docs_tr))))])
        tr = [i for i in sp["train"] if rows[i]["doc_title"] in keep]
        r = {"n_train": len(tr), "n_docs": len(keep), "tfidf_acc": tfidf_acc(tr, sp["test"]), "zero-shot_enc": evaluate(base, tr, sp["test"])}
        ft = finetune(tr)
        r["fine-tuned"] = evaluate(ft, tr, sp["test"])
        res[str(frac)] = r
        print(frac, json.dumps(r)[:300], flush=True)
elif mode == "cv":
    folds = group_folds(rows)
    for f in range(5):
        te = folds[f]
        tr = [i for g in range(5) if g != f for i in folds[g]]
        ft = finetune(tr, epochs=2)
        res[str(f)] = {"fine-tuned": evaluate(ft, tr, te), "tfidf_acc": tfidf_acc(tr, te)}
        print("fold", f, json.dumps(res[str(f)])[:300], flush=True)
json.dump(res, open(ROOT + f"/out/extra_{mode}.json", "w"), indent=1)
print("saved", mode, flush=True)
