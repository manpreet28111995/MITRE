import os
import sys, json, numpy as np, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from sentence_transformers import SentenceTransformer

kb = load_kb()
ids = sorted(kb)
docs = [kb_doc(kb[i]) for i in ids]
rows = load_single()
sp = doc_split(rows)
print({k: len(v) for k, v in sp.items()}, "docs", {k: len({rows[i]['doc_title'] for i in v}) for k, v in sp.items()})
trn = {norm_text(rows[i]["text"]) for i in sp["train"]}
for k in ("val", "test"):
    seen = sum(norm_text(rows[i]["text"]) in trn for i in sp[k])
    print(k, "texts seen verbatim in train:", seen, f"({seen/len(sp[k]):.1%})")
lab50 = sorted({r["label"] for r in rows})
res = {}
models = {
    "all-MiniLM-L6-v2": ("sentence-transformers/all-MiniLM-L6-v2", "", ""),
    "bge-small-en-v1.5": ("BAAI/bge-small-en-v1.5", "Represent this sentence for searching relevant passages: ", ""),
    "gte-small": ("thenlper/gte-small", "", ""),
    "e5-small-v2": ("intfloat/e5-small-v2", "query: ", "passage: "),
}
for name, (hf, qp, dp) in models.items():
    t0 = time.time()
    m = SentenceTransformer(hf, device="cpu")
    m.max_seq_length = 256
    D = m.encode([dp + d for d in docs], batch_size=32, normalize_embeddings=True)
    res[name] = {}
    for split in ("val", "test"):
        idx = sp[split]
        Q = m.encode([qp + rows[i]["text"] for i in idx], batch_size=64, normalize_embeddings=True)
        S = Q @ D.T
        gold = [rows[i]["label"] for i in idx]
        ranks = [[ids[j] for j in np.argsort(-s)[:20]] for s in S]
        res[name][split] = recall_at(ranks, gold)
        mask = np.array([ids[j] in set(lab50) for j in range(len(ids))])
        S2 = np.where(mask, S, -9)
        ranks2 = [[ids[j] for j in np.argsort(-s)[:20]] for s in S2]
        res[name][split + "_50"] = recall_at(ranks2, gold)
    print(name, round(time.time() - t0), {k: {a: round(b, 3) for a, b in v.items()} for k, v in res[name].items()}, flush=True)
json.dump(res, open(ROOT + "/out/zs_retrieval.json", "w"), indent=1)
