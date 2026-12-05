import os
import sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

kb = load_kb()
ids = sorted(kb)
ix = {t: i for i, t in enumerate(ids)}
rows = load_single()
sp = doc_split(rows)
labels50 = sorted({r["label"] for r in rows})
mask50 = np.array([t in set(labels50) for t in ids])
gold = [r["label"] for r in rows]
trn = sp["train"]
trn_lab = np.array([ix[gold[i]] for i in trn])
trn_text = {norm_text(rows[i]["text"]) for i in trn}

ZD, ZS = np.load(ROOT + "/out/emb_zs_docs.npy"), np.load(ROOT + "/out/emb_zs_sent.npy")
FD, FS = np.load(ROOT + "/out/emb_ft_docs.npy"), np.load(ROOT + "/out/emb_ft_sent.npy")


def exemplar_scores(Q, Etr, k, tau):
    sims = Q @ Etr.T
    out = np.zeros((len(Q), len(ids)))
    top = np.argsort(-sims, axis=1)[:, :k]
    for r in range(len(Q)):
        for j in top[r]:
            out[r, trn_lab[j]] += np.exp((sims[r, j] - 1.0) / tau)
    return out, top


def ranked(S, n=20):
    return [[ids[j] for j in np.argsort(-s)[:n]] for s in S]


def evaluate(S, idx, restrict=False):
    if restrict:
        S = np.where(mask50, S, -1e9)
    g = [gold[i] for i in idx]
    r = recall_at(ranked(S), g, ks=(1, 3, 5, 8, 10))
    return r


def build(split, params, Qf, Df, Etr):
    idx = sp[split]
    Q = Qf[idx]
    Sd = Q @ Df.T
    Se, top = exemplar_scores(Q, Etr, params["k"], params["tau"])
    Se = Se / (Se.sum(1, keepdims=True) + 1e-9)
    return Sd + params["lam"] * Se, Sd, Se, top


report = {}
for name, (Qf, Df) in {"zero-shot": (ZS, ZD), "fine-tuned": (FS, FD)}.items():
    report[name] = {s: evaluate(Qf[sp[s]] @ Df.T, sp[s]) for s in ("val", "test")}

Etr = FS[trn]
best, best_score = None, -1
grid = [(k, tau, lam) for k in (5, 10, 20) for tau in (0.05, 0.1, 0.2) for lam in (0.0, 0.1, 0.2, 0.4, 0.8)]
for k, tau, lam in grid:
    p = {"k": k, "tau": tau, "lam": lam}
    S, _, _, _ = build("val", p, FS, FD, Etr)
    m = evaluate(S, sp["val"])
    sc = m["MRR"] + 0.5 * m["R@5"]
    if sc > best_score:
        best, best_score = p, sc
print("best fusion params", best, flush=True)
report["fusion_params"] = best
Sv, Sdv, Sev, topv = build("val", best, FS, FD, Etr)
St, Sdt, Set, topt = build("test", best, FS, FD, Etr)
report["fused"] = {"val": evaluate(Sv, sp["val"]), "test": evaluate(St, sp["test"])}
Sev_only = {s: build(s, {**best, "lam": 1e6}, FS, FD, Etr)[0] for s in ("val", "test")}
report["exemplar-only"] = {s: evaluate(Sev_only[s], sp[s]) for s in ("val", "test")}
seen = np.array([norm_text(rows[i]["text"]) in trn_text for i in sp["test"]])
g = [gold[i] for i in sp["test"]]
for nm, SS in (("zero-shot", ZS[sp["test"]] @ ZD.T), ("fine-tuned", FS[sp["test"]] @ FD.T), ("fused", St)):
    for lab, m in (("unseen_text", ~seen), ("seen_text", seen)):
        sub = np.where(m)[0]
        report.setdefault("by_overlap", {})[f"{nm}/{lab}"] = recall_at(ranked(SS[sub]), [g[i] for i in sub], ks=(1, 3, 5, 8, 10))
        report["by_overlap"][f"{nm}/{lab}"]["n"] = int(len(sub))
report["restricted50"] = {"zero-shot": evaluate(ZS[sp["test"]] @ ZD.T, sp["test"], True), "fine-tuned": evaluate(FS[sp["test"]] @ FD.T, sp["test"], True), "fused": evaluate(St, sp["test"], True)}

K = 8
cands = {}
for split, S, top in (("val", Sv, topv), ("test", St, topt)):
    idx = sp[split]
    for r, i in enumerate(idx):
        order = np.argsort(-S[r])[:K]
        cands[str(i)] = {
            "cands": [ids[j] for j in order],
            "scores": [float(S[r, j]) for j in order],
            "exemplars": [[int(trn[j]), rows[trn[j]]["label"]] for j in top[r][:3]],
            "split": split,
        }
json.dump(cands, open(ROOT + "/out/candidates.json", "w"))
json.dump(report, open(ROOT + "/out/retrieval_report.json", "w"), indent=1)
for k, v in report.items():
    print(k, json.dumps(v, default=float)[:600])
