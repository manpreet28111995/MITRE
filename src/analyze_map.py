import os
import sys, json, os, numpy as np, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from sklearn.metrics import f1_score

kb = load_kb()
ids = sorted(kb)
rows = load_single()
sp = doc_split(rows)
cands = json.load(open(ROOT + "/out/candidates.json"))
gold = {i: rows[i]["label"] for i in range(len(rows))}
doc = {i: rows[i]["doc_title"] for i in range(len(rows))}
trn_text = {norm_text(rows[i]["text"]) for i in sp["train"]}


def load(path):
    if not os.path.exists(path):
        return None
    return {r["i"]: r for r in map(json.loads, open(path))}


def softmax(x):
    x = np.asarray(x, float)
    e = np.exp(x - x.max())
    return e / e.sum()


def decide(rec, i, a, T, cand_file=None):
    order = rec["order"]
    cs = cands_use[str(i)]
    sc = {t: s for t, s in zip(cs["cands"], cs["scores"])}
    pr = softmax([sc[t] / T for t in order])
    lp = np.array(rec["logp"])
    f = a * lp + (1 - a) * np.log(pr + 1e-12)
    p = softmax(f)
    return order[int(f.argmax())], float(p.max())


def tune(valrecs):
    best = (-1, None)
    for a in np.linspace(0, 1, 11):
        for T in (0.02, 0.05, 0.1, 0.2):
            acc = np.mean([decide(r, i, a, T)[0] == gold[i] for i, r in valrecs.items()])
            if acc > best[0] + 1e-9:
                best = (acc, (float(a), T))
    return best


def ece(conf, correct, bins=10):
    conf, correct = np.array(conf), np.array(correct, float)
    e = 0.0
    for b in range(bins):
        m = (conf > b / bins) & (conf <= (b + 1) / bins)
        if m.sum():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)


def boot_ci(correct, groups, B=2000, seed=0):
    rng = np.random.RandomState(seed)
    g = sorted(set(groups))
    idx = {x: [k for k, y in enumerate(groups) if y == x] for x in g}
    c = np.array(correct, float)
    vals = []
    for _ in range(B):
        s = rng.choice(len(g), len(g))
        ii = np.concatenate([idx[g[j]] for j in s])
        vals.append(c[ii].mean())
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_p(c1, c2, groups, B=4000, seed=0):
    rng = np.random.RandomState(seed)
    g = sorted(set(groups))
    idx = {x: [k for k, y in enumerate(groups) if y == x] for x in g}
    d = np.array(c1, float) - np.array(c2, float)
    obs = d.mean()
    vals = []
    for _ in range(B):
        s = rng.choice(len(g), len(g))
        ii = np.concatenate([idx[g[j]] for j in s])
        vals.append(d[ii].mean())
    vals = np.array(vals)
    p = 2 * min((vals <= 0).mean(), (vals >= 0).mean())
    return float(obs), float(min(1.0, max(p, 1.0 / B)))


def summarize(pred, conf, ids_):
    y = [gold[i] for i in ids_]
    corr = [p == g for p, g in zip(pred, y)]
    lo, hi = boot_ci(corr, [doc[i] for i in ids_])
    labs = sorted(set(y) | set(pred))
    return {"acc": float(np.mean(corr)), "ci": [lo, hi], "macro_f1": float(f1_score(y, pred, labels=sorted(set(y)), average="macro", zero_division=0)),
            "ece": ece(conf, corr) if conf is not None else None, "n": len(y)}, corr


results, corrs = {}, {}
cands_use = cands
full_t = load(ROOT + "/out/llm_full_test.jsonl")
full_v = load(ROOT + "/out/llm_full_val.jsonl")
test_ids = sorted(full_t) if full_t else []
print("test subset", len(test_ids))

if full_t and full_v:
    acc_v, (a, T) = tune(full_v)
    print("tuned on val: acc", round(acc_v, 4), "a", a, "T", T)
    results["fusion_params"] = {"a": a, "T": T, "val_acc": float(acc_v), "n_val": len(full_v)}
else:
    a, T = 0.5, 0.1


def eval_llm(name, recs, use_fusion, a_=None, T_=None):
    if recs is None:
        return
    ii = [i for i in test_ids if i in recs]
    if len(ii) < len(test_ids):
        print("partial", name, len(ii))
    pred, conf = [], []
    for i in ii:
        r = recs[i]
        if use_fusion:
            p, c = decide(r, i, a_, T_)
        else:
            k = int(np.argmax(r["logp"]))
            p, c = r["order"][k], float(np.exp(max(r["logp"])))
        pred.append(p)
        conf.append(c)
    s, c = summarize(pred, conf, ii)
    results[name] = s
    corrs[name] = dict(zip(ii, c))


top1 = {i: cands[str(i)]["cands"][0] for i in test_ids}
conf_ret = {i: float(softmax(np.array(cands[str(i)]["scores"][:5]) / 0.1).max()) for i in test_ids}
s, c = summarize([top1[i] for i in test_ids], [conf_ret[i] for i in test_ids], test_ids)
results["Retriever only (fused top-1)"] = s
corrs["Retriever only (fused top-1)"] = dict(zip(test_ids, c))
rec = [i for i in test_ids if gold[i] in cands[str(i)]["cands"][:5]]
results["candidate_recall@5"] = float(len(rec) / max(1, len(test_ids)))

eval_llm("LLM-MITRE (retrieval + LLM rerank, fused)", full_t, True, a, T)
eval_llm("LLM rerank only (no score fusion)", full_t, False)
eval_llm("LLM argmax, full prompt (1.5B)", full_t, False)
eval_llm("LLM argmax, no exemplar shots in prompt", load(ROOT + "/out/llm_noshots_test.jsonl"), False)
eval_llm("LLM argmax, 0.5B model", load(ROOT + "/out/llm_full05_test.jsonl"), False)
for tag, vf, tf_ in (("LoRA, position-ordered training", "llm_lora_val.jsonl", "llm_lora_test.jsonl"), ("LoRA, shuffled training", "llm_lora2_val.jsonl", "llm_lora2_test.jsonl")):
    lv = load(ROOT + "/out/" + vf)
    lt = load(ROOT + "/out/" + tf_)
    if lv and lt and len(lv) >= 250 and len(lt) >= 590:
        acc_l, (a2, T2) = tune(lv)
        results["fusion_params " + tag] = {"a": a2, "T": T2, "val_acc": float(acc_l), "n_val": len(lv)}
        eval_llm(tag + ", fused", lt, True, a2, T2)
        eval_llm(tag + ", LLM argmax", lt, False)

dofile = load(ROOT + "/out/llm_docsonly_test.jsonl")
if dofile:
    cands_use = json.load(open(ROOT + "/out/candidates_zs.json"))
    ii = [i for i in test_ids if i in dofile]
    pr = [decide(dofile[i], i, a, T)[0] for i in ii]
    cf = [decide(dofile[i], i, a, T)[1] for i in ii]
    s, c = summarize(pr, cf, ii)
    results["Docs-only RAG (no exemplars, zero-shot retriever)"] = s
    corrs["Docs-only RAG (no exemplars, zero-shot retriever)"] = dict(zip(ii, c))
    pr = [dofile[i]["order"][int(np.argmax(dofile[i]["logp"]))] for i in ii]
    s, c = summarize(pr, None, ii)
    results["Docs-only RAG, LLM argmax"] = s
    cands_use = cands
    zsr = [cands_use_zs for cands_use_zs in []]

gen = load(ROOT + "/out/llm_gen_test.jsonl")
if gen:
    ii = [i for i in test_ids if i in gen]
    pred = [gen[i]["pred"] or "NONE" for i in ii]
    s, c = summarize(pred, None, ii)
    results["LLM zero-shot, no retrieval (ID generation)"] = s
    corrs["LLM zero-shot, no retrieval (ID generation)"] = dict(zip(ii, c))
    par = np.mean([(p.split(".")[0] == gold[i].split(".")[0]) for p, i in zip(pred, ii)])
    results["LLM zero-shot, no retrieval (ID generation)"]["parent_acc"] = float(par)
    results["LLM zero-shot, no retrieval (ID generation)"]["valid_id_rate"] = float(np.mean([p in kb for p in pred]))

labels = sorted({r["label"] for r in rows})
test_all = sp["test"]
pos = {i: k for k, i in enumerate(test_all)}
for nm, path in (("TF-IDF + logistic regression", "tfidf_test_proba.npy"), ("SecureBERT fine-tuned", "securebert_test_proba.npy")):
    pth = ROOT + "/out/" + path
    if os.path.exists(pth):
        P = np.load(pth)
        pred = [labels[int(P[pos[i]].argmax())] for i in test_ids]
        conf = [float(P[pos[i]].max()) for i in test_ids]
        s, c = summarize(pred, conf, test_ids)
        results[nm] = s
        corrs[nm] = dict(zip(test_ids, c))

main = "LLM-MITRE (retrieval + LLM rerank, fused)"
sig = {}
if main in corrs:
    for k in corrs:
        if k == main:
            continue
        ii = sorted(set(corrs[main]) & set(corrs[k]))
        d, p = paired_p([corrs[main][i] for i in ii], [corrs[k][i] for i in ii], [doc[i] for i in ii])
        sig[k] = {"diff": d, "p": p}
results["significance_vs_main"] = sig

seen = {i: norm_text(rows[i]["text"]) in trn_text for i in test_ids}
if main in corrs:
    for nm in (main, "Retriever only (fused top-1)", "TF-IDF + logistic regression"):
        if nm in corrs:
            for lab, flag in (("unseen_text", False), ("seen_text", True)):
                v = [corrs[nm][i] for i in test_ids if seen[i] == flag and i in corrs[nm]]
                results.setdefault("by_overlap", {})[f"{nm}/{lab}"] = {"acc": float(np.mean(v)), "n": len(v)}

json.dump(results, open(ROOT + "/out/results_map.json", "w"), indent=1)
for k, v in results.items():
    if isinstance(v, dict) and "acc" in v:
        print(f"{k:55s} acc={v['acc']:.3f} [{v['ci'][0]:.3f},{v['ci'][1]:.3f}] F1={v['macro_f1']:.3f} ECE={v['ece']}")
    else:
        print(k, v)
