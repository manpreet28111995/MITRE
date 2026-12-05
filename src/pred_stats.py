import os
ROOT = os.environ.get("LLMMITRE_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import os
import json, numpy as np
R = json.load(open(ROOT + "/out/pred_ranks.json"))
S = json.load(open(ROOT + "/out/pred_semmarkov.json"))
out = {}
for ds in ("A", "B"):
    meta = R["meta" + ds]
    grp = np.array([m["seq"] for m in meta])
    seen = np.array([m["seen"] for m in meta])
    ranks = {k: np.array(v, float) for k, v in R[ds].items()}
    ranks["Semantic Markov"] = np.array(S[ds + "_ranks"], float)[:, None]
    acc1 = {k: (v <= 1).mean(1) for k, v in ranks.items()}
    mrr = {k: (1.0 / v).mean(1) for k, v in ranks.items()}
    ug = np.unique(grp)
    idx = {g: np.where(grp == g)[0] for g in ug}
    rng = np.random.RandomState(0)

    def boot(x, y=None, B=2000):
        v = []
        for _ in range(B):
            gs = rng.choice(ug, len(ug))
            ii = np.concatenate([idx[g] for g in gs])
            v.append(x[ii].mean() - (y[ii].mean() if y is not None else 0))
        return np.percentile(v, [2.5, 97.5]).tolist()
    d = {}
    for k in ranks:
        d[k] = {"acc1": float(acc1[k].mean()), "acc1_ci": boot(acc1[k]), "mrr": float(mrr[k].mean()), "mrr_ci": boot(mrr[k])}
    best = max(("Popularity", "Markov-1", "Tactic prior"), key=lambda k: mrr[k].mean())
    d["best_simple"] = best
    d["diff_semGRU_vs_best_mrr"] = {"diff": float(mrr["GRU (semantic)"].mean() - mrr[best].mean()), "ci": boot(mrr["GRU (semantic)"], mrr[best])}
    d["diff_markov_vs_pop_mrr"] = {"diff": float(mrr["Markov-1"].mean() - mrr["Popularity"].mean()), "ci": boot(mrr["Markov-1"], mrr["Popularity"])}
    d["unseen_target_frac"] = float(1 - seen.mean())
    d["acc1_seen"] = {k: float(acc1[k][seen == 1].mean()) for k in ranks}
    d["acc1_unseen"] = {k: float(acc1[k][seen == 0].mean()) if (seen == 0).any() else None for k in ranks}
    out[ds] = d
json.dump(out, open(ROOT + "/out/pred_stats.json", "w"), indent=1)
for ds in out:
    print(ds, out[ds]["best_simple"], out[ds]["diff_semGRU_vs_best_mrr"], out[ds]["diff_markov_vs_pop_mrr"], round(out[ds]["unseen_target_frac"], 3))
