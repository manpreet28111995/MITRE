import os
import sys
sys.argv = ["x"]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "predict_exp.py")).read().split("t0 = time.time()")[0]
exec(compile(src, "pred_head", "exec"))

En = E / np.linalg.norm(E, axis=1, keepdims=True)
SIM = En @ En.T


class SemMarkov:
    def __init__(self, tau=None, lam=None, alpha=None):
        self.tau, self.lam, self.alpha = tau, lam, alpha

    def fit(self, seqs):
        self.pop = Pop().fit(seqs).p
        C = np.zeros((V, V))
        for s in seqs:
            for a, b in zip(s[:-1], s[1:]):
                C[a, b] += 1
        self.C = C
        if self.tau is None:
            self.tau, self.lam, self.alpha = select(seqs)
        K = np.exp((SIM - 1.0) / self.tau)
        K /= K.sum(1, keepdims=True)
        self.Cs = K @ C
        self.P = self._build()
        return self

    def _build(self):
        Cs = self.Cs + self.alpha * self.C
        rs = Cs.sum(1, keepdims=True)
        T = np.where(rs > 0, Cs / np.maximum(rs, 1e-12), 0.0)
        w = (rs / (rs + self.lam))
        return w * T + (1 - w) * self.pop[None, :]

    def score(self, prefix):
        return np.log(self.P[prefix[-1]] + 1e-12)


GRID = [(t, l, a) for t in (0.05, 0.1, 0.2) for l in (1.0, 5.0) for a in (0.0, 2.0)]


def select(seqs):
    rng = np.random.RandomState(0)
    idx = rng.permutation(len(seqs))
    cut = max(1, int(0.8 * len(seqs)))
    tr = [seqs[i] for i in idx[:cut]]
    va = [seqs[i] for i in idx[cut:]]
    best, bp = -1e9, GRID[0]
    for p in GRID:
        m = SemMarkov(*p).fit(tr)
        ll = 0.0
        n = 0
        for s in va:
            for t in range(1, len(s)):
                ll += m.score(s[:t])[s[t]]
                n += 1
        if n and ll / n > best:
            best, bp = ll / n, p
    return bp


import time
t0 = time.time()
mk = {"Semantic Markov": lambda: SemMarkov()}
res = {}
out = {}
rng = np.random.RandomState(13)
foldsA = [[i] for i in range(len(seqA))]
perm = rng.permutation(len(seqB))
foldsB = [list(perm[k::5]) for k in range(5)]
for ds, seqs, folds in (("A", seqA, foldsA), ("B", seqB, foldsB)):
    r, meta = run(seqs, folds, mk, seeds=(0,))
    out[ds] = summarize(r["Semantic Markov"])
    out[ds + "_ranks"] = [int(x[0]) for x in r["Semantic Markov"]]
    print(ds, {a: round(b, 3) for a, b in out[ds].items()}, round(time.time() - t0), flush=True)
json.dump(out, open(ROOT + "/out/pred_semmarkov.json", "w"), default=int)
