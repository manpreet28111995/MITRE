import os
import sys, json, time, pickle, collections, numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from sentence_transformers import SentenceTransformer

torch.set_num_threads(2)
kb = load_kb()
ids = sorted(kb)
ix = {t: i for i, t in enumerate(ids)}
V = len(ids)
tactics = sorted({t for v in kb.values() for t in v["tactics"]})
tix = {t: i for i, t in enumerate(tactics)}
prim = np.array([tix[kb[t]["tactics"][0]] for t in ids])

import os
cache = ROOT + "/out/kbemb_zs.npy"
if os.path.exists(cache):
    E = np.load(cache)
else:
    m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    m.max_seq_length = 128
    E = m.encode([kb_doc(kb[t], 400) for t in ids], batch_size=32, normalize_embeddings=True)
    np.save(cache, E)
E = E.astype(np.float32)

flows = json.load(open(ROOT + "/data/flows.json"))
seqA = [[ix[t] for t in f["seq_valid"]] for f in flows if len(f["seq_valid"]) >= 2]
nameA = [f["name"] for f in flows if len(f["seq_valid"]) >= 2]
multi = json.load(open(TRAM_MULTI))
bydoc = collections.OrderedDict()
for r in multi:
    for l in r["labels"]:
        if l in ix:
            bydoc.setdefault(r["doc_title"], []).append(ix[l])
seqB = []
for d, s in bydoc.items():
    c = [s[0]] if s else []
    for t in s[1:]:
        if t != c[-1]:
            c.append(t)
    if len(c) >= 3:
        seqB.append(c)
print("A flows", len(seqA), "targets", sum(len(s) - 1 for s in seqA), "| B docs", len(seqB), "targets", sum(len(s) - 1 for s in seqB), flush=True)


WIN = 12


def examples(seqs):
    return [(s[max(0, t - WIN):t], s[t]) for s in seqs for t in range(1, len(s))]


class Pop:
    def fit(self, seqs):
        c = np.ones(V) * 0.5
        for s in seqs:
            for t in s:
                c[t] += 1
        self.p = c / c.sum()
        return self

    def score(self, prefix):
        return np.log(self.p)


class Markov:
    def __init__(self, alpha=0.5, lam=0.7):
        self.alpha, self.lam = alpha, lam

    def fit(self, seqs):
        self.pop = Pop().fit(seqs).p
        self.c = collections.defaultdict(lambda: np.zeros(V))
        for s in seqs:
            for a, b in zip(s[:-1], s[1:]):
                self.c[a][b] += 1
        return self

    def score(self, prefix):
        c = self.c.get(prefix[-1]) if prefix[-1] in self.c else None
        if c is None or c.sum() == 0:
            return np.log(self.pop)
        p = self.lam * c / c.sum() + (1 - self.lam) * self.pop
        return np.log(p)


class TacticPrior:
    def fit(self, seqs):
        self.pop = Pop().fit(seqs).p
        T = len(tactics)
        tt = np.ones((T, T)) * 0.5
        for s in seqs:
            for a, b in zip(s[:-1], s[1:]):
                tt[prim[a], prim[b]] += 1
        self.tt = tt / tt.sum(1, keepdims=True)
        tc = np.zeros(T)
        for k in range(V):
            tc[prim[k]] += self.pop[k]
        self.within = self.pop / tc[prim]
        return self

    def score(self, prefix):
        return np.log(self.tt[prim[prefix[-1]]][prim] * self.within)


class SemGRU:
    def __init__(self, hidden=128, epochs=60, seed=0, lr=3e-3, drop=0.3, wd=1e-3, semantic=True):
        self.h, self.ep, self.seed, self.lr, self.drop, self.wd, self.sem = hidden, epochs, seed, lr, drop, wd, semantic

    def fit(self, seqs):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        ex = examples(seqs)
        self.Et = torch.tensor(E)
        d = E.shape[1]
        if self.sem:
            self.inp = nn.Linear(d, self.h)
            self.outp = nn.Linear(self.h, d)
            self.bias = nn.Parameter(torch.zeros(V))
            self.res = nn.Parameter(torch.zeros(V, d))
            self.scale = nn.Parameter(torch.tensor(10.0))
            mods = [self.inp, self.outp]
            params = list(self.inp.parameters()) + list(self.outp.parameters()) + [self.bias, self.res, self.scale]
        else:
            self.emb = nn.Embedding(V, self.h)
            self.outp = nn.Linear(self.h, V)
            mods = [self.emb, self.outp]
            params = list(self.emb.parameters()) + list(self.outp.parameters())
        self.gru = nn.GRU(self.h, self.h, batch_first=True)
        self.dp = nn.Dropout(self.drop)
        params += list(self.gru.parameters())
        opt = torch.optim.AdamW(params, lr=self.lr, weight_decay=self.wd)
        maxlen = max(len(p) for p, _ in ex)
        X = torch.zeros(len(ex), maxlen, dtype=torch.long)
        L = torch.tensor([len(p) for p, _ in ex])
        for k, (p, _) in enumerate(ex):
            X[k, : len(p)] = torch.tensor(p)
        Y = torch.tensor([y for _, y in ex])
        for e in range(self.ep):
            perm = torch.randperm(len(ex))
            for b in range(0, len(ex), 64):
                sel = perm[b : b + 64]
                loss = nn.functional.cross_entropy(self.logits(X[sel], L[sel], True), Y[sel])
                opt.zero_grad()
                loss.backward()
                opt.step()
        return self

    def logits(self, X, L, train):
        if self.sem:
            z = self.inp(self.Et[X])
        else:
            z = self.emb(X)
        z = self.dp(z) if train else z
        o, _ = self.gru(z)
        h = o[torch.arange(len(X)), L - 1]
        if self.sem:
            q = nn.functional.normalize(self.outp(self.dp(h) if train else h), dim=-1)
            D = nn.functional.normalize(self.Et + self.res, dim=-1)
            return self.scale * q @ D.T + self.bias
        return self.outp(self.dp(h) if train else h)

    def score(self, prefix):
        with torch.no_grad():
            prefix = prefix[-WIN:]
            X = torch.tensor([prefix])
            return torch.log_softmax(self.logits(X, torch.tensor([len(prefix)]), False)[0], 0).numpy()


class Mix:
    def __init__(self, a, b, w):
        self.a, self.b, self.w = a, b, w

    def score(self, prefix):
        return self.w * self.a.score(prefix) + (1 - self.w) * self.b.score(prefix)


def rank_of(sc, target, prefix):
    return int((sc > sc[target]).sum()) + 1


def run(seqs, folds, makers, seeds=(0, 1, 2), ckpt=None):
    res = {k: [] for k in makers}
    meta = []
    start = 0
    if ckpt and os.path.exists(ckpt):
        st = pickle.load(open(ckpt, 'rb'))
        res, meta, start = st['res'], st['meta'], st['done']
        print('resume at fold', start + 1, flush=True)
    for f, test in enumerate(folds):
        if f < start:
            continue
        trn = [s for i, s in enumerate(seqs) if i not in set(test)]
        seen = {t for s in trn for t in s}
        models = {}
        for name, mk in makers.items():
            if name.startswith("GRU") or name.startswith("Mix"):
                continue
            models[name] = mk().fit(trn)
        gru = {name: [mk(seed=s).fit(trn) for s in seeds] for name, mk in makers.items() if name.startswith("GRU")}
        for i in test:
            s = seqs[i]
            for t in range(1, len(s)):
                pre, tgt = s[:t], s[t]
                meta.append({"fold": f, "seq": i, "pos": t, "seen": int(tgt in seen)})
                for name in makers:
                    if name in models:
                        res[name].append([rank_of(models[name].score(pre), tgt, pre)])
                    elif name in gru:
                        res[name].append([rank_of(m.score(pre), tgt, pre) for m in gru[name]])
        for name, mk in makers.items():
            if name.startswith("Mix"):
                for k, (pre_ok) in enumerate([]):
                    pass
        print("fold", f + 1, "/", len(folds), flush=True)
        if ckpt:
            pickle.dump({'res': res, 'meta': meta, 'done': f + 1}, open(ckpt, 'wb'))
    return res, meta


def summarize(r):
    r = np.array(r, dtype=float)
    out = {}
    for k in (1, 3, 5, 10):
        out[f"Acc@{k}"] = float((r <= k).mean())
    out["MRR"] = float((1.0 / r).mean())
    out["MedianRank"] = float(np.median(r))
    return out


makers = {
    "Popularity": Pop,
    "Markov-1": lambda: Markov(),
    "Tactic prior": TacticPrior,
    "GRU (index emb.)": lambda seed=0: SemGRU(semantic=False, seed=seed, epochs=60),
    "GRU (semantic)": lambda seed=0: SemGRU(semantic=True, seed=seed),
}

t0 = time.time()
foldsA = [[i] for i in range(len(seqA))]
resA, metaA = run(seqA, foldsA, makers, ckpt=ROOT + '/out/ckpt_A.pkl')
print("A done", round(time.time() - t0), flush=True)
rng = np.random.RandomState(13)
perm = rng.permutation(len(seqB))
foldsB = [list(perm[k::5]) for k in range(5)]
resB, metaB = run(seqB, foldsB, makers, seeds=(0, 1, 2), ckpt=ROOT + '/out/ckpt_B.pkl')
print("B done", round(time.time() - t0), flush=True)
out = {"A": {k: summarize(v) for k, v in resA.items()}, "B": {k: summarize(v) for k, v in resB.items()}}
out["A_n_targets"] = len(metaA)
out["B_n_targets"] = len(metaB)
out["A_unseen_frac"] = 1 - float(np.mean([m["seen"] for m in metaA]))
out["B_unseen_frac"] = 1 - float(np.mean([m["seen"] for m in metaB]))
json.dump(out, open(ROOT + "/out/pred_results.json", "w"), indent=1)
json.dump({"A": {k: v for k, v in resA.items()}, "metaA": metaA, "B": {k: v for k, v in resB.items()}, "metaB": metaB}, open(ROOT + "/out/pred_ranks.json", "w"), default=int)
for ds in ("A", "B"):
    for k, v in out[ds].items():
        print(ds, f"{k:20s}", {a: round(b, 3) for a, b in v.items()})
