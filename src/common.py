import os
import json, re, random, collections
import numpy as np

ROOT = os.environ.get("LLMMITRE_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
KB_PATH = ROOT + "/data/enterprise-attack-14.1.json"
TRAM_SINGLE = os.environ.get("TRAM_DIR", ROOT + "/data/tram2-data") + "/single_label.json"
TRAM_MULTI = os.environ.get("TRAM_DIR", ROOT + "/data/tram2-data") + "/multi_label.json"


def clean_text(t):
    t = re.sub(r"\(Citation:[^)]*\)", "", t)
    t = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", t)
    t = re.sub(r"</?code>", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def first_sentence(t, limit=220):
    m = re.search(r"(.+?[.!?])(\s|$)", t)
    s = m.group(1) if m else t
    return s[:limit]


def load_kb():
    objs = json.load(open(KB_PATH))["objects"]
    out = {}
    for o in objs:
        if o["type"] != "attack-pattern" or o.get("revoked") or o.get("x_mitre_deprecated"):
            continue
        tid = None
        for r in o["external_references"]:
            if r["source_name"] == "mitre-attack":
                tid = r["external_id"]
        if tid is None:
            continue
        tactics = [p["phase_name"] for p in o.get("kill_chain_phases", [])]
        desc = clean_text(o.get("description", ""))
        out[tid] = {
            "id": tid,
            "name": o["name"],
            "tactics": tactics,
            "desc": desc,
            "short": first_sentence(desc),
            "parent": tid.split(".")[0],
            "is_sub": "." in tid,
        }
    return out


def kb_doc(t, max_chars=700):
    tac = ", ".join(t["tactics"])
    return f'{t["name"]} ({t["id"]}; {tac}). {t["desc"][:max_chars]}'


def norm_text(s):
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


def load_single():
    return json.load(open(TRAM_SINGLE))


def doc_split(rows, seed=13, frac=(0.7, 0.1, 0.2)):
    docs = sorted({r["doc_title"] for r in rows})
    rnd = random.Random(seed)
    rnd.shuffle(docs)
    n = len(docs)
    ntr = int(round(frac[0] * n))
    nva = int(round(frac[1] * n))
    sets = {"train": set(docs[:ntr]), "val": set(docs[ntr:ntr + nva]), "test": set(docs[ntr + nva:])}
    return {k: [i for i, r in enumerate(rows) if r["doc_title"] in v] for k, v in sets.items()}


def group_folds(rows, k=5, seed=13):
    docs = sorted({r["doc_title"] for r in rows})
    rnd = random.Random(seed)
    rnd.shuffle(docs)
    fold_of = {d: i % k for i, d in enumerate(docs)}
    return [[i for i, r in enumerate(rows) if fold_of[r["doc_title"]] == f] for f in range(k)]


def recall_at(rank_lists, gold, ks=(1, 3, 5, 10)):
    res = {}
    for k in ks:
        res[f"R@{k}"] = float(np.mean([g in r[:k] for r, g in zip(rank_lists, gold)]))
    rr = []
    for r, g in zip(rank_lists, gold):
        rr.append(1.0 / (r.index(g) + 1) if g in r else 0.0)
    res["MRR"] = float(np.mean(rr))
    return res
