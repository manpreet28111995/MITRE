import os
import sys, json, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
rows = load_single()
gold = {i: rows[i]["label"] for i in range(len(rows))}
O = ROOT + "/out/"
files = {"1.5B zero-shot": "llm_full_test.jsonl", "0.5B zero-shot": "llm_full05_test.jsonl", "1.5B no exemplars": "llm_noshots_test.jsonl", "1.5B LoRA": "llm_lora_test.jsonl", "1.5B LoRA shuffled": "llm_lora2_test.jsonl", "1.5B LoRA shuffled, reversed order": "llm_lora2_rev_test.jsonl", "1.5B reversed order": "llm_rev_test.jsonl"}
out = {}
for k, f in files.items():
    if not os.path.exists(O + f):
        continue
    recs = [json.loads(l) for l in open(O + f)]
    n = len(recs)
    first = np.mean([int(np.argmax(r["logp"])) == 0 for r in recs])
    gold_first = np.mean([r["order"][0] == gold[r["i"]] for r in recs])
    in_c = [r for r in recs if gold[r["i"]] in r["order"]]
    acc = np.mean([r["order"][int(np.argmax(r["logp"]))] == gold[r["i"]] for r in recs])
    nf = [r for r in recs if r["order"][0] != gold[r["i"]] and gold[r["i"]] in r["order"]]
    acc_nf = np.mean([r["order"][int(np.argmax(r["logp"]))] == gold[r["i"]] for r in nf]) if nf else None
    out[k] = {"n": n, "acc": float(acc), "picks_first": float(first), "gold_first": float(gold_first), "acc_when_gold_not_first": None if acc_nf is None else float(acc_nf), "n_gold_not_first": len(nf)}
    print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in out[k].items()})
json.dump(out, open(O + "bias.json", "w"), indent=1)
