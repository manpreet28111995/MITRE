import os
import json, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

kb = load_kb()
rows = load_single()
sp = doc_split(rows)
c = json.load(open(ROOT + "/out/candidates.json"))
test = [i for i in sp["test"] if str(i) in c]
bad = [i for i in test if c[str(i)]["cands"][0] != rows[i]["label"]]
pairs = [(rows[i]["label"], c[str(i)]["cands"][0]) for i in bad]
parent = lambda t: t.split(".")[0]
cats = collections.Counter()
for g, p in pairs:
    if parent(g) == parent(p):
        cats["same parent technique"] += 1
    elif set(kb[g]["tactics"]) & set(kb[p]["tactics"]):
        cats["shared tactic"] += 1
    else:
        cats["different tactic"] += 1
train_labels = {rows[j]["label"] for j in sp["train"]}
out = {
    "n_test": len(test),
    "n_wrong": len(bad),
    "gold_in_top5": sum(rows[i]["label"] in c[str(i)]["cands"][:5] for i in bad),
    "categories": dict(cats),
    "predicted_unseen_label": sum(p not in train_labels for g, p in pairs),
    "top_pairs": [[g, kb[g]["name"], p, kb[p]["name"], n] for (g, p), n in collections.Counter(pairs).most_common(8)],
}
json.dump(out, open(ROOT + "/out/errors.json", "w"), indent=1)
print(json.dumps(out)[:600])
