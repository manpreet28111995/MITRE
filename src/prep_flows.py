import os
import json, glob, os, collections, sys

CORPUS = sys.argv[1]
OUT = sys.argv[2]
KB = sys.argv[3]

kb = json.load(open(KB))["objects"]
valid = set()
for o in kb:
    if o["type"] == "attack-pattern" and not o.get("revoked") and not o.get("x_mitre_deprecated"):
        for r in o["external_references"]:
            if r["source_name"] == "mitre-attack":
                valid.add(r["external_id"])


def props(o):
    return {p[0]: p[1] for p in o.get("properties", []) if isinstance(p, list) and len(p) == 2}


def parse(path):
    d = json.load(open(path))
    objs = d["objects"]
    by = {o["instance"]: o for o in objs}
    owner = {}
    for o in objs:
        for a in (o.get("anchors") or {}).values():
            owner[a] = o["instance"]
    latch_owner = {}
    for o in objs:
        if o["id"].endswith("_anchor"):
            for l in o.get("latches", []):
                latch_owner[l] = owner.get(o["instance"])
    nodes = {o["instance"]: o for o in objs if o["id"] in ("action", "condition", "AND_operator", "OR_operator")}
    edges = collections.defaultdict(set)
    for o in objs:
        if o["id"] == "dynamic_line":
            s = latch_owner.get(o["source"])
            t = latch_owner.get(o["target"])
            if s in nodes and t in nodes:
                edges[s].add(t)
    return nodes, edges


def action_dag(nodes, edges):
    acts = [n for n, o in nodes.items() if o["id"] == "action" and props(o).get("technique_id")]
    out = {a: set() for a in acts}
    for a in acts:
        stack = list(edges.get(a, []))
        seen = set()
        while stack:
            x = stack.pop()
            if x in seen:
                continue
            seen.add(x)
            if x in out:
                out[a].add(x)
            else:
                stack.extend(edges.get(x, []))
    return acts, out


def topo(acts, out):
    indeg = {a: 0 for a in acts}
    for a in acts:
        for b in out[a]:
            indeg[b] += 1
    order, ready = [], sorted([a for a in acts if indeg[a] == 0])
    while ready:
        x = ready.pop(0)
        order.append(x)
        for b in sorted(out[x]):
            indeg[b] -= 1
            if indeg[b] == 0:
                ready.append(b)
    return order if len(order) == len(acts) else None


flows = []
for p in sorted(glob.glob(os.path.join(CORPUS, "*.afb"))):
    nodes, edges = parse(p)
    acts, out = action_dag(nodes, edges)
    order = topo(acts, out)
    if order is None:
        continue
    seq = [props(nodes[a])["technique_id"] for a in order]
    pairs = [(props(nodes[a])["technique_id"], props(nodes[b])["technique_id"]) for a in acts for b in out[a]]
    flows.append({"name": os.path.basename(p)[:-4], "n_actions": len(acts), "seq": seq, "edges": pairs})

keep = []
for f in flows:
    f["seq_valid"] = [t for t in f["seq"] if t in valid]
    f["n_unmapped"] = len(f["seq"]) - len(f["seq_valid"])
    keep.append(f)
json.dump(keep, open(OUT, "w"), indent=1)
tot = sum(len(f["seq"]) for f in keep)
print("flows", len(keep), "actions", tot, "valid", sum(len(f["seq_valid"]) for f in keep))
print("flows with >=3 valid actions", sum(len(f["seq_valid"]) >= 3 for f in keep))
print("unique techniques", len({t for f in keep for t in f["seq_valid"]}))
print("edges", sum(len(f["edges"]) for f in keep))
