import os
import json, os
ROOT = os.environ.get("LLMMITRE_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
O = ROOT + "/out/"
T = ROOT + "/paper/"


def f3(x):
    return "%.3f" % x


def load(n):
    p = O + n
    return json.load(open(p)) if os.path.exists(p) else None


def table(name, caption, label, header, rows, spec, note=None):
    s = ["\\begin{table}[t]", "\\caption{%s}\\label{%s}" % (caption, label), "\\centering", "\\small", "\\setlength{\\tabcolsep}{4pt}",
         "\\begin{tabular}{%s}" % spec, "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    for r in rows:
        s.append(" & ".join(r) + " \\\\")
    s += ["\\bottomrule", "\\end{tabular}"]
    if note:
        s.append("\\\\[2pt]\\parbox{0.96\\linewidth}{\\footnotesize %s}" % note)
    s.append("\\end{table}")
    open(T + name, "w").write("\n".join(s) + "\n")


zs = load("zs_retrieval.json")
names = {"all-MiniLM-L6-v2": "all-MiniLM-L6-v2", "bge-small-en-v1.5": "bge-small-en-v1.5", "gte-small": "gte-small", "e5-small-v2": "e5-small-v2"}
rows = []
for k, lab in names.items():
    t, t50 = zs[k]["test"], zs[k]["test_50"]
    rows.append([lab, f3(t["R@1"]), f3(t["R@5"]), f3(t["R@10"]), f3(t["MRR"]), f3(t50["R@1"]), f3(t50["R@5"])])
table("tab_zs.tex", "Zero-shot retrieval of the gold technique for 1120 test sentences. Technique descriptions are cut at 700 characters and inputs at 256 tokens, unlike Table~\\ref{tab:ret}. The first four metric columns rank all 625 techniques; the last two restrict the ranking to the 50 techniques that occur in the benchmark.", "tab:zs",
      ["Encoder", "R@1", "R@5", "R@10", "MRR", "R@1 (50)", "R@5 (50)"], rows, "lccccccc"[:7])

rr = load("retrieval_report.json")
rows = []
for lab, k in [("Zero-shot encoder", "zero-shot"), ("Fine-tuned encoder", "fine-tuned"), ("Exemplar memory only", "exemplar-only"), ("Fused (retriever of LLM-MITRE)", "fused")]:
    t = rr[k]["test"]
    rows.append([lab, f3(t["R@1"]), f3(t["R@3"]), f3(t["R@5"]), f3(t["R@10"]), f3(t["MRR"])])
table("tab_ret.tex", "Retrieval stages on the 1120 test sentences, ranking all 625 techniques, with descriptions cut at 400 characters and inputs at 128 tokens. R@$k$ is the fraction of sentences whose gold technique is within the top $k$ candidates.", "tab:ret",
      ["Retriever", "R@1", "R@3", "R@5", "R@10", "MRR"], rows, "lccccc")

pr = load("pred_results.json")
sm = load("pred_semmarkov.json")
rows = []
for ds, nm in (("A", "Attack Flow"), ("B", "TRAM sequences")):
    for k, v in pr[ds].items():
        rows.append([nm if k == "Popularity" else "", k, f3(v["Acc@1"]), f3(v["Acc@3"]), f3(v["Acc@5"]), f3(v["Acc@10"]), f3(v["MRR"])])
    v = sm[ds]
    rows.append(["", "Semantic Markov", f3(v["Acc@1"]), f3(v["Acc@3"]), f3(v["Acc@5"]), f3(v["Acc@10"]), f3(v["MRR"])])
table("tab_pred.tex", "Next-technique prediction over all 625 techniques. Attack Flow uses leave-one-flow-out evaluation (525 targets, 31 flows); TRAM sequences use five-fold cross-validation over reports (3733 targets). Neural models are averaged over three seeds.", "tab:pred",
      ["Data", "Model", "Acc@1", "Acc@3", "Acc@5", "Acc@10", "MRR"], rows, "llccccc")

ex = load("extra_unseen.json")
rows = []
for lab, blk, key in [("Zero-shot encoder, documents only", "zero-shot", "docs_only"), ("Fine-tuned encoder, documents only", "fine-tuned", "docs_only"), ("Fine-tuned encoder, exemplar memory only", "fine-tuned", "exemplar_only"), ("Fine-tuned encoder, fused", "fine-tuned", "fused")]:
    t = ex[blk][key]
    rows.append([lab, f3(t["R@1"]), f3(t["R@3"]), f3(t["R@5"]), f3(t["R@10"]), f3(t["MRR"])])
rows.append(["TF-IDF classifier (50 seen labels)", f3(ex["supervised_tfidf_acc"]), "--", "--", "--", "--"])
table("tab_open.tex", "Retrieval of ten techniques removed from all training data. Evaluation uses 353 validation and test sentences and ranks all 625 techniques.", "tab:open", ["Method", "R@1", "R@3", "R@5", "R@10", "MRR"], rows, "lccccc")

lo = load("extra_lowres.json")
b = load("baselines_a.json")
rows = []
for fr, nm in (("0.1", "10\\%"), ("0.25", "25\\%"), ("0.5", "50\\%")):
    v = lo[fr]
    rows.append([nm + " (%d rep.)" % v["n_docs"], str(v["n_train"]), f3(v["tfidf_acc"]), f3(v["zero-shot_enc"]["fused"]["R@1"]), f3(v["fine-tuned"]["fused"]["R@1"]), f3(v["fine-tuned"]["fused"]["MRR"])])
rows.append(["100\\% (104 rep.)", "3454", f3(b["tfidf_lr_test"]["acc"]), "--", f3(rr["fused"]["test"]["R@1"]), f3(rr["fused"]["test"]["MRR"])])
table("tab_low.tex", "Effect of the amount of labelled training data on the 1120 test sentences. The TF-IDF column is the accuracy of the supervised classifier. The retrieval columns give the first-rank rate over all 625 techniques, with the encoder zero-shot or fine-tuned and an exemplar memory built from the same reports; MRR is for the fine-tuned retriever.", "tab:low", ["Training data", "Sentences", "TF-IDF", "Zero-shot", "Fine-tuned", "MRR"], rows, "lccccc")

rm = load("results_map.json")


def cell(k):
    v = rm.get(k)
    if v is None:
        return None
    ci = "%s--%s" % (f3(v["ci"][0]), f3(v["ci"][1]))
    return [f3(v["acc"]), ci, f3(v["macro_f1"]), ("--" if v.get("ece") is None else f3(v["ece"]))]


def pv(k):
    if k == "Retriever only (fused top-1)":
        return "--"
    sg = rm["significance_vs_main"].get(k) or rm["significance_vs_main"].get(k.replace("LLM-MITRE (retrieval + LLM rerank, fused)", "Retriever only (fused top-1)"))
    if sg is None:
        return "--"
    d = sg["diff"]
    ds = "0.000" if abs(d) < 0.0005 else ("%+.3f" % d).replace("-", "$-$")
    return ds + (" ($p<0.001$)" if sg["p"] < 0.001 else " ($p=%.3f$)" % sg["p"])


groups = [
    ("Supervised, closed set of 50 labels", [("TF-IDF, logistic regression", "TF-IDF + logistic regression"), ("SecureBERT, fine-tuned", "SecureBERT fine-tuned")]),
    ("Language model without retrieval", [("Identifier generation", "LLM zero-shot, no retrieval (ID generation)")]),
    ("Retrieval-augmented, language model decides", [("Documents-only shortlist, no exemplars", "Docs-only RAG, LLM argmax"), ("No exemplars in prompt", "LLM argmax, no exemplar shots in prompt"), ("1.5B, zero-shot", "LLM argmax, full prompt (1.5B)"), ("0.5B, zero-shot", "LLM argmax, 0.5B model"), ("1.5B, LoRA, ordered lists", "LoRA, position-ordered training, LLM argmax"), ("1.5B, LoRA, shuffled lists", "LoRA, shuffled training, LLM argmax")]),
    ("Retrieval only and full pipeline", [("Retriever (encoder and exemplars)", "Retriever only (fused top-1)"), ("LLM-MITRE, zero-shot reranker, fused", "LLM-MITRE (retrieval + LLM rerank, fused)"), ("LLM-MITRE, LoRA reranker, fused", "LoRA, shuffled training, fused")]),
]
rows = []
for g, items in groups:
    rows.append(["\\multicolumn{6}{l}{\\textit{%s}} \\\\" % g])
for g, items in groups:
    pass
body = []
for g, items in groups:
    body.append("\\multicolumn{5}{l}{\\textit{%s}}" % g)
    for lab, k in items:
        c = cell(k)
        if c is None:
            continue
        body.append(" & ".join([lab, c[0] + " (" + c[1] + ")", c[2], c[3], pv(k)]))
tp = ["\\begin{table}[t]", "\\caption{Technique mapping accuracy on 600 test sentences. The sentences were sampled from the 30 held-out reports and all 625 techniques are ranked, except in the supervised rows, which choose among their 50 training labels. Intervals are 95\\% report-clustered bootstrap intervals; the last column is the paired difference to the retriever with its bootstrap $p$-value. ECE is the expected calibration error. Identifier generation yields a valid ATT\\&CK identifier for 19.8\\% of the sentences and an exactly correct one for none.}\\label{tab:map}", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{lcccc}", "\\toprule", "Method & Acc. (95\\% CI) & Macro-F1 & ECE & Retriever $-$ method \\\\", "\\midrule"]
for b in body:
    tp.append(b + (" \\\\" if "&" in b else " \\\\"))
tp += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
open(T + "tab_map.tex", "w").write("\n".join(tp) + "\n")

bs = load("bias.json")
rows = []
for lab, k in [("1.5B zero-shot", "1.5B zero-shot"), ("1.5B zero-shot, reversed", "1.5B reversed order"), ("1.5B, no exemplars", "1.5B no exemplars"), ("0.5B zero-shot", "0.5B zero-shot"), ("1.5B LoRA, ordered lists", "1.5B LoRA"), ("1.5B LoRA, shuffled lists", "1.5B LoRA shuffled"), ("1.5B LoRA shuffled, reversed", "1.5B LoRA shuffled, reversed order")]:
    v = bs.get(k)
    if v is None:
        continue
    rows.append([lab, f3(v["acc"]), f3(v["picks_first"]), f3(v["gold_first"]), f3(v["acc_when_gold_not_first"]), str(v["n_gold_not_first"])])
table("tab_bias.tex", "Sensitivity of the language-model reranker to the position of the options (600 test sentences). Columns give the accuracy, the share of sentences for which the first option is chosen, the share for which the first option is correct, and the accuracy on sentences whose correct technique is in the shortlist but not first, with their number.", "tab:bias", ["Reranker", "Acc.", "Chooses first", "First correct", "Acc. if not first", "n"], rows, "lccccc")
print("ok")
