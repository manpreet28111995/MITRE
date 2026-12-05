import os
import sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import *
import numpy as np
from matplotlib.lines import Line2D
ROOT = os.environ.get("LLMMITRE_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = ROOT + "/paper/"
J = lambda n: json.load(open(f"{ROOT}/out/{n}.json"))
W = 5.16

def save(fig, name):
    fig.savefig(OUT + name + ".pdf")
    fig.savefig(f"{ROOT}/figs/{name}.png", dpi=200)
    plt.close(fig)

setup(11)
R = J("retrieval_report")
ks = [1, 3, 5, 8, 10]
ser = [("Zero-shot encoder, documents only", R["zero-shot"]["test"], GREY, "o", (0, (4, 2.5))),
       ("Fine-tuned encoder, documents only", R["fine-tuned"]["test"], NAVY, "s", "-"),
       ("Exemplar memory only", R["exemplar-only"]["test"], RED, "^", (0, (5, 1.5, 1.2, 1.5))),
       ("Fused (documents + exemplars)", R["fused"]["test"], INK, "D", "-")]
fig, ax = plt.subplots(figsize=(W, 3.5))
for n, d, c, m, ls in ser:
    ax.plot(ks, [100 * d[f"R@{k}"] for k in ks], color=c, marker=m, ls=ls, lw=1.3, ms=5, label=n, mfc="white" if n.startswith("Zero") else c)
ax.set_xlabel("Shortlist size $k$"); ax.set_ylabel("Recall@$k$ (%)")
ax.set_xticks(ks); ax.set_ylim(20, 100); ax.set_xlim(0.6, 10.4)
ax.legend(loc="lower right", handlelength=2.6)
fig.tight_layout(pad=0.4)
save(fig, "fig_recall")

lo = J("extra_lowres"); b = J("baselines_a")
fr = ["0.1", "0.25", "0.5"]; x = [10, 25, 50, 100]
tf = [lo[f]["tfidf_acc"] for f in fr] + [b["tfidf_lr_test"]["acc"]]
zs = [lo[f]["zero-shot_enc"]["fused"]["R@1"] for f in fr]
ft = [lo[f]["fine-tuned"]["fused"]["R@1"] for f in fr] + [R["fused"]["test"]["R@1"]]
fig, ax = plt.subplots(figsize=(W, 3.5))
ax.plot(x, ft, "s-", color=NAVY, lw=1.4, ms=5.5, label="Fine-tuned encoder + exemplars")
ax.plot(x[:3], zs, "o--", color=RED, lw=1.3, ms=5.5, mfc="white", label="Zero-shot encoder + exemplars")
ax.plot(x, tf, "^:", color=GREY, lw=1.4, ms=6, label="TF-IDF + logistic regression")
for xi, yi in zip(x, ft): ax.annotate(f"{yi:.3f}", (xi, yi), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=9.5, color=NAVY)
for xi, yi in zip(x, tf): ax.annotate(f"{yi:.3f}", (xi, yi), textcoords="offset points", xytext=(4, -14), ha="center", fontsize=9.5, color="#444")
ax.set_xticks(x); ax.set_xlim(4, 108); ax.set_ylim(0.5, 0.96)
ax.set_xlabel("Share of training reports (%)"); ax.set_ylabel("Top-1 accuracy on test")
ax.legend(loc="lower right", handlelength=2.6)
fig.tight_layout(pad=0.4)
save(fig, "fig_lowres")

B = J("bias"); M = J("results_map")
groups = ["Zero-shot\nQwen2.5-1.5B", "Qwen2.5-1.5B with adapter\ntrained on shuffled lists"]
orig = [B["1.5B zero-shot"]["acc"], B["1.5B LoRA shuffled"]["acc"]]
rev = [B["1.5B reversed order"]["acc"], B["1.5B LoRA shuffled, reversed order"]["acc"]]
fig, ax = plt.subplots(figsize=(W, 3.5))
xs = np.arange(2); bw = 0.3
b1 = ax.bar(xs - bw / 2 - 0.01, orig, bw, color=NAVY, ec=INK, lw=0.6, label="Retriever order", zorder=3)
b2 = ax.bar(xs + bw / 2 + 0.01, rev, bw, color="white", ec=INK, lw=0.8, hatch="////", label="Reversed order", zorder=3)
for bars in (b1, b2):
    for r in bars: ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.015, f"{r.get_height():.3f}", ha="center", fontsize=10.5, bbox=dict(fc="white", ec="none", pad=0.6))
ref = M["Retriever only (fused top-1)"]["acc"]
ax.axhline(ref, color=RED, lw=1.1, ls=(0, (5, 2)), zorder=2)
ax.text(-0.62, ref + 0.015, f"retriever alone, {ref:.3f}", ha="left", fontsize=10, color=RED)
ax.set_xticks(xs); ax.set_xticklabels(groups); ax.set_ylim(0, 1.12); ax.set_xlim(-0.65, 1.6)
ax.set_yticks(np.arange(0, 1.01, 0.2)); ax.tick_params(axis="x", top=False)
ax.set_ylabel("Top-1 accuracy (600 sentences)")
ax.legend(loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.0), columnspacing=1.0, handlelength=1.4)
fig.tight_layout(pad=0.4)
save(fig, "fig_order")

U = J("extra_unseen")["fine-tuned"]
cats = ["TF-IDF\nclassifier", "Exemplar\nmemory only", "Documents\n+ exemplars", "Documents\nonly"]
r1 = [J("extra_unseen")["supervised_tfidf_acc"], U["exemplar_only"]["R@1"], U["fused"]["R@1"], U["docs_only"]["R@1"]]
r5 = [U["exemplar_only"]["R@5"], U["fused"]["R@5"], U["docs_only"]["R@5"]]
fig, ax = plt.subplots(figsize=(W, 3.5))
xs = np.arange(4); bw = 0.34
b1 = ax.bar(xs - bw / 2 - 0.01, r1, bw, color=NAVY, ec=INK, lw=0.6, label="Recall@1", zorder=3)
b5 = ax.bar([1, 2, 3 ] + np.array([bw / 2 + 0.01] * 3), r5, bw, color="white", ec=INK, lw=0.8, hatch="////", label="Recall@5", zorder=3)
for r in list(b1) + list(b5): ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.015, f"{r.get_height():.3f}", ha="center", fontsize=10)
ax.set_xticks(xs); ax.set_xticklabels(cats); ax.set_ylim(0, 0.9); ax.tick_params(axis="x", top=False)
ax.set_ylabel("Recall on 353 held-out sentences")
ax.legend(loc="upper left", handlelength=1.4)
fig.tight_layout(pad=0.4)
save(fig, "fig_heldout")

S = J("pred_stats")
models = ["Popularity", "Markov-1", "Tactic prior", "GRU (index emb.)", "GRU (semantic)", "Semantic Markov"]
fig, axs = plt.subplots(1, 2, figsize=(W + 0.9, 3.3), sharey=True)
for ax, key, title in zip(axs, "AB", ["(a) Attack Flow (525 targets)", "(b) TRAM sequences (3733 targets)"]):
    ys = np.arange(len(models))[::-1]
    for y, m in zip(ys, models):
        v = S[key][m]; lo_, hi_ = v["mrr_ci"]
        learned = m.startswith("GRU")
        col = RED if learned else NAVY
        ax.plot([lo_, hi_], [y, y], color=col, lw=1.4, solid_capstyle="butt")
        ax.plot([lo_, lo_], [y - 0.14, y + 0.14], color=col, lw=1.2); ax.plot([hi_, hi_], [y - 0.14, y + 0.14], color=col, lw=1.2)
        ax.plot(v["mrr"], y, "s" if learned else "o", color=col, ms=5.5, mfc="white" if learned else col, mew=1.2)
        ax.text(hi_ + 0.01 * (0.42 if key == "B" else 0.26) / 0.26 * 0.6, y, f"{v['mrr']:.3f}", va="center", fontsize=9.5)
    ax.set_yticks(ys); ax.set_yticklabels(models)
    ax.set_xlabel("Mean reciprocal rank"); ax.set_title(title, fontsize=10.5, pad=6, loc="left")
    ax.set_xlim(0, 0.42 if key == "B" else 0.27); ax.tick_params(axis="y", right=False)
fig.legend(handles=[Line2D([0], [0], color=NAVY, marker="o", lw=1.4, label="counting models"), Line2D([0], [0], color=RED, marker="s", mfc="white", mew=1.2, lw=1.4, label="neural models (GRU)")], loc="lower center", ncol=2, fontsize=10)
fig.tight_layout(pad=0.4, rect=(0, 0.07, 1, 1))
save(fig, "fig_pred")
print("done")
