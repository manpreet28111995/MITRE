import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.environ.get("LLMMITRE_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from figstyle import *
from matplotlib.patches import Rectangle, FancyArrowPatch
setup(10)
fig, ax = plt.subplots(figsize=(5.16, 4.6))
fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.99)
ax.set_xlim(0, 100); ax.set_ylim(0, 89); ax.axis("off")
EC = INK
def group(y, h, label):
    ax.add_patch(Rectangle((0.5, y), 99, h, fc="none", ec=GREY, lw=0.8, ls=(0, (4, 2.5))))
    ax.text(2, y + h - 1.3, label, fontsize=10, fontstyle="italic", va="top", ha="left")
def box(x, y, w, h, text, fill="white", fs=9.2):
    ax.add_patch(Rectangle((x, y), w, h, fc=fill, ec=EC, lw=0.9, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.15, zorder=3)
def line(pts, head=True):
    xs, ys = zip(*pts)
    ax.plot(xs[:-1] if head else xs, ys[:-1] if head else ys, color=EC, lw=0.9, zorder=1, solid_joinstyle="miter") if len(pts) > 2 else None
    p, q = pts[-2], pts[-1]
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, lw=0.9, color=EC, shrinkA=0, shrinkB=0, zorder=1))
G = "#e6e6e6"
group(61.5, 27, "Retrieval")
box(2.5, 66, 14, 15, "Report\nsentence $q$")
box(21, 66, 15, 15, "Fine-tuned\nbi-encoder", G)
box(41, 74, 19, 11, "ATT&CK\ntechnique\ndocuments", "white", 8.8)
box(41, 62.8, 19, 9.5, "Labelled\nexemplar memory", "white", 8.8)
box(65, 66, 14, 15, "Score\nfusion", G)
box(83, 66, 14.5, 15, "Top-5\nshortlist")
line([(16.5, 73.5), (21, 73.5)])
line([(36, 76), (38.5, 76), (38.5, 79.5), (41, 79.5)])
line([(36, 71), (38.5, 71), (38.5, 67.5), (41, 67.5)])
line([(60, 79.5), (62.5, 79.5), (62.5, 76), (65, 76)])
line([(60, 67.5), (62.5, 67.5), (62.5, 71), (65, 71)])
line([(79, 73.5), (83, 73.5)])

group(32.5, 25.5, "Reranking")
box(2.5, 36, 21, 15, "Prompt: sentence,\n3 exemplars,\nlettered options", "white", 8.8)
box(29, 36, 20, 15, "Language model\n(Qwen2.5-1.5B)\noption logits", "white", 8.8)
box(55, 36, 18, 15, "Score\ncombination\n($\\alpha$, $T$)", G, 8.8)
box(78, 36, 19, 15, "Technique,\ntactic,\nconfidence", "white", 8.8)
line([(90.25, 66), (90.25, 59.8), (19, 59.8), (19, 51)])
line([(23.5, 43.5), (29, 43.5)]); line([(49, 43.5), (55, 43.5)]); line([(73, 43.5), (78, 43.5)])

group(2, 26, "Prediction")
box(2.5, 5.5, 22, 14, "Techniques\nrecognised in the\nreport $c_{1:\\ell}$", "white", 8.8)
box(33, 5.5, 25, 14, "GRU head over\nfrozen technique\nembeddings", G, 8.8)
box(67, 5.5, 30, 14, "Ranked list of\nlikely next techniques", "white", 8.8)
line([(87.5, 36), (87.5, 31), (19, 31), (19, 19.5)])
line([(24.5, 12.5), (33, 12.5)]); line([(58, 12.5), (67, 12.5)])
ax.text(98.5, 26.7, "grey boxes: fitted on training data", fontsize=8.5, ha="right", va="top", color=GREY, fontstyle="italic")
fig.savefig(ROOT + "/paper/fig_architecture.pdf")
fig.savefig(ROOT + "/figs/fig_architecture.png", dpi=200)
