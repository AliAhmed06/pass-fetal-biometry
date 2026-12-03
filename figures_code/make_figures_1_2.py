import os
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(OUT, exist_ok=True)
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e7e7e7"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "DejaVu Sans"})
DELTA = 0.10


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def grouped_thirds(ax, a, b, la, lb, title, ymax):
    x = np.arange(3); w = 0.36
    for off, vals, col in [(-w / 2 - 0.01, a, BLUE), (w / 2 + 0.01, b, ORANGE)]:
        ax.bar(x + off, vals, w, color=col, zorder=3)
    ax.axhline(DELTA, color=INK, ls=(0, (4, 3)), lw=1, zorder=4)
    ax.set_xticks(x, ["low", "mid", "high"]); ax.set_ylim(0, ymax)
    ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0); ax.set_axisbelow(True)
    ax.set_title(title, fontsize=8, color=INK, loc="left")


tert = pd.read_csv(os.path.join(RES, "real_tertiles.csv"))
e2e = pd.read_csv(os.path.join(RES, "e2e_summary.csv"), header=[0, 1], index_col=[0, 1, 2, 3])
fig = plt.figure(figsize=(7.2, 4.4))
sub = fig.subfigures(2, 1, hspace=0.06)
sub[0].suptitle("a  Frame budget, ACOUSLIC-AI, frozen scorer", x=0.01, ha="left", fontsize=8.5, weight="bold")
sub[1].suptitle("b  Measurement guarantee, four scorers (lenient, δ = 0.10)", x=0.01, ha="left", fontsize=8.5, weight="bold")
axA = sub[0].subplots(1, 4, sharey=True); axB = sub[1].subplots(1, 4, sharey=True)
for ax, (var, k) in zip(axA, [("lenient", 0), ("lenient", 2), ("strict", 0), ("strict", 2)]):
    g = tert[(tert.dataset == "ACOUSLIC-AI") & (tert.variant == var) & (tert.k == k)].set_index("method")
    cols = ["viol_low", "viol_mid", "viol_high"]
    grouped_thirds(ax, g.loc["PASS", cols].values, g.loc["PASS-G3", cols].values, "PASS", "PASS-G3", f"{var}, k = {k}", 0.30)
axA[0].set_ylabel("patients above the\nframe budget")
axA[0].text(-0.45, DELTA + 0.008, "δ = 0.10", ha="left", va="bottom", fontsize=6.8, color=INK)
names = [("E2E-ConvNeXt-T", "E2E ConvNeXt-T"), ("Frozen ConvNeXt-T + head", "Frozen ConvNeXt-T"),
         ("ResNet-50 (A3-style, 10 ep)", "ResNet-50, 10 ep"), ("ResNet-50 (A3-style)", "ResNet-50, 3 ep")]
for ax, (key, lab) in zip(axB, names):
    cols = [("mean", f"unsafe_10_{t}") for t in ("low", "mid", "high")]
    a_ = e2e.loc[(key, "lenient", 0, "ML-PASS"), cols].values.astype(float)
    b_ = e2e.loc[(key, "lenient", 0, "ML-PASS-G3"), cols].values.astype(float)
    grouped_thirds(ax, a_, b_, "ML-PASS", "ML-PASS-G3", lab, 0.30)
axB[0].set_ylabel("patients given an unsafe\ncircumference")
for sf in sub: sf.subplots_adjust(top=0.78, bottom=0.17, left=0.11, right=0.99, wspace=0.12)
sub[1].supxlabel("patient third (label-free)", fontsize=7.5, y=0.02)
from matplotlib.patches import Patch
sub[1].legend(handles=[Patch(color=BLUE, label="single threshold (PASS / ML-PASS)"),
                    Patch(color=ORANGE, label="three label-free groups (PASS-G3 / ML-PASS-G3)")],
           loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.16), fontsize=7.5)
save(fig, "figure2_risk_concentration")

fig, ax = plt.subplots(figsize=(7.2, 2.7)); ax.set_xlim(0, 100); ax.set_ylim(0, 38); ax.axis("off")


def box(x, y, w, h, title, body, edge=INK2, fill="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fill, ec=edge, lw=0.9))
    ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=7.6, weight="bold")
    ax.text(x + w / 2, y + h - 6.4, body, ha="center", va="top", fontsize=6.3, color=INK, linespacing=1.35)


def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, lw=0.9, color=INK2))


box(1, 18, 21, 18, "Calibration scans", "n labelled scans,\nframes within a scan\nmay be dependent")
box(26, 18, 23, 18, "Safe threshold τ_k", "smallest t at which the\nscan's loss is within budget,\nat t and every stricter t")
box(53, 18, 21, 18, "Order statistic", "t̂ = τ_(r)\nr = ⌈(1−δ)(n+1)⌉\nP(unsafe) ≤ δ  (Theorem 1)")
box(78, 18, 21, 18, "New patient's scan", "accept frames with\nscore ≥ t̂, no labels\nneeded at deployment")
for x0, x1 in [(22.6, 25.4), (49.6, 52.4), (74.6, 77.4)]:
    arrow(x0, 27, x1, 27)
ax.text(37.5, 15.5, "the guarantee depends on a scan only through τ (Lemma 1)", ha="center", fontsize=6.6, color=INK2, style="italic")
box(12, 0.5, 25, 12, "PASS-G", "one t̂ per label-free group,\nevery group ≤ δ", edge=ORANGE)
box(42, 0.5, 25, 12, "ML-PASS", "loss = unsafe measurement,\nP(unsafe measurement) ≤ δ", edge=BLUE)
box(72, 0.5, 27, 12, "PASS-PAC  /  W-PASS", "valid for this calibration set,\nreweighted under covariate shift", edge=INK2)
ax.text(1, 6.5, "same\nreduction", fontsize=6.6, color=INK2, va="center")
save(fig, "figure1_overview")
print("saved:", sorted(os.listdir(OUT)))
