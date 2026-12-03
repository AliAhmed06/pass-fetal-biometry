import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "figures")
os.makedirs(OUT, exist_ok=True)
INK, MUTED, GRIDC = "#1f1f1f", "#666666", "#e6e6e6"
SER = ["#257de0", "#f47230", "#00b894", "#f2a600"]
C = pd.read_csv(os.path.join(HERE, "..", "results", "workload_curve.csv"))
names = [("E2E-ConvNeXt-T", "E2E ConvNeXt-T"), ("SonoNet-64 fine-tuned", "SonoNet-64 fine-tuned"),
         ("ResNet-50 (A3-style, 10 ep)", "ResNet-50"), ("SonoNet-64 zero-shot", "SonoNet-64 zero-shot")]
mlpass = {"E2E-ConvNeXt-T": (.615, .093), "ResNet-50 (A3-style, 10 ep)": (.348, .073),
          "SonoNet-64 fine-tuned": (.584, .096), "SonoNet-64 zero-shot": (.209, .091)}
rule = {"E2E-ConvNeXt-T": (.942, .314), "ResNet-50 (A3-style, 10 ep)": (.935, .295),
        "SonoNet-64 fine-tuned": (.788, .255), "SonoNet-64 zero-shot": (.203, .086)}
plt.rcParams.update({"font.size": 8, "axes.edgecolor": GRIDC, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.5), gridspec_kw=dict(wspace=0.32))
for c, (k, lab) in enumerate(names):
    d = C[C.scorer == k].sort_values("served")
    a1.plot(d.served, d.unsafe, color=SER[c], lw=2, label=lab, zorder=2)
    a1.scatter(*mlpass[k], s=42, color=SER[c], edgecolor="white", lw=1.5, zorder=4)
    a1.scatter(*rule[k], s=40, facecolor="white", edgecolor=SER[c], lw=1.8, zorder=4)
a1.axhline(0.10, color=MUTED, lw=1, ls="--", zorder=1)
a1.text(0.01, 0.106, "δ = 0.10", color=MUTED, fontsize=7)
a1.scatter([], [], s=42, color=MUTED, label="ML-PASS operating point")
a1.scatter([], [], s=40, facecolor="white", edgecolor=MUTED, lw=1.8, label="challenge-style rule")
a1.set_xlim(-0.02, 1.02); a1.set_ylim(-0.01, 0.34)
a1.set_xlabel("patients measured automatically"); a1.set_ylabel("patients with an unsafe measurement")
a1.set_title("a) Workload against safety, four scorers", loc="left", fontsize=8.5, color=INK)
a1.legend(fontsize=6.3, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.93))
M = {"Top-1 always": (.735, .241, "#666666", "--"), "Challenge-style rule": (.628, .314, "#191919", ":"),
     "ML-PASS": (.522, .093, "#6a4ce2", "-"), "ML-PASS-PAC": (.403, .053, "#008a17", "-"),
     "LTT": (.349, .043, "#ee7fac", "-")}
w = np.linspace(0.5, 10, 400)
for k, (cor, uns, col, ls) in M.items():
    a2.plot(w, cor - w * uns, color=col, ls=ls, lw=2, label=k)
a2.axhline(0, color=MUTED, lw=1)
a2.text(0.6, -0.07, "refer everyone", color=MUTED, fontsize=6.8, ha="left")
edges = [(0.5, 1.44, "Top-1"), (1.44, 2.98, "ML-PASS"), (2.98, 5.41, "ML-PASS-PAC"), (5.41, 8.12, "LTT"), (8.12, 10.0, "refer")]
for i, (lo, hi, lab) in enumerate(edges):
    if i % 2 == 1:
        a2.axvspan(lo, hi, color="#257de0", alpha=0.06, lw=0)
    a2.text((lo + hi) / 2, 0.74 if i % 2 == 0 else 0.66, lab, ha="center", fontsize=6.3, color=INK)
for x in [1.44, 2.98, 5.41, 8.12]:
    a2.axvline(x, color=GRIDC, lw=0.8, zorder=0)
a2.set_xlim(0.5, 10); a2.set_ylim(-0.8, 0.8)
a2.set_xlabel("harm of one unsafe measurement, w (referrals)"); a2.set_ylabel("net benefit per patient")
a2.set_title("b) Net benefit, E2E ConvNeXt-T", loc="left", fontsize=8.5, color=INK)
a2.legend(fontsize=6.3, frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.86))
for ax in (a1, a2):
    ax.grid(color=GRIDC, lw=0.6); ax.set_axisbelow(True)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(OUT, f"figure4_utility.{ext}"), dpi=300, bbox_inches="tight")
print("ok")
