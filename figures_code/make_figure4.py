import os
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(HERE, "..", "figures"), exist_ok=True)
INK, MUTED, GRIDC = "#1f1f1f", "#6b6b6b", "#e6e6e6"
SER = ["#257de0", "#f47230", "#00b894", "#f2a600"]
C = pd.read_csv(os.path.join(HERE, "..", "results", "workload_curve.csv"))
names = [("E2E-ConvNeXt-T", "E2E ConvNeXt-T"), ("SonoNet-64 fine-tuned", "SonoNet-64 fine-tuned"),
         ("ResNet-50 (A3-style, 10 ep)", "ResNet-50"), ("SonoNet-64 zero-shot", "SonoNet-64 zero-shot")]
mlpass = {"E2E-ConvNeXt-T": (.615, .093), "ResNet-50 (A3-style, 10 ep)": (.348, .073),
          "SonoNet-64 fine-tuned": (.584, .096), "SonoNet-64 zero-shot": (.209, .091)}
rule = {"E2E-ConvNeXt-T": (.942, .314), "ResNet-50 (A3-style, 10 ep)": (.935, .295),
        "SonoNet-64 fine-tuned": (.788, .255), "SonoNet-64 zero-shot": (.203, .086)}
plt.rcParams.update({"font.size": 8, "axes.edgecolor": GRIDC, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.4), gridspec_kw=dict(wspace=0.32))
for c, (k, lab) in enumerate(names):
    d = C[C.scorer == k].sort_values("served")
    a1.plot(d.served, d.unsafe, color=SER[c], lw=2, label=lab, zorder=2)
    a1.scatter(*mlpass[k], s=42, color=SER[c], edgecolor="white", lw=1.5, zorder=4)
    a1.scatter(*rule[k], s=40, facecolor="white", edgecolor=SER[c], lw=1.8, zorder=4)
a1.axhline(0.10, color=MUTED, lw=1, ls="--", zorder=1); a1.text(0.01, 0.106, "δ = 0.10", color=MUTED, fontsize=7)
a1.scatter([], [], s=42, color=MUTED, label="ML-PASS operating point"); a1.scatter([], [], s=40, facecolor="white", edgecolor=MUTED, lw=1.8, label="challenge-style rule (A3 / SonoNet)")
a1.set_xlim(-0.02, 1.02); a1.set_ylim(-0.01, 0.34)
a1.set_xlabel("patients measured automatically"); a1.set_ylabel("patients with an unsafe measurement")
a1.set_title("a) Workload against safety, four scorers", loc="left", fontsize=8.5, color=INK)
a1.legend(fontsize=6.3, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.93))
M = {"Top-1 always": (.735, .241), "A3 rule": (.628, .314), "ML-PASS": (.522, .093), "ML-PASS-G3": (.410, .072)}
w = np.linspace(1, 8, 200)
SER_B = {"Top-1 always": ("#6a4ce2", "--"), "A3 rule": ("#ee7fac", "--"), "ML-PASS": ("#008a17", "-"), "ML-PASS-G3": ("#ec4647", "-")}
for k, (cor, uns) in M.items():
    a2.plot(w, cor - w * uns, color=SER_B[k][0], ls=SER_B[k][1], lw=2, label=k + (" (guarantee)" if SER_B[k][1] == "-" else ""))
a2.axhline(0, color=MUTED, lw=1); a2.text(7.95, 0.015, "refer everyone", color=MUTED, fontsize=7, ha="right")
a2.axvspan(1.48, 5.3, color="#257de0", alpha=0.06, lw=0)
a2.text(2.75, 0.62, "ML-PASS highest\nw ≈ 1.5–5.3", ha="center", fontsize=7, color=INK)
a2.set_xlim(1, 8); a2.set_ylim(-0.75, 0.8)
a2.set_xlabel("harm of one unsafe measurement, w (referrals)"); a2.set_ylabel("net benefit per patient")
a2.set_title("b) Net benefit, E2E ConvNeXt-T", loc="left", fontsize=8.5, color=INK)
a2.legend(fontsize=6.5, frameon=False, loc="upper right")
for ax in (a1, a2):
    ax.grid(color=GRIDC, lw=0.6); ax.set_axisbelow(True)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, "..", "figures", f"figure4_utility.{ext}"), dpi=300, bbox_inches="tight")
print("ok")
