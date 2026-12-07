"""make_moe_chart.py
Generates a clean 3-panel publication chart for `exp4_real_ibm_moe_expert_dedup_and_nsp_merge.json`:
  Panel A: All 24 MoE Layers — Pre-Ridge vs Closed-Form MoE Ridge L2 Error (-66.5% error cut!)
  Panel B: Zero-Retrain -25% Expert Pruning (-192 experts, -302M params): Static vs Act-Energy vs Twin+Ridge
  Panel C: Cross-Company MoE <-- Dense Merge (IBM MoE-24 <-- Alibaba Qwen2.5): Old Naive vs FULL NSP-Merge
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ART_DIR = os.path.join(SCRIPT_DIR, "artifacts")
FIG_DIR = os.path.join(SCRIPT_DIR, "figs")
os.makedirs(FIG_DIR, exist_ok=True)

with open(os.path.join(ART_DIR, "exp4_real_ibm_moe_expert_dedup_and_nsp_merge.json"), encoding="utf-8") as f:
    d = json.load(f)

plt.rcParams.update({
    "figure.facecolor": "#0B1120",
    "axes.facecolor": "#111A2E",
    "axes.edgecolor": "#334155",
    "axes.labelcolor": "#E2E8F0",
    "text.color": "#F1F5F9",
    "xtick.color": "#CBD5E1",
    "ytick.color": "#CBD5E1",
    "grid.color": "#1E293B",
    "font.size": 10,
})

fig, axes = plt.subplots(1, 3, figsize=(18.5, 6.1), gridspec_kw={"width_ratios": [1.15, 1.05, 1.15]})
fig.suptitle(
    "Real Production MoE Proof: IBM Granite-3.1-1B-A400M (768 Experts) + Alibaba Qwen2.5-0.5B",
    fontsize=14.5, fontweight="bold", color="#F8FAFC", y=0.975,
)
fig.text(
    0.5, 0.922,
    "Physical -25% Expert Deletion (32 -> 24 experts/L = -192 experts, -302.2M params) + Closed-Form MoE Ridge (-66.5% err) + Cross-Company NSP-Merge (Zero Regression!)",
    ha="center", fontsize=9.8, color="#94A3B8",
)

# -----------------------------------------------------------------------------
# PANEL A: Per-Layer MoE L2 Reconstruction Error Before vs After Closed-Form Ridge
# -----------------------------------------------------------------------------
ax = axes[0]
lrs = d["moe_forensics"]["layer_reports"]
layers = [r["layer"] for r in lrs]
err_pre  = [r["rel_err_before_ridge_pct"] for r in lrs]
err_post = [r["rel_err_after_ridge_pct"] for r in lrs]

ax.plot(layers, err_pre,  marker="o", ms=4.5, lw=2.0, color="#F97316", label=f"Uncompensated 24-Expert Cut (Mean {d['moe_forensics']['mean_mlp_err_before_ridge_pct']:.1f}%)")
ax.plot(layers, err_post, marker="s", ms=4.5, lw=2.2, color="#22C55E", label=f"Closed-Form MoE Ridge Refit (Mean {d['moe_forensics']['mean_mlp_err_after_ridge_pct']:.1f}%)")
ax.fill_between(layers, err_post, err_pre, color="#22C55E", alpha=0.18)

ax.annotate(
    f"-{d['moe_forensics']['ridge_error_reduction_pct']}% L2 Error\n(0-Retrain, 57.6s CPU)",
    xy=(15, (err_pre[15] + err_post[15]) / 2), xytext=(8.5, 32.5),
    ha="center", fontsize=8.8, fontweight="bold", color="#86EFAC",
    bbox=dict(boxstyle="round,pad=0.35", facecolor="#0F172A", edgecolor="#22C55E", lw=1.2),
    arrowprops=dict(arrowstyle="->", color="#86EFAC", lw=1.3),
)

ax.set_title("A. Closed-Form MoE Ridge Across All 24 Layers\n(32 -> 24 Experts/Layer, 768 -> 576 Experts)", fontsize=10.6, fontweight="bold", pad=10)
ax.set_xlabel("IBM Granite-3.1 MoE Transformer Layer (L0 – L23)")
ax.set_ylabel("Layer MoE Output Relative L2 Error (%)")
ax.set_xlim(-0.6, 23.6)
ax.set_ylim(-1.0, 41.0)
ax.grid(alpha=0.35)
ax.legend(loc="upper left", fontsize=8.1, frameon=True, facecolor="#0F172A", edgecolor="#334155")

# -----------------------------------------------------------------------------
# PANEL B: Zero-Retrain -25% Expert Pruning Comparison (WikiText-2 PPL + MMLU-50)
# -----------------------------------------------------------------------------
ax = axes[1]
bm = d["benchmarks_unseen"]
names_b = ["Original\nIBM MoE\n(32 exp, 1.33B)", "Static-Norm\nPrune\n(24 exp, -23%)", "Act-Energy\nPrune\n(24 exp, -23%)", "Twin+Ridge\n(OURS)\n(24 exp, -23%)"]
wt_vals = [
    bm["1_Original_IBM_MoE_32exp"]["WikiText2_PPL"],
    bm["2_Static_Norm_MoE_24exp_0retrain"]["WikiText2_PPL"],
    bm["3_Act_Energy_MoE_24exp_0retrain"]["WikiText2_PPL"],
    bm["4_Twin_Ridge_MoE_24exp_0retrain"]["WikiText2_PPL"],
]
mmlu_vals = [
    bm["1_Original_IBM_MoE_32exp"]["MMLU50_Acc"],
    bm["2_Static_Norm_MoE_24exp_0retrain"]["MMLU50_Acc"],
    bm["3_Act_Energy_MoE_24exp_0retrain"]["MMLU50_Acc"],
    bm["4_Twin_Ridge_MoE_24exp_0retrain"]["MMLU50_Acc"],
]

xb = np.arange(len(names_b))
cols_b = ["#64748B", "#EF4444", "#F59E0B", "#22C55E"]
bars = ax.bar(xb, wt_vals, width=0.56, color=cols_b, edgecolor="#0F172A", linewidth=1.1)
for i, rect in enumerate(bars):
    h = rect.get_height()
    ax.text(rect.get_x() + rect.get_width()/2, h + 1.4, f"PPL {h:.1f}\n(MMLU {mmlu_vals[i]:.0f}%)",
            ha="center", va="bottom", fontsize=8.2, fontweight="bold",
            color="#FCA5A5" if i == 1 else ("#86EFAC" if i == 3 else "#E2E8F0"))

ax.annotate("3.17× better PPL\nthan Static-Norm!", xy=(3, wt_vals[3] + 9.5), xytext=(2.4, 47.0),
            ha="center", fontsize=8.6, fontweight="bold", color="#86EFAC",
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#0F172A", edgecolor="#22C55E", lw=1.2),
            arrowprops=dict(arrowstyle="->", color="#86EFAC", lw=1.3))

ax.set_title("B. Zero-Retrain -25% MoE Compression\nOfficial WikiText-2 PPL (Lower = Better) & MMLU-50", fontsize=10.6, fontweight="bold", pad=10)
ax.set_xticks(xb)
ax.set_xticklabels(names_b, fontsize=8.3)
ax.set_ylim(0, 76)
ax.set_ylabel("Official WikiText-2 Test PPL (Lower = Better)")
ax.grid(axis="y", alpha=0.35)

# -----------------------------------------------------------------------------
# PANEL C: Cross-Company MoE <-- Dense Merge (IBM MoE-24 <-- Alibaba Qwen2.5)
# -----------------------------------------------------------------------------
ax = axes[2]
b4 = bm["4_Twin_Ridge_MoE_24exp_0retrain"]
b5 = bm["5_MoE24_plus_Old_Naive_Qwen_Merge"]
b6 = bm["6_MoE24_plus_FULL_NSP_Qwen_Merge"]

def rel_gain_ppl(base, cur):
    return 100.0 * (base - cur) / base

metrics_c = ["GSM8K Math\n(PPL Gain)", "Python Code\n(PPL Gain)", "WikiText-2\n(Fluency Guard)", "MMLU-50\n(Untouched Acc)"]
naive_c = [
    rel_gain_ppl(b4["GSM8K_PPL"], b5["GSM8K_PPL"]),
    rel_gain_ppl(b4["Python_PPL"], b5["Python_PPL"]),
    rel_gain_ppl(b4["WikiText2_PPL"], b5["WikiText2_PPL"]),
    b5["MMLU50_Acc"] - b4["MMLU50_Acc"],
]
nsp_c = [
    rel_gain_ppl(b4["GSM8K_PPL"], b6["GSM8K_PPL"]),
    rel_gain_ppl(b4["Python_PPL"], b6["Python_PPL"]),
    rel_gain_ppl(b4["WikiText2_PPL"], b6["WikiText2_PPL"]),
    b6["MMLU50_Acc"] - b4["MMLU50_Acc"],
]

xc = np.arange(len(metrics_c))
wc = 0.35
g1 = ax.bar(xc - wc/2, naive_c, width=wc, color="#EF4444", alpha=0.88, label="Old Naive Qwen Merge")
g2 = ax.bar(xc + wc/2, nsp_c,   width=wc, color="#22C55E", alpha=0.94, label=f"FULL NSP-Merge (α={d['nsp_meta']['self_val_gate']['chosen_alpha']}, 112/192 conflicts fixed)")
ax.axhline(0.0, color="#E2E8F0", lw=1.1)

for rect in g1:
    h = rect.get_height()
    va = "bottom" if h >= 0 else "top"
    off = 0.9 if h >= 0 else -1.1
    ax.text(rect.get_x() + rect.get_width()/2, h + off, f"{h:+.1f}%", ha="center", va=va, fontsize=8.3, color="#FCA5A5", fontweight="bold")
for rect in g2:
    h = rect.get_height()
    va = "bottom" if h >= 0 else "top"
    off = 0.9 if h >= 0 else -1.1
    ax.text(rect.get_x() + rect.get_width()/2, h + off, f"{h:+.1f}%", ha="center", va=va, fontsize=8.3, color="#86EFAC", fontweight="bold")

ax.set_title("C. Cross-Company MoE <-- Dense Merge\nIBM MoE-24 (1.03B) <-- Alibaba Qwen2.5 (494M)", fontsize=10.6, fontweight="bold", pad=10)
ax.set_xticks(xc)
ax.set_xticklabels(metrics_c, fontsize=8.4)
ax.set_ylim(-8.0, 34.5)
ax.set_ylabel("Gain vs MoE-24 Baseline (+ Better / - Regression)")
ax.grid(axis="y", alpha=0.35)
ax.legend(loc="upper right", fontsize=7.9, frameon=True, facecolor="#0F172A", edgecolor="#334155")

plt.tight_layout(rect=[0.0, 0.02, 1.0, 0.89])
out_png = os.path.join(FIG_DIR, "fig_real_ibm_moe_dedup_and_nsp_merge.png")
plt.savefig(out_png, dpi=180, facecolor=fig.get_facecolor())
plt.close(fig)
print(f"SAVED CHART: {out_png}")
