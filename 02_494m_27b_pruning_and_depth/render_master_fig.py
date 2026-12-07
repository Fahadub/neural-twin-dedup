"""Re-renders fig02_27b_dedup_and_master_5scale.png cleanly from verified JSON artifacts."""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

st17 = json.load(open(os.path.join(REPO, "10_dedup_decompile_17k", "artifacts", "stage3_l0_and_scaling.json"), encoding="utf-8"))
st494 = json.load(open(os.path.join(HERE, "artifacts", "stage1_494m_dedup_decompile.json"), encoding="utf-8"))
st2 = json.load(open(os.path.join(HERE, "artifacts", "stage2_27b_dedup_decompile.json"), encoding="utf-8"))

depth_xray = st2["depth_xray"]
live_results = st2["live_27b_merge_proof"]["pairs"]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Tahoma", "Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 120,
    "savefig.dpi": 175,
    "figure.autolayout": True,
})

fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.1))
fig.patch.set_facecolor("#0b1120")
for ax in axes:
    ax.set_facecolor("#111827")
    ax.tick_params(colors="#cbd5e1")
    for sp in ax.spines.values():
        sp.set_color("#334155")
    ax.grid(color="#1e293b", linestyle="--", linewidth=0.7)

ls = [r["layer"] for r in depth_xray]
r90s = [r["svd90_red_pct"] for r in depth_xray]
mcos = [r["sample_max_cos"] * 100 for r in depth_xray]
axes[0].plot(ls, r90s, "o-", color="#22d3ee", lw=2.5, ms=6, label="SVD-90% Redundancy (%)")
axes[0].plot(ls, mcos, "s-", color="#f59e0b", lw=2.4, ms=6, label="Peak Duplicate Cosine x100 (%)")
axes[0].set_title("Qwen3.8-27B: 64-Layer Weight Redundancy X-Ray", color="#f8fafc", fontsize=10.5, fontweight="bold")
axes[0].set_xlabel("Transformer Layer (0 -> 63)", color="#cbd5e1")
axes[0].set_ylabel("Percentage (%)", color="#cbd5e1")
axes[0].set_ylim(0, 100)
axes[0].legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.2)


def nice_tok_label(t):
    s = t.strip()
    if any(ord(ch) > 127 for ch in s):
        return "CJK: review"
    return s[:14]


plabs = [
    f"{lr['pair'].split(' + ')[0]}\n+\n{lr['pair'].split(' + ')[1]}\n({nice_tok_label(lr['live_merged_top3'][0]['token'])})"
    for lr in live_results
]
c1 = [lr["live_prob_cos_merged_n1"] * 100 for lr in live_results]
c2 = [lr["live_prob_cos_merged_n2"] * 100 for lr in live_results]
xi = np.arange(len(plabs))
b1 = axes[1].bar(xi - 0.19, c1, width=0.38, color="#10b981", label="Live Prob Cosine: Merged <-> Neuron 1")
b2 = axes[1].bar(xi + 0.19, c2, width=0.38, color="#22d3ee", label="Live Prob Cosine: Merged <-> Neuron 2")
for b, v in zip(list(b1) + list(b2), c1 + c2):
    axes[1].text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.0f}%", ha="center", color="#f8fafc", fontsize=8.5, fontweight="bold")
axes[1].set_xticks(xi)
axes[1].set_xticklabels(plabs, fontsize=8.2)
axes[1].set_ylim(0, 118)
axes[1].set_ylabel("Live 27B Output Prob Cosine (%)", color="#cbd5e1")
axes[1].set_title("Live 27B Causal Proof: 2 Twin Neurons -> 1 Merged", color="#f8fafc", fontsize=10.2, fontweight="bold")
axes[1].legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.8, loc="lower right")

l23_50 = [r for r in st494["layer23_stress_sweep"]["fold"] if r["removed_pct"] == 50.0][0]
m_27b = st2["live_27b_merge_proof"]["mean_live_prob_cos_pct"]
ladder_names = [
    "17.7K\nGlassGPT\n(-50% L1)",
    "360K\nArabicGPT\n(-50% L3)",
    "1.05M\nMemoGPT\n(-50% L3)",
    "494M\nQwen-0.5B\n(-50% L23)",
    "27B\nQwen3.8\n(Live Merge)",
]
ladder_vals = [
    st17["redundancy_scaling_law"][0]["fold50_top1_agree_pct"],
    st17["redundancy_scaling_law"][1]["fold50_top1_agree_pct"],
    st17["redundancy_scaling_law"][2]["fold50_top1_agree_pct"],
    l23_50["top1_agree_pct"],
    m_27b,
]
ladder_cols = ["#64748b", "#f59e0b", "#a78bfa", "#22d3ee", "#10b981"]
x5 = np.arange(len(ladder_names))
bs = axes[2].bar(x5, ladder_vals, color=ladder_cols, width=0.58, edgecolor="#e2e8f0", linewidth=0.7)
for b, v in zip(bs, ladder_vals):
    axes[2].text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", color="#f8fafc", fontsize=9, fontweight="bold")
axes[2].set_xticks(x5)
axes[2].set_xticklabels(ladder_names, fontsize=8.0)
axes[2].set_ylim(0, 115)
axes[2].set_ylabel("Zero-Retrain Fold / Live Merge Fidelity (%)", color="#cbd5e1")
axes[2].set_title("Master 5-Scale Deduplication Ladder (17.7K -> 27B)", color="#f8fafc", fontsize=10.3, fontweight="bold")

fig.suptitle("Qwen3.8-27B Duplicate Neuron Discovery, Live Merge Proof & 5-Scale Ladder (CPU Only)", color="#f8fafc", fontsize=12.8, fontweight="bold", y=0.99)
out_p = os.path.join(HERE, "figs", "fig02_27b_dedup_and_master_5scale.png")
fig.savefig(out_p, facecolor=fig.get_facecolor())
plt.close(fig)
print("POLISHED_OK:", out_p)
