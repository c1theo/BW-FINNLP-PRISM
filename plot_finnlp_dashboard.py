"""Generate Publication-Grade 300-DPI 3-Panel Dashboard for BW-FINNLP-PRISM.

Panel A: 5-Suite Official Macro-F1 comparison across baselines vs BW-FINNLP-PRISM.
Panel B: 5-Suite Mean Selective Risk (AURC x100) & Multiclass Brier Score (x100, Lower = Better).
Panel C: Institutional Mondrian Conformal Triage (alpha = 0.10): Auto-Execute Rate & Accuracy.

Zero em dashes (U+2014) anywhere in labels, titles, or annotations.
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")
SUMMARY_PATH = os.path.join(RESULTS_DIR, "finnlp_prism_summary.json")
OUT_PNG = os.path.join(RESULTS_DIR, "finnlp_prism_dashboard.png")

SUITE_ORDER = [
    ("fpb_allagree", "FPB\n100%-Agree"),
    ("fpb_50agree", "FPB\n>=50%-Agree"),
    ("fomc_hawk_dove", "FOMC\nHawk-Dove"),
    ("fiqa_2018_sentiment", "FiQA-2018\nSentiment"),
    ("headline_news_cls", "Headline\nNews (9-Task)"),
]


def main() -> None:
    summary = json.load(open(SUMMARY_PATH, encoding="utf-8"))
    suites = summary["suites"]
    agg = summary["macro_aggregate"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.3,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.9), dpi=300)
    fig.patch.set_facecolor("white")

    # ================= PANEL A: 5-Suite Macro-F1 Comparison =================
    ax = axes[0]
    models_a = [
        ("TFIDF-LogReg", "#94a3b8", "TF-IDF + LogReg"),
        ("FinBERT", "#f59e0b", "FinBERT (ProsusAI)"),
        ("BGE-base", "#6366f1", "BGE-base-en-v1.5"),
        ("Ablation-RawProbAvg", "#64748b", "Raw Prob Avg (Abl.)"),
        ("BW-FINNLP-PRISM", "#059669", "BW-FINNLP-PRISM"),
    ]
    x = np.arange(len(SUITE_ORDER))
    w = 0.16
    for idx, (m_key, color, label) in enumerate(models_a):
        vals = [suites[s]["metrics"][m_key]["macro_f1"] * 100.0 for s, _ in SUITE_ORDER]
        offset = (idx - 2) * w
        bars = ax.bar(
            x + offset, vals, width=w * 0.90, color=color, label=label,
            edgecolor="#0f172a" if m_key == "BW-FINNLP-PRISM" else "none",
            linewidth=0.8 if m_key == "BW-FINNLP-PRISM" else 0.0,
            zorder=3,
        )
        if m_key == "BW-FINNLP-PRISM":
            for b, v in zip(bars, vals):
                ax.text(
                    b.get_x() + b.get_width() / 2.0, v + 1.3, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#065f46",
                )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in SUITE_ORDER], fontsize=8.2)
    ax.set_ylabel("Macro-F1 (%)")
    ax.set_ylim(0, 118)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax.set_title("A. 5-Suite Official Macro-F1 Comparison", pad=8)
    ax.legend(loc="upper center", ncol=2, fontsize=7.5, frameon=True, framealpha=0.95, edgecolor="#cbd5e1")

    # ================= PANEL B: 5-Suite Mean AURC Risk & Multiclass Brier =================
    ax = axes[1]
    models_b = [
        ("TFIDF-LogReg", "TF-IDF\nLogReg", "#94a3b8"),
        ("LightGBM-Lexicon", "LGBM\nLexicon", "#cbd5e1"),
        ("DeBERTa-v3-base", "DeBERTa\nv3-base", "#2563eb"),
        ("FinBERT", "FinBERT", "#f59e0b"),
        ("BGE-base", "BGE\nbase", "#6366f1"),
        ("RoBERTa-base", "RoBERTa\nbase", "#60a5fa"),
        ("Ablation-RawProbAvg", "RawAvg\n(Abl.)", "#64748b"),
        ("BW-FINNLP-PRISM", "BW-FINNLP\nPRISM", "#059669"),
    ]
    xb = np.arange(len(models_b))
    aurc_vals = [agg[m]["mean_aurc"] * 100.0 for m, _, _ in models_b]
    brier_vals = [agg[m]["mean_brier"] * 100.0 for m, _, _ in models_b]

    bars_aurc = ax.bar(
        xb - 0.19, aurc_vals, width=0.36,
        color=[c for _, _, c in models_b], alpha=0.93, label="Mean AURC Risk (x100)", zorder=3,
        edgecolor=["#0f172a" if m == "BW-FINNLP-PRISM" else "none" for m, _, _ in models_b],
        linewidth=0.9,
    )
    ax.bar(
        xb + 0.19, brier_vals, width=0.36,
        color="#0f172a", alpha=0.20, hatch="///", edgecolor="#334155", linewidth=0.5,
        label="Mean Brier Score (x100)", zorder=3,
    )
    for b, v in zip(bars_aurc, aurc_vals):
        ax.text(
            b.get_x() + b.get_width() / 2.0, v + 0.6, f"{v:.1f}",
            ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#0f172a",
        )
    ymax_b = max(max(aurc_vals), max(brier_vals)) * 1.24
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl, _ in models_b], fontsize=7.3)
    ax.set_ylabel("Risk / Proper Scoring Loss (Lower = Better)")
    ax.set_ylim(0, ymax_b)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax.set_title("B. 5-Suite Selective Risk (AURC) & Brier", pad=8)
    ax.legend(loc="upper right", fontsize=7.8, frameon=True, framealpha=0.95, edgecolor="#cbd5e1")
    ax.text(
        0.98, 0.77, "4-Suite In-Dist ECE:\nPRISM 2.40% vs FinBERT 6.14%",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#ecfdf5", edgecolor="#059669", linewidth=0.8),
        color="#065f46",
    )

    # ================= PANEL C: Mondrian Conformal 90% Auto-Execute vs Coverage =================
    ax = axes[2]
    yc = np.arange(len(SUITE_ORDER))
    prism_auto_acc = [suites[s]["mondrian_conformal"]["alpha_0.10"]["singleton_auto_execute_acc"] * 100.0 for s, _ in SUITE_ORDER]
    prism_auto_rate = [suites[s]["mondrian_conformal"]["alpha_0.10"]["singleton_auto_execute_rate"] * 100.0 for s, _ in SUITE_ORDER]
    fb_auto_acc = [suites[s]["mondrian_conformal_finbert_ref"]["alpha_0.10_singleton_acc"] * 100.0 for s, _ in SUITE_ORDER]
    fb_auto_rate = [suites[s]["mondrian_conformal_finbert_ref"]["alpha_0.10_singleton_rate"] * 100.0 for s, _ in SUITE_ORDER]

    h = 0.34
    b1 = ax.barh(yc + h / 2, prism_auto_rate, height=h, color="#059669", edgecolor="#0f172a", linewidth=0.7,
                 label="BW-FINNLP-PRISM Auto-Exec %", zorder=3)
    b2 = ax.barh(yc - h / 2, fb_auto_rate, height=h, color="#f59e0b", alpha=0.88,
                 label="FinBERT Auto-Exec %", zorder=3)

    for bar, rate, acc in zip(b1, prism_auto_rate, prism_auto_acc):
        ax.text(
            rate + 1.8, bar.get_y() + bar.get_height() / 2.0,
            f"{rate:.1f}% ({acc:.1f}% acc)", va="center", ha="left",
            fontsize=7.3, fontweight="bold", color="#065f46",
        )
    for bar, rate, acc in zip(b2, fb_auto_rate, fb_auto_acc):
        lbl = f"{rate:.1f}% ({acc:.1f}% acc)" if rate > 0 else "0.0% (all abstained)"
        ax.text(
            rate + 1.8, bar.get_y() + bar.get_height() / 2.0,
            lbl, va="center", ha="left",
            fontsize=7.1, color="#92400e",
        )

    ax.set_yticks(yc)
    ax.set_yticklabels([lbl for _, lbl in SUITE_ORDER], fontsize=8.2)
    ax.set_xlabel("Singleton Auto-Execute Rate (%) at 90% Target Coverage")
    ax.set_xlim(0, 152)
    ax.set_ylim(-0.6, 5.15)
    ax.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax.set_title("C. Mondrian Conformal Triage (alpha = 0.10)", pad=8)
    ax.legend(loc="upper center", ncol=1, fontsize=7.5, frameon=True, framealpha=0.95, edgecolor="#cbd5e1")

    fig.suptitle(
        "BW-FINNLP-PRISM: Institutional Central-Bank & Financial-Text Intelligence (5 Official Peer-Reviewed Suites)",
        fontsize=12.4, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 300-DPI dashboard -> {OUT_PNG}")


if __name__ == "__main__":
    main()
