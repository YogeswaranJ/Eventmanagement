"""Generate high-resolution Flowchart, System Architecture diagram, and ML Evaluation charts."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache_mpl"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import OUTPUT_DIR, OUTPUT_SUBDIRS, ensure_directories

CHARTS_DIR = OUTPUT_SUBDIRS["charts"]


def _draw_box(ax, x, y, w, h, title, subtitle="", facecolor="#EEF2FF", edgecolor="#4F46E5", title_color="#1E1B4B"):
    box = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=1.8
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=10, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center", fontsize=8.2, color="#475569")
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=10, fontweight="bold", color=title_color)


def _draw_arrow(ax, x1, y1, x2, y2, color="#4F46E5"):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", color=color, lw=1.7)
    )


def build_flowchart() -> Path:
    fig, ax = plt.subplots(figsize=(11, 6.2), dpi=220)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.5)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(5, 6.15, "EventSphere AI — End-to-End Event Lifecycle Flowchart", ha="center", va="center", fontsize=14, fontweight="bold", color="#1E1B4B")

    # Row 1 (Left to Right)
    _draw_box(ax, 0.3, 4.6, 2.0, 1.0, "1. Event & Hierarchy", "Event->Day->Track->Session\nConflict-Free Scheduling", "#EEF2FF", "#4F46E5")
    _draw_box(ax, 2.8, 4.6, 2.0, 1.0, "2. Ticketing & Promo", "6 Tiers, Group 5+ (-10%)\nDiscounts & Waitlist", "#EEF2FF", "#4F46E5")
    _draw_box(ax, 5.3, 4.6, 2.0, 1.0, "3. Registration & QR", "Payment Stub + Unique QR\nConfirmation Log", "#EEF2FF", "#4F46E5")
    _draw_box(ax, 7.7, 4.6, 2.0, 1.0, "4. No-Show XGBoost", "SHAP Top-5 Drivers\nFlag Risk >= 0.60", "#FEF3C7", "#D97706", "#78350F")

    _draw_arrow(ax, 2.3, 5.1, 2.8, 5.1)
    _draw_arrow(ax, 4.8, 5.1, 5.3, 5.1)
    _draw_arrow(ax, 7.3, 5.1, 7.7, 5.1)

    # Connector down
    _draw_arrow(ax, 8.7, 4.6, 8.7, 3.85, "#D97706")

    # Row 2 (Right to Left)
    _draw_box(ax, 7.7, 2.8, 2.0, 1.0, "5. Proactive Nudges", "SMS/Email Reminders\n-30%+ No-Show Lift", "#ECFDF5", "#059669", "#064E3B")
    _draw_box(ax, 5.3, 2.8, 2.0, 1.0, "6. Check-In Kiosk", "QR Scan / Manual / Walk-In\nBadge Print & >90% Alerts", "#ECFDF5", "#059669", "#064E3B")
    _draw_box(ax, 2.8, 2.8, 2.0, 1.0, "7. Hybrid Recommender", "0.6 Content + 0.4 SVD\nTop-5 Conflict-Free Sessions", "#F5F3FF", "#7C3AED", "#4C1D95")
    _draw_box(ax, 0.3, 2.8, 2.0, 1.0, "8. AI Networking", ">=30% Cross-Industry\nGenAI 50-80w Intro Msg", "#F5F3FF", "#7C3AED", "#4C1D95")

    _draw_arrow(ax, 7.7, 3.3, 7.3, 3.3, "#059669")
    _draw_arrow(ax, 5.3, 3.3, 4.8, 3.3, "#059669")
    _draw_arrow(ax, 2.8, 3.3, 2.3, 3.3, "#7C3AED")

    # Connector down
    _draw_arrow(ax, 1.3, 2.8, 1.3, 1.95, "#7C3AED")

    # Row 3 (Left to Right)
    _draw_box(ax, 0.3, 0.9, 2.8, 1.0, "9. GenAI Studio", "Descriptions, Agendas, Bios\nFeedback & Thank-You Emails", "#EFF6FF", "#2563EB", "#1E3A8A")
    _draw_box(ax, 3.6, 0.9, 2.8, 1.0, "10. ROI & What-If Sim", "Ticket+Sponsor-Cost ROI\nInteractive Scenario Sliders", "#EFF6FF", "#2563EB", "#1E3A8A")
    _draw_box(ax, 6.9, 0.9, 2.8, 1.0, "11. Audit & PDF Reports", "audit_log + genai_log CSVs\n500w Analytics PDF Export", "#F1F5F9", "#334155", "#0F172A")

    _draw_arrow(ax, 3.1, 1.4, 3.6, 1.4, "#2563EB")
    _draw_arrow(ax, 6.4, 1.4, 6.9, 1.4, "#2563EB")

    out = CHARTS_DIR / "fig_01_flowchart.png"
    plt.tight_layout()
    plt.savefig(out, dpi=220)
    plt.close(fig)
    return out


def build_architecture() -> Path:
    fig, ax = plt.subplots(figsize=(11, 6.6), dpi=220)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.0)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(5, 6.65, "EventSphere AI — Layered System Architecture", ha="center", va="center", fontsize=14, fontweight="bold", color="#1E1B4B")

    # Layer 1: Presentation & RBAC
    ax.add_patch(patches.FancyBboxPatch((0.25, 5.15), 9.5, 1.15, boxstyle="round,pad=0.05", facecolor="#F5F3FF", edgecolor="#7C3AED", lw=1.6))
    ax.text(0.45, 6.08, "PRESENTATION & RBAC LAYER (Streamlit Multi-Tab Workspace)", fontsize=9.5, fontweight="bold", color="#4C1D95")
    _draw_box(ax, 0.45, 5.28, 2.8, 0.65, "13 Role-Scoped Tabs", "Dashboard -> Admin + Live Sim", "#FFFFFF", "#8B5CF6")
    _draw_box(ax, 3.55, 5.28, 2.9, 0.65, "RBAC Policy Matrix", "6 Roles: Attendee to Admin", "#FFFFFF", "#8B5CF6")
    _draw_box(ax, 6.75, 5.28, 2.8, 0.65, "Interactive Visuals", "Plotly, QR Scanner, Badges", "#FFFFFF", "#8B5CF6")

    # Layer 2: Business & Domain Engines
    ax.add_patch(patches.FancyBboxPatch((0.25, 3.55), 9.5, 1.25, boxstyle="round,pad=0.05", facecolor="#EEF2FF", edgecolor="#4F46E5", lw=1.6))
    ax.text(0.45, 4.58, "APPLICATION & DOMAIN ENGINE LAYER", fontsize=9.5, fontweight="bold", color="#1E1B4B")
    _draw_box(ax, 0.45, 3.68, 2.1, 0.72, "Event Engine", "Multi-day Hierarchy\nConflict Prevention", "#FFFFFF", "#4F46E5")
    _draw_box(ax, 2.78, 3.68, 2.1, 0.72, "Ticketing Engine", "6 Tiers, Discounts\nRefunds & Transfers", "#FFFFFF", "#4F46E5")
    _draw_box(ax, 5.11, 3.68, 2.1, 0.72, "Check-In Kiosk", "pyzbar/CV2 QR Decode\n>90% Capacity Alerts", "#FFFFFF", "#4F46E5")
    _draw_box(ax, 7.44, 3.68, 2.1, 0.72, "ROI & What-If Sim", "Revenue/Cost Model\nChannel & Tier ROI", "#FFFFFF", "#4F46E5")

    # Layer 3: AI / ML / GenAI Intelligence
    ax.add_patch(patches.FancyBboxPatch((0.25, 1.95), 9.5, 1.25, boxstyle="round,pad=0.05", facecolor="#ECFDF5", edgecolor="#059669", lw=1.6))
    ax.text(0.45, 2.98, "AI / ML & GENERATIVE AI INTELLIGENCE LAYER", fontsize=9.5, fontweight="bold", color="#064E3B")
    _draw_box(ax, 0.45, 2.08, 2.1, 0.72, "XGBoost No-Show", "ROC-AUC >= 0.85\nTreeSHAP Top-5", "#FFFFFF", "#10B981")
    _draw_box(ax, 2.78, 2.08, 2.1, 0.72, "XGBoost Popularity", "Occupancy Forecast\nMAE < 15%", "#FFFFFF", "#10B981")
    _draw_box(ax, 5.11, 2.08, 2.1, 0.72, "Hybrid Recommenders", "0.6 TF-IDF + 0.4 SVD\nDiversity Networking", "#FFFFFF", "#10B981")
    _draw_box(ax, 7.44, 2.08, 2.1, 0.72, "LangChain GenAI", "ChatOpenAI + Fallback\nRubric Guardrails", "#FFFFFF", "#10B981")

    # Layer 4: Data & Persistence
    ax.add_patch(patches.FancyBboxPatch((0.25, 0.35), 9.5, 1.25, boxstyle="round,pad=0.05", facecolor="#F8FAFC", edgecolor="#475569", lw=1.6))
    ax.text(0.45, 1.38, "DATA, ARTIFACT & LOGGING PERSISTENCE LAYER", fontsize=9.5, fontweight="bold", color="#0F172A")
    _draw_box(ax, 0.45, 0.48, 2.1, 0.72, "SQLite WAL DB", "13 Relational Tables\nFKs & Lock Retries", "#FFFFFF", "#64748B")
    _draw_box(ax, 2.78, 0.48, 2.1, 0.72, "11 CSV Datasets", "100 Events, 30k Regs\n50k Tickets, 40k Chks", "#FFFFFF", "#64748B")
    _draw_box(ax, 5.11, 0.48, 2.1, 0.72, "Models & Media", "Joblib XGB Bundles\nQR PNGs & Badges", "#FFFFFF", "#64748B")
    _draw_box(ax, 7.44, 0.48, 2.1, 0.72, "Audit & GenAI Logs", "audit_log.csv\ngenai_log.csv & PDFs", "#FFFFFF", "#64748B")

    for x_pos in [1.5, 3.8, 6.1, 8.5]:
        _draw_arrow(ax, x_pos, 5.15, x_pos, 4.82, "#6366F1")
        _draw_arrow(ax, x_pos, 3.55, x_pos, 3.22, "#059669")
        _draw_arrow(ax, x_pos, 1.95, x_pos, 1.62, "#475569")

    out = CHARTS_DIR / "fig_02_architecture.png"
    plt.tight_layout()
    plt.savefig(out, dpi=220)
    plt.close(fig)
    return out


def build_ml_charts() -> list[Path]:
    summary = json.loads((OUTPUT_DIR / "evaluation_summary.json").read_text(encoding="utf-8"))
    ns = summary["ml"]["noshow"]
    comp = pd.DataFrame(ns["model_comparison"])
    sns.set_theme(style="whitegrid")
    created: list[Path] = []

    # 1. Accuracy Comparison Chart
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=200)
    colors_list = ["#94A3B8", "#60A5FA", "#4F46E5"]
    bars = ax.bar(comp["model"], comp["accuracy"] * 100, color=colors_list, width=0.52)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Model Accuracy Comparison — No-Show Prediction (Chronological Test Set)", fontweight="bold")
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.2f}%", ha="center", fontweight="bold")
    p = CHARTS_DIR / "fig_03_accuracy_comparison.png"
    plt.tight_layout(); plt.savefig(p, dpi=200); plt.close(fig)
    created.append(p)

    # 2. Precision / Recall / F1 Chart
    fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=200)
    x = np.arange(len(comp))
    w = 0.24
    b1 = ax.bar(x - w, comp["precision"] * 100, width=w, label="Precision", color="#6366F1")
    b2 = ax.bar(x, comp["recall"] * 100, width=w, label="Recall", color="#8B5CF6")
    b3 = ax.bar(x + w, comp["f1"] * 100, width=w, label="F1-Score", color="#10B981")
    ax.set_xticks(x); ax.set_xticklabels(comp["model"])
    ax.set_ylim(0, 108)
    ax.set_ylabel("Score (%)")
    ax.set_title("Precision, Recall, and F1-Score Comparison Across Classifiers", fontweight="bold")
    ax.legend()
    for grp in [b1, b2, b3]:
        for b in grp:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}", ha="center", fontsize=8)
    p = CHARTS_DIR / "fig_04_prf1_comparison.png"
    plt.tight_layout(); plt.savefig(p, dpi=200); plt.close(fig)
    created.append(p)

    # 3. Confusion Matrix
    cm = np.array(ns["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6.0, 4.8), dpi=200)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Purples", cbar=True,
                xticklabels=["Attended (0)", "No-Show (1)"], yticklabels=["Attended (0)", "No-Show (1)"], ax=ax)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("XGBoost No-Show Classifier — Test Confusion Matrix", fontweight="bold")
    p = CHARTS_DIR / "fig_05_confusion_matrix.png"
    plt.tight_layout(); plt.savefig(p, dpi=200); plt.close(fig)
    created.append(p)

    # 4. Training vs Validation Loss Curve
    lc = ns["loss_curve"]
    fig, ax = plt.subplots(figsize=(7.8, 4.3), dpi=200)
    ax.plot(lc["epochs"], lc["train_logloss"], label="Training LogLoss", color="#4F46E5", lw=2.2)
    ax.plot(lc["epochs"], lc["val_logloss"], label="Validation LogLoss", color="#F59E0B", lw=2.2, linestyle="--")
    ax.set_xlabel("Boosting Round (Epoch)")
    ax.set_ylabel("LogLoss")
    ax.set_title("XGBoost Training vs Validation Loss Curve", fontweight="bold")
    ax.legend()
    p = CHARTS_DIR / "fig_06_loss_curve.png"
    plt.tight_layout(); plt.savefig(p, dpi=200); plt.close(fig)
    created.append(p)

    # 5. ROC Curve
    roc = ns["roc_curve"]
    fig, ax = plt.subplots(figsize=(6.6, 5.0), dpi=200)
    ax.plot(roc["fpr"], roc["tpr"], color="#4F46E5", lw=2.5, label=f"XGBoost (ROC-AUC = {ns['xgboost_test']['roc_auc']:.4f})")
    ax.plot([0, 1], [0, 1], color="#94A3B8", linestyle="--", label="Random Classifier (0.50)")
    ax.fill_between(roc["fpr"], roc["tpr"], alpha=0.12, color="#6366F1")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — XGBoost No-Show Classifier", fontweight="bold")
    ax.legend(loc="lower right")
    p = CHARTS_DIR / "fig_07_roc_curve.png"
    plt.tight_layout(); plt.savefig(p, dpi=200); plt.close(fig)
    created.append(p)

    # 6. Feature Importance Chart (SHAP Top 12)
    shap_df = pd.DataFrame(ns["shap_top15"][:12]).sort_values("importance", ascending=True)
    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=200)
    ax.barh(shap_df["feature"], shap_df["importance"], color="#6366F1")
    ax.set_xlabel("Mean |SHAP Value| (Impact on No-Show Log-Odds)")
    ax.set_title("Global SHAP Feature Importance — Top 12 Drivers", fontweight="bold")
    p = CHARTS_DIR / "fig_08_feature_importance.png"
    plt.tight_layout(); plt.savefig(p, dpi=200); plt.close(fig)
    created.append(p)

    # 7. Business Impact & ROI Summary Chart
    fig, ax = plt.subplots(figsize=(8.0, 4.2), dpi=200)
    metrics_labels = ["No-Show Rate\n(Baseline)", "No-Show Rate\n(Post-AI Nudges)", "Recommender\nPrecision@5", "Networking\nAcceptance"]
    metrics_vals = [
        ns["baseline_noshow_rate"] * 100,
        ns["post_intervention_noshow_rate"] * 100,
        summary["session_recommender"]["precision_at_5"] * 100,
        summary["networking_recommender"]["acceptance_rate"] * 100,
    ]
    bar_cols = ["#EF4444", "#10B981", "#4F46E5", "#8B5CF6"]
    bars = ax.bar(metrics_labels, metrics_vals, color=bar_cols, width=0.52)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Operational & AI Performance KPIs Across Event Lifecycle", fontweight="bold")
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}%", ha="center", fontweight="bold")
    p = CHARTS_DIR / "fig_09_kpi_impact.png"
    plt.tight_layout(); plt.savefig(p, dpi=200); plt.close(fig)
    created.append(p)

    return created


def main() -> None:
    ensure_directories()
    p1 = build_flowchart()
    p2 = build_architecture()
    charts = build_ml_charts()
    print("Generated diagrams & charts:", [str(x.name) for x in [p1, p2, *charts]])


if __name__ == "__main__":
    main()

