"""Generate publication-quality evaluation charts from experiment reports."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
CHARTS_DIR = REPORTS_DIR / "charts"

STRATEGY_ORDER = ["zero_shot", "few_shot", "structured_istqb"]
STRATEGY_LABELS = {
    "zero_shot": "Zero-Shot",
    "few_shot": "Few-Shot",
    "structured_istqb": "Structured ISTQB",
}
STRATEGY_COLORS = {
    "zero_shot": "#4C78A8",
    "few_shot": "#F58518",
    "structured_istqb": "#54A24B",
}
REFERENCE_COLOR = "#2F3E46"


def apply_clean_style(ax: plt.Axes) -> None:
    """Apply consistent minimalist academic styling to matplotlib axes."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CCCCCC")
    ax.spines["bottom"].set_color("#CCCCCC")
    ax.yaxis.grid(True, linestyle="--", alpha=0.45, color="#BDBDBD")
    ax.set_axisbelow(True)


def add_bar_labels(ax: plt.Axes, bars, fmt: str = "{:.1f}%", offset: float = 1.5) -> None:
    """Place crisp value annotations above bars."""
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            fmt.format(height),
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, offset),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#222222",
        )


def plot_quality_metrics(summary_df: pd.DataFrame) -> Path:
    """Chart 1: Core SQA Quality Metrics across the 3 prompt strategies."""
    metrics = [
        ("req_coverage_pct", "Coarse REQ\nCoverage"),
        ("avg_checkpoint_recall_pct", "37-Checkpoint\nRecall (Avg)"),
        ("avg_bva_recall_pct", "20-BVA\nRecall (Avg)"),
        ("technical_accuracy_pct", "Technical\nAccuracy"),
        ("hallucination_rate_pct", "Hallucination\nRate (Lower=Better)"),
    ]

    x = np.arange(len(metrics))
    width = 0.25

    fig, ax = plt.subplots(figsize=(11, 5.6), dpi=300)
    apply_clean_style(ax)

    for idx, strategy in enumerate(STRATEGY_ORDER):
        row = summary_df[summary_df["strategy"] == strategy].iloc[0]
        vals = [float(row[col]) for col, _ in metrics]
        bars = ax.bar(
            x + (idx - 1) * width,
            vals,
            width,
            label=STRATEGY_LABELS[strategy],
            color=STRATEGY_COLORS[strategy],
            edgecolor="white",
            linewidth=0.8,
        )
        add_bar_labels(ax, bars, fmt="{:.1f}%", offset=3)

    ax.set_title(
        "Core Software Quality Metrics by Prompt Strategy (gpt-4o-mini, T=0.3)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.set_ylabel("Percentage (%)", fontsize=10.5)
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metrics], fontsize=9.5)
    ax.set_ylim(0, 114)
    ax.legend(frameon=False, loc="upper right", ncol=3, fontsize=9.5)

    out_path = CHARTS_DIR / "01_quality_metrics_comparison.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    return out_path


def plot_rtm_depth(rtm_df: pd.DataFrame) -> Path:
    """Chart 2: Requirement-level depth — Reference Checkpoints vs. Generated Tests."""
    req_ids = rtm_df["req_id"].tolist()
    x = np.arange(len(req_ids))
    width = 0.20

    fig, ax = plt.subplots(figsize=(11.5, 5.6), dpi=300)
    apply_clean_style(ax)

    ref_bars = ax.bar(
        x - 1.5 * width,
        rtm_df["reference_checkpoints"],
        width,
        label="Reference Target (37 Total)",
        color=REFERENCE_COLOR,
        edgecolor="white",
        linewidth=0.8,
    )
    add_bar_labels(ax, ref_bars, fmt="{:.0f}", offset=2)

    offsets = [-0.5, 0.5, 1.5]
    for offset, strategy in zip(offsets, STRATEGY_ORDER):
        col = f"{strategy}_avg_tests"
        bars = ax.bar(
            x + offset * width,
            rtm_df[col],
            width,
            label=f"{STRATEGY_LABELS[strategy]} (Avg/Run)",
            color=STRATEGY_COLORS[strategy],
            edgecolor="white",
            linewidth=0.8,
        )
        add_bar_labels(ax, bars, fmt="{:.1f}", offset=2)

    ax.set_title(
        "Requirement Traceability Depth: Reference Checkpoints vs. Average Generated Tests",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    ax.set_ylabel("Number of Test Cases / Checkpoints", fontsize=10.5)
    ax.set_xticks(x)
    ax.set_xticklabels(req_ids, fontsize=10)
    ax.set_ylim(0, 9.4)
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=9.5)

    out_path = CHARTS_DIR / "02_rtm_depth_vs_reference.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    return out_path


def plot_structural_tradeoffs(summary_df: pd.DataFrame) -> Path:
    """Chart 3: Structural Completeness, Labeling, Union Recall, and Clean Rate Trade-offs."""
    metrics = [
        ("union_checkpoint_recall_pct", "Union Recall\n(3 Runs Combined)"),
        ("preconditions_filled_pct", "Preconditions\nFilled Rate"),
        ("boundary_label_pct", "Explicit 'boundary'\nLabel Usage"),
        ("fully_clean_rate_pct", "Fully Clean Rate\n(Accurate & Grounded)"),
    ]

    x = np.arange(len(metrics))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=300)
    apply_clean_style(ax)

    for idx, strategy in enumerate(STRATEGY_ORDER):
        row = summary_df[summary_df["strategy"] == strategy].iloc[0]
        vals = [float(row[col]) for col, _ in metrics]
        bars = ax.bar(
            x + (idx - 1) * width,
            vals,
            width,
            label=STRATEGY_LABELS[strategy],
            color=STRATEGY_COLORS[strategy],
            edgecolor="white",
            linewidth=0.8,
        )
        add_bar_labels(ax, bars, fmt="{:.1f}%", offset=3)

    ax.set_title(
        "Strategy Trade-Offs: Coverage Depth, Structural Completeness & Cleanliness",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    ax.set_ylabel("Percentage (%)", fontsize=10.5)
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metrics], fontsize=9.5)
    ax.set_ylim(0, 115)
    ax.legend(frameon=False, loc="upper center", ncol=3, fontsize=9.5)

    out_path = CHARTS_DIR / "03_structural_tradeoffs.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    return out_path


def plot_repeatability_and_efficiency(
    summary_df: pd.DataFrame,
    per_run_df: pd.DataFrame,
) -> Path:
    """Chart 4: Two-panel chart showing Repeatability across 3 runs & Token/Latency Cost."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2), dpi=300)

    # Panel 1: Per-run test case counts (Repeatability)
    apply_clean_style(ax1)
    runs = [1, 2, 3]
    x1 = np.arange(len(STRATEGY_ORDER))
    width = 0.23
    run_shades = ["#8FB3D9", "#4C78A8", "#2B4C7E"]

    for r_idx, run_num in enumerate(runs):
        vals = []
        for strategy in STRATEGY_ORDER:
            sub = per_run_df[
                (per_run_df["strategy"] == strategy) & (per_run_df["run"] == run_num)
            ]
            vals.append(int(sub["test_case_count"].iloc[0]))
        bars = ax1.bar(
            x1 + (r_idx - 1) * width,
            vals,
            width,
            label=f"Run {run_num}",
            color=run_shades[r_idx],
            edgecolor="white",
        )
        add_bar_labels(ax1, bars, fmt="{:.0f}", offset=2)

    cv_labels = []
    for strategy in STRATEGY_ORDER:
        cv = float(summary_df[summary_df["strategy"] == strategy]["repeatability_cv_pct"].iloc[0])
        cv_labels.append(f"{STRATEGY_LABELS[strategy]}\n(CV = {cv:.1f}%)")

    ax1.set_title("Repeatability: Test Case Count per Run", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_ylabel("Generated Test Cases", fontsize=10)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(cv_labels, fontsize=9.5)
    ax1.set_ylim(0, 25)
    ax1.legend(frameon=False, loc="upper left", ncol=3, fontsize=9)

    # Panel 2: Average Tokens & Average Latency
    apply_clean_style(ax2)
    x2 = np.arange(len(STRATEGY_ORDER))
    avg_tokens = [
        float(summary_df[summary_df["strategy"] == s]["avg_tokens"].iloc[0])
        for s in STRATEGY_ORDER
    ]
    avg_latency = [
        float(summary_df[summary_df["strategy"] == s]["avg_latency_sec"].iloc[0])
        for s in STRATEGY_ORDER
    ]
    total_costs = [
        float(summary_df[summary_df["strategy"] == s]["total_cost_usd"].iloc[0])
        for s in STRATEGY_ORDER
    ]

    bar_colors = [STRATEGY_COLORS[s] for s in STRATEGY_ORDER]
    tok_bars = ax2.bar(
        x2,
        avg_tokens,
        width=0.5,
        color=bar_colors,
        alpha=0.85,
        edgecolor="white",
        label="Avg Total Tokens",
    )
    for bar, tok, cost in zip(tok_bars, avg_tokens, total_costs):
        ax2.annotate(
            f"{tok:,.0f} tok\n(${cost:.4f} / 3 runs)",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#222222",
        )

    ax2.set_title("Efficiency: Avg Token Usage & Latency per Run", fontsize=11.5, fontweight="bold", pad=10)
    ax2.set_ylabel("Average Total Tokens", fontsize=10)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([STRATEGY_LABELS[s] for s in STRATEGY_ORDER], fontsize=9.5)
    ax2.set_ylim(0, 5200)

    ax2_twin = ax2.twinx()
    ax2_twin.spines["top"].set_visible(False)
    ax2_twin.spines["left"].set_visible(False)
    ax2_twin.spines["right"].set_color("#999999")
    ax2_twin.plot(
        x2,
        avg_latency,
        color="#D62728",
        marker="o",
        linewidth=2.2,
        markersize=7,
        label="Avg Latency (s)",
    )
    for xi, lat in zip(x2, avg_latency):
        ax2_twin.annotate(
            f"{lat:.1f}s",
            xy=(xi, lat),
            xytext=(0, -16),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#B01E1E",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#D62728", alpha=0.85),
        )
    ax2_twin.set_ylabel("Average Latency (seconds)", fontsize=10, color="#B01E1E")
    ax2_twin.set_ylim(0, 32)
    ax2_twin.tick_params(axis="y", colors="#B01E1E")

    # Combined legend for panel 2
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, frameon=False, loc="upper left", fontsize=8.5)

    out_path = CHARTS_DIR / "04_repeatability_and_efficiency.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    return out_path


def main() -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_df = pd.read_csv(REPORTS_DIR / "final_eval_summary.csv")
    rtm_df = pd.read_csv(REPORTS_DIR / "rtm_matrix.csv")
    per_run_df = pd.read_csv(REPORTS_DIR / "checkpoint_recall_per_run.csv")

    generated = [
        plot_quality_metrics(summary_df),
        plot_rtm_depth(rtm_df),
        plot_structural_tradeoffs(summary_df),
        plot_repeatability_and_efficiency(summary_df, per_run_df),
    ]
    for path in generated:
        print(f"Saved chart: {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
