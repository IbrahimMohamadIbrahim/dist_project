"""Generate all 8 publication-quality matplotlib PNG charts at 200 DPI in results/charts/."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = ROOT / "results" / "report_tables"
CHARTS_DIR = ROOT / "results" / "charts"
SCREENSHOTS_DIR = ROOT / "results" / "screenshots"

MODE_COLORS = {
    "sequential": "#4C72B0",
    "multicore": "#55A868",
    "distributed": "#C44E52",
}
PROB_COLORS = {
    "kmeans": "#1f77b4",
    "graph": "#2ca02c",
    "montecarlo": "#d62728",
}
PROB_LABELS = {
    "kmeans": "K-Means (100k)",
    "graph": "Graph (3k)",
    "montecarlo": "Monte Carlo (1M)",
}


def _bar_labels(ax: plt.Axes, bars, fmt: str = "{:.2f}", fontsize: int = 8, yerr: np.ndarray | None = None) -> None:
    for i, b in enumerate(bars):
        h = b.get_height()
        top = h + (float(yerr[i]) if yerr is not None else 0.0)
        ax.annotate(
            fmt.format(h),
            xy=(b.get_x() + b.get_width() / 2.0, top),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=fontsize,
            fontweight="bold",
            bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=0.5),
        )


def make_fig1() -> Path:
    df = pd.read_csv(TABLES_DIR / "mode_scheduling_comparison.csv")
    # Dynamic scheduling (or sequential which only has dynamic)
    sub = df[(df["mode"] == "sequential") | ((df["scheduling"] == "dynamic") & (~df["load_balanced"]))]

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.3), dpi=200)
    problems = ["kmeans", "graph", "montecarlo"]
    modes = ["sequential", "multicore", "distributed"]
    mode_labels = ["Sequential", "Multicore\n(4w, Dyn)", "Distributed\n(4w, Dyn)"]

    for ax, prob in zip(axes, problems):
        p_df = sub[sub["problem"] == prob].set_index("mode").reindex(modes)
        means = p_df["exec_mean"].to_numpy()
        stds = p_df["exec_std"].to_numpy()
        colors = [MODE_COLORS[m] for m in modes]
        bars = ax.bar(mode_labels, means, yerr=stds, capsize=4, color=colors, edgecolor="#222", linewidth=0.7, alpha=0.92)
        _bar_labels(ax, bars, fmt="{:.3f}s", fontsize=8, yerr=stds)
        ax.set_title(f"{PROB_LABELS[prob]}", fontsize=10.5, fontweight="bold")
        ax.set_ylabel("Mean Execution Time (s)", fontsize=9)
        ax.set_xlabel("Execution Mode", fontsize=9)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.set_ylim(0, max(means + stds) * 1.22)

    handles = [mpatches.Patch(color=MODE_COLORS[m], label=m.capitalize()) for m in modes]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.94), frameon=True, fontsize=9)
    fig.suptitle(
        "Figure 1: Mean Execution Time by Mode Across K-Means, Graph, and Monte Carlo (Mean ± SD, 3 Reps)",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    out = CHARTS_DIR / "fig1_exec_time_by_problem.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def make_fig2() -> Path:
    df = pd.read_csv(TABLES_DIR / "worker_scaling.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6), dpi=200)

    workers = [1, 2, 4]
    ax1.plot(workers, workers, "k--", linewidth=1.6, label="Ideal Speedup (y = n)")
    ax2.plot(workers, [1.0, 1.0, 1.0], "k--", linewidth=1.6, label="Ideal Efficiency (1.0)")

    markers = {"multicore": "o", "distributed": "s"}
    linestyles = {"multicore": "-", "distributed": "--"}

    for prob in ["kmeans", "graph", "montecarlo"]:
        for mode in ["multicore", "distributed"]:
            sub = df[(df["problem"] == prob) & (df["mode"] == mode)].sort_values("num_workers")
            lbl = f"{prob.capitalize()} ({mode.capitalize()})"
            ax1.plot(
                sub["num_workers"],
                sub["speedup_mean"],
                color=PROB_COLORS[prob],
                marker=markers[mode],
                linestyle=linestyles[mode],
                linewidth=2.0,
                markersize=6,
                label=lbl,
            )
            ax2.plot(
                sub["num_workers"],
                sub["efficiency_mean"],
                color=PROB_COLORS[prob],
                marker=markers[mode],
                linestyle=linestyles[mode],
                linewidth=2.0,
                markersize=6,
                label=lbl,
            )

    ax1.set_title("Parallel Speedup S(n) vs. Workers", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Number of Workers (n)", fontsize=9.5)
    ax1.set_ylabel("Speedup S(n) = T_seq / T_n", fontsize=9.5)
    ax1.set_xticks(workers)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(fontsize=7.8, loc="upper left")

    ax2.set_title("Parallel Efficiency E(n) = S(n) / n vs. Workers", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Number of Workers (n)", fontsize=9.5)
    ax2.set_ylabel("Efficiency E(n) (ratio)", fontsize=9.5)
    ax2.set_xticks(workers)
    ax2.set_ylim(0, 1.12)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(fontsize=7.8, loc="upper right")

    fig.suptitle(
        "Figure 2: Worker Scaling (1, 2, 4 Workers, Dynamic Scheduling) — K-Means, Graph, and Monte Carlo",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = CHARTS_DIR / "fig2_speedup_efficiency.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def make_fig3() -> Path:
    df = pd.read_csv(TABLES_DIR / "chunk_size_study.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.8), dpi=200)

    linestyles = {"sequential": ":", "multicore": "-", "distributed": "--"}
    markers = {"sequential": "^", "multicore": "o", "distributed": "s"}

    for prob in ["kmeans", "graph", "montecarlo"]:
        for mode in ["sequential", "multicore", "distributed"]:
            sub = df[(df["problem"] == prob) & (df["mode"] == mode)].sort_values("chunk_size")
            lbl = f"{prob.capitalize()} ({mode})"
            ax1.plot(
                sub["chunk_size"],
                sub["exec_mean"],
                color=PROB_COLORS[prob],
                linestyle=linestyles[mode],
                marker=markers[mode],
                linewidth=1.8,
                markersize=5.5,
                label=lbl,
            )
            ax2.plot(
                sub["chunk_size"],
                sub["comm_mean"].clip(lower=1e-4),
                color=PROB_COLORS[prob],
                linestyle=linestyles[mode],
                marker=markers[mode],
                linewidth=1.8,
                markersize=5.5,
                label=lbl,
            )

    for ax in (ax1, ax2):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([100, 1000, 10000, 50000])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel("Chunk Size (items/tasks, log scale)", fontsize=9.5)
        ax.grid(True, which="both", linestyle="--", alpha=0.35)

    ax1.set_title("Mean Execution Time vs. Chunk Size", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Mean Execution Time (s, log scale)", fontsize=9.5)

    ax2.set_title("Estimated Comm. Overhead (exec - compute) vs. Chunk Size", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Estimated Comm. Overhead (s, log scale)", fontsize=9.5)

    handles, labels = ax2.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.935), fontsize=7.4, frameon=True)
    fig.suptitle(
        "Figure 3: Chunk Size Sensitivity (100–50,000) Across All Problems & Modes (comm_overhead_est_s is an estimate)",
        fontsize=11.0,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.85])
    out = CHARTS_DIR / "fig3_chunk_size.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def make_fig4() -> Path:
    df = pd.read_csv(TABLES_DIR / "ram_cpu_summary.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=200)

    problems = ["kmeans", "graph", "montecarlo"]
    modes = ["sequential", "multicore", "distributed"]
    x = np.arange(len(problems))
    width = 0.25

    for idx, mode in enumerate(modes):
        sub = df[df["mode"] == mode].set_index("problem").reindex(problems)
        offset = (idx - 1) * width
        b1 = ax1.bar(
            x + offset,
            sub["ram_mean"],
            width,
            label=mode.capitalize(),
            color=MODE_COLORS[mode],
            edgecolor="#222",
            linewidth=0.7,
        )
        _bar_labels(ax1, b1, fmt="{:.0f}", fontsize=7.5)

        b2 = ax2.bar(
            x + offset,
            sub["cpu_mean"],
            width,
            label=mode.capitalize(),
            color=MODE_COLORS[mode],
            edgecolor="#222",
            linewidth=0.7,
        )
        _bar_labels(ax2, b2, fmt="{:.1f}%", fontsize=7.5)

    for ax in (ax1, ax2):
        ax.set_xticks(x)
        ax.set_xticklabels([PROB_LABELS[p] for p in problems], fontsize=9)
        ax.set_xlabel("Benchmark Problem", fontsize=9.5)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    ax1.set_title("Mean Peak RAM Usage by Problem & Mode", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Mean Peak RAM (MB)", fontsize=9.5)
    ax1.set_ylim(0, df["ram_mean"].max() * 1.18)

    ax2.set_title("Mean CPU Utilization by Problem & Mode", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Mean CPU Utilization (%)", fontsize=9.5)
    ax2.set_ylim(0, 112)

    handles = [mpatches.Patch(color=MODE_COLORS[m], label=m.capitalize()) for m in modes]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.935), fontsize=9, frameon=True)
    fig.suptitle(
        "Figure 4: Resource Utilization (Peak RAM & Average CPU %) Across All 207 Benchmark Runs",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    out = CHARTS_DIR / "fig4_ram_cpu.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def make_fig5() -> Path:
    df = pd.read_csv(ROOT / "results" / "load_balancing_results.csv")
    strategies = df["strategy"].tolist()
    labels = [s.upper() if s == "lpt" else s.capitalize() for s in strategies]
    colors = ["#C44E52", "#55A868", "#4C72B0"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.2, 4.2), dpi=200)

    b1 = ax1.bar(labels, df["wall_time"], color=colors, edgecolor="#222", linewidth=0.7)
    _bar_labels(ax1, b1, fmt="{:.2f}s", fontsize=8.5)
    ax1.set_title("Wall Time (Makespan)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Wall Time (s)", fontsize=9)
    ax1.set_xlabel("Scheduling Strategy", fontsize=9)
    ax1.set_ylim(0, df["wall_time"].max() * 1.20)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    b2 = ax2.bar(labels, df["imbalance"], color=colors, edgecolor="#222", linewidth=0.7)
    _bar_labels(ax2, b2, fmt="{:.3f}", fontsize=8.5)
    ax2.axhline(1.0, color="gray", linestyle="--", linewidth=1.2, label="Ideal (1.000)")
    ax2.set_title("Load Imbalance Ratio (Max / Mean)", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Imbalance Ratio", fontsize=9)
    ax2.set_xlabel("Scheduling Strategy", fontsize=9)
    ax2.set_ylim(0, df["imbalance"].max() * 1.22)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8)

    b3 = ax3.bar(labels, df["idle_pct"], color=colors, edgecolor="#222", linewidth=0.7)
    _bar_labels(ax3, b3, fmt="{:.2f}%", fontsize=8.5)
    ax3.set_title("Worker Idle Percentage", fontsize=10.5, fontweight="bold")
    ax3.set_ylabel("Worker Idle Time (%)", fontsize=9)
    ax3.set_xlabel("Scheduling Strategy", fontsize=9)
    ax3.set_ylim(0, df["idle_pct"].max() * 1.20)
    ax3.grid(axis="y", linestyle="--", alpha=0.4)

    handles = [mpatches.Patch(color=c, label=lbl) for c, lbl in zip(colors, labels)]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.93), fontsize=9)
    fig.suptitle(
        "Figure 5: Graph Workload Load Balancing — Static vs. LPT vs. Dynamic (4 Workers)",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    out = CHARTS_DIR / "fig5_load_balancing.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def make_fig6() -> Path:
    ft_df = pd.read_csv(ROOT / "results" / "fault_tolerance_results.csv")
    tasks_df = pd.read_csv(TABLES_DIR / "fault_tolerance_tasks.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=200)

    # Panel 1: Tasks per worker (Rep 1) showing completed vs rescheduled + killed worker
    workers = sorted(tasks_df["worker_id"].unique().tolist(), key=lambda x: str(x))
    comp_counts = [
        int(((tasks_df["worker_id"] == w) & (tasks_df["status"] == "completed")).sum())
        for w in workers
    ]
    resched_counts = [
        int(((tasks_df["worker_id"] == w) & (tasks_df["status"] == "rescheduled")).sum())
        for w in workers
    ]
    # Include the killed worker explicitly on the x-axis with 0 completed tasks after kill
    victim_label = f"Killed\n(:{ft_df.loc[0, 'victim_worker'].split(':')[-1]})"
    def _short_w(w: str) -> str:
        s = str(w)
        if s.startswith("tcp://"):
            return f"Worker\n(:{s.split(':')[-1]})"
        return f"Worker {s}"
    x_labels = [_short_w(w) for w in workers] + [victim_label]
    comp_plot = comp_counts + [0]
    resched_plot = resched_counts + [0]

    x = np.arange(len(x_labels))
    b1 = ax1.bar(x, comp_plot, color="#4C72B0", edgecolor="#222", linewidth=0.7, label="Completed Normally")
    b2 = ax1.bar(
        x,
        resched_plot,
        bottom=comp_plot,
        color="#DD8452",
        edgecolor="#222",
        linewidth=0.7,
        label="Rescheduled After Crash",
    )
    # Mark killed worker bar
    ax1.bar([len(x_labels) - 1], [0.15], color="#C44E52", edgecolor="#222", hatch="//", label="Killed Mid-Run (os._exit)")
    for i, (c, r) in enumerate(zip(comp_plot, resched_plot)):
        tot = c + r
        if i == len(x_labels) - 1:
            ax1.text(i, 0.3, "KILLED\n(0 final)", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#C44E52")
        else:
            lbl = f"{tot}" if r == 0 else f"{tot}\n(+{r} resch.)"
            ax1.text(i, tot + 0.15, lbl, ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels, fontsize=8.5)
    ax1.set_ylabel("Task Count (20 total chunks)", fontsize=9.5)
    ax1.set_xlabel("Dask Worker Process", fontsize=9.5)
    ax1.set_title("Rep 1 Task Distribution & Rescheduling (2 Rescheduled)", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0, max([c + r for c, r in zip(comp_plot, resched_plot)]) + 2.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(fontsize=7.8, loc="upper right")

    # Panel 2: Recovery wall time across 3 repetitions
    reps = [f"Rep {int(r)}" for r in ft_df["repetition"]]
    rec_times = ft_df["recovery_wall_time_s"].to_numpy()
    mean_rec = float(rec_times.mean())
    b3 = ax2.bar(reps, rec_times, color="#55A868", edgecolor="#222", linewidth=0.7, width=0.5, label="Recovery Wall Time (s)")
    _bar_labels(ax2, b3, fmt="{:.2f}s", fontsize=9)
    ax2.axhline(mean_rec, color="#C44E52", linestyle="--", linewidth=1.6, label=f"Mean = {mean_rec:.2f}s")
    ax2.set_title("Recovery Wall Time Across 3 Repetitions (All Verified)", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Wall Time (s)", fontsize=9.5)
    ax2.set_xlabel("Experiment Repetition (4 Workers, 400k Paths)", fontsize=9.5)
    ax2.set_ylim(0, max(rec_times) * 1.25)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8.5, loc="lower right")

    fig.suptitle(
        "Figure 6: Dask Distributed Fault Tolerance — Worker Crash, Task Rescheduling & Recovery (Monte Carlo)",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = CHARTS_DIR / "fig6_fault_tolerance.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def make_fig7() -> Path:
    df_stat = pd.read_csv(TABLES_DIR / "timeline_static.csv")
    df_lpt = pd.read_csv(TABLES_DIR / "timeline_lpt.csv")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.0, 5.4), dpi=200, sharex=True)
    workers = ["worker-0", "worker-1", "worker-2", "worker-3"]
    phase_colors = {"bfs": "#4C72B0", "pr": "#55A868", "deg": "#DD8452"}

    def _plot_timeline(ax: plt.Axes, df: pd.DataFrame, title: str) -> None:
        # Normalize start_time so first task starts at 0.0
        t0 = float(df["start_time"].min())
        for w_idx, w in enumerate(workers):
            sub = df[df["worker_id"] == w]
            for _, row in sub.iterrows():
                tid = str(row["task_id"])
                phase = "bfs" if tid.startswith("bfs") else ("pr" if tid.startswith("pr") else "deg")
                ax.broken_barh(
                    [(row["start_time"] - t0, max(row["duration"], 0.0015))],
                    (w_idx - 0.35, 0.7),
                    facecolors=phase_colors[phase],
                    edgecolors="none",
                    alpha=0.88,
                )
        makespan = float(df["end_time"].max() - t0)
        ax.axvline(makespan, color="#C44E52", linestyle="--", linewidth=1.4, label=f"Makespan = {makespan:.3f}s")
        ax.set_yticks(range(len(workers)))
        ax.set_yticklabels(workers, fontsize=9)
        ax.set_ylabel("Worker", fontsize=9.5)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        ax.legend(loc="upper right", fontsize=8.5)

    _plot_timeline(ax1, df_stat, "Static Contiguous Partitioning (Unbalanced — Hub Straggler on worker-0)")
    _plot_timeline(ax2, df_lpt, "Static LPT Load-Balanced Partitioning (Degree-Weighted Bin-Packing)")
    ax2.set_xlabel("Elapsed Task Time (s)", fontsize=9.5)

    handles = [
        mpatches.Patch(color=phase_colors["bfs"], label="BFS Sources"),
        mpatches.Patch(color=phase_colors["pr"], label="PageRank Iterations"),
        mpatches.Patch(color=phase_colors["deg"], label="Degree Centrality"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.94), fontsize=9)
    fig.suptitle(
        "Figure 7: Graph Processing Worker Timeline (Multicore, 4 Workers, 3,000 Nodes) — Static vs. LPT",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    out = CHARTS_DIR / "fig7_worker_timeline.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def make_fig8() -> Path:
    imgs = [
        ("01_configure_run.png", "(a) Configure & Run"),
        ("02_live_monitor.png", "(b) Live Monitor (Distributed Run)"),
        ("03_results_charts.png", "(c) Results & Charts"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=200)
    for ax, (fname, title) in zip(axes, imgs):
        im = Image.open(SCREENSHOTS_DIR / fname)
        ax.imshow(im)
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.axis("off")

    fig.suptitle(
        "Figure 8: Streamlit Desktop Application — Configure & Run, Live Monitor, and Results & Export",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out = CHARTS_DIR / "fig8_gui.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def generate_all_charts() -> list[Path]:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    paths = [
        make_fig1(),
        make_fig2(),
        make_fig3(),
        make_fig4(),
        make_fig5(),
        make_fig6(),
        make_fig7(),
        make_fig8(),
    ]
    print("Generated 8 charts at 200 DPI:", [p.name for p in paths])
    return paths


if __name__ == "__main__":
    generate_all_charts()
