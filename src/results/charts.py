"""Four required performance charts (Plotly for Streamlit + Matplotlib for PDF/Notebook)."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.common.models import ExperimentResult, TaskRecord


def results_to_dataframe(results: Sequence[ExperimentResult]) -> pd.DataFrame:
    """Convert a sequence of ExperimentResult objects into a flat summary DataFrame."""
    if not results:
        return pd.DataFrame()
    return pd.DataFrame([r.to_summary_dict() for r in results])


def chart_execution_time_modes(df: pd.DataFrame) -> go.Figure:
    """Chart 1: Execution time of the three modes (averaged across repetitions)."""
    if df.empty:
        return go.Figure().update_layout(title="1. Execution Time by Mode (No data yet)")
    agg = (
        df.groupby(["problem", "mode"], as_index=False)
        .agg(
            mean_time=("execution_time_s", "mean"),
            std_time=("execution_time_s", "std"),
            compute_time=("compute_time_s", "mean"),
            comm_overhead=("comm_overhead_est_s", "mean"),
        )
        .fillna(0.0)
    )
    fig = px.bar(
        agg,
        x="mode",
        y="mean_time",
        color="mode",
        facet_col="problem" if agg["problem"].nunique() > 1 else None,
        error_y="std_time",
        text_auto=".3f",
        title="1. Execution Time Comparison Across Modes",
        labels={"mode": "Execution Mode", "mean_time": "Execution Time (s)"},
        color_discrete_map={
            "sequential": "#636EFA",
            "multicore": "#00CC96",
            "distributed": "#EF553B",
        },
    )
    fig.update_layout(template="plotly_white", showlegend=False)
    return fig


def chart_speedup_efficiency(df: pd.DataFrame) -> go.Figure:
    """Chart 2: Speedup S(n) and Efficiency E(n) vs number of workers."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Speedup S(n) = T₁ / Tₙ", "Parallel Efficiency E(n) = S(n) / n"),
    )
    if df.empty:
        return fig.update_layout(title="2. Speedup & Efficiency vs Workers (No data yet)")

    par_df = df[df["mode"] != "sequential"]
    if par_df.empty:
        par_df = df

    agg = (
        par_df.groupby(["mode", "num_workers"], as_index=False)
        .agg(speedup=("speedup", "mean"), efficiency=("efficiency", "mean"))
        .sort_values("num_workers")
    )

    colors = {"sequential": "#636EFA", "multicore": "#00CC96", "distributed": "#EF553B"}
    for mode_name, grp in agg.groupby("mode"):
        c = colors.get(str(mode_name), "#AB63FA")
        fig.add_trace(
            go.Scatter(
                x=grp["num_workers"],
                y=grp["speedup"],
                mode="lines+markers",
                name=f"{mode_name} (S)",
                line=dict(color=c, width=2.5),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=grp["num_workers"],
                y=grp["efficiency"],
                mode="lines+markers",
                name=f"{mode_name} (E)",
                line=dict(color=c, width=2.5, dash="dot"),
            ),
            row=1,
            col=2,
        )

    # Ideal speedup & efficiency reference lines
    workers_sorted = sorted(agg["num_workers"].unique())
    if workers_sorted:
        fig.add_trace(
            go.Scatter(
                x=workers_sorted,
                y=workers_sorted,
                mode="lines",
                name="Ideal Speedup",
                line=dict(color="gray", dash="dash"),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=workers_sorted,
                y=[1.0] * len(workers_sorted),
                mode="lines",
                name="Ideal Efficiency (1.0)",
                line=dict(color="gray", dash="dash"),
            ),
            row=1,
            col=2,
        )

    fig.update_xaxes(title_text="Number of Workers (n)", row=1, col=1)
    fig.update_xaxes(title_text="Number of Workers (n)", row=1, col=2)
    fig.update_yaxes(title_text="Speedup S(n)", row=1, col=1)
    fig.update_yaxes(title_text="Efficiency E(n)", row=1, col=2)
    fig.update_layout(
        title="2. Speedup and Parallel Efficiency vs Number of Workers",
        template="plotly_white",
    )
    return fig


def chart_chunk_size_effect(df: pd.DataFrame) -> go.Figure:
    """Chart 3: Effect of chunk size on total execution time."""
    if df.empty:
        return go.Figure().update_layout(title="3. Effect of Chunk Size on Execution Time (No data yet)")
    agg = (
        df.groupby(["mode", "chunk_size"], as_index=False)
        .agg(mean_time=("execution_time_s", "mean"))
        .sort_values("chunk_size")
    )
    fig = px.line(
        agg,
        x="chunk_size",
        y="mean_time",
        color="mode",
        markers=True,
        log_x=True,
        title="3. Effect of Chunk Size on Total Execution Time",
        labels={"chunk_size": "Chunk Size (log scale)", "mean_time": "Execution Time (s)"},
        color_discrete_map={
            "sequential": "#636EFA",
            "multicore": "#00CC96",
            "distributed": "#EF553B",
        },
    )
    fig.update_layout(template="plotly_white")
    return fig


def chart_worker_timeline(
    task_records: Sequence[TaskRecord],
    title: str = "4. Worker Timeline (Task Utilization & Load Balance)",
    max_tasks: int = 250,
) -> go.Figure:
    """Chart 4: Worker timeline showing which worker ran which task and when."""
    if not task_records:
        return go.Figure().update_layout(title=f"{title} (No task records)")

    records = list(task_records[:max_tasks])
    fig = go.Figure()
    status_colors = {
        "completed": "#00CC96",
        "rescheduled": "#FFA15A",
        "failed": "#EF553B",
    }
    workers = sorted({r.worker_id for r in records})

    for status_name in ("completed", "rescheduled", "failed"):
        subset = [r for r in records if r.status == status_name]
        if not subset:
            continue
        fig.add_trace(
            go.Bar(
                y=[r.worker_id for r in subset],
                x=[max(r.duration, 1e-4) for r in subset],
                base=[r.start_time for r in subset],
                orientation="h",
                name=status_name,
                marker_color=status_colors.get(status_name, "#636EFA"),
                text=[r.task_id for r in subset],
                hovertemplate=(
                    "Task: %{text}<br>"
                    "Worker: %{y}<br>"
                    "Start: %{base:.4f}s<br>"
                    "Duration: %{x:.4f}s<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title=title,
        barmode="overlay",
        xaxis_title="Elapsed Time (s)",
        yaxis_title="Worker",
        yaxis=dict(categoryorder="array", categoryarray=workers),
        template="plotly_white",
    )
    return fig


def save_matplotlib_charts(
    df: pd.DataFrame,
    task_records: Sequence[TaskRecord],
    out_dir: str | Path,
) -> dict[str, Path]:
    """Render the 4 charts as PNG files using Matplotlib (for PDF report & offline viewing)."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # 1. Execution time by mode
    p1 = out_path / "chart1_modes.png"
    fig, ax = plt.subplots(figsize=(7, 4))
    if not df.empty:
        agg = df.groupby("mode")["execution_time_s"].mean()
        agg.plot(kind="bar", ax=ax, color=["#636EFA", "#00CC96", "#EF553B"][: len(agg)])
        ax.set_ylabel("Execution Time (s)")
        ax.set_xlabel("Execution Mode")
        ax.set_title("1. Execution Time of the Three Modes")
        ax.grid(axis="y", alpha=0.3)
    else:
        ax.text(0.5, 0.5, "No Data", ha="center", va="center")
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    paths["chart1"] = p1

    # 2. Speedup and Efficiency
    p2 = out_path / "chart2_speedup_efficiency.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4))
    par_df = df[df["mode"] != "sequential"] if not df.empty else df
    if not par_df.empty:
        for mode_name, grp in par_df.groupby("mode"):
            g = grp.groupby("num_workers")[["speedup", "efficiency"]].mean().sort_index()
            ax1.plot(g.index, g["speedup"], marker="o", label=str(mode_name))
            ax2.plot(g.index, g["efficiency"], marker="s", label=str(mode_name))
        ws = sorted(par_df["num_workers"].unique())
        ax1.plot(ws, ws, "k--", alpha=0.5, label="Ideal")
        ax2.plot(ws, [1.0] * len(ws), "k--", alpha=0.5, label="Ideal")
        ax1.legend()
        ax2.legend()
    ax1.set_title("Speedup S(n)")
    ax1.set_xlabel("Workers (n)")
    ax1.set_ylabel("S(n)")
    ax1.grid(alpha=0.3)
    ax2.set_title("Parallel Efficiency E(n)")
    ax2.set_xlabel("Workers (n)")
    ax2.set_ylabel("E(n)")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    paths["chart2"] = p2

    # 3. Chunk size effect
    p3 = out_path / "chart3_chunk_size.png"
    fig, ax = plt.subplots(figsize=(7, 4))
    if not df.empty:
        for mode_name, grp in df.groupby("mode"):
            g = grp.groupby("chunk_size")["execution_time_s"].mean().sort_index()
            ax.plot(g.index, g.values, marker="o", label=str(mode_name))
        ax.set_xscale("log")
        ax.set_xlabel("Chunk Size (log scale)")
        ax.set_ylabel("Execution Time (s)")
        ax.set_title("3. Effect of Chunk Size on Execution Time")
        ax.legend()
        ax.grid(alpha=0.3)
    else:
        ax.text(0.5, 0.5, "No Data", ha="center", va="center")
    fig.tight_layout()
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    paths["chart3"] = p3

    # 4. Worker timeline
    p4 = out_path / "chart4_worker_timeline.png"
    fig, ax = plt.subplots(figsize=(8, 4))
    if task_records:
        recs = list(task_records[:200])
        workers = sorted({r.worker_id for r in recs})
        w_map = {w: i for i, w in enumerate(workers)}
        for r in recs:
            color = "#FFA15A" if r.status == "rescheduled" else "#00CC96"
            if r.status == "failed":
                color = "#EF553B"
            ax.barh(w_map[r.worker_id], max(r.duration, 1e-4), left=r.start_time, height=0.6, color=color, edgecolor="white", linewidth=0.3)
        ax.set_yticks(range(len(workers)))
        ax.set_yticklabels(workers)
        ax.set_xlabel("Elapsed Time (s)")
        ax.set_title("4. Worker Timeline (Task Execution & Load Balance)")
        ax.grid(axis="x", alpha=0.3)
    else:
        ax.text(0.5, 0.5, "No Task Records", ha="center", va="center")
    fig.tight_layout()
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    paths["chart4"] = p4

    return paths
