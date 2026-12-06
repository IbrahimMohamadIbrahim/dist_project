"""CSV export and ReportLab PDF performance report generator."""

from __future__ import annotations

import os
import platform
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Sequence

import pandas as pd
import psutil
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.common.models import ExperimentResult, TaskRecord
from src.results.charts import results_to_dataframe, save_matplotlib_charts


def export_results_csv(results: Sequence[ExperimentResult], filepath: str | Path) -> Path:
    """Export experiment history to a CSV file."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = results_to_dataframe(results)
    df.to_csv(path, index=False)
    return path


def generate_pdf_report(
    results: Sequence[ExperimentResult],
    task_records: Sequence[TaskRecord],
    output_pdf: str | Path,
) -> Path:
    """Generate a structured PDF performance report following Section 9 outline."""
    out_path = Path(output_pdf)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = results_to_dataframe(results)

    styles = getSampleStyleSheet()
    story = []

    # 1. Cover / Title
    story.append(Paragraph("Distributed Processing: Performance Evaluation Report", styles["Title"]))
    story.append(
        Paragraph(
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | "
            "Problems: K-Means Clustering, Large-Scale Graph Processing, Monte Carlo Simulation",
            styles["Normal"],
        )
    )
    story.append(Spacer(1, 14))

    # 2. Experimental Setup
    story.append(Paragraph("Experimental Setup", styles["Heading2"]))
    ram_gb = psutil.virtual_memory().total / (1024 ** 3)
    setup_rows = [
        ["OS / Platform", platform.platform()],
        ["Processor", platform.processor() or "x86_64"],
        ["Logical / Physical Cores", f"{os.cpu_count()} logical / {psutil.cpu_count(logical=False)} physical"],
        ["System RAM", f"{ram_gb:.1f} GB"],
        ["Python Version", platform.python_version()],
    ]
    t_setup = Table(setup_rows, colWidths=[180, 320])
    t_setup.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.lightgrey),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
            ]
        )
    )
    story.append(t_setup)
    story.append(Spacer(1, 12))

    # 3. Results Table
    story.append(Paragraph("Experiment Measurements", styles["Heading2"]))
    if not df.empty:
        cols = [
            "problem",
            "mode",
            "dataset_size",
            "num_workers",
            "chunk_size",
            "execution_time_s",
            "speedup",
            "efficiency",
            "peak_ram_mb",
        ]
        present_cols = [c for c in cols if c in df.columns]
        table_data = [present_cols] + df[present_cols].fillna("N/A").astype(str).values.tolist()
        t_res = Table(table_data, repeatRows=1)
        t_res.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2C3E50")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                    ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ]
            )
        )
        story.append(t_res)
    else:
        story.append(Paragraph("No experiments recorded yet.", styles["Normal"]))
    story.append(Spacer(1, 12))

    # 4. Charts
    story.append(Paragraph("Performance Charts", styles["Heading2"]))
    with tempfile.TemporaryDirectory() as tmpdir:
        chart_paths = save_matplotlib_charts(df, task_records, tmpdir)
        for key in ("chart1", "chart2", "chart3", "chart4"):
            if key in chart_paths and chart_paths[key].exists():
                story.append(Image(str(chart_paths[key]), width=460, height=250))
                story.append(Spacer(1, 8))

        # 5. Analysis Summary
        story.append(Paragraph("Analysis & Key Findings", styles["Heading2"]))
        story.append(
            Paragraph(
                "1. Speedup & Efficiency: Parallel speedup is bounded by Amdahl's Law (serial aggregation, "
                "center updates, and iterative synchronization barriers in K-Means and PageRank). "
                "2. Multi-core vs Distributed: Python multiprocessing avoids network/scheduler serialization "
                "overhead on a single node, while Dask Distributed adds task-graph scheduling and fault tolerance. "
                "3. Chunk Size & Scheduling: Too-small chunks increase task creation and IPC overhead; too-large "
                "chunks reduce worker utilization. Dynamic scheduling and LPT load balancing mitigate stragglers "
                "on skewed workloads (e.g., Barabasi-Albert graphs), while on uniform-cost K-Means and Monte Carlo "
                "chunks LPT is a genuine no-op. "
                "4. Fault Tolerance: Dask detects worker loss and reschedules unfinished tasks onto healthy workers.",
                styles["Normal"],
            )
        )

        doc = SimpleDocTemplate(str(out_path), pagesize=letter)
        doc.build(story)

    return out_path
