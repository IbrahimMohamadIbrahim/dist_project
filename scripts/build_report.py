"""Master build script: regenerates all report tables, all 8 charts, and the A4 PDF report."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.clean_report_data import clean_and_aggregate
from scripts.generate_charts import generate_all_charts

TABLES_DIR = ROOT / "results" / "report_tables"
CHARTS_DIR = ROOT / "results" / "charts"
OUT_PDF = ROOT / "Distributed_Processing_Project_Report.pdf"

TEAM_MEMBERS = [
    (1, "إبراهيم محمد إبراهيم فتح الله", "2401249383"),
    (2, "اشرقت حمدي احمد", "2401248516"),
    (3, "محمد اشرف هيبةالله", "23011446"),
    (4, "محمد رمضان محمد اللحام", "2401249013"),
    (5, "ريان محمد عبدالله", "2401246633"),
    (6, "احمد السيد محمد سلامة", "2401246189"),
    (7, "رغد محجوب محمدالحسن عثمان", "2401245510"),
    (8, "نجلاء الفاتح عبدالله احمد", "2401247126"),
    (9, "مشارق بدرالدين محمد عبده", "2401249148"),
    (10, "دعاء حافظ وهبي صديق", "2401248863"),
]


def _render_team_table_png() -> Path | None:
    """Render the Arabic team table via Edge headless so RTL shaping is exact."""
    edge_path = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    out_png = TABLES_DIR / "team_table.png"
    if not edge_path.exists():
        return out_png if out_png.exists() else None

    rows_html = "\n".join(
        f"<tr><td class='idx'>{idx}</td><td class='name' dir='rtl'>{name}</td><td class='sid'>{sid}</td></tr>"
        for idx, name, sid in TEAM_MEMBERS
    )
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<style>
  body {{ margin: 0; padding: 8px; background: #ffffff; font-family: 'Segoe UI', Tahoma, Arial, sans-serif; }}
  table {{ border-collapse: collapse; width: 780px; font-size: 15px; }}
  th {{ background: #1B365D; color: #ffffff; padding: 9px 12px; border: 1px solid #B8C4D4; font-weight: 600; }}
  td {{ padding: 7px 12px; border: 1px solid #C8D2DE; color: #1A202C; }}
  tr:nth-child(even) td {{ background: #F7FAFC; }}
  td.idx {{ text-align: center; width: 45px; }}
  td.name {{ text-align: right; font-family: 'Segoe UI', 'Tahoma', sans-serif; font-size: 16px; }}
  td.sid {{ text-align: center; width: 145px; font-family: Consolas, monospace; }}
</style>
</head>
<body>
<table>
  <thead><tr><th>#</th><th>Student Name</th><th>Student ID</th></tr></thead>
  <tbody>{rows_html}</tbody>
</table>
</body>
</html>"""
    tmp_html = TABLES_DIR / "_team_table.html"
    tmp_raw = TABLES_DIR / "_team_table_raw.png"
    tmp_html.write_text(html, encoding="utf-8")
    subprocess.run(
        [
            str(edge_path),
            "--headless",
            "--disable-gpu",
            "--window-size=840,560",
            f"--screenshot={tmp_raw}",
            tmp_html.as_uri(),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    im = PILImage.open(tmp_raw).convert("RGB")
    # Auto-crop white border
    arr = np.asarray(im)
    mask = np.any(arr < 250, axis=2)
    ys, xs = np.where(mask)
    if len(ys) and len(xs):
        pad = 6
        box = (
            max(0, int(xs.min()) - pad),
            max(0, int(ys.min()) - pad),
            min(im.width, int(xs.max()) + pad),
            min(im.height, int(ys.max()) + pad),
        )
        im = im.crop(box)
    im.save(out_png)
    tmp_html.unlink(missing_ok=True)
    tmp_raw.unlink(missing_ok=True)
    return out_png


class NumberedCanvas(canvas.Canvas):
    """Canvas that adds 'Page X of Y' footers on all pages except page 1."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_footer(num_pages)
            super().showPage()
        super().save()

    def draw_footer(self, page_count: int):
        page_num = self._pageNumber
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#4A5568"))
        if page_num > 1:
            self.line(16 * mm, 13 * mm, A4[0] - 16 * mm, 13 * mm)
            self.drawString(16 * mm, 9 * mm, "Distributed Processing System — Final Project Report")
            self.drawRightString(A4[0] - 16 * mm, 9 * mm, f"Page {page_num} of {page_count}")
        self.restoreState()


class ReportDocTemplate(BaseDocTemplate):
    """Two-pass DocTemplate supporting automatic Table of Contents entries."""

    def __init__(self, filename: str, **kw):
        super().__init__(filename, **kw)
        frame = Frame(
            self.leftMargin,
            self.bottomMargin,
            self.width,
            self.height,
            id="normal",
            leftPadding=0,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
        )
        self.addPageTemplates([PageTemplate(id="main", frames=[frame])])

    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph):
            style_name = flowable.style.name
            text = flowable.getPlainText()
            if style_name == "SectionH1":
                self.notify("TOCEntry", (0, text, self.page))
            elif style_name == "SectionH2":
                self.notify("TOCEntry", (1, text, self.page))


def _styled_table(data: list[list[str]], col_widths=None, font_size: float = 7.4) -> Table:
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B365D")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), font_size),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E0")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return t


def _img_flowable(path: Path, max_w_mm: float = 176.0) -> Image:
    im = PILImage.open(path)
    w_px, h_px = im.size
    w_pt = max_w_mm * mm
    h_pt = w_pt * (h_px / w_px)
    return Image(str(path), width=w_pt, height=h_pt)


def build_pdf_report() -> Path:
    # Load all verified CSV data
    mode_df = pd.read_csv(TABLES_DIR / "mode_scheduling_comparison.csv")
    ws_df = pd.read_csv(TABLES_DIR / "worker_scaling.csv")
    chunk_df = pd.read_csv(TABLES_DIR / "chunk_size_study.csv")
    ram_df = pd.read_csv(TABLES_DIR / "ram_cpu_summary.csv")
    flags_df = pd.read_csv(TABLES_DIR / "data_quality_flags.csv")
    lb_df = pd.read_csv(ROOT / "results" / "load_balancing_results.csv")
    ft_df = pd.read_csv(ROOT / "results" / "fault_tolerance_results.csv")
    prov_km = pd.read_csv(TABLES_DIR / "provided_kmeans_1m.csv")
    prov_gr = pd.read_csv(TABLES_DIR / "provided_graph_100k.csv")
    prov_mc = pd.read_csv(TABLES_DIR / "provided_montecarlo_50k.csv")

    team_png = _render_team_table_png()

    styles = getSampleStyleSheet()
    s_title = ParagraphStyle(
        "ReportTitle", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=20, leading=24,
        textColor=colors.HexColor("#1B365D"), alignment=TA_LEFT, spaceAfter=6,
    )
    s_sub = ParagraphStyle(
        "ReportSub", parent=styles["Normal"], fontSize=10, leading=13.5,
        textColor=colors.HexColor("#4A5568"), spaceAfter=10,
    )
    s_h1 = ParagraphStyle(
        "SectionH1", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=12.5, leading=15,
        textColor=colors.HexColor("#1B365D"), spaceBefore=10, spaceAfter=4, keepWithNext=True,
    )
    s_h2 = ParagraphStyle(
        "SectionH2", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=10.2, leading=13,
        textColor=colors.HexColor("#2B6CB0"), spaceBefore=7, spaceAfter=3, keepWithNext=True,
    )
    s_body = ParagraphStyle(
        "Body", parent=styles["Normal"], fontSize=8.7, leading=11.8, alignment=TA_JUSTIFY, spaceAfter=4.5,
    )
    s_cap = ParagraphStyle(
        "Caption", parent=styles["Normal"], fontName="Helvetica-Oblique", fontSize=7.9, leading=10.2,
        textColor=colors.HexColor("#2D3748"), alignment=TA_CENTER, spaceBefore=2, spaceAfter=6,
    )
    s_tbl_cap = ParagraphStyle(
        "TblCaption", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=8.2, leading=10.5,
        textColor=colors.HexColor("#1B365D"), spaceBefore=4, spaceAfter=2, keepWithNext=True,
    )
    s_code = ParagraphStyle(
        "CodeBlock", parent=styles["Normal"], fontName="Courier", fontSize=7.4, leading=9.5,
        backColor=colors.HexColor("#F7FAFC"), leftIndent=6, rightIndent=6, spaceBefore=3, spaceAfter=5,
    )

    story = []

    # ------------------------------------------------------------------
    # 1. TITLE PAGE
    # ------------------------------------------------------------------
    story.append(Spacer(1, 8 * mm))
    story.append(Paragraph("DISTRIBUTED PROCESSING — FINAL PROJECT REPORT", ParagraphStyle(
        "Pill", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=8.5,
        textColor=colors.HexColor("#2B6CB0"), spaceAfter=6,
    )))
    story.append(Paragraph("Distributed Processing System:<br/>Performance Evaluation &amp; Benchmarking Report", s_title))
    story.append(Paragraph(
        "Comparative Analysis of Sequential, Multi-Core (multiprocessing), and Distributed (dask.distributed) "
        "Execution Across Large-Scale K-Means Clustering, Graph Processing, and Monte Carlo Portfolio Simulation",
        s_sub,
    ))
    meta_box = Table(
        [[Paragraph(
            f"<b>Submission Date:</b> December 8, 2026 &nbsp;|&nbsp; "
            f"<b>Platform:</b> Python {platform.python_version()}, Streamlit 1.68.0, Dask &amp; Distributed 2026.11.0<br/>"
            f"<b>Hardware:</b> {os.cpu_count()} Logical / {psutil.cpu_count(logical=False)} Physical Cores, "
            f"{psutil.virtual_memory().total / (1024**3):.1f} GB RAM, {platform.platform()}<br/>"
            f"<b>Verification:</b> 18 / 18 Automated Pytest Cases Passed (80.85 s) &nbsp;|&nbsp; "
            f"<b>Benchmark Suite:</b> 207 Experimental Runs + Provided Data Pack + 3× Fault-Tolerance Runs",
            ParagraphStyle("Meta", parent=styles["Normal"], fontSize=8.5, leading=12),
        )]],
        colWidths=[176 * mm],
    )
    meta_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EDF2F7")),
        ("LINEBEFORE", (0, 0), (0, -1), 3, colors.HexColor("#2B6CB0")),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
    ]))
    story.append(meta_box)
    story.append(Spacer(1, 7 * mm))
    story.append(Paragraph("Team Members", s_h2))
    if team_png and team_png.exists():
        story.append(_img_flowable(team_png, max_w_mm=174.0))
    else:
        t_data = [["#", "Student Name", "Student ID"]] + [[str(i), n, s] for i, n, s in TEAM_MEMBERS]
        story.append(_styled_table(t_data, col_widths=[14 * mm, 118 * mm, 44 * mm], font_size=8.5))
    story.append(PageBreak())

    # ------------------------------------------------------------------
    # 2. ABSTRACT & TABLE OF CONTENTS
    # ------------------------------------------------------------------
    story.append(Paragraph("Abstract", s_h1))
    story.append(Paragraph(
        "This report evaluates a Python distributed processing workbench that executes three computationally intensive "
        "workloads—K-Means clustering, large-scale graph analytics (BFS, PageRank, and Degree Centrality), and "
        "correlated Monte Carlo portfolio simulation—across Sequential, Multi-Core (multiprocessing.Pool), and "
        "Distributed (dask.distributed) modes. Across 207 controlled benchmark runs (3 repetitions per configuration), "
        "multi-core execution achieved mean execution speedups of 1.529× on K-Means (100,000 points), 2.360× on "
        "Graph processing with LPT load balancing (3,000 nodes), and 1.535× on Monte Carlo (1,000,000 paths). On a "
        "single 4-core host, Dask Distributed incurred 1.65–3.62 s cluster startup and TCP serialization overhead, "
        "yielding execution speedups below 1.0× for sub-second tasks while demonstrating resilient worker-crash "
        "recovery (2/20 tasks rescheduled, 5.53 s mean wall time, 3/3 sequential-verified). Validation against the "
        "external data/provided/ pack (1M K-Means points, 100k-node/499,975-edge graph, 50k×20 asset returns) "
        "confirms numerical parity with scikit-learn (center diff ≤ 7.82e-13, ARI 0.9994), NetworkX, and empirical "
        "bootstrapping, with 100k-node graph multi-core execution reaching 3.655× speedup (91.4% efficiency).",
        s_body,
    ))
    story.append(Spacer(1, 3 * mm))
    story.append(Paragraph("Table of Contents", s_h1))
    toc = TableOfContents()
    toc.levelStyles = [
        ParagraphStyle(fontName="Helvetica-Bold", fontSize=8.8, name="TOCHeading1", leftIndent=0, firstLineIndent=0, spaceBefore=2, leading=11),
        ParagraphStyle(fontName="Helvetica", fontSize=8.0, name="TOCHeading2", leftIndent=12, firstLineIndent=0, spaceBefore=1, leading=10),
    ]
    story.append(toc)
    story.append(PageBreak())

    # ------------------------------------------------------------------
    # 3. INTRODUCTION AND OBJECTIVES
    # ------------------------------------------------------------------
    story.append(Paragraph("1. Introduction and Objectives", s_h1))
    story.append(Paragraph(
        "Modern data-intensive workloads require evaluating when parallel or distributed execution outweighs "
        "coordination, serialization, and cluster startup costs. This project implements and benchmarks three "
        "canonical workloads across three execution backends on a shared workstation: (1) <b>K-Means Clustering</b> "
        "(iterative distance computation and partial-sum reduction), (2) <b>Large-Scale Graph Processing</b> "
        "(unweighted Breadth-First Search across 32 sources, iterative PageRank, and Degree Centrality), and "
        "(3) <b>Monte Carlo Portfolio Simulation</b> (correlated multi-asset Geometric Brownian Motion paths with "
        "chunk-scoped SeedSequence streams). Each problem runs in <b>Sequential</b> (single-process NumPy/Python), "
        "<b>Multi-Core</b> (multiprocessing.Pool with shared initialization), and <b>Distributed</b> "
        "(dask.distributed LocalCluster over local TCP).",
        s_body,
    ))
    story.append(Paragraph(
        "Our evaluation is framed by <b>Amdahl's Law</b>, S(n) = 1 / (s + (1 - s)/n), which bounds fixed-size "
        "speedup by the serial fraction s (aggregation, center updates, PageRank barriers, and IPC), and "
        "<b>Gustafson's Law</b>, S_scaled(n) = n - s(n - 1), which explains why scaling dataset size (e.g., from "
        "3,000 to 100,000 graph nodes) increases the parallel compute fraction and improves efficiency from 50.8% "
        "to 91.4% in multi-core mode.",
        s_body,
    ))

    # ------------------------------------------------------------------
    # 4. SYSTEM ARCHITECTURE
    # ------------------------------------------------------------------
    story.append(Paragraph("2. System Architecture", s_h1))
    story.append(Paragraph(
        "The codebase is organized into modular packages: <b>src/common/</b> (ExperimentResult, TaskRecord, "
        "MonitorSnapshot dataclasses, index chunking, and LPT bin-packing), <b>src/engines/</b> (kmeans.py, "
        "graph.py, montecarlo.py, fault_tolerance.py, and runner.py), <b>src/monitoring/</b> (MonitoringEngine "
        "sampling CPU, RAM, and task events), <b>src/results/</b> (charts.py and export.py), <b>app/</b> "
        "(3-tab Streamlit workbench), <b>scripts/</b> (run_experiments.py, load_balancing_experiment.py, "
        "build_report.py), and <b>tests/</b> (18 pytest verification cases).",
        s_body,
    ))
    story.append(Paragraph(
        "<b>End-to-End Execution &amp; Timing Definitions:</b> Every run produces an ExperimentResult record "
        "capturing <i>startup_time_s</i> (process pool or Dask LocalCluster boot time), <i>execution_time_s</i> "
        "(computation plus task scheduling/IPC after workers are ready, used for speedup and efficiency), and "
        "<i>total_wall_time_s = startup_time_s + execution_time_s</i> (used for speedup_incl_setup). "
        "<i>compute_time_s</i> sums worker task durations divided by active workers, and "
        "<i>comm_overhead_est_s = execution_time_s - compute_time_s</i> estimates scheduling and communication overhead.",
        s_body,
    ))

    # ------------------------------------------------------------------
    # 5. METHODOLOGY & DATA CLEANING
    # ------------------------------------------------------------------
    story.append(Paragraph("3. Methodology, Data Pack, and Data Cleaning", s_h1))
    story.append(Paragraph(
        "<b>Primary Benchmark Matrix (results/notebook_experiments.csv, 207 rows):</b> Three repetitions per "
        "configuration across K-Means (100,000 4D points, k=5, 15 iterations, primary chunk=10,000), Graph "
        "(3,000-node Barabasi-Albert graph, avg_degree=8, 11,984 edges, primary chunk=500, 20 PageRank iterations, "
        "32 BFS sources), and Monte Carlo (1,000,000 4-asset GBM paths, primary chunk=50,000). Experiments cover "
        "mode/scheduling variants at 4 workers (63 rows), worker scaling over n in {1, 2, 4} (36 new rows + 4w), "
        "and chunk sizes {100, 1,000, 10,000, 50,000} (108 rows).",
        s_body,
    ))
    story.append(Paragraph(
        "<b>Provided Data Pack (data/provided/, seed=42):</b> To verify behavior beyond synthetic small/medium "
        "benchmarks, we loaded three external datasets: (1) <i>data_kmeans_1M_5clusters.csv</i> (1,000,000 rows, "
        "2D Gaussian clusters sigma=12, k=5, seed=42, ground-truth labels 0–4) for 1M-point K-Means and "
        "scikit-learn parity; (2) <i>data_graph_100k_nodes.csv</i> (499,975 undirected weighted edges over "
        "100,000 nodes, Barabasi-Albert m=5, weights in [1,10], seed=42) for unweighted BFS/PageRank/Degree and "
        "weighted Dijkstra shortest paths; and (3) <i>data_montecarlo_returns_50k_x_20.csv</i> (50,000 daily "
        "log-return rows × 20 correlated assets, seed=42) for 100,000-path 252-day bootstrap simulation compared "
        "against the repository's GBM generator. Note: on the 100k-node graph, Dask distributed mode timed out "
        "exceeding 8 minutes due to TCP/pickle serialization of the 100k-element Python adjacency list, so 100k "
        "graph measurements are reported for Sequential and Multi-Core modes.",
        s_body,
    ))
    story.append(Paragraph(
        "<b>Baseline Recomputation, Noise &amp; Overhead Caveats:</b> In the raw CSV, individual sequential "
        "repetitions scatter in speedup between 0.6383 and 1.4387 (with aggregated sequential means up to 1.177 in "
        "the prior report) because each repetition was divided by the 3-run sequential mean. We recomputed the "
        "sequential baseline per (problem, dataset_size, chunk_size) in results/report_tables/ so the sequential "
        "baseline speedup is exactly 1.000, and report the 0.6383–1.4387 band as measurement noise. Four fast "
        "sequential K-Means runs (&lt;0.16 s) recorded avg_cpu_percent = 0.0 because the 0.25 s polling thread exited "
        "before sampling; these 4 rows are flagged in data_quality_flags.csv. Everywhere it appears, "
        "<i>comm_overhead_est_s = execution_time_s - compute_time_s</i> is an estimate, not a measured byte count. "
        "All 18 unit and integration tests in tests/test_engines.py passed in 80.85 s.",
        s_body,
    ))

    # ------------------------------------------------------------------
    # 6. RESULTS (PER PROBLEM)
    # ------------------------------------------------------------------
    story.append(Paragraph("4. Quantitative Results by Problem", s_h1))

    # Helper to format mode table for one problem
    def _mode_table_for(prob: str, tbl_num: int, title: str) -> None:
        sub = mode_df[mode_df["problem"] == prob].sort_values(["mode", "scheduling", "load_balanced"])
        rows = [["Mode", "Sched", "LPT", "Exec Mean±SD (s)", "Range (min–max)", "Startup (s)", "Speedup", "Eff."]]
        for _, r in sub.iterrows():
            rows.append([
                r["mode"],
                r["scheduling"],
                str(bool(r["load_balanced"])),
                f"{r['exec_mean']:.3f} ± {r['exec_std']:.3f}",
                f"{r['exec_min']:.3f}–{r['exec_max']:.3f}",
                f"{r['startup_mean']:.3f}",
                f"{r['speedup_mean']:.3f}",
                f"{r['efficiency_mean']:.3f}",
            ])
        story.append(Paragraph(f"Table {tbl_num}: {title}", s_tbl_cap))
        story.append(_styled_table(rows, col_widths=[22*mm, 16*mm, 12*mm, 34*mm, 28*mm, 18*mm, 16*mm, 14*mm], font_size=7.3))

    def _ws_table_for(prob: str, tbl_num: int, title: str) -> None:
        sub = ws_df[ws_df["problem"] == prob].sort_values(["mode", "num_workers"])
        rows = [["Mode", "Workers", "Exec Mean±SD (s)", "Range (min–max)", "Startup (s)", "Wall (s)", "Speedup", "Eff."]]
        for _, r in sub.iterrows():
            rows.append([
                r["mode"],
                str(int(r["num_workers"])),
                f"{r['exec_mean']:.3f} ± {r['exec_std']:.3f}",
                f"{r['exec_min']:.3f}–{r['exec_max']:.3f}",
                f"{r['startup_mean']:.3f}",
                f"{r['wall_mean']:.3f}",
                f"{r['speedup_mean']:.3f}",
                f"{r['efficiency_mean']:.3f}",
            ])
        story.append(Paragraph(f"Table {tbl_num}: {title}", s_tbl_cap))
        story.append(_styled_table(rows, col_widths=[22*mm, 14*mm, 34*mm, 28*mm, 18*mm, 18*mm, 16*mm, 14*mm], font_size=7.3))

    # 4.1 K-Means
    story.append(Paragraph("4.1 K-Means Clustering", s_h2))
    _mode_table_for("kmeans", 1, "K-Means (100k points, chunk=10k, 4w) Mode & Scheduling Comparison (Mean of 3 Reps)")
    _ws_table_for("kmeans", 2, "K-Means (100k points, dynamic) Worker Scaling (1, 2, 4 Workers)")
    km_rows = [["Mode", "Workers", "Exec (s)", "Wall (s)", "ARI vs Truth", "Purity", "Max Center Diff vs sklearn"]]
    for _, r in prov_km.iterrows():
        km_rows.append([
            r["mode"], str(int(r["num_workers"])), f"{r['execution_time_s']:.3f}", f"{r['total_wall_time_s']:.3f}",
            f"{r['ari_vs_truth']:.6f}", f"{r['purity_vs_truth']:.6f}", f"{r['max_center_diff_vs_sklearn']:.2e}",
        ])
    story.append(Paragraph("Table 3: K-Means 1M Validation on data_kmeans_1M_5clusters.csv (1,000,000 rows, k=5, seed=42)", s_tbl_cap))
    story.append(_styled_table(km_rows, col_widths=[24*mm, 16*mm, 18*mm, 18*mm, 26*mm, 22*mm, 38*mm], font_size=7.3))
    story.append(Paragraph(
        "<b>Interpretation:</b> At 100,000 points (Table 1, Figure 1), Multi-Core Dynamic achieves 1.529× speedup "
        "(0.140 s vs 0.203 s sequential). In worker scaling (Table 2, Figure 2), Distributed K-Means exhibits a "
        "non-monotonic curve across workers: 0.731 s (1w) → 1.026 s (2w) → 0.787 s (4w). With only 10 chunks per "
        "iteration, adding a second Dask worker introduces cross-process TCP serialization and scheduler round-trips "
        "that exceed the 0.05 s compute gain; at 4 workers, parallel distance evaluation partially offsets this fixed "
        "overhead. On the 1M-row provided dataset (Table 3), Multi-Core (1.075 s) outperforms Sequential (1.423 s, "
        "1.324× speedup), and all modes match scikit-learn (0.362 s Cython fit) to within 7.82e-13 with ARI = 0.999405 "
        "and Purity = 0.999762.",
        s_body,
    ))

    # 4.2 Graph
    story.append(Paragraph("4.2 Large-Scale Graph Processing (BFS, PageRank, Degree, Dijkstra)", s_h2))
    _mode_table_for("graph", 4, "Graph Processing (3k nodes, chunk=500, 4w) Mode & Scheduling Comparison (Mean of 3 Reps)")
    _ws_table_for("graph", 5, "Graph Processing (3k nodes, dynamic) Worker Scaling (1, 2, 4 Workers)")
    gr_rows = [["Mode", "Workers", "Exec (s)", "Wall (s)", "Unweighted BFS Hops", "Weighted Dijkstra Dist", "Top PR Node"]]
    for _, r in prov_gr.iterrows():
        gr_rows.append([
            r["mode"], str(int(r["num_workers"])), f"{r['execution_time_s']:.3f}", f"{r['total_wall_time_s']:.3f}",
            f"{r['mean_bfs_unweighted_hops']:.4f}", f"{r['mean_dijkstra_weighted_dist']:.4f}", str(int(r["top_pagerank_node"])),
        ])
    story.append(Paragraph("Table 6: Graph 100k Validation on data_graph_100k_nodes.csv (100,000 nodes, 499,975 edges, seed=42)", s_tbl_cap))
    story.append(_styled_table(gr_rows, col_widths=[24*mm, 16*mm, 18*mm, 18*mm, 30*mm, 34*mm, 22*mm], font_size=7.3))
    story.append(Paragraph(
        "<b>Interpretation:</b> On the 3,000-node graph (Table 4, Figure 1), Multi-Core Static+LPT reaches 2.360× "
        "speedup (0.189 s vs 0.442 s sequential). Conversely, in worker scaling (Table 5, Figure 2), Distributed Graph "
        "degrades monotonically with workers: 5.559 s (1w) → 8.225 s (2w) → 9.809 s (4w). PageRank executes 20 "
        "synchronous iterations where the coordinator scatters updated rank vectors to every worker on each step, so "
        "TCP communication scales with worker count and dominates the ~0.12 s compute work. On the real 100,000-node, "
        "499,975-edge graph (Table 6), Multi-Core cuts execution from 16.216 s to 4.437 s (3.655× speedup, 91.4% "
        "efficiency), proving that the 3k-node overhead is a scale effect rather than an algorithmic limitation. "
        "Unweighted BFS averages 4.2848 hops while weighted Dijkstra (0.371 s) averages 14.2201 distance, confirming "
        "hub-dominated small-world structure (top PageRank node 0).",
        s_body,
    ))

    # 4.3 Monte Carlo
    story.append(Paragraph("4.3 Monte Carlo Portfolio Simulation", s_h2))
    _mode_table_for("montecarlo", 7, "Monte Carlo (1M paths, chunk=50k, 4w) Mode & Scheduling Comparison (Mean of 3 Reps)")
    _ws_table_for("montecarlo", 8, "Monte Carlo (1M paths, dynamic) Worker Scaling (1, 2, 4 Workers)")
    mc_rows = [["Method", "Paths", "Exec (s)", "Mean Return", "Prob Loss", "VaR 95%", "Worst 1% CVaR"]]
    s_cell = ParagraphStyle("TblCell", parent=styles["Normal"], fontSize=7.0, leading=8.8)
    for _, r in prov_mc.iterrows():
        mc_rows.append([
            Paragraph(str(r["method"]), s_cell), f"{int(r['n_paths']):,}", f"{r['execution_time_s']:.3f}",
            f"{r['mean_return']:.4f}", f"{r['prob_loss']:.5f}", f"{r['var_95_return']:.4f}", f"{r['worst_1pct_cvar']:.4f}",
        ])
    story.append(Paragraph("Table 9: Monte Carlo Bootstrap (data_montecarlo_returns_50k_x_20.csv) vs. Repo GBM (100k paths, seed=42)", s_tbl_cap))
    story.append(_styled_table(mc_rows, col_widths=[60*mm, 16*mm, 15*mm, 20*mm, 18*mm, 17*mm, 22*mm], font_size=7.1))
    story.append(Paragraph(
        "<b>Interpretation:</b> In Table 7 (Figure 1), Multi-Core Static achieves 1.535× speedup (0.234 s vs 0.305 s "
        "sequential), while in Table 8 (Figure 2), Distributed scales inversely (2.318 s at 1w → 3.323 s at 4w) due "
        "to task-graph and result-gathering overhead. Using the 50,000 × 20 daily log-return matrix (Table 9), "
        "252-day bootstrap resampling produces mean return 0.1886, loss probability 0.00010, and 95% VaR 0.0907, "
        "agreeing in order of magnitude with the repo's GBM engine parameterized by empirical annualized moments "
        "(mean return 0.1460, prob loss 0.00293, VaR 0.0532).",
        s_body,
    ))

    story.append(KeepTogether([
        _img_flowable(CHARTS_DIR / "fig1_exec_time_by_problem.png", max_w_mm=174.0),
        Paragraph("Figure 1: Mean execution time (±1 SD, 3 reps) across Sequential, Multi-Core (4w, Dynamic), and Distributed (4w, Dynamic).", s_cap),
    ]))
    story.append(KeepTogether([
        _img_flowable(CHARTS_DIR / "fig2_speedup_efficiency.png", max_w_mm=174.0),
        Paragraph("Figure 2: Worker scaling (1, 2, 4 workers, Dynamic) showing Speedup S(n) and Parallel Efficiency E(n) against ideal lines.", s_cap),
    ]))

    # ------------------------------------------------------------------
    # 7. CROSS-CUTTING STUDIES
    # ------------------------------------------------------------------
    story.append(Paragraph("5. Cross-Cutting Studies", s_h1))
    story.append(Paragraph("5.1 Chunk-Size Sensitivity (100 to 50,000)", s_h2))
    # Compact chunk table for distributed & multicore
    ch_sub = chunk_df[chunk_df["mode"].isin(["multicore", "distributed"])].sort_values(["problem", "mode", "chunk_size"])
    ch_rows = [["Problem", "Mode", "Chunk", "Tasks", "Exec Mean±SD (s)", "Range (min–max)", "Comm Est (s)", "Speedup"]]
    for _, r in ch_sub.iterrows():
        ch_rows.append([
            r["problem"], r["mode"], str(int(r["chunk_size"])), str(int(r["tasks_mean"])),
            f"{r['exec_mean']:.3f} ± {r['exec_std']:.3f}", f"{r['exec_min']:.3f}–{r['exec_max']:.3f}",
            f"{r['comm_mean']:.3f}", f"{r['speedup_mean']:.3f}",
        ])
    story.append(Paragraph("Table 10: Chunk-Size Study (4 Workers, Mean of 3 Reps; comm_overhead_est_s is an estimate)", s_tbl_cap))
    story.append(_styled_table(ch_rows, col_widths=[20*mm, 20*mm, 14*mm, 14*mm, 32*mm, 30*mm, 20*mm, 16*mm], font_size=7.0))
    story.append(Paragraph(
        "As shown in Table 10 and Figure 3, at chunk_size=100 Monte Carlo Distributed creates 10,000 tasks and averages "
        "95.45 s with a wide repetition spread of 79.50–114.25 s (estimated communication overhead 94.66 s). "
        "Increasing chunk_size to 10,000–50,000 cuts task count to 20–100 and reduces Distributed execution to "
        "2.74–3.55 s.",
        s_body,
    ))
    story.append(KeepTogether([
        _img_flowable(CHARTS_DIR / "fig3_chunk_size.png", max_w_mm=174.0),
        Paragraph("Figure 3: Impact of chunk size (100–50,000) on execution time and estimated communication overhead (log-log).", s_cap),
    ]))

    story.append(Paragraph("5.2 Load Balancing (Static vs. LPT vs. Dynamic) and Worker Timeline", s_h2))
    lb_rows = [["Strategy", "Wall Time (s)", "Imbalance Ratio", "Worker Idle (%)"]]
    for _, r in lb_df.iterrows():
        lb_rows.append([r["strategy"], f"{r['wall_time']:.4f}", f"{r['imbalance']:.3f}", f"{r['idle_pct']:.2f}%"])
    story.append(Paragraph("Table 11: Graph Load-Balancing Benchmark (results/load_balancing_results.csv)", s_tbl_cap))
    story.append(_styled_table(lb_rows, col_widths=[40*mm, 40*mm, 42*mm, 42*mm], font_size=7.5))
    story.append(Paragraph(
        "On skewed Barabasi-Albert graphs (Table 11, Figure 5), contiguous Static assignment concentrates high-degree "
        "hub nodes on worker-0, yielding wall time 6.08 s, imbalance 2.775, and 63.97% idle time. Longest Processing "
        "Time First (LPT) degree-weighted bin-packing cuts wall time to 3.51 s, imbalance to 1.015, and idle time to "
        "1.47%; Dynamic work-stealing achieves 3.07 s (imbalance 1.066, idle 6.17%). Figure 7 illustrates the "
        "straggler elimination in Multi-Core mode (makespan 0.212 s → 0.159 s).",
        s_body,
    ))
    story.append(KeepTogether([
        _img_flowable(CHARTS_DIR / "fig5_load_balancing.png", max_w_mm=174.0),
        Paragraph("Figure 5: Load balancing comparison showing wall time, imbalance ratio, and worker idle percentage.", s_cap),
    ]))
    story.append(KeepTogether([
        _img_flowable(CHARTS_DIR / "fig7_worker_timeline.png", max_w_mm=174.0),
        Paragraph("Figure 7: Graph worker execution timeline (4 workers, 3k nodes) comparing Static straggler vs. LPT balance.", s_cap),
    ]))

    story.append(Paragraph("5.3 Memory and CPU Utilization", s_h2))
    rc_rows = [["Problem", "Mode", "Runs", "Mean Peak RAM (MB)", "Max Peak RAM (MB)", "Mean CPU (%)", "Zero-CPU Flags"]]
    for _, r in ram_df.iterrows():
        rc_rows.append([
            r["problem"], r["mode"], str(int(r["n_reps"])), f"{r['ram_mean']:.1f}", f"{r['ram_max']:.1f}",
            f"{r['cpu_mean']:.1f}%", str(int(r["zero_cpu_flags"])),
        ])
    story.append(Paragraph("Table 12: Peak RAM and CPU Utilization Summary Across All 207 Runs", s_tbl_cap))
    story.append(_styled_table(rc_rows, col_widths=[24*mm, 24*mm, 14*mm, 30*mm, 30*mm, 24*mm, 24*mm], font_size=7.3))
    story.append(Paragraph(
        "Table 12 and Figure 4 summarize memory and CPU behavior across all 207 runs: Distributed mode consumes the "
        "most RAM (626.6–838.3 MB mean peak, up to 1191.3 MB max) due to multiple worker processes plus scheduler, "
        "while parallel modes sustain 71.6%–92.4% CPU utilization compared to 35.9%–49.6% sequential.",
        s_body,
    ))
    story.append(KeepTogether([
        _img_flowable(CHARTS_DIR / "fig4_ram_cpu.png", max_w_mm=174.0),
        Paragraph("Figure 4: Mean Peak RAM (MB) and Mean CPU Utilization (%) across all 207 runs (4 fast K-Means seq runs flagged at 0%).", s_cap),
    ]))

    # ------------------------------------------------------------------
    # 8. FAULT TOLERANCE
    # ------------------------------------------------------------------
    story.append(Paragraph("6. Fault Tolerance Evaluation", s_h1))
    ft_rows = [["Rep", "Workers Killed", "Tasks Rescheduled", "Recovery Wall (s)", "Peak RAM (MB)", "CPU (%)", "All 4 Flags Passed"]]
    for _, r in ft_df.iterrows():
        all_ok = bool(r["failure_detected"]) and bool(r["recovered"]) and bool(r["verified_against_sequential"]) and bool(r["all_simulations_completed"])
        ft_rows.append([
            str(int(r["repetition"])), str(int(r["workers_killed"])), f"{int(r['tasks_rescheduled'])} / {int(r['total_tasks'])}",
            f"{r['recovery_wall_time_s']:.3f}", f"{r['peak_ram_mb']:.1f}", f"{r['avg_cpu_percent']:.1f}%", str(all_ok),
        ])
    story.append(Paragraph("Table 13: Dask Distributed Fault-Tolerance Runs (4 Workers, 400k Monte Carlo Paths, Chunk=20k)", s_tbl_cap))
    story.append(_styled_table(ft_rows, col_widths=[14*mm, 24*mm, 30*mm, 28*mm, 24*mm, 20*mm, 28*mm], font_size=7.4))
    story.append(Paragraph(
        "Across 3 independent runs on a 4-worker Dask LocalCluster (Table 13, Figure 6), terminating one busy "
        "worker mid-flight via os._exit(1) caused Dask to detect the dead worker, reschedule 2 in-flight tasks per "
        "run onto surviving workers, and complete all 400,000 simulations in 5.20–5.71 s (mean 5.53 s). Every run "
        "matched the sequential baseline identically (mean_return 0.113827, var_95_return -0.131518, "
        "worst_1pct_return -0.244210) with all 4 verification flags True.",
        s_body,
    ))
    story.append(KeepTogether([
        _img_flowable(CHARTS_DIR / "fig6_fault_tolerance.png", max_w_mm=174.0),
        Paragraph("Figure 6: Dask fault-tolerance task rescheduling (Rep 1) and recovery wall time across 3 repetitions.", s_cap),
    ]))

    # ------------------------------------------------------------------
    # 9. THE APPLICATION
    # ------------------------------------------------------------------
    story.append(Paragraph("7. Interactive Streamlit Application", s_h1))
    story.append(Paragraph(
        "The Streamlit workbench (app/streamlit_app.py) provides three screens (Figure 8): (a) <b>Configure &amp; Run</b> "
        "for selecting problems, synthetic or CSV datasets, workers, chunk sizes, and scheduling; (b) <b>Live Monitor</b> "
        "displaying real-time CPU%, RAM, active workers, task progress, and the one-click Dask fault-tolerance demo; "
        "and (c) <b>Results &amp; Export</b> presenting Plotly charts, worker timelines, CSV export, and ReportLab PDF generation.",
        s_body,
    ))
    story.append(KeepTogether([
        _img_flowable(CHARTS_DIR / "fig8_gui.png", max_w_mm=174.0),
        Paragraph("Figure 8: Live Streamlit application screenshots: Configure & Run, Live Monitor during distributed run, and Results & Charts.", s_cap),
    ]))

    # ------------------------------------------------------------------
    # 10. DISCUSSION, LIMITATIONS, CONCLUSION
    # ------------------------------------------------------------------
    story.append(Paragraph("8. Discussion", s_h1))
    story.append(Paragraph(
        "<b>Why Distributed Loses on a Single Machine:</b> On one 4-core Windows host, Python multiprocessing shares "
        "memory pages at fork/spawn initialization and avoids TCP framing, whereas Dask Distributed routes every "
        "task future and result through a local TCP scheduler with 1.65–3.62 s startup and ~0.7–11.8 s estimated "
        "communication overhead. When chunk_size is small (e.g., 100), scheduling 10,000 Dask tasks creates "
        "94.66 s of overhead for 0.80 s of compute. <b>Multi-Node Cluster Extrapolation:</b> On a multi-node cluster "
        "with 16–64+ cores and datasets exceeding single-node RAM (tens of millions of points or multi-million-node "
        "graphs), multiprocessing cannot scale beyond one host, whereas Dask distributes memory and compute across "
        "nodes—provided adjacency structures use compact NumPy/CSR arrays rather than Python lists.",
        s_body,
    ))
    story.append(Paragraph(
        "<b>Amdahl's Law Evaluation:</b> Inverting Amdahl's Law s = (1/S(n) - 1/n) / (1 - 1/n) at n=4 for our "
        "best Multi-Core speedups yields effective serial fractions of s ≈ 0.323 for Graph 3k (S=2.360×), s ≈ 0.539 "
        "for K-Means 100k (S=1.529×), and s ≈ 0.535 for Monte Carlo 1M (S=1.535×). Scaling Graph to 100,000 nodes "
        "drops the effective serial fraction to s ≈ 0.031 (S=3.655×), confirming Gustafson's Law.",
        s_body,
    ))

    story.append(Paragraph("9. Limitations and Threats to Validity", s_h1))
    story.append(Paragraph(
        "(1) <b>Single-Machine 4-Core Hardware:</b> All runs share 4 physical cores on Windows 11, so Dask workers "
        "compete for the same CPU/memory bus. (2) <b>Estimated Communication Overhead:</b> comm_overhead_est_s is "
        "derived as execution_time_s - compute_time_s, not measured network bytes. (3) <b>Measurement Noise &amp; "
        "Polling Granularity:</b> Sub-second sequential baselines scatter (0.6383–1.4387), and 4 sub-0.16 s runs "
        "missed the 0.25 s CPU sampler. (4) <b>100k-Node Graph Dask Serialization:</b> Python list-of-lists "
        "adjacency representation caused Dask distributed to exceed 8 minutes at 100k nodes.",
        s_body,
    ))

    story.append(Paragraph("10. Conclusion", s_h1))
    story.append(Paragraph(
        "Multi-Core multiprocessing delivers consistent 1.53×–3.66× speedups on a single workstation, while LPT "
        "load balancing eliminates graph hub stragglers (imbalance 2.775 → 1.015, idle 63.97% → 1.47%). Dask "
        "Distributed trades single-node latency for cluster scalability and verified fault tolerance (100% recovery "
        "across 3 worker-crash runs), and external data-pack tests confirm numerical accuracy against scikit-learn "
        "and NetworkX.",
        s_body,
    ))

    # ------------------------------------------------------------------
    # 13. REFERENCES & APPENDIX
    # ------------------------------------------------------------------
    story.append(Paragraph("11. References", s_h1))
    refs = [
        "[1] G. M. Amdahl, 'Validity of the single processor approach to achieving large scale computing capabilities,' AFIPS Spring Joint Computer Conference, 1967, pp. 483–485.",
        "[2] J. L. Gustafson, 'Reevaluating Amdahl's Law,' Communications of the ACM, vol. 31, no. 5, pp. 532–533, 1988.",
        "[3] J. Dean and S. Ghemawat, 'MapReduce: Simplified data processing on large clusters,' OSDI, 2004, pp. 137–150.",
        "[4] Dask Development Team, 'Dask & Distributed Documentation (v2026.11.0),' https://distributed.dask.org/",
        "[5] F. Pedregosa et al., 'Scikit-learn: Machine Learning in Python,' JMLR 12, pp. 2825–2830, 2011.",
        "[6] A. Hagberg, P. Swart, and D. Chult, 'Exploring network structure, dynamics, and function using NetworkX,' SciPy, 2008.",
        "[7] C. R. Harris et al., 'Array programming with NumPy,' Nature 585, pp. 357–362, 2020.",
    ]
    for ref in refs:
        story.append(Paragraph(ref, ParagraphStyle("Ref", parent=s_body, fontSize=8.0, leading=10.5, spaceAfter=2.5)))

    story.append(Paragraph("Appendix A: CSV Schemas &amp; Reproduction Commands", s_h1))
    story.append(Paragraph(
        "<b>notebook_experiments.csv (207 rows, 37 cols):</b> problem, mode, num_workers, chunk_size, scheduling, "
        "load_balanced, dataset_size, repetition, execution_time_s, startup_time_s, total_wall_time_s, "
        "compute_time_s, comm_overhead_est_s, speedup, speedup_incl_setup, efficiency, peak_ram_mb, "
        "avg_cpu_percent, completed_tasks, failed_tasks, and 17 metric_* columns.<br/>"
        "<b>load_balancing_results.csv (3 rows):</b> strategy, wall_time, imbalance, idle_pct.<br/>"
        "<b>fault_tolerance_results.csv (3 rows):</b> repetition, num_workers, n_simulations, chunk_size, "
        "workers_killed, victim_worker, total_tasks, completed_tasks, tasks_rescheduled, recovery_wall_time_s, "
        "failure_detected, recovered, verified_against_sequential, all_simulations_completed.",
        s_body,
    ))
    story.append(Paragraph(
        "python -m pytest -v<br/>"
        "python scripts/run_experiments.py<br/>"
        "python scripts/load_balancing_experiment.py<br/>"
        "python scripts/run_provided_and_ft.py<br/>"
        "python scripts/build_report.py",
        s_code,
    ))

    doc = ReportDocTemplate(
        str(OUT_PDF),
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=15 * mm,
        bottomMargin=17 * mm,
    )
    doc.multiBuild(story, canvasmaker=NumberedCanvas)
    print(f"Built {OUT_PDF}")
    return OUT_PDF


def main() -> None:
    clean_and_aggregate()
    generate_all_charts()
    build_pdf_report()


if __name__ == "__main__":
    main()
