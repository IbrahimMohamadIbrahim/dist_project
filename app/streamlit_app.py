"""Streamlit GUI for the Distributed Processing Final Project."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from data.generators import (
    default_portfolio_config,
    generate_graph,
    generate_kmeans_data,
    load_graph_edgelist,
    load_kmeans_csv,
)
from src.common.models import ExperimentResult
from src.engines.fault_tolerance import run_dask_fault_tolerance_demo
from src.engines.kmeans import init_kmeans_centers
from src.engines.runner import compute_speedup_and_efficiency, run_single_experiment
from src.monitoring.monitor import MonitoringEngine
from src.results.charts import (
    chart_chunk_size_effect,
    chart_execution_time_modes,
    chart_speedup_efficiency,
    chart_worker_timeline,
    results_to_dataframe,
)
from src.results.export import export_results_csv, generate_pdf_report


st.set_page_config(
    page_title="Distributed Processing Lab",
    page_icon="⚡",
    layout="wide",
)


def _init_state() -> None:
    if "history" not in st.session_state:
        st.session_state.history = []  # list[ExperimentResult]
    if "monitor" not in st.session_state:
        st.session_state.monitor = MonitoringEngine()
    if "worker_thread" not in st.session_state:
        st.session_state.worker_thread = None
    if "job_running" not in st.session_state:
        st.session_state.job_running = False
    if "job_results_buffer" not in st.session_state:
        st.session_state.job_results_buffer = []
    if "job_error" not in st.session_state:
        st.session_state.job_error = None
    if "ft_result" not in st.session_state:
        st.session_state.ft_result = None


def _background_experiment_job(
    params: dict,
    monitor: MonitoringEngine,
    results_buffer: list[ExperimentResult],
    error_holder: list[str],
) -> None:
    """Run selected mode(s) and repetitions in a background thread."""
    try:
        problem = params["problem"]
        modes = params["modes"]
        reps = params["repetitions"]

        # Pre-generate or use uploaded dataset once so all modes use identical inputs
        kmeans_points = params.get("kmeans_points")
        kmeans_init = None
        graph_adj = params.get("graph_adj")
        mc_portfolio = params.get("mc_portfolio")

        if problem == "kmeans" and kmeans_points is None:
            kmeans_points = generate_kmeans_data(
                params["dataset_size"],
                n_features=params["kmeans_features"],
                n_centers=params["kmeans_k"],
                seed=params["seed"],
            )
        if problem == "kmeans":
            kmeans_init = init_kmeans_centers(
                kmeans_points, params["kmeans_k"], seed=params["seed"]
            )

        if problem == "graph" and graph_adj is None:
            graph_adj = generate_graph(
                n_nodes=params["dataset_size"],
                avg_degree=params["graph_avg_degree"],
                graph_type=params["graph_type"],
                seed=params["seed"],
            )

        if problem == "montecarlo" and mc_portfolio is None:
            mc_portfolio = default_portfolio_config(params["mc_assets"])

        for rep in range(1, reps + 1):
            for mode_name in modes:
                if monitor.cancel_requested:
                    break
                res = run_single_experiment(
                    problem=problem,
                    mode=mode_name,
                    dataset_size=(
                        len(kmeans_points)
                        if problem == "kmeans"
                        else (len(graph_adj[0]) if problem == "graph" else params["dataset_size"])
                    ),
                    num_workers=params["num_workers"],
                    chunk_size=params["chunk_size"],
                    scheduling=params["scheduling"],
                    load_balanced=params["load_balanced"],
                    seed=params["seed"],
                    repetition=rep,
                    monitor=monitor,
                    kmeans_points=kmeans_points,
                    kmeans_k=params["kmeans_k"],
                    kmeans_max_iter=params["kmeans_max_iter"],
                    kmeans_init_centers=kmeans_init,
                    graph_adj=graph_adj,
                    graph_algorithm=params["graph_algorithm"],
                    mc_portfolio=mc_portfolio,
                )
                results_buffer.append(res)
    except Exception as exc:
        error_holder.append(f"{type(exc).__name__}: {exc}")


def _background_ft_job(
    params: dict,
    monitor: MonitoringEngine,
    results_buffer: list[ExperimentResult],
    error_holder: list[str],
) -> None:
    try:
        res = run_dask_fault_tolerance_demo(
            n_simulations=params["ft_sims"],
            chunk_size=params["ft_chunk"],
            num_workers=params["num_workers"],
            seed=params["seed"],
            monitor=monitor,
        )
        results_buffer.append(res)
    except Exception as exc:
        error_holder.append(f"{type(exc).__name__}: {exc}")


def _sync_finished_job() -> None:
    thread: threading.Thread | None = st.session_state.worker_thread
    if st.session_state.job_running and thread is not None and not thread.is_alive():
        st.session_state.job_running = False
        errors = st.session_state.get("_err_holder") or []
        st.session_state.job_error = "\n".join(errors) or None
        if st.session_state.job_results_buffer:
            for r in st.session_state.job_results_buffer:
                if r.problem == "montecarlo_fault_tolerance":
                    st.session_state.ft_result = r
                else:
                    st.session_state.history.append(r)
            compute_speedup_and_efficiency(st.session_state.history)
            st.session_state.job_results_buffer = []


_init_state()
_sync_finished_job()

st.title("⚡ Distributed Processing Workbench")
st.caption(
    "Compare Sequential, Multi-core (multiprocessing), and Distributed (Dask) execution "
    "across K-Means Clustering, Large-Scale Graph Processing, and Monte Carlo Simulation."
)

if st.session_state.job_error:
    st.error(f"Experiment failed: {st.session_state.job_error}")

tab_config, tab_monitor, tab_results = st.tabs(
    ["⚙️ Configure & Run", "📡 Live Monitor", "📊 Results & Export"]
)

# ---------------------------------------------------------------------------
# SCREEN 1: CONFIGURE & RUN
# ---------------------------------------------------------------------------
with tab_config:
    col_left, col_right = st.columns([1.2, 1.0], gap="large")

    with col_left:
        st.subheader("1. Problem & Dataset")
        problem_label = st.selectbox(
            "Select Problem",
            ["K-Means Clustering", "Large-Scale Graph Processing", "Monte Carlo Simulation"],
        )
        problem_key = {
            "K-Means Clustering": "kmeans",
            "Large-Scale Graph Processing": "graph",
            "Monte Carlo Simulation": "montecarlo",
        }[problem_label]

        dataset_source = st.radio(
            "Dataset Source",
            ["Generate Synthetic", "Upload File"],
            horizontal=True,
        )

        kmeans_points = None
        graph_adj = None
        dataset_size = 50_000

        if problem_key == "kmeans":
            if dataset_source == "Upload File":
                up = st.file_uploader("Upload numeric CSV", type=["csv"])
                if up is not None:
                    kmeans_points = load_kmeans_csv(up)
                    dataset_size = len(kmeans_points)
                    st.success(f"Loaded {dataset_size:,} points ({kmeans_points.shape[1]} features).")
            else:
                dataset_size = st.select_slider(
                    "Number of Points",
                    options=[1_000, 10_000, 50_000, 100_000, 500_000, 1_000_000],
                    value=50_000,
                )
            c1, c2, c3 = st.columns(3)
            kmeans_k = c1.number_input("Clusters (K)", min_value=2, max_value=50, value=5)
            kmeans_features = c2.number_input("Features", min_value=2, max_value=32, value=4)
            kmeans_max_iter = c3.number_input("Max Iterations", min_value=1, max_value=200, value=25)
            graph_type, graph_avg_degree, graph_algorithm, mc_assets = "barabasi_albert", 6, "all", 4

        elif problem_key == "graph":
            if dataset_source == "Upload File":
                up = st.file_uploader("Upload Edge List (CSV/TXT)", type=["csv", "txt", "edgelist"])
                if up is not None:
                    graph_adj = load_graph_edgelist(up)
                    dataset_size = len(graph_adj[0])
                    st.success(f"Loaded graph with {dataset_size:,} nodes.")
            else:
                dataset_size = st.select_slider(
                    "Number of Nodes",
                    options=[200, 1_000, 2_500, 5_000, 10_000, 25_000],
                    value=2_500,
                )
            c1, c2, c3 = st.columns(3)
            graph_type = c1.selectbox("Graph Model", ["barabasi_albert", "erdos_renyi", "watts_strogatz"])
            graph_avg_degree = c2.number_input("Avg Degree", min_value=2, max_value=50, value=6)
            graph_algorithm = c3.selectbox("Algorithm", ["all", "bfs", "pagerank", "degree"])
            kmeans_k, kmeans_features, kmeans_max_iter, mc_assets = 5, 4, 25, 4

        else:  # montecarlo
            if dataset_source == "Upload File":
                st.info("Monte Carlo has no file upload; synthetic portfolio data is used.")
            dataset_size = st.select_slider(
                "Number of Simulations",
                options=[10_000, 100_000, 500_000, 1_000_000, 5_000_000, 10_000_000],
                value=100_000,
            )
            mc_assets = st.slider("Portfolio Assets", min_value=3, max_value=12, value=4)
            kmeans_k, kmeans_features, kmeans_max_iter = 5, 4, 25
            graph_type, graph_avg_degree, graph_algorithm = "barabasi_albert", 6, "all"

    with col_right:
        st.subheader("2. Execution & Scheduling")
        mode_choice = st.selectbox(
            "Execution Mode",
            ["Compare All 3 Modes", "sequential", "multicore", "distributed"],
        )
        modes_to_run = (
            ["sequential", "multicore", "distributed"]
            if mode_choice == "Compare All 3 Modes"
            else [mode_choice]
        )

        c1, c2 = st.columns(2)
        num_workers = c1.slider("Number of Workers", min_value=1, max_value=16, value=4)
        chunk_size = c2.select_slider(
            "Chunk Size",
            options=[100, 500, 1_000, 5_000, 10_000, 25_000, 50_000],
            value=10_000 if problem_key != "graph" else 500,
        )

        c3, c4 = st.columns(2)
        scheduling = c3.radio("Task Scheduling", ["dynamic", "static"], horizontal=True)
        load_balanced = c4.checkbox("Enable LPT Load Balancing", value=True)

        c5, c6 = st.columns(2)
        repetitions = c5.number_input("Repetitions", min_value=1, max_value=10, value=3)
        seed = c6.number_input("Random Seed", min_value=0, max_value=999_999, value=42)

        st.divider()
        b1, b2 = st.columns(2)
        start_clicked = b1.button(
            "▶ Start Experiment",
            type="primary",
            use_container_width=True,
            disabled=st.session_state.job_running,
        )
        stop_clicked = b2.button(
            "⏹ Stop",
            use_container_width=True,
            disabled=not st.session_state.job_running,
        )

        if start_clicked:
            st.session_state.job_results_buffer = []
            st.session_state.job_error = None
            err_holder: list[str] = []
            st.session_state._err_holder = err_holder
            params = {
                "problem": problem_key,
                "modes": modes_to_run,
                "dataset_size": int(dataset_size),
                "num_workers": int(num_workers),
                "chunk_size": int(chunk_size),
                "scheduling": scheduling,
                "load_balanced": bool(load_balanced),
                "repetitions": int(repetitions),
                "seed": int(seed),
                "kmeans_points": kmeans_points,
                "kmeans_k": int(kmeans_k),
                "kmeans_features": int(kmeans_features),
                "kmeans_max_iter": int(kmeans_max_iter),
                "graph_adj": graph_adj,
                "graph_type": graph_type,
                "graph_avg_degree": int(graph_avg_degree),
                "graph_algorithm": graph_algorithm,
                "mc_assets": int(mc_assets),
            }
            t = threading.Thread(
                target=_background_experiment_job,
                args=(
                    params,
                    st.session_state.monitor,
                    st.session_state.job_results_buffer,
                    err_holder,
                ),
                daemon=True,
            )
            st.session_state.worker_thread = t
            st.session_state.job_running = True
            t.start()
            st.toast("Experiment started! Switch to Live Monitor to watch progress.")
            st.rerun()

        if stop_clicked:
            st.session_state.monitor.request_cancel()
            st.warning("Stop signal sent to running computation.")


# ---------------------------------------------------------------------------
# SCREEN 2: LIVE MONITOR
# ---------------------------------------------------------------------------
with tab_monitor:
    snap = st.session_state.monitor.get_snapshot()

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Current Mode", snap.current_mode)
    m2.metric("Active Workers", snap.active_workers)
    m3.metric("Completed Tasks", f"{snap.completed_tasks} / {snap.total_tasks}")
    m4.metric("Failed Tasks", snap.failed_tasks)
    m5.metric("Elapsed Time", f"{snap.elapsed_time:.2f} s")

    r1, r2, r3 = st.columns(3)
    r1.metric("CPU Usage", f"{snap.cpu_percent:.1f}%")
    r2.metric("Current RAM", f"{snap.ram_mb:.1f} MB")
    r3.metric("Peak RAM", f"{snap.peak_ram_mb:.1f} MB")

    progress = (
        min(1.0, snap.completed_tasks / snap.total_tasks) if snap.total_tasks > 0 else 0.0
    )
    st.progress(progress, text=f"Status: {snap.status.upper()} ({progress * 100:.1f}%)")

    st.subheader("🛡️ Dask Fault-Tolerance Demo (Section 6.4)")
    st.write(
        "Starts a distributed Monte Carlo computation on a 4-worker Dask LocalCluster, "
        "terminates one worker mid-execution, detects the failure, reschedules unfinished "
        "tasks onto remaining workers, and verifies the result matches Sequential."
    )
    ft_col1, ft_col2 = st.columns(2)
    ft_sims = ft_col1.number_input(
        "Simulations",
        min_value=10_000,
        max_value=5_000_000,
        value=400_000,
        step=50_000,
    )
    ft_chunk = ft_col2.number_input(
        "Chunk size",
        min_value=1_000,
        max_value=500_000,
        value=20_000,
        step=5_000,
    )
    if st.button(
        "🔥 Run Fault-Tolerance Demo",
        disabled=st.session_state.job_running,
    ):
        st.session_state.job_results_buffer = []
        st.session_state.job_error = None
        err_holder = []
        st.session_state._err_holder = err_holder
        t = threading.Thread(
            target=_background_ft_job,
            args=(
                {
                    "ft_sims": int(ft_sims),
                    "ft_chunk": int(ft_chunk),
                    "num_workers": int(num_workers),
                    "seed": int(seed),
                },
                st.session_state.monitor,
                st.session_state.job_results_buffer,
                err_holder,
            ),
            daemon=True,
        )
        st.session_state.worker_thread = t
        st.session_state.job_running = True
        t.start()
        st.rerun()

    if st.session_state.ft_result is not None:
        ft = st.session_state.ft_result
        verified_seq = ft.metrics.get("verified_against_sequential", False)
        verified = verified_seq and ft.metrics.get("recovered", False)
        if verified:
            st.success(
                f"Fault-Tolerance Recovery PASSED | Victim Worker: `{ft.metrics.get('victim_worker')}` | "
                f"Task Records: {len(ft.task_records)} | Verified vs Sequential: {verified_seq} | "
                f"Time: {ft.execution_time:.2f}s | Completed: {ft.completed_tasks} | "
                f"Mean Return: {ft.metrics.get('mean_return', 0):.6f}"
            )
        else:
            st.error(
                f"Fault-Tolerance verification failed | Victim Worker: `{ft.metrics.get('victim_worker')}` | "
                f"Task Records: {len(ft.task_records)} | Verified vs Sequential: {verified_seq}"
            )

    st.subheader("Live Execution Events")
    st.code("\n".join(snap.events) if snap.events else "No events recorded yet.", language="text")


# ---------------------------------------------------------------------------
# SCREEN 3: RESULTS & EXPORT
# ---------------------------------------------------------------------------
with tab_results:
    history: list[ExperimentResult] = st.session_state.history
    if not history and st.session_state.ft_result is None:
        st.info("Run an experiment in **Configure & Run** to view charts, tables, and exports.")
    else:
        df = results_to_dataframe(history)
        if not df.empty:
            fastest = df.loc[df["execution_time_s"].idxmin()]
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Total Runs", len(df))
            k2.metric("Fastest Mode", str(fastest["mode"]))
            best = df["speedup"].max()
            k3.metric("Best Speedup", "N/A" if pd.isna(best) else f"{best:.2f}x")
            k4.metric("Max Peak RAM", f"{df['peak_ram_mb'].max():.1f} MB")

            c_left, c_right = st.columns(2)
            with c_left:
                st.plotly_chart(chart_execution_time_modes(df), use_container_width=True)
            with c_right:
                st.plotly_chart(chart_speedup_efficiency(df), use_container_width=True)

            st.plotly_chart(chart_chunk_size_effect(df), use_container_width=True)

        # Worker Timeline selector
        timeline_candidates = history + (
            [st.session_state.ft_result] if st.session_state.ft_result is not None else []
        )
        if timeline_candidates:
            labels = [
                f"#{i+1}: {r.problem} | {r.mode} | n={r.num_workers} | chunk={r.chunk_size} | {r.scheduling}"
                for i, r in enumerate(timeline_candidates)
            ]
            selected_idx = st.selectbox(
                "Select Run for Worker Timeline",
                range(len(timeline_candidates)),
                format_func=lambda i: labels[i],
                index=len(timeline_candidates) - 1,
            )
            chosen_run = timeline_candidates[selected_idx]
            st.plotly_chart(
                chart_worker_timeline(chosen_run.task_records),
                use_container_width=True,
            )

        st.subheader("Experiment History")
        if not df.empty:
            st.dataframe(df, use_container_width=True)

        exp1, exp2, _ = st.columns([1, 1, 2])
        if not df.empty:
            csv_path = ROOT_DIR / "results" / "experiments_export.csv"
            if exp1.button("💾 Save CSV to results/"):
                export_results_csv(history, csv_path)
                st.success(f"Saved to {csv_path}")
            exp1.download_button(
                "⬇️ Download CSV",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name="distributed_processing_results.csv",
                mime="text/csv",
            )

            if exp2.button("📄 Generate PDF Report"):
                pdf_path = ROOT_DIR / "results" / "performance_report.pdf"
                recs = timeline_candidates[-1].task_records if timeline_candidates else []
                generate_pdf_report(history, recs, pdf_path)
                st.session_state.last_pdf = pdf_path.read_bytes()
                st.success(f"Generated PDF report at {pdf_path}")

            if "last_pdf" in st.session_state:
                exp2.download_button(
                    "⬇️ Download PDF Report",
                    data=st.session_state.last_pdf,
                    file_name="performance_report.pdf",
                    mime="application/pdf",
                )

if st.session_state.job_running:
    time.sleep(0.5)
    st.rerun()
