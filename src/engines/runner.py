"""Unified experiment runner supporting repetitions, speedup/efficiency, and all 3 problems."""

from __future__ import annotations

from typing import Any

import numpy as np

from data.generators import default_portfolio_config, generate_graph, generate_kmeans_data
from src.common.models import ExecutionMode, ExperimentResult, SchedulingPolicy
from src.engines.graph import run_graph_processing
from src.engines.kmeans import init_kmeans_centers, run_kmeans
from src.engines.montecarlo import run_monte_carlo
from src.monitoring.monitor import MonitoringEngine


def run_single_experiment(
    problem: str,
    mode: ExecutionMode | str,
    dataset_size: int,
    num_workers: int = 4,
    chunk_size: int = 10_000,
    scheduling: SchedulingPolicy | str = SchedulingPolicy.DYNAMIC,
    load_balanced: bool = False,
    seed: int = 42,
    repetition: int = 1,
    monitor: MonitoringEngine | None = None,
    # Problem-specific optional inputs
    kmeans_points: np.ndarray | None = None,
    kmeans_k: int = 5,
    kmeans_max_iter: int = 30,
    kmeans_init_centers: np.ndarray | None = None,
    graph_adj: tuple[list[list[int]], list[list[int]]] | None = None,
    graph_algorithm: str = "all",
    graph_avg_degree: int = 6,
    graph_type: str = "barabasi_albert",
    mc_portfolio: dict[str, Any] | None = None,
) -> ExperimentResult:
    """Run one problem in one execution mode."""
    if problem == "kmeans":
        pts = (
            kmeans_points
            if kmeans_points is not None
            else generate_kmeans_data(dataset_size, n_features=4, n_centers=kmeans_k, seed=seed)
        )
        init_c = (
            kmeans_init_centers
            if kmeans_init_centers is not None
            else init_kmeans_centers(pts, kmeans_k, seed=seed)
        )
        return run_kmeans(
            points=pts,
            k=kmeans_k,
            mode=mode,
            num_workers=num_workers,
            chunk_size=chunk_size,
            scheduling=scheduling,
            load_balanced=load_balanced,
            max_iter=kmeans_max_iter,
            seed=seed,
            initial_centers=init_c,
            monitor=monitor,
            repetition=repetition,
        )

    if problem == "graph":
        if graph_adj is not None:
            out_adj, in_adj = graph_adj
        else:
            out_adj, in_adj = generate_graph(
                n_nodes=dataset_size,
                avg_degree=graph_avg_degree,
                graph_type=graph_type,
                seed=seed,
            )
        return run_graph_processing(
            out_adj=out_adj,
            in_adj=in_adj,
            algorithm=graph_algorithm,
            mode=mode,
            num_workers=num_workers,
            chunk_size=chunk_size,
            scheduling=scheduling,
            load_balanced=load_balanced,
            monitor=monitor,
            repetition=repetition,
        )

    if problem == "montecarlo":
        cfg = mc_portfolio or default_portfolio_config(4)
        return run_monte_carlo(
            n_simulations=dataset_size,
            portfolio_config=cfg,
            mode=mode,
            num_workers=num_workers,
            chunk_size=chunk_size,
            scheduling=scheduling,
            load_balanced=load_balanced,
            seed=seed,
            monitor=monitor,
            repetition=repetition,
        )

    raise ValueError(f"Unknown problem: {problem}")


def compute_speedup_and_efficiency(results: list[ExperimentResult]) -> list[ExperimentResult]:
    """Update speedup S(n)=T1/Tn and efficiency E(n)=S(n)/n using matching sequential baselines."""
    def key(r: ExperimentResult) -> tuple:
        # Baseline must solve the same workload (size, chunk_size, K, graph density, algorithm).
        m = r.metrics
        return (r.problem, r.dataset_size, r.chunk_size, m.get("k"), m.get("n_edges"), m.get("algorithm"))

    seq_times: dict[tuple, list[float]] = {}
    seq_wall_times: dict[tuple, list[float]] = {}
    for r in results:
        if r.mode == ExecutionMode.SEQUENTIAL.value:
            seq_times.setdefault(key(r), []).append(r.execution_time)
            seq_wall_times.setdefault(key(r), []).append(r.total_wall_time)

    for r in results:
        times = seq_times.get(key(r))
        if times and r.execution_time > 0:
            r.speedup = (sum(times) / len(times)) / r.execution_time
            r.efficiency = r.speedup / max(1, r.num_workers)
        else:
            # No matching sequential run: leave empty instead of inventing 1.0
            r.speedup = float("nan")
            r.efficiency = float("nan")

        wall_times = seq_wall_times.get(key(r))
        if wall_times and r.total_wall_time > 0:
            r.speedup_incl_setup = (sum(wall_times) / len(wall_times)) / r.total_wall_time
        else:
            r.speedup_incl_setup = float("nan")
    return results
