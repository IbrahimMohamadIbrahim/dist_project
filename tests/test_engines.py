"""Automated correctness and edge-case tests for all three problems and fault tolerance."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest
from sklearn.cluster import KMeans

from data.generators import default_portfolio_config, generate_graph, generate_kmeans_data
from src.common.chunking import assign_static_chunks, make_index_chunks
from src.engines.fault_tolerance import run_dask_fault_tolerance_demo
from src.engines.graph import run_graph_processing
from src.engines.kmeans import init_kmeans_centers, run_kmeans
from src.engines.montecarlo import run_monte_carlo


# ---------------------------------------------------------------------------
# Chunking & Load Balancing Unit Tests
# ---------------------------------------------------------------------------
def test_make_index_chunks_non_divisible():
    chunks = make_index_chunks(103, 17)
    covered = []
    for s, e in chunks:
        covered.extend(range(s, e))
    assert covered == list(range(103))


def test_lpt_load_balancing_improves_balance():
    chunks = make_index_chunks(100, 10)
    # Skewed weights: first few chunks are very heavy
    weights = [100, 90, 80, 70, 10, 10, 10, 10, 10, 10]
    unbalanced = assign_static_chunks(chunks, num_workers=2, weights=weights, load_balanced=False)
    balanced = assign_static_chunks(chunks, num_workers=2, weights=weights, load_balanced=True)

    unbal_loads = [sum(weights[idx] for idx, _ in b) for b in unbalanced]
    bal_loads = [sum(weights[idx] for idx, _ in b) for b in balanced]
    assert max(bal_loads) - min(bal_loads) < max(unbal_loads) - min(unbal_loads)


# ---------------------------------------------------------------------------
# Problem 1: K-Means Correctness & Edge Cases
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n_points,k,chunk_size,num_workers", [
    (37, 3, 11, 2),       # very small + non-divisible chunk
    (20, 3, 50, 4),       # more workers than chunks
    (500, 4, 500, 1),     # 1 worker
    (2000, 5, 333, 2),    # medium + non-divisible chunk
])
def test_kmeans_all_modes_match_sklearn(n_points, k, chunk_size, num_workers):
    pts = generate_kmeans_data(n_points, n_features=3, n_centers=k, seed=123, cluster_std=0.6)
    init_c = init_kmeans_centers(pts, k, seed=123)

    res_seq = run_kmeans(pts, k=k, mode="sequential", chunk_size=chunk_size, initial_centers=init_c, max_iter=50)
    res_mc = run_kmeans(pts, k=k, mode="multicore", num_workers=num_workers, chunk_size=chunk_size, initial_centers=init_c, max_iter=50)
    res_dist = run_kmeans(pts, k=k, mode="distributed", num_workers=num_workers, chunk_size=chunk_size, initial_centers=init_c, max_iter=50)

    assert res_seq.metrics["iterations"] == res_mc.metrics["iterations"] == res_dist.metrics["iterations"]
    np.testing.assert_allclose(res_seq.metrics["centers"], res_mc.metrics["centers"], atol=1e-9)
    np.testing.assert_allclose(res_seq.metrics["centers"], res_dist.metrics["centers"], atol=1e-9)

    sk = KMeans(n_clusters=k, init=init_c, n_init=1, tol=1e-8, max_iter=50).fit(pts)
    np.testing.assert_allclose(res_seq.metrics["centers"], sk.cluster_centers_, atol=1e-5)


def test_kmeans_static_and_dynamic():
    pts = generate_kmeans_data(1000, n_features=4, n_centers=4, seed=7)
    init_c = init_kmeans_centers(pts, 4, seed=7)
    r_stat = run_kmeans(pts, k=4, mode="multicore", num_workers=2, chunk_size=150, scheduling="static", load_balanced=True, initial_centers=init_c)
    r_dyn = run_kmeans(pts, k=4, mode="multicore", num_workers=2, chunk_size=150, scheduling="dynamic", initial_centers=init_c)
    np.testing.assert_allclose(r_stat.metrics["centers"], r_dyn.metrics["centers"], atol=1e-9)


# ---------------------------------------------------------------------------
# Problem 2: Graph Processing Correctness & Edge Cases
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n_nodes,chunk_size,num_workers", [
    (23, 7, 2),    # very small + non-divisible
    (15, 50, 4),   # more workers than chunks
    (80, 25, 1),   # 1 worker
    (250, 40, 2),  # medium + non-divisible
])
def test_graph_all_modes_match_networkx(n_nodes, chunk_size, num_workers):
    out_adj, in_adj = generate_graph(n_nodes=n_nodes, avg_degree=4, graph_type="barabasi_albert", seed=42)
    sources = [0, min(5, n_nodes - 1), n_nodes - 1]

    res_seq = run_graph_processing(out_adj, in_adj, algorithm="all", bfs_sources=sources, mode="sequential", chunk_size=chunk_size)
    res_mc = run_graph_processing(out_adj, in_adj, algorithm="all", bfs_sources=sources, mode="multicore", num_workers=num_workers, chunk_size=chunk_size)
    res_dist = run_graph_processing(out_adj, in_adj, algorithm="all", bfs_sources=sources, mode="distributed", num_workers=num_workers, chunk_size=chunk_size)

    # BFS identical across all modes
    for s in sources:
        np.testing.assert_array_equal(res_seq.metrics["bfs_distances"][s], res_mc.metrics["bfs_distances"][s])
        np.testing.assert_array_equal(res_seq.metrics["bfs_distances"][s], res_dist.metrics["bfs_distances"][s])

    # Degree centrality identical across all modes
    np.testing.assert_allclose(res_seq.metrics["degree_centrality"], res_mc.metrics["degree_centrality"], atol=1e-12)
    np.testing.assert_allclose(res_seq.metrics["degree_centrality"], res_dist.metrics["degree_centrality"], atol=1e-12)

    # PageRank agrees within 1e-6 across all modes
    np.testing.assert_allclose(res_seq.metrics["pagerank"], res_mc.metrics["pagerank"], atol=1e-6)
    np.testing.assert_allclose(res_seq.metrics["pagerank"], res_dist.metrics["pagerank"], atol=1e-6)

    # Verify against NetworkX
    g_nx = nx.Graph()
    g_nx.add_nodes_from(range(n_nodes))
    for u, nbrs in enumerate(out_adj):
        for v in nbrs:
            g_nx.add_edge(u, v)

    nx_deg = nx.degree_centrality(g_nx)
    nx_deg_arr = np.array([nx_deg[i] for i in range(n_nodes)])
    np.testing.assert_allclose(res_seq.metrics["degree_centrality"], nx_deg_arr, atol=1e-12)

    nx_pr = nx.pagerank(g_nx, alpha=0.85, tol=1e-9, max_iter=200)
    nx_pr_arr = np.array([nx_pr[i] for i in range(n_nodes)])
    np.testing.assert_allclose(res_seq.metrics["pagerank"], nx_pr_arr, atol=1e-5)

    for s in sources:
        lengths = nx.single_source_shortest_path_length(g_nx, s)
        nx_dist = np.array([lengths.get(i, -1) for i in range(n_nodes)], dtype=np.int32)
        np.testing.assert_array_equal(res_seq.metrics["bfs_distances"][s], nx_dist)


# ---------------------------------------------------------------------------
# Problem 3: Monte Carlo Correctness & Edge Cases
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n_sims,chunk_size,num_workers", [
    (53, 17, 2),      # very small + non-divisible
    (40, 100, 4),     # more workers than chunks
    (500, 200, 1),    # 1 worker
    (5_000, 777, 2),  # non-divisible
])
def test_montecarlo_all_modes_identical(n_sims, chunk_size, num_workers):
    cfg = default_portfolio_config(4)
    r_seq = run_monte_carlo(n_sims, cfg, mode="sequential", chunk_size=chunk_size, seed=99)
    r_mc = run_monte_carlo(n_sims, cfg, mode="multicore", num_workers=num_workers, chunk_size=chunk_size, seed=99)
    r_dist = run_monte_carlo(n_sims, cfg, mode="distributed", num_workers=num_workers, chunk_size=chunk_size, seed=99)

    for key in ("total_simulations", "mean_return", "prob_loss", "var_95_return", "worst_1pct_return"):
        assert r_seq.metrics[key] == pytest.approx(r_mc.metrics[key], rel=1e-12, abs=1e-12)
        assert r_seq.metrics[key] == pytest.approx(r_dist.metrics[key], rel=1e-12, abs=1e-12)
    assert r_seq.metrics["total_simulations"] == n_sims


# ---------------------------------------------------------------------------
# Section 6.4: Dask Fault-Tolerance Scenario
# ---------------------------------------------------------------------------
def test_dask_fault_tolerance_recovery():
    n_sims = 50_000
    chunk_size = 5_000
    res = run_dask_fault_tolerance_demo(
        n_simulations=n_sims,
        chunk_size=chunk_size,
        num_workers=3,
        seed=42,
    )
    assert res.metrics["failure_detected"] is True
    assert res.metrics["recovered"] is True
    assert res.metrics["verified_against_sequential"] is True
    assert res.metrics["total_simulations"] == n_sims
    assert res.metrics["victim_worker"] is not None
    assert len(res.task_records) == n_sims // chunk_size


# ---------------------------------------------------------------------------
# Parallel BFS & Startup Time Telemetry Tests
# ---------------------------------------------------------------------------
def test_bfs_runs_in_parallel():
    out_adj, in_adj = generate_graph(
        n_nodes=3_000, avg_degree=8, graph_type="barabasi_albert", seed=42
    )
    res_seq = run_graph_processing(
        out_adj, in_adj, algorithm="bfs", mode="sequential", chunk_size=500
    )
    res_mc = run_graph_processing(
        out_adj, in_adj, algorithm="bfs", mode="multicore", num_workers=2, chunk_size=500
    )
    assert res_mc.metrics["bfs_task_count"] > 1
    assert res_mc.completed_tasks == res_mc.metrics["bfs_task_count"]
    for src, dist in res_seq.metrics["bfs_distances"].items():
        np.testing.assert_array_equal(res_mc.metrics["bfs_distances"][src], dist)


def test_startup_time_recorded():
    pts = generate_kmeans_data(200, n_features=3, n_centers=3, seed=42)
    init_c = init_kmeans_centers(pts, 3, seed=42)

    res_seq = run_kmeans(
        pts, k=3, mode="sequential", chunk_size=100, initial_centers=init_c, max_iter=10
    )
    assert res_seq.startup_time == 0.0

    res_dist = run_kmeans(
        pts,
        k=3,
        mode="distributed",
        num_workers=2,
        chunk_size=100,
        initial_centers=init_c,
        max_iter=10,
    )
    assert res_dist.startup_time > 0.0
    assert abs(res_dist.total_wall_time - (res_dist.startup_time + res_dist.execution_time)) < 1e-6
