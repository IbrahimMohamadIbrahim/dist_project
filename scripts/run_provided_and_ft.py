"""Run Step 0 (data/provided/ experiments) and Step 2 (3x Dask fault-tolerance runs)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.generators import default_portfolio_config
from src.engines.fault_tolerance import run_dask_fault_tolerance_demo
from src.engines.graph import run_graph_processing
from src.engines.kmeans import init_kmeans_centers, run_kmeans
from src.engines.montecarlo import run_monte_carlo

DATA_DIR = ROOT / "data" / "provided"
OUT_TABLES = ROOT / "results" / "report_tables"


def _cluster_purity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    total = len(y_true)
    if total == 0:
        return 0.0
    purity_sum = 0
    for c in np.unique(y_pred):
        mask = y_pred == c
        _, counts = np.unique(y_true[mask], return_counts=True)
        purity_sum += int(counts.max())
    return purity_sum / total


def run_provided_kmeans() -> None:
    print("[Step 0.1] Loading data_kmeans_1M_5clusters.csv...", flush=True)
    df = pd.read_csv(DATA_DIR / "data_kmeans_1M_5clusters.csv")
    points = df[["x", "y"]].to_numpy(dtype=np.float64)
    labels_true = df["label"].to_numpy(dtype=np.int64)
    n_points = len(points)
    k = 5
    init_c = init_kmeans_centers(points, k=k, seed=42)

    # scikit-learn reference on the exact same initial centers
    t0 = time.perf_counter()
    sk = KMeans(n_clusters=k, init=init_c, n_init=1, tol=1e-8, max_iter=30).fit(points)
    sk_time = time.perf_counter() - t0
    sk_ari = float(adjusted_rand_score(labels_true, sk.labels_))
    sk_purity = float(_cluster_purity(labels_true, sk.labels_))

    rows = []
    for mode, nw in [("sequential", 1), ("multicore", 4)]:
        print(f"  Running K-Means 1M mode={mode} workers={nw}...", flush=True)
        res = run_kmeans(
            points=points,
            k=k,
            mode=mode,
            num_workers=nw,
            chunk_size=100_000,
            scheduling="dynamic",
            max_iter=30,
            seed=42,
            initial_centers=init_c,
        )
        centers = res.metrics["centers"]
        # Assign labels using converged centers to compute ARI & Purity
        diff = points[:, None, :] - centers[None, :, :]
        pred_labels = np.argmin(np.sum(diff * diff, axis=2), axis=1)
        ari = float(adjusted_rand_score(labels_true, pred_labels))
        purity = float(_cluster_purity(labels_true, pred_labels))
        center_diff = float(np.max(np.abs(centers - sk.cluster_centers_)))
        ari_vs_sk = float(adjusted_rand_score(sk.labels_, pred_labels))
        rows.append(
            {
                "dataset": "data_kmeans_1M_5clusters.csv",
                "n_rows": n_points,
                "seed": 42,
                "mode": mode,
                "num_workers": nw,
                "chunk_size": 100_000,
                "execution_time_s": round(res.execution_time, 6),
                "startup_time_s": round(res.startup_time, 6),
                "total_wall_time_s": round(res.total_wall_time, 6),
                "iterations": res.metrics["iterations"],
                "sse": round(float(res.metrics["sse"]), 2),
                "ari_vs_truth": round(ari, 6),
                "purity_vs_truth": round(purity, 6),
                "max_center_diff_vs_sklearn": center_diff,
                "ari_vs_sklearn": round(ari_vs_sk, 6),
                "sklearn_fit_time_s": round(sk_time, 6),
                "sklearn_ari_vs_truth": round(sk_ari, 6),
                "sklearn_purity_vs_truth": round(sk_purity, 6),
            }
        )
    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_TABLES / "provided_kmeans_1m.csv", index=False)
    print(out_df[["mode", "execution_time_s", "ari_vs_truth", "purity_vs_truth", "max_center_diff_vs_sklearn"]].to_string(index=False))


def run_provided_graph() -> None:
    print("[Step 0.2] Loading data_graph_100k_nodes.csv...", flush=True)
    df = pd.read_csv(DATA_DIR / "data_graph_100k_nodes.csv")
    src = df["source"].to_numpy(dtype=np.int32)
    dst = df["target"].to_numpy(dtype=np.int32)
    w = df["weight"].to_numpy(dtype=np.float64)
    n_nodes = int(max(src.max(), dst.max()) + 1)
    n_edges = len(df)

    out_adj: list[list[int]] = [[] for _ in range(n_nodes)]
    in_adj: list[list[int]] = [[] for _ in range(n_nodes)]
    for u, v in zip(src.tolist(), dst.tolist()):
        out_adj[u].append(v)
        out_adj[v].append(u)
        in_adj[v].append(u)
        in_adj[u].append(v)

    # Weighted CSR for Dijkstra
    rows_sym = np.concatenate([src, dst])
    cols_sym = np.concatenate([dst, src])
    weights_sym = np.concatenate([w, w])
    w_csr = csr_matrix((weights_sym, (rows_sym, cols_sym)), shape=(n_nodes, n_nodes))

    step = max(1, n_nodes // 32)
    bfs_sources = list(range(0, n_nodes, step))[:32]
    t0 = time.perf_counter()
    dist_w = dijkstra(w_csr, directed=False, indices=bfs_sources)
    dijkstra_time = time.perf_counter() - t0
    finite_w = dist_w[np.isfinite(dist_w) & (dist_w > 0)]
    mean_w_dist = float(np.mean(finite_w))

    rows = []
    for mode, nw in [("sequential", 1), ("multicore", 4)]:
        print(f"  Running Graph 100k mode={mode} workers={nw}...", flush=True)
        res = run_graph_processing(
            out_adj=out_adj,
            in_adj=in_adj,
            algorithm="all",
            bfs_sources=bfs_sources,
            mode=mode,
            num_workers=nw,
            chunk_size=10_000,
            scheduling="dynamic",
            pr_max_iter=20,
        )
        bfs_dists = np.concatenate([res.metrics["bfs_distances"][s] for s in bfs_sources])
        valid_bfs = bfs_dists[bfs_dists > 0]
        mean_bfs_dist = float(np.mean(valid_bfs))
        top_pr_node = int(np.argmax(res.metrics["pagerank"]))
        top_pr_val = float(np.max(res.metrics["pagerank"]))
        top_deg_node = int(np.argmax(res.metrics["degree_centrality"]))
        top_deg_val = float(np.max(res.metrics["degree_centrality"]))

        rows.append(
            {
                "dataset": "data_graph_100k_nodes.csv",
                "n_nodes_loaded": n_nodes,
                "n_edges_loaded": n_edges,
                "seed": 42,
                "mode": mode,
                "num_workers": nw,
                "chunk_size": 10_000,
                "execution_time_s": round(res.execution_time, 6),
                "startup_time_s": round(res.startup_time, 6),
                "total_wall_time_s": round(res.total_wall_time, 6),
                "mean_bfs_unweighted_hops": round(mean_bfs_dist, 4),
                "dijkstra_weighted_time_s": round(dijkstra_time, 6),
                "mean_dijkstra_weighted_dist": round(mean_w_dist, 4),
                "top_pagerank_node": top_pr_node,
                "top_pagerank_val": round(top_pr_val, 6),
                "top_degree_node": top_deg_node,
                "top_degree_val": round(top_deg_val, 6),
            }
        )
    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_TABLES / "provided_graph_100k.csv", index=False)
    print(out_df[["mode", "execution_time_s", "mean_bfs_unweighted_hops", "mean_dijkstra_weighted_dist", "top_pagerank_node"]].to_string(index=False))


def run_provided_montecarlo() -> None:
    print("[Step 0.3] Loading data_montecarlo_returns_50k_x_20.csv...", flush=True)
    df = pd.read_csv(DATA_DIR / "data_montecarlo_returns_50k_x_20.csv")
    asset_cols = [c for c in df.columns if c.startswith("asset")]
    returns_mat = df[asset_cols].to_numpy(dtype=np.float64)  # (50000, 20)
    n_rows, n_assets = returns_mat.shape

    # Bootstrap 100,000 annual paths (252 trading days each) from empirical log-returns
    n_paths = 100_000
    n_days = 252
    weights = np.full(n_assets, 1.0 / n_assets, dtype=np.float64)
    rng = np.random.default_rng(42)
    t0 = time.perf_counter()
    # Chunked bootstrap to keep memory low
    port_returns = np.empty(n_paths, dtype=np.float64)
    batch = 10_000
    for start in range(0, n_paths, batch):
        end = min(start + batch, n_paths)
        b_len = end - start
        idx = rng.integers(0, n_rows, size=(b_len, n_days))
        # Daily log-returns summed over 252 days -> asset simple returns -> weighted portfolio return
        cum_log = returns_mat[idx].sum(axis=1)  # (b_len, 20)
        asset_simple_ret = np.expm1(cum_log)
        port_returns[start:end] = asset_simple_ret @ weights
    boot_time = time.perf_counter() - t0

    boot_mean = float(np.mean(port_returns))
    boot_prob_loss = float(np.mean(port_returns < 0.0))
    boot_var_95 = float(np.percentile(port_returns, 5.0))
    cutoff_5 = np.percentile(port_returns, 5.0)
    boot_cvar_95 = float(np.mean(port_returns[port_returns <= cutoff_5]))
    cutoff_1 = np.percentile(port_returns, 1.0)
    boot_cvar_1 = float(np.mean(port_returns[port_returns <= cutoff_1]))

    # Compare with repo's own GBM generator (20 assets, empirical annualized parameters + default_portfolio_config(20))
    emp_mu_annual = (returns_mat.mean(axis=0) * n_days).tolist()
    emp_vol_annual = (returns_mat.std(axis=0) * np.sqrt(n_days)).tolist()
    emp_corr = np.corrcoef(returns_mat, rowvar=False).tolist()
    emp_cfg = {
        "weights": weights.tolist(),
        "mean_returns": emp_mu_annual,
        "volatilities": emp_vol_annual,
        "corr_matrix": emp_corr,
        "initial_value": 100_000.0,
        "horizon_years": 1.0,
    }
    res_gbm_emp = run_monte_carlo(
        n_simulations=n_paths,
        portfolio_config=emp_cfg,
        mode="sequential",
        chunk_size=10_000,
        seed=42,
    )
    res_gbm_def = run_monte_carlo(
        n_simulations=n_paths,
        portfolio_config=default_portfolio_config(20),
        mode="sequential",
        chunk_size=10_000,
        seed=42,
    )

    rows = [
        {
            "method": "Bootstrap (data_montecarlo_returns_50k_x_20.csv)",
            "n_rows_source": n_rows,
            "n_assets": n_assets,
            "n_paths": n_paths,
            "seed": 42,
            "execution_time_s": round(boot_time, 6),
            "mean_return": round(boot_mean, 6),
            "prob_loss": round(boot_prob_loss, 6),
            "var_95_return": round(boot_var_95, 6),
            "cvar_95_return": round(boot_cvar_95, 6),
            "worst_1pct_cvar": round(boot_cvar_1, 6),
        },
        {
            "method": "Repo GBM (empirical 20-asset params)",
            "n_rows_source": n_rows,
            "n_assets": n_assets,
            "n_paths": n_paths,
            "seed": 42,
            "execution_time_s": round(res_gbm_emp.execution_time, 6),
            "mean_return": round(res_gbm_emp.metrics["mean_return"], 6),
            "prob_loss": round(res_gbm_emp.metrics["prob_loss"], 6),
            "var_95_return": round(res_gbm_emp.metrics["var_95_return"], 6),
            "cvar_95_return": float("nan"),
            "worst_1pct_cvar": round(res_gbm_emp.metrics["worst_1pct_return"], 6),
        },
        {
            "method": "Repo GBM (default_portfolio_config(20))",
            "n_rows_source": 0,
            "n_assets": n_assets,
            "n_paths": n_paths,
            "seed": 42,
            "execution_time_s": round(res_gbm_def.execution_time, 6),
            "mean_return": round(res_gbm_def.metrics["mean_return"], 6),
            "prob_loss": round(res_gbm_def.metrics["prob_loss"], 6),
            "var_95_return": round(res_gbm_def.metrics["var_95_return"], 6),
            "cvar_95_return": float("nan"),
            "worst_1pct_cvar": round(res_gbm_def.metrics["worst_1pct_return"], 6),
        },
    ]
    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_TABLES / "provided_montecarlo_50k.csv", index=False)
    print(out_df[["method", "mean_return", "prob_loss", "var_95_return", "worst_1pct_cvar"]].to_string(index=False))


def run_fault_tolerance_3x() -> None:
    print("[Step 2] Running Dask fault-tolerance demo 3 times (4 workers)...", flush=True)
    ft_rows = []
    for rep in range(1, 4):
        print(f"  Fault tolerance rep {rep}/3...", flush=True)
        res = run_dask_fault_tolerance_demo(
            n_simulations=400_000,
            chunk_size=20_000,
            num_workers=4,
            seed=42,
        )
        rescheduled_count = sum(1 for r in res.task_records if r.status == "rescheduled")
        all_sims_done = int(res.metrics.get("total_simulations", 0)) == 400_000
        ft_rows.append(
            {
                "repetition": rep,
                "num_workers": res.num_workers,
                "n_simulations": res.dataset_size,
                "chunk_size": res.chunk_size,
                "workers_killed": 1 if res.metrics.get("failure_detected") else 0,
                "victim_worker": res.metrics.get("victim_worker", ""),
                "total_tasks": len(res.task_records),
                "completed_tasks": res.completed_tasks,
                "tasks_rescheduled": rescheduled_count,
                "failed_tasks_event_count": res.failed_tasks,
                "recovery_wall_time_s": round(res.execution_time, 6),
                "compute_time_s": round(res.compute_time, 6),
                "comm_overhead_est_s": round(res.comm_overhead_est, 6),
                "peak_ram_mb": round(res.peak_ram_mb, 2),
                "avg_cpu_percent": round(res.avg_cpu_percent, 2),
                "failure_detected": bool(res.metrics.get("failure_detected")),
                "recovered": bool(res.metrics.get("recovered")),
                "verified_against_sequential": bool(res.metrics.get("verified_against_sequential")),
                "all_simulations_completed": all_sims_done,
                "mean_return": round(float(res.metrics["mean_return"]), 6),
                "var_95_return": round(float(res.metrics["var_95_return"]), 6),
                "worst_1pct_return": round(float(res.metrics["worst_1pct_return"]), 6),
            }
        )
        if rep == 1:
            task_rows = [
                {
                    "task_id": r.task_id,
                    "worker_id": r.worker_id,
                    "start_time": round(r.start_time, 6),
                    "end_time": round(r.end_time, 6),
                    "duration": round(r.duration, 6),
                    "status": r.status,
                    "chunk_size": r.chunk_size,
                }
                for r in res.task_records
            ]
            pd.DataFrame(task_rows).to_csv(OUT_TABLES / "fault_tolerance_tasks.csv", index=False)

    ft_df = pd.DataFrame(ft_rows)
    ft_df.to_csv(ROOT / "results" / "fault_tolerance_results.csv", index=False)
    print(ft_df[["repetition", "workers_killed", "tasks_rescheduled", "recovery_wall_time_s", "failure_detected", "recovered", "verified_against_sequential", "all_simulations_completed"]].to_string(index=False))


if __name__ == "__main__":
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    run_provided_kmeans()
    run_provided_graph()
    run_provided_montecarlo()
    run_fault_tolerance_3x()
