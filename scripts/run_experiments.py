"""Run the complete benchmark suite and write results/notebook_experiments.csv."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from data.generators import default_portfolio_config, generate_graph, generate_kmeans_data
from src.common.models import ExperimentResult
from src.engines.graph import run_graph_processing
from src.engines.kmeans import init_kmeans_centers, run_kmeans
from src.engines.montecarlo import run_monte_carlo
from src.engines.runner import compute_speedup_and_efficiency
from src.results.charts import results_to_dataframe
from src.results.export import export_results_csv


def validate(results: list[ExperimentResult]) -> None:
    """Validate completeness, speedup baselines, and cross-mode result equality."""
    if not results:
        print("VALIDATION FAILED: no experiment results produced.", file=sys.stderr)
        sys.exit(1)

    # 1. Every (problem, mode, scheduling, load_balanced) combination must have >= 3 rows,
    #    and every problem must include sequential + the 3 parallel scheduling variants.
    counts: dict[tuple[str, str, str, bool], int] = {}
    for r in results:
        k = (r.problem, r.mode, r.scheduling, r.load_balanced)
        counts[k] = counts.get(k, 0) + 1

    for k, cnt in counts.items():
        if cnt < 3:
            print(f"VALIDATION FAILED: {k} has only {cnt} rows (< 3).", file=sys.stderr)
            sys.exit(1)

    required_variants = [
        ("sequential", "dynamic", False),
        ("multicore", "static", False),
        ("multicore", "static", True),
        ("multicore", "dynamic", False),
        ("distributed", "static", False),
        ("distributed", "static", True),
        ("distributed", "dynamic", False),
    ]
    for problem in ("kmeans", "graph", "montecarlo"):
        for mode, sched, lb in required_variants:
            if counts.get((problem, mode, sched, lb), 0) < 3:
                print(
                    f"VALIDATION FAILED: missing >= 3 rows for {(problem, mode, sched, lb)}.",
                    file=sys.stderr,
                )
                sys.exit(1)

    # 2. If a parallel row has a matching sequential baseline, speedup must not be NaN.
    def workload_key(r: ExperimentResult) -> tuple:
        m = r.metrics
        return (r.problem, r.dataset_size, m.get("k"), m.get("n_edges"), m.get("algorithm"))

    seq_keys = {workload_key(r) for r in results if r.mode == "sequential"}
    for r in results:
        if r.mode != "sequential" and workload_key(r) in seq_keys:
            if math.isnan(r.speedup) or math.isnan(r.speedup_incl_setup):
                print(
                    f"VALIDATION FAILED: NaN speedup for {r.problem} {r.mode} "
                    f"size={r.dataset_size} workers={r.num_workers} chunk={r.chunk_size}",
                    file=sys.stderr,
                )
                sys.exit(1)

    # 3. Cross-mode equality on primary configurations.
    for problem, size in [("kmeans", 100_000), ("graph", 3_000), ("montecarlo", 1_000_000)]:
        by_mode = {}
        for mode in ("sequential", "multicore", "distributed"):
            matches = [
                r
                for r in results
                if r.problem == problem
                and r.mode == mode
                and r.dataset_size == size
                and r.scheduling == "dynamic"
                and not r.load_balanced
            ]
            if not matches:
                print(f"VALIDATION FAILED: missing {problem} {mode} primary run.", file=sys.stderr)
                sys.exit(1)
            by_mode[mode] = matches[0]

        seq = by_mode["sequential"]
        for mode in ("multicore", "distributed"):
            par = by_mode[mode]
            if problem == "kmeans":
                if not np.allclose(seq.metrics["centers"], par.metrics["centers"], atol=1e-9):
                    print(f"VALIDATION FAILED: kmeans centers mismatch ({mode}).", file=sys.stderr)
                    sys.exit(1)
            elif problem == "graph":
                for s, dist in seq.metrics["bfs_distances"].items():
                    if not np.array_equal(dist, par.metrics["bfs_distances"][s]):
                        print(f"VALIDATION FAILED: graph BFS mismatch ({mode}).", file=sys.stderr)
                        sys.exit(1)
                if not np.allclose(seq.metrics["degree_centrality"], par.metrics["degree_centrality"], atol=1e-12):
                    print(f"VALIDATION FAILED: graph degree mismatch ({mode}).", file=sys.stderr)
                    sys.exit(1)
                if not np.allclose(seq.metrics["pagerank"], par.metrics["pagerank"], atol=1e-6):
                    print(f"VALIDATION FAILED: graph pagerank mismatch ({mode}).", file=sys.stderr)
                    sys.exit(1)
            elif problem == "montecarlo":
                for mk in ("total_simulations", "mean_return", "var_95_return", "worst_1pct_return"):
                    if not math.isclose(seq.metrics[mk], par.metrics[mk], rel_tol=1e-12, abs_tol=1e-12):
                        print(f"VALIDATION FAILED: montecarlo {mk} mismatch ({mode}).", file=sys.stderr)
                        sys.exit(1)


def main() -> list[ExperimentResult]:
    results: list[ExperimentResult] = []
    reps = 3

    # Shared inputs per problem
    pts_100k = generate_kmeans_data(100_000, n_features=4, n_centers=5, seed=42)
    init_c = init_kmeans_centers(pts_100k, 5, seed=42)

    out_adj, in_adj = generate_graph(
        n_nodes=3_000, avg_degree=8, graph_type="barabasi_albert", seed=42
    )

    cfg = default_portfolio_config(4)

    # ------------------------------------------------------------------
    # 1. Mode comparison + Scheduling & Load-Balancing matrix (3 reps)
    # ------------------------------------------------------------------
    sched_variants = [
        ("static", False),
        ("static", True),
        ("dynamic", False),
    ]

    for rep in range(1, reps + 1):
        # K-Means (100,000 points, chunk 10,000)
        results.append(
            run_kmeans(
                pts_100k,
                k=5,
                mode="sequential",
                chunk_size=10_000,
                initial_centers=init_c,
                max_iter=15,
                repetition=rep,
            )
        )
        for mode in ("multicore", "distributed"):
            for sched, lb in sched_variants:
                results.append(
                    run_kmeans(
                        pts_100k,
                        k=5,
                        mode=mode,
                        num_workers=4,
                        chunk_size=10_000,
                        scheduling=sched,
                        load_balanced=lb,
                        initial_centers=init_c,
                        max_iter=15,
                        repetition=rep,
                    )
                )

        # Graph (3,000 nodes, avg_degree 8, chunk 500, algorithm='all')
        results.append(
            run_graph_processing(
                out_adj,
                in_adj,
                algorithm="all",
                mode="sequential",
                chunk_size=500,
                pr_max_iter=20,
                repetition=rep,
            )
        )
        for mode in ("multicore", "distributed"):
            for sched, lb in sched_variants:
                results.append(
                    run_graph_processing(
                        out_adj,
                        in_adj,
                        algorithm="all",
                        mode=mode,
                        num_workers=4,
                        chunk_size=500,
                        scheduling=sched,
                        load_balanced=lb,
                        pr_max_iter=20,
                        repetition=rep,
                    )
                )

        # Monte Carlo (1,000,000 simulations, chunk 50,000)
        results.append(
            run_monte_carlo(
                1_000_000,
                cfg,
                mode="sequential",
                chunk_size=50_000,
                seed=42,
                repetition=rep,
            )
        )
        for mode in ("multicore", "distributed"):
            for sched, lb in sched_variants:
                results.append(
                    run_monte_carlo(
                        1_000_000,
                        cfg,
                        mode=mode,
                        num_workers=4,
                        chunk_size=50_000,
                        scheduling=sched,
                        load_balanced=lb,
                        seed=42,
                        repetition=rep,
                    )
                )

    # ------------------------------------------------------------------
    # 2. Worker scaling (1, 2, 4 workers) x 3 reps
    #    (4 workers dynamic already ran above; run 1 and 2 workers here)
    # ------------------------------------------------------------------
    for rep in range(1, reps + 1):
        for nw in (1, 2):
            for mode in ("multicore", "distributed"):
                results.append(
                    run_kmeans(
                        pts_100k,
                        k=5,
                        mode=mode,
                        num_workers=nw,
                        chunk_size=10_000,
                        initial_centers=init_c,
                        max_iter=15,
                        repetition=rep,
                    )
                )
                results.append(
                    run_graph_processing(
                        out_adj,
                        in_adj,
                        algorithm="all",
                        mode=mode,
                        num_workers=nw,
                        chunk_size=500,
                        pr_max_iter=20,
                        repetition=rep,
                    )
                )
                results.append(
                    run_monte_carlo(
                        1_000_000,
                        cfg,
                        mode=mode,
                        num_workers=nw,
                        chunk_size=50_000,
                        seed=42,
                        repetition=rep,
                    )
                )

    # ------------------------------------------------------------------
    # 3. Chunk-size study (100, 1000, 10000, 50000) x 3 reps
    #    Uses 200,000 sims for Monte Carlo (with matching sequential baseline)
    # ------------------------------------------------------------------
    for rep in range(1, reps + 1):
        results.append(
            run_monte_carlo(
                200_000,
                cfg,
                mode="sequential",
                chunk_size=10_000,
                seed=42,
                repetition=rep,
            )
        )
        for cs in (100, 1_000, 10_000, 50_000):
            if cs != 10_000:
                results.append(
                    run_kmeans(
                        pts_100k,
                        k=5,
                        mode="multicore",
                        num_workers=4,
                        chunk_size=cs,
                        initial_centers=init_c,
                        max_iter=15,
                        repetition=rep,
                    )
                )
            results.append(
                run_graph_processing(
                    out_adj,
                    in_adj,
                    algorithm="all",
                    mode="multicore",
                    num_workers=4,
                    chunk_size=cs,
                    pr_max_iter=20,
                    repetition=rep,
                )
            )
            results.append(
                run_monte_carlo(
                    200_000,
                    cfg,
                    mode="multicore",
                    num_workers=4,
                    chunk_size=cs,
                    seed=42,
                    repetition=rep,
                )
            )

    compute_speedup_and_efficiency(results)
    out_csv = ROOT_DIR / "results" / "notebook_experiments.csv"
    export_results_csv(results, out_csv)

    df = results_to_dataframe(results)
    summary = (
        df.groupby(["problem", "mode", "scheduling", "load_balanced"], as_index=False)
        .agg(
            rows=("execution_time_s", "count"),
            mean_execution_time_s=("execution_time_s", "mean"),
            mean_startup_time_s=("startup_time_s", "mean"),
            mean_speedup=("speedup", "mean"),
        )
        .sort_values(["problem", "mode", "scheduling", "load_balanced"])
    )
    print("\n=== Experiment Summary ===")
    print(summary.to_string(index=False))
    print(f"\nWrote {len(df)} rows to {out_csv}")

    validate(results)
    print("Validation PASSED.")
    return results


if __name__ == "__main__":
    main()
