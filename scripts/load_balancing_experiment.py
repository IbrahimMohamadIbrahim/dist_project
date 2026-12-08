"""Reproducible load-balancing experiment comparing Static, LPT, and Dynamic scheduling.

Generates a CSV with columns (strategy, wall_time, imbalance, idle_pct) on a skewed
Barabasi-Albert graph workload across 4 workers.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.generators import generate_graph
from src.common.models import TaskRecord
from src.engines.graph import run_graph_processing


def _worker_metrics(records: list[TaskRecord], num_workers: int, wall_time: float) -> tuple[float, float]:
    """Compute imbalance ratio (max/mean worker busy time) and worker idle %."""
    busy: dict[str, float] = {}
    for r in records:
        busy[r.worker_id] = busy.get(r.worker_id, 0.0) + r.duration
    loads = list(busy.values())
    while len(loads) < num_workers:
        loads.append(0.0)
    mean_load = sum(loads) / max(1, len(loads))
    max_load = max(loads) if loads else 0.0
    imbalance = (max_load / mean_load) if mean_load > 0 else 1.0
    makespan = max(wall_time, max_load, 1e-9)
    total_idle = sum(max(0.0, makespan - ld) for ld in loads)
    idle_pct = 100.0 * total_idle / (len(loads) * makespan)
    return imbalance, idle_pct


def run_load_balancing_comparison(
    n_nodes: int = 3_000,
    avg_degree: int = 8,
    chunk_size: int = 250,
    num_workers: int = 4,
    seed: int = 42,
    output_csv: Path = ROOT / "results" / "load_balancing_results.csv",
) -> pd.DataFrame:
    out_adj, in_adj = generate_graph(
        n_nodes=n_nodes, avg_degree=avg_degree, graph_type="barabasi_albert", seed=seed
    )

    configs = [
        ("static", "static", False),
        ("lpt", "static", True),
        ("dynamic", "dynamic", False),
    ]

    rows = []
    for strategy_name, sched, lb in configs:
        t0 = time.perf_counter()
        res = run_graph_processing(
            out_adj=out_adj,
            in_adj=in_adj,
            algorithm="all",
            mode="distributed",
            num_workers=num_workers,
            chunk_size=chunk_size,
            scheduling=sched,
            load_balanced=lb,
            pr_max_iter=20,
        )
        wall_time = res.execution_time if res.execution_time > 0 else (time.perf_counter() - t0)
        imbalance, idle_pct = _worker_metrics(res.task_records, num_workers, wall_time)
        rows.append(
            {
                "strategy": strategy_name,
                "wall_time": wall_time,
                "imbalance": imbalance,
                "idle_pct": idle_pct,
            }
        )

    df = pd.DataFrame(rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Static vs LPT vs Dynamic load-balancing benchmark.")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "load_balancing_results.csv")
    args = parser.parse_args()
    df_out = run_load_balancing_comparison(output_csv=args.output)
    print(df_out.to_string(index=False))
