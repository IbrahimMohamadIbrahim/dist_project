"""Problem 3: Large-scale Monte Carlo Portfolio Simulation (Sequential, Multi-core, Distributed)."""

from __future__ import annotations

import multiprocessing as mp
import time
from typing import Any

import numpy as np
from dask.distributed import Client, LocalCluster, as_completed

from data.generators import default_portfolio_config
from src.common.chunking import assign_static_chunks, make_index_chunks
from src.common.models import (
    ExecutionMode,
    ExperimentResult,
    SchedulingPolicy,
    TaskRecord,
)
from src.monitoring.monitor import MonitoringEngine


def _noop(_: int) -> None:
    return None


def _simulate_mc_chunk(
    args: tuple[
        int,
        int,
        np.random.SeedSequence,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        float,
    ],
) -> dict[str, Any]:
    """Simulate a chunk of market scenarios using a chunk-tied SeedSequence."""
    chunk_idx, n_sims, seed_seq, weights, mu, sigma, chol, horizon = args
    t0 = time.perf_counter()

    rng = np.random.default_rng(seed_seq)
    n_assets = len(weights)
    z = rng.standard_normal((n_sims, n_assets))
    corr_z = z @ chol.T
    drift = (mu - 0.5 * (sigma ** 2)) * horizon
    diffusion = sigma * np.sqrt(horizon) * corr_z
    asset_returns = np.exp(drift + diffusion) - 1.0
    port_returns = asset_returns @ weights

    sum_returns = float(np.sum(port_returns))
    loss_count = int(np.sum(port_returns < 0.0))

    t1 = time.perf_counter()
    return {
        "chunk_idx": chunk_idx,
        "chunk_len": n_sims,
        "sum_returns": sum_returns,
        "loss_count": loss_count,
        "returns": port_returns,
        "start_time": t0,
        "end_time": t1,
        "worker_pid": mp.current_process().name,
    }


def _mc_static_bucket(
    args: tuple[
        int,
        list[tuple[int, int, np.random.SeedSequence]],
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        float,
    ],
) -> list[dict[str, Any]]:
    worker_idx, items, weights, mu, sigma, chol, horizon = args
    out = []
    for chunk_idx, n_sims, seed_seq in items:
        res = _simulate_mc_chunk(
            (chunk_idx, n_sims, seed_seq, weights, mu, sigma, chol, horizon)
        )
        res["worker_pid"] = f"worker-{worker_idx}"
        out.append(res)
    return out


def _simulate_mc_chunk_dask(
    chunk_idx: int,
    n_sims: int,
    seed_seq: np.random.SeedSequence,
    weights: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    chol: np.ndarray,
    horizon: float,
) -> dict[str, Any]:
    res = _simulate_mc_chunk((chunk_idx, n_sims, seed_seq, weights, mu, sigma, chol, horizon))
    try:
        from dask.distributed import get_worker

        res["worker_pid"] = get_worker().name or get_worker().address
    except Exception:
        pass
    return res


def _combine_mc_partials(
    partials: list[dict[str, Any]],
    initial_value: float,
) -> dict[str, Any]:
    """Combine chunk partial sums and full return arrays into exact portfolio risk metrics."""
    # Sort by chunk_idx for deterministic aggregation order
    partials_sorted = sorted(partials, key=lambda r: r["chunk_idx"])
    total_sims = sum(r["chunk_len"] for r in partials_sorted)
    if total_sims == 0:
        return {
            "total_simulations": 0,
            "mean_return": 0.0,
            "mean_portfolio_value": initial_value,
            "prob_loss": 0.0,
            "var_95_return": 0.0,
            "var_95_loss": 0.0,
            "worst_1pct_return": 0.0,
            "worst_1pct_loss": 0.0,
        }

    total_sum = sum(r["sum_returns"] for r in partials_sorted)
    total_losses = sum(r["loss_count"] for r in partials_sorted)
    all_returns = np.concatenate([r["returns"] for r in partials_sorted])

    mean_return = total_sum / total_sims
    prob_loss = total_losses / total_sims

    # 95% Value at Risk: 5th percentile of return distribution
    var_95_return = float(np.percentile(all_returns, 5.0))
    var_95_loss = -var_95_return * initial_value

    # Expected worst-case (CVaR): mean of the worst 1% of scenarios
    k_worst = max(1, int(np.floor(0.01 * total_sims)))
    worst_k = np.partition(all_returns, k_worst - 1)[:k_worst]
    worst_1pct_return = float(np.mean(worst_k))
    worst_1pct_loss = -worst_1pct_return * initial_value

    return {
        "total_simulations": total_sims,
        "mean_return": float(mean_return),
        "mean_portfolio_value": float(initial_value * (1.0 + mean_return)),
        "prob_loss": float(prob_loss),
        "var_95_return": var_95_return,
        "var_95_loss": float(var_95_loss),
        "worst_1pct_return": worst_1pct_return,
        "worst_1pct_loss": float(worst_1pct_loss),
    }


def run_monte_carlo(
    n_simulations: int = 100_000,
    portfolio_config: dict[str, Any] | None = None,
    mode: ExecutionMode | str = ExecutionMode.SEQUENTIAL,
    num_workers: int = 4,
    chunk_size: int = 10_000,
    scheduling: SchedulingPolicy | str = SchedulingPolicy.DYNAMIC,
    load_balanced: bool = False,
    seed: int = 42,
    monitor: MonitoringEngine | None = None,
    repetition: int = 1,
    dask_client: Client | None = None,
) -> ExperimentResult:
    """Run Monte Carlo portfolio simulation in Sequential, Multi-core, or Distributed mode."""
    mode = ExecutionMode(mode)
    scheduling = SchedulingPolicy(scheduling)
    cfg = portfolio_config or default_portfolio_config(4)

    weights = np.asarray(cfg["weights"], dtype=np.float64)
    weights = weights / np.sum(weights)
    mu = np.asarray(cfg["mean_returns"], dtype=np.float64)
    sigma = np.asarray(cfg["volatilities"], dtype=np.float64)
    corr = np.asarray(cfg["corr_matrix"], dtype=np.float64)
    chol = np.linalg.cholesky(corr)
    initial_value = float(cfg.get("initial_value", 100_000.0))
    horizon = float(cfg.get("horizon_years", 1.0))

    index_chunks = make_index_chunks(n_simulations, chunk_size)
    n_chunks = len(index_chunks)
    # Tie random streams to chunks (NOT workers) for exact cross-mode reproducibility
    child_seeds = np.random.SeedSequence(seed).spawn(n_chunks)
    effective_workers = 1 if mode == ExecutionMode.SEQUENTIAL else max(1, num_workers)

    own_monitor = monitor is None
    if own_monitor:
        monitor = MonitoringEngine()
    assert monitor is not None
    monitor.start(mode=mode.value, total_tasks=n_chunks, active_workers=effective_workers)

    startup_time = 0.0
    t_start = time.perf_counter()
    compute_time_acc = 0.0
    all_records: list[TaskRecord] = []
    partials: list[dict[str, Any]] = []

    try:
        if mode == ExecutionMode.SEQUENTIAL:
            t_start = time.perf_counter()
            for idx, (s, e) in enumerate(index_chunks):
                if monitor.cancel_requested:
                    break
                res = _simulate_mc_chunk(
                    (idx, e - s, child_seeds[idx], weights, mu, sigma, chol, horizon)
                )
                compute_time_acc += res["end_time"] - res["start_time"]
                partials.append(res)
                rec = TaskRecord(
                    task_id=f"mc_chunk{idx}",
                    worker_id="worker-0",
                    start_time=res["start_time"] - t_start,
                    end_time=res["end_time"] - t_start,
                    chunk_size=e - s,
                )
                all_records.append(rec)
                monitor.record_task(rec)

        elif mode == ExecutionMode.MULTICORE:
            ctx = mp.get_context("spawn")
            setup_t0 = time.perf_counter()
            with ctx.Pool(processes=effective_workers) as pool:
                pool.map(_noop, range(effective_workers))
                startup_time = time.perf_counter() - setup_t0
                t_start = time.perf_counter()
                if scheduling == SchedulingPolicy.STATIC:
                    buckets = assign_static_chunks(
                        index_chunks, effective_workers, load_balanced=load_balanced
                    )
                    tasks = [
                        (
                            w_idx,
                            [(c_idx, e - s, child_seeds[c_idx]) for c_idx, (s, e) in bucket],
                            weights,
                            mu,
                            sigma,
                            chol,
                            horizon,
                        )
                        for w_idx, bucket in enumerate(buckets)
                        if bucket
                    ]
                    for sublist in pool.map(_mc_static_bucket, tasks):
                        partials.extend(sublist)
                else:
                    tasks = [
                        (idx, e - s, child_seeds[idx], weights, mu, sigma, chol, horizon)
                        for idx, (s, e) in enumerate(index_chunks)
                    ]
                    for res in pool.imap_unordered(_simulate_mc_chunk, tasks, chunksize=1):
                        partials.append(res)
                        if monitor.cancel_requested:
                            break

                compute_time_acc += (
                    sum(r["end_time"] - r["start_time"] for r in partials) / effective_workers
                )
                for res in partials:
                    rec = TaskRecord(
                        task_id=f"mc_chunk{res['chunk_idx']}",
                        worker_id=str(res["worker_pid"]),
                        start_time=max(0.0, res["start_time"] - t_start),
                        end_time=max(0.0, res["end_time"] - t_start),
                        chunk_size=res["chunk_len"],
                    )
                    all_records.append(rec)
                    monitor.record_task(rec)

        elif mode == ExecutionMode.DISTRIBUTED:
            owns_client = dask_client is None
            cluster = None
            client = dask_client
            setup_t0 = time.perf_counter()
            if owns_client:
                cluster = LocalCluster(
                    n_workers=effective_workers,
                    threads_per_worker=1,
                    processes=True,
                    silence_logs=50,
                )
                client = Client(cluster)
            assert client is not None

            try:
                if owns_client:
                    try:
                        client.wait_for_workers(effective_workers, timeout=120)
                    except Exception as exc:
                        monitor.log_event(f"Timed out waiting for Dask workers: {exc}")
                startup_time = time.perf_counter() - setup_t0
                t_start = time.perf_counter()
                worker_addrs = list(client.scheduler_info(n_workers=-1).get("workers", {}).keys())
                futures = []
                if scheduling == SchedulingPolicy.STATIC and worker_addrs:
                    buckets = assign_static_chunks(
                        index_chunks, len(worker_addrs), load_balanced=load_balanced
                    )
                    for w_idx, bucket in enumerate(buckets):
                        for c_idx, (s, e) in bucket:
                            futures.append(
                                client.submit(
                                    _simulate_mc_chunk_dask,
                                    c_idx,
                                    e - s,
                                    child_seeds[c_idx],
                                    weights,
                                    mu,
                                    sigma,
                                    chol,
                                    horizon,
                                    workers=[worker_addrs[w_idx]],
                                    allow_other_workers=False,
                                    pure=False,
                                )
                            )
                else:
                    for c_idx, (s, e) in enumerate(index_chunks):
                        futures.append(
                            client.submit(
                                _simulate_mc_chunk_dask,
                                c_idx,
                                e - s,
                                child_seeds[c_idx],
                                weights,
                                mu,
                                sigma,
                                chol,
                                horizon,
                                pure=False,
                            )
                        )

                if scheduling == SchedulingPolicy.DYNAMIC:
                    for fut in as_completed(futures):
                        if monitor.cancel_requested:
                            break
                        res = fut.result()
                        partials.append(res)
                        rec = TaskRecord(
                            task_id=f"mc_chunk{res['chunk_idx']}",
                            worker_id=str(res["worker_pid"]),
                            start_time=max(0.0, res["start_time"] - t_start),
                            end_time=max(0.0, res["end_time"] - t_start),
                            chunk_size=res["chunk_len"],
                        )
                        all_records.append(rec)
                        monitor.record_task(rec)
                else:
                    partials = client.gather(futures)
                    for res in partials:
                        rec = TaskRecord(
                            task_id=f"mc_chunk{res['chunk_idx']}",
                            worker_id=str(res["worker_pid"]),
                            start_time=max(0.0, res["start_time"] - t_start),
                            end_time=max(0.0, res["end_time"] - t_start),
                            chunk_size=res["chunk_len"],
                        )
                        all_records.append(rec)
                        monitor.record_task(rec)

                compute_time_acc += (
                    sum(r["end_time"] - r["start_time"] for r in partials) / effective_workers
                )
            finally:
                if owns_client:
                    client.close()
                    if cluster is not None:
                        cluster.close()

        stats = _combine_mc_partials(partials, initial_value)
        status = "stopped" if monitor.cancel_requested else "completed"
    finally:
        total_time = time.perf_counter() - t_start
        monitor.set_total_tasks(len(all_records))
        monitor.stop_monitoring(status=status if "status" in locals() else "failed")

    comm_overhead = max(0.0, total_time - compute_time_acc)
    return ExperimentResult(
        problem="montecarlo",
        mode=mode.value,
        num_workers=effective_workers,
        chunk_size=chunk_size,
        scheduling=scheduling.value,
        load_balanced=load_balanced,
        dataset_size=n_simulations,
        repetition=repetition,
        execution_time=total_time,
        startup_time=startup_time,
        compute_time=compute_time_acc,
        comm_overhead_est=comm_overhead,
        peak_ram_mb=monitor.peak_ram_mb,
        avg_cpu_percent=monitor.avg_cpu_percent,
        completed_tasks=monitor.completed_tasks,
        failed_tasks=monitor.failed_tasks,
        task_records=all_records,
        events=monitor.events,
        metrics=stats,
    )
