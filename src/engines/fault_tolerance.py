"""Dask Distributed fault-tolerance demonstration and recovery verification."""

from __future__ import annotations

import os
import time
from typing import Any

import dask
import numpy as np
from dask.distributed import Client, LocalCluster, as_completed

from data.generators import default_portfolio_config
from src.common.chunking import make_index_chunks
from src.common.models import ExperimentResult, TaskRecord
from src.engines.montecarlo import (
    _combine_mc_partials,
    _simulate_mc_chunk_dask,
    run_monte_carlo,
)
from src.monitoring.monitor import MonitoringEngine


def _slow_mc_chunk(*args: Any) -> dict[str, Any]:
    """Same simulation, slowed slightly so tasks are still running when the crash happens."""
    time.sleep(0.2)
    return _simulate_mc_chunk_dask(*args)


def _processing_keys(address: str, dask_scheduler: Any = None) -> list[str]:
    worker = dask_scheduler.workers.get(address)
    return [str(ts.key) for ts in worker.processing] if worker else []


def run_dask_fault_tolerance_demo(
    n_simulations: int = 400_000,
    chunk_size: int = 20_000,
    num_workers: int = 4,
    seed: int = 42,
    monitor: MonitoringEngine | None = None,
) -> ExperimentResult:
    """Start a Dask Monte Carlo run, stop one worker mid-flight, recover, and verify.

    Demonstrates Section 6.4:
    1. Start a distributed computation on Dask LocalCluster.
    2. Stop one worker while tasks are running.
    3. Detect the failure (worker count drops, interrupted task recorded).
    4. Reschedule unfinished tasks onto remaining workers.
    5. Finish computation and verify result matches sequential reference.
    """
    num_workers = max(2, num_workers)
    cfg = default_portfolio_config(4)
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
    child_seeds = np.random.SeedSequence(seed).spawn(n_chunks)

    own_monitor = monitor is None
    if own_monitor:
        monitor = MonitoringEngine()
    assert monitor is not None
    monitor.start(mode="distributed (fault-tolerance)", total_tasks=n_chunks, active_workers=num_workers)

    t_start = time.perf_counter()
    all_records: list[TaskRecord] = []
    partials: list[dict[str, Any]] = []
    victim_worker = None
    failure_triggered = False
    failure_triggered_confirmed = False
    recovered = False
    interrupted: set[str] = set()

    with dask.config.set({"distributed.scheduler.allowed-failures": 5}):
        cluster = LocalCluster(
            n_workers=num_workers,
            threads_per_worker=1,
            processes=True,
            silence_logs=50,
        )
        client = Client(cluster)
        try:
            workers = list(client.scheduler_info(n_workers=-1).get("workers", {}).keys())
            monitor.log_event(f"Cluster ready with {len(workers)} Dask workers.")

            futures = [
                client.submit(
                    _slow_mc_chunk,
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
                for c_idx, (s, e) in enumerate(index_chunks)
            ]
            monitor.log_event(f"Submitted {len(futures)} tasks to Dask scheduler.")

            kill_after = max(1, n_chunks // 3)
            completed_count = 0

            for fut in as_completed(futures):
                if monitor.cancel_requested:
                    break
                res = fut.result()
                partials.append(res)
                completed_count += 1

                rec = TaskRecord(
                    task_id=f"mc_chunk{res['chunk_idx']}",
                    worker_id=str(res["worker_pid"]),
                    start_time=max(0.0, res["start_time"] - t_start),
                    end_time=max(0.0, res["end_time"] - t_start),
                    status="rescheduled" if str(fut.key) in interrupted else "completed",
                    chunk_size=res["chunk_len"],
                )
                all_records.append(rec)
                monitor.record_task(rec)

                # Mid-flight: stop one worker and detect the failure
                if not failure_triggered and completed_count >= kill_after:
                    failure_triggered = True
                    current_workers = list(client.scheduler_info(n_workers=-1)["workers"])
                    unfinished = {str(f.key) for f in futures if not f.done()}
                    if len(current_workers) >= 2 and unfinished:
                        # Pick a worker that is busy right now
                        for address in current_workers:
                            keys = client.run_on_scheduler(_processing_keys, address)
                            victim_worker = address
                            if keys:
                                interrupted = set(keys)
                                break
                        monitor.record_failure(
                            f"Crashing worker {victim_worker} (running {len(interrupted)} task(s))"
                        )
                        try:
                            # Hard process exit: a real crash, not a graceful retirement
                            client.run(os._exit, 1, workers=[victim_worker])
                        except Exception:
                            pass  # expected: the connection drops when the process dies

                        deadline = time.time() + 15
                        while time.time() < deadline:
                            alive = client.scheduler_info(n_workers=-1)["workers"]
                            if victim_worker not in alive:
                                failure_triggered_confirmed = True
                                break
                            time.sleep(0.05)
                        monitor.set_active_workers(len(alive))
                        monitor.log_event(
                            f"Worker lost: {victim_worker not in alive}. "
                            f"Dask reschedules its unfinished tasks; the nanny may start a replacement."
                        )

            stats = _combine_mc_partials(partials, initial_value)
            # Recovered only if the worker really died and every simulation still finished
            recovered = (
                failure_triggered_confirmed
                and stats["total_simulations"] == n_simulations
            )

            # Verify correctness against sequential reference
            seq_ref = run_monte_carlo(
                n_simulations=n_simulations,
                portfolio_config=cfg,
                mode="sequential",
                chunk_size=chunk_size,
                seed=seed,
            )
            ref_stats = seq_ref.metrics
            verified = (
                abs(stats["mean_return"] - ref_stats["mean_return"]) < 1e-12
                and abs(stats["var_95_return"] - ref_stats["var_95_return"]) < 1e-12
                and abs(stats["worst_1pct_return"] - ref_stats["worst_1pct_return"]) < 1e-12
                and stats["total_simulations"] == n_simulations
            )
            monitor.log_event(
                f"Correctness check vs Sequential: {'PASSED' if verified else 'FAILED'}"
            )
            status = "completed"
        finally:
            total_time = time.perf_counter() - t_start
            client.close()
            cluster.close()
            monitor.set_total_tasks(n_chunks)
            monitor.stop_monitoring(status=status if "status" in locals() else "failed")

    compute_time_acc = (
        sum(r.duration for r in all_records) / max(1, num_workers)
    )
    return ExperimentResult(
        problem="montecarlo_fault_tolerance",
        mode="distributed",
        num_workers=num_workers,
        chunk_size=chunk_size,
        scheduling="dynamic",
        load_balanced=False,
        dataset_size=n_simulations,
        repetition=1,
        execution_time=total_time,
        compute_time=compute_time_acc,
        comm_overhead_est=max(0.0, total_time - compute_time_acc),
        peak_ram_mb=monitor.peak_ram_mb,
        avg_cpu_percent=monitor.avg_cpu_percent,
        completed_tasks=monitor.completed_tasks,
        failed_tasks=monitor.failed_tasks,
        task_records=all_records,
        events=monitor.events,
        metrics={
            **stats,
            "victim_worker": victim_worker,
            "failure_detected": failure_triggered_confirmed,
            "recovered": recovered,
            "verified_against_sequential": verified,
        },
    )
