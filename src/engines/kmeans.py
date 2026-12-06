"""Problem 1: Large-scale K-Means clustering (Sequential, Multi-core, Distributed)."""

from __future__ import annotations

import multiprocessing as mp
import time
from typing import Any

import numpy as np
from dask.distributed import Client, LocalCluster, as_completed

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


def _assign_chunk(args: tuple[int, np.ndarray, np.ndarray, int]) -> dict[str, Any]:
    """Worker function: assign a chunk of points to nearest centers and return partial sums."""
    chunk_idx, chunk_points, centers, iteration = args
    t0 = time.perf_counter()
    k = centers.shape[0]
    d = centers.shape[1]

    # Compute squared Euclidean distances without modifying input
    diff = chunk_points[:, np.newaxis, :] - centers[np.newaxis, :, :]
    sq_dists = np.sum(diff * diff, axis=2)
    labels = np.argmin(sq_dists, axis=1)
    min_sq_dists = sq_dists[np.arange(chunk_points.shape[0]), labels]
    sse = float(np.sum(min_sq_dists))

    partial_sums = np.zeros((k, d), dtype=np.float64)
    partial_counts = np.zeros(k, dtype=np.int64)
    for c in range(k):
        mask = labels == c
        cnt = int(np.sum(mask))
        if cnt > 0:
            partial_counts[c] = cnt
            partial_sums[c] = np.sum(chunk_points[mask], axis=0)

    t1 = time.perf_counter()
    return {
        "chunk_idx": chunk_idx,
        "partial_sums": partial_sums,
        "partial_counts": partial_counts,
        "sse": sse,
        "chunk_len": int(chunk_points.shape[0]),
        "iteration": iteration,
        "start_time": t0,
        "end_time": t1,
        "worker_pid": mp.current_process().name,
    }


def _assign_static_bucket(
    args: tuple[int, list[tuple[int, np.ndarray]], np.ndarray, int],
) -> list[dict[str, Any]]:
    """Worker function for static scheduling: process all chunks pre-assigned to this worker."""
    worker_idx, chunk_list, centers, iteration = args
    results = []
    for chunk_idx, chunk_points in chunk_list:
        res = _assign_chunk((chunk_idx, chunk_points, centers, iteration))
        res["worker_pid"] = f"worker-{worker_idx}"
        results.append(res)
    return results


def init_kmeans_centers(points: np.ndarray, k: int, seed: int = 42) -> np.ndarray:
    """Select K distinct initial centers deterministically from points."""
    if k <= 0 or k > points.shape[0]:
        raise ValueError(f"k={k} must be between 1 and n_points={points.shape[0]}")
    rng = np.random.default_rng(seed)
    indices = rng.choice(points.shape[0], size=k, replace=False)
    return points[indices].copy()


def _combine_partials(
    partials: list[dict[str, Any]],
    prev_centers: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Combine partial cluster sums and counts into updated centers and total SSE."""
    k, d = prev_centers.shape
    total_sums = np.zeros((k, d), dtype=np.float64)
    total_counts = np.zeros(k, dtype=np.int64)
    total_sse = 0.0

    for p in partials:
        total_sums += p["partial_sums"]
        total_counts += p["partial_counts"]
        total_sse += p["sse"]

    new_centers = prev_centers.copy()
    for c in range(k):
        if total_counts[c] > 0:
            new_centers[c] = total_sums[c] / total_counts[c]
    return new_centers, total_sse


def run_kmeans(
    points: np.ndarray,
    k: int = 5,
    mode: ExecutionMode | str = ExecutionMode.SEQUENTIAL,
    num_workers: int = 4,
    chunk_size: int = 10_000,
    scheduling: SchedulingPolicy | str = SchedulingPolicy.DYNAMIC,
    load_balanced: bool = False,
    max_iter: int = 50,
    tol: float = 1e-6,
    seed: int = 42,
    initial_centers: np.ndarray | None = None,
    monitor: MonitoringEngine | None = None,
    repetition: int = 1,
    dask_client: Client | None = None,
) -> ExperimentResult:
    """Run K-Means in Sequential, Multi-core, or Distributed mode."""
    mode = ExecutionMode(mode)
    scheduling = SchedulingPolicy(scheduling)
    n_points = int(points.shape[0])

    if initial_centers is None:
        centers = init_kmeans_centers(points, k, seed=seed)
    else:
        centers = initial_centers.copy()

    index_chunks = make_index_chunks(n_points, chunk_size)
    n_chunks = len(index_chunks)
    if mode == ExecutionMode.SEQUENTIAL:
        effective_workers = 1
    else:
        effective_workers = max(1, num_workers)

    own_monitor = monitor is None
    if own_monitor:
        monitor = MonitoringEngine()
    assert monitor is not None
    monitor.start(mode=mode.value, total_tasks=n_chunks * max_iter, active_workers=effective_workers)

    startup_time = 0.0
    t_start = time.perf_counter()
    compute_time_acc = 0.0
    final_sse = 0.0
    iterations_run = 0
    all_records: list[TaskRecord] = []

    try:
        if mode == ExecutionMode.SEQUENTIAL:
            t_start = time.perf_counter()
            for it in range(max_iter):
                if monitor.cancel_requested:
                    break
                partials = []
                for idx, (s, e) in enumerate(index_chunks):
                    res = _assign_chunk((idx, points[s:e], centers, it))
                    compute_time_acc += res["end_time"] - res["start_time"]
                    rec = TaskRecord(
                        task_id=f"iter{it}_chunk{idx}",
                        worker_id="worker-0",
                        start_time=res["start_time"] - t_start,
                        end_time=res["end_time"] - t_start,
                        chunk_size=e - s,
                        iteration=it,
                    )
                    all_records.append(rec)
                    monitor.record_task(rec)
                    partials.append(res)

                new_centers, final_sse = _combine_partials(partials, centers)
                iterations_run = it + 1
                shift = float(np.linalg.norm(new_centers - centers))
                centers = new_centers
                if shift <= tol:
                    break

        elif mode == ExecutionMode.MULTICORE:
            ctx = mp.get_context("spawn")
            setup_t0 = time.perf_counter()
            with ctx.Pool(processes=effective_workers) as pool:
                pool.map(_noop, range(effective_workers))
                startup_time = time.perf_counter() - setup_t0
                t_start = time.perf_counter()
                for it in range(max_iter):
                    if monitor.cancel_requested:
                        break
                    it_t0 = time.perf_counter()
                    partials = []

                    if scheduling == SchedulingPolicy.STATIC:
                        buckets = assign_static_chunks(
                            index_chunks, effective_workers, load_balanced=load_balanced
                        )
                        tasks = [
                            (w_idx, [(c_idx, points[s:e]) for c_idx, (s, e) in bucket], centers, it)
                            for w_idx, bucket in enumerate(buckets)
                            if bucket
                        ]
                        worker_outputs = pool.map(_assign_static_bucket, tasks)
                        for sublist in worker_outputs:
                            partials.extend(sublist)
                    else:
                        tasks = [
                            (idx, points[s:e], centers, it)
                            for idx, (s, e) in enumerate(index_chunks)
                        ]
                        for res in pool.imap_unordered(_assign_chunk, tasks, chunksize=1):
                            partials.append(res)

                    it_t1 = time.perf_counter()
                    # Wall-clock compute time approximation across workers
                    worker_durations = [r["end_time"] - r["start_time"] for r in partials]
                    compute_time_acc += sum(worker_durations) / max(1, effective_workers)

                    for res in partials:
                        rec = TaskRecord(
                            task_id=f"iter{it}_chunk{res['chunk_idx']}",
                            worker_id=str(res["worker_pid"]),
                            start_time=max(0.0, res["start_time"] - t_start),
                            end_time=max(0.0, res["end_time"] - t_start),
                            chunk_size=res["chunk_len"],
                            iteration=it,
                        )
                        all_records.append(rec)
                        monitor.record_task(rec)

                    new_centers, final_sse = _combine_partials(partials, centers)
                    iterations_run = it + 1
                    shift = float(np.linalg.norm(new_centers - centers))
                    centers = new_centers
                    if shift <= tol:
                        break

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
                # Scatter chunk slices once to workers to avoid resending points every iteration
                chunk_arrays = [points[s:e] for s, e in index_chunks]
                scattered_chunks = client.scatter(chunk_arrays, broadcast=False)
                worker_addrs = list(client.scheduler_info(n_workers=-1).get("workers", {}).keys())

                for it in range(max_iter):
                    if monitor.cancel_requested:
                        break
                    futures = []
                    if scheduling == SchedulingPolicy.STATIC and worker_addrs:
                        buckets = assign_static_chunks(
                            index_chunks, len(worker_addrs), load_balanced=load_balanced
                        )
                        for w_idx, bucket in enumerate(buckets):
                            target_worker = [worker_addrs[w_idx]]
                            for c_idx, _ in bucket:
                                fut = client.submit(
                                    _assign_chunk_dask,
                                    c_idx,
                                    scattered_chunks[c_idx],
                                    centers,
                                    it,
                                    workers=target_worker,
                                    allow_other_workers=False,
                                    pure=False,
                                )
                                futures.append(fut)
                    else:
                        for c_idx in range(n_chunks):
                            fut = client.submit(
                                _assign_chunk_dask,
                                c_idx,
                                scattered_chunks[c_idx],
                                centers,
                                it,
                                pure=False,
                            )
                            futures.append(fut)

                    partials = []
                    if scheduling == SchedulingPolicy.DYNAMIC:
                        for fut in as_completed(futures):
                            res = fut.result()
                            partials.append(res)
                            rec = TaskRecord(
                                task_id=f"iter{it}_chunk{res['chunk_idx']}",
                                worker_id=str(res["worker_pid"]),
                                start_time=max(0.0, res["start_time"] - t_start),
                                end_time=max(0.0, res["end_time"] - t_start),
                                chunk_size=res["chunk_len"],
                                iteration=it,
                            )
                            all_records.append(rec)
                            monitor.record_task(rec)
                    else:
                        results = client.gather(futures)
                        for res in results:
                            partials.append(res)
                            rec = TaskRecord(
                                task_id=f"iter{it}_chunk{res['chunk_idx']}",
                                worker_id=str(res["worker_pid"]),
                                start_time=max(0.0, res["start_time"] - t_start),
                                end_time=max(0.0, res["end_time"] - t_start),
                                chunk_size=res["chunk_len"],
                                iteration=it,
                            )
                            all_records.append(rec)
                            monitor.record_task(rec)

                    worker_durations = [r["end_time"] - r["start_time"] for r in partials]
                    compute_time_acc += sum(worker_durations) / max(1, effective_workers)

                    new_centers, final_sse = _combine_partials(partials, centers)
                    iterations_run = it + 1
                    shift = float(np.linalg.norm(new_centers - centers))
                    centers = new_centers
                    if shift <= tol:
                        break
            finally:
                if owns_client:
                    client.close()
                    if cluster is not None:
                        cluster.close()

        status = "stopped" if monitor.cancel_requested else "completed"
    finally:
        total_time = time.perf_counter() - t_start
        monitor.set_total_tasks(len(all_records))
        monitor.stop_monitoring(status=status if "status" in locals() else "failed")

    comm_overhead = max(0.0, total_time - compute_time_acc)
    return ExperimentResult(
        problem="kmeans",
        mode=mode.value,
        num_workers=effective_workers,
        chunk_size=chunk_size,
        scheduling=scheduling.value,
        load_balanced=load_balanced,
        dataset_size=n_points,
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
        metrics={
            "k": k,
            "iterations": iterations_run,
            "sse": final_sse,
            "centers": centers,
        },
    )


def _assign_chunk_dask(
    chunk_idx: int,
    chunk_points: np.ndarray,
    centers: np.ndarray,
    iteration: int,
) -> dict[str, Any]:
    """Dask-friendly wrapper around _assign_chunk that tags the Dask worker ID."""
    res = _assign_chunk((chunk_idx, chunk_points, centers, iteration))
    try:
        from dask.distributed import get_worker

        res["worker_pid"] = get_worker().name or get_worker().address
    except Exception:
        pass
    return res
