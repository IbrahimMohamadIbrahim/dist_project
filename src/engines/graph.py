"""Problem 2: Large-scale Graph Processing (BFS, PageRank, Degree Centrality)."""

from __future__ import annotations

import multiprocessing as mp
import time
from collections import deque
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


_GRAPH: list[list[int]] = []


def _noop(_: int) -> None:
    return None


def _init_graph(out_adj: list[list[int]]) -> None:
    global _GRAPH
    _GRAPH = out_adj


def _bfs_single(out_adj: list[list[int]], source: int) -> np.ndarray:
    """Compute unweighted shortest path distances from source to all nodes (-1 if unreachable)."""
    n = len(out_adj)
    dist = np.full(n, -1, dtype=np.int32)
    dist[source] = 0
    q: deque[int] = deque([source])
    while q:
        u = q.popleft()
        d_next = dist[u] + 1
        for v in out_adj[u]:
            if dist[v] == -1:
                dist[v] = d_next
                q.append(v)
    return dist


def _bfs_chunk_worker(args: tuple[int, list[int], list[list[int]]]) -> dict[str, Any]:
    chunk_idx, sources_chunk, out_adj = args
    t0 = time.perf_counter()
    dists = {s: _bfs_single(out_adj, s) for s in sources_chunk}
    t1 = time.perf_counter()
    return {
        "chunk_idx": chunk_idx,
        "dists": dists,
        "chunk_len": len(sources_chunk),
        "start_time": t0,
        "end_time": t1,
        "worker_pid": mp.current_process().name,
    }


def _bfs_static_bucket(
    args: tuple[int, list[tuple[int, list[int]]], list[list[int]]],
) -> list[dict[str, Any]]:
    worker_idx, items, out_adj = args
    out = []
    for chunk_idx, sources_chunk in items:
        res = _bfs_chunk_worker((chunk_idx, sources_chunk, out_adj))
        res["worker_pid"] = f"worker-{worker_idx}"
        out.append(res)
    return out


def _bfs_chunk_pool(args: tuple[int, list[int]]) -> dict[str, Any]:
    chunk_idx, sources_chunk = args
    return _bfs_chunk_worker((chunk_idx, sources_chunk, _GRAPH))


def _bfs_static_bucket_pool(
    args: tuple[int, list[tuple[int, list[int]]]],
) -> list[dict[str, Any]]:
    worker_idx, items = args
    out = []
    for chunk_idx, sources_chunk in items:
        res = _bfs_chunk_worker((chunk_idx, sources_chunk, _GRAPH))
        res["worker_pid"] = f"worker-{worker_idx}"
        out.append(res)
    return out


def _pagerank_chunk_worker(
    args: tuple[int, int, int, list[list[int]], np.ndarray, np.ndarray, float, float, int],
) -> dict[str, Any]:
    """Compute PageRank values for nodes in [start, end) for one iteration."""
    chunk_idx, start, end, in_adj_slice, ranks, out_deg, damping, base_val, iteration = args
    t0 = time.perf_counter()
    local_ranks = np.empty(end - start, dtype=np.float64)
    for local_i, neighbors in enumerate(in_adj_slice):
        s = 0.0
        for u in neighbors:
            deg = out_deg[u]
            if deg > 0:
                s += ranks[u] / deg
        local_ranks[local_i] = base_val + damping * s
    t1 = time.perf_counter()
    return {
        "chunk_idx": chunk_idx,
        "start": start,
        "end": end,
        "local_ranks": local_ranks,
        "chunk_len": end - start,
        "iteration": iteration,
        "start_time": t0,
        "end_time": t1,
        "worker_pid": mp.current_process().name,
    }


def _pagerank_static_bucket(
    args: tuple[
        int,
        list[tuple[int, int, int, list[list[int]]]],
        np.ndarray,
        np.ndarray,
        float,
        float,
        int,
    ],
) -> list[dict[str, Any]]:
    worker_idx, items, ranks, out_deg, damping, base_val, iteration = args
    out = []
    for chunk_idx, start, end, in_adj_slice in items:
        res = _pagerank_chunk_worker(
            (chunk_idx, start, end, in_adj_slice, ranks, out_deg, damping, base_val, iteration)
        )
        res["worker_pid"] = f"worker-{worker_idx}"
        out.append(res)
    return out


def _degree_chunk_worker(
    args: tuple[int, int, int, list[list[int]], int],
) -> dict[str, Any]:
    chunk_idx, start, end, out_adj_slice, n_nodes = args
    t0 = time.perf_counter()
    denom = float(n_nodes - 1) if n_nodes > 1 else 1.0
    local_deg = np.array([len(nbrs) / denom for nbrs in out_adj_slice], dtype=np.float64)
    t1 = time.perf_counter()
    return {
        "chunk_idx": chunk_idx,
        "start": start,
        "end": end,
        "local_deg": local_deg,
        "chunk_len": end - start,
        "start_time": t0,
        "end_time": t1,
        "worker_pid": mp.current_process().name,
    }


def _degree_static_bucket(
    args: tuple[int, list[tuple[int, int, int, list[list[int]]]], int],
) -> list[dict[str, Any]]:
    worker_idx, items, n_nodes = args
    out = []
    for chunk_idx, start, end, out_adj_slice in items:
        res = _degree_chunk_worker((chunk_idx, start, end, out_adj_slice, n_nodes))
        res["worker_pid"] = f"worker-{worker_idx}"
        out.append(res)
    return out


def _tag_dask_worker(res: dict[str, Any]) -> dict[str, Any]:
    try:
        from dask.distributed import get_worker

        res["worker_pid"] = get_worker().name or get_worker().address
    except Exception:
        pass
    return res


def _bfs_chunk_dask(chunk_idx: int, sources_chunk: list[int], out_adj: list[list[int]]) -> dict[str, Any]:
    return _tag_dask_worker(_bfs_chunk_worker((chunk_idx, sources_chunk, out_adj)))


def _pagerank_chunk_dask(
    chunk_idx: int,
    start: int,
    end: int,
    in_adj_slice: list[list[int]],
    ranks: np.ndarray,
    out_deg: np.ndarray,
    damping: float,
    base_val: float,
    iteration: int,
) -> dict[str, Any]:
    return _tag_dask_worker(
        _pagerank_chunk_worker(
            (chunk_idx, start, end, in_adj_slice, ranks, out_deg, damping, base_val, iteration)
        )
    )


def _degree_chunk_dask(
    chunk_idx: int,
    start: int,
    end: int,
    out_adj_slice: list[list[int]],
    n_nodes: int,
) -> dict[str, Any]:
    return _tag_dask_worker(_degree_chunk_worker((chunk_idx, start, end, out_adj_slice, n_nodes)))


def run_graph_processing(
    out_adj: list[list[int]],
    in_adj: list[list[int]] | None = None,
    algorithm: str = "all",
    bfs_sources: list[int] | None = None,
    mode: ExecutionMode | str = ExecutionMode.SEQUENTIAL,
    num_workers: int = 4,
    chunk_size: int = 500,
    bfs_sources_per_task: int = 4,
    scheduling: SchedulingPolicy | str = SchedulingPolicy.DYNAMIC,
    load_balanced: bool = False,
    damping: float = 0.85,
    pr_max_iter: int = 50,
    pr_tol: float = 1e-7,
    monitor: MonitoringEngine | None = None,
    repetition: int = 1,
    dask_client: Client | None = None,
) -> ExperimentResult:
    """Run BFS, PageRank, and/or Degree Centrality in Sequential, Multi-core, or Distributed mode."""
    mode = ExecutionMode(mode)
    scheduling = SchedulingPolicy(scheduling)
    n_nodes = len(out_adj)
    if in_adj is None:
        in_adj = out_adj
    if bfs_sources is None:
        step = max(1, n_nodes // 32)
        bfs_sources = list(range(0, n_nodes, step))[:32]

    effective_workers = 1 if mode == ExecutionMode.SEQUENTIAL else max(1, num_workers)

    run_bfs = algorithm in ("all", "bfs")
    run_pr = algorithm in ("all", "pagerank")
    run_deg = algorithm in ("all", "degree")

    node_chunks = make_index_chunks(n_nodes, chunk_size)
    per_task = max(1, min(bfs_sources_per_task, len(bfs_sources)))
    source_chunks = make_index_chunks(len(bfs_sources), per_task)
    node_weights = [float(sum(len(in_adj[v]) for v in range(s, e)) + 1) for s, e in node_chunks]

    own_monitor = monitor is None
    if own_monitor:
        monitor = MonitoringEngine()
    assert monitor is not None
    est_tasks = (len(source_chunks) if run_bfs else 0) + (len(node_chunks) * pr_max_iter if run_pr else 0) + (len(node_chunks) if run_deg else 0)
    monitor.start(mode=mode.value, total_tasks=max(1, est_tasks), active_workers=effective_workers)

    startup_time = 0.0
    t_start = time.perf_counter()
    compute_time_acc = 0.0
    all_records: list[TaskRecord] = []

    bfs_distances: dict[int, np.ndarray] = {}
    pagerank_scores = np.full(n_nodes, 1.0 / n_nodes, dtype=np.float64)
    pr_iters = 0
    degree_centrality = np.zeros(n_nodes, dtype=np.float64)

    out_deg = np.array([len(nbrs) for nbrs in out_adj], dtype=np.int64)
    dangling_mask = out_deg == 0

    try:
        if mode == ExecutionMode.SEQUENTIAL:
            t_start = time.perf_counter()
            if run_bfs and not monitor.cancel_requested:
                for idx, (s, e) in enumerate(source_chunks):
                    res = _bfs_chunk_worker((idx, bfs_sources[s:e], out_adj))
                    compute_time_acc += res["end_time"] - res["start_time"]
                    bfs_distances.update(res["dists"])
                    rec = TaskRecord(
                        task_id=f"bfs_chunk{idx}",
                        worker_id="worker-0",
                        start_time=res["start_time"] - t_start,
                        end_time=res["end_time"] - t_start,
                        chunk_size=e - s,
                    )
                    all_records.append(rec)
                    monitor.record_task(rec)

            if run_pr and not monitor.cancel_requested:
                ranks = np.full(n_nodes, 1.0 / n_nodes, dtype=np.float64)
                for it in range(pr_max_iter):
                    if monitor.cancel_requested:
                        break
                    dangling_sum = float(np.sum(ranks[dangling_mask]))
                    base_val = (1.0 - damping) / n_nodes + damping * dangling_sum / n_nodes
                    new_ranks = np.empty(n_nodes, dtype=np.float64)
                    for idx, (s, e) in enumerate(node_chunks):
                        res = _pagerank_chunk_worker(
                            (idx, s, e, in_adj[s:e], ranks, out_deg, damping, base_val, it)
                        )
                        compute_time_acc += res["end_time"] - res["start_time"]
                        new_ranks[s:e] = res["local_ranks"]
                        rec = TaskRecord(
                            task_id=f"pr_iter{it}_chunk{idx}",
                            worker_id="worker-0",
                            start_time=res["start_time"] - t_start,
                            end_time=res["end_time"] - t_start,
                            chunk_size=e - s,
                            iteration=it,
                        )
                        all_records.append(rec)
                        monitor.record_task(rec)
                    pr_iters = it + 1
                    err = float(np.sum(np.abs(new_ranks - ranks)))
                    ranks = new_ranks
                    if err < n_nodes * pr_tol:
                        break
                pagerank_scores = ranks

            if run_deg and not monitor.cancel_requested:
                for idx, (s, e) in enumerate(node_chunks):
                    res = _degree_chunk_worker((idx, s, e, out_adj[s:e], n_nodes))
                    compute_time_acc += res["end_time"] - res["start_time"]
                    degree_centrality[s:e] = res["local_deg"]
                    rec = TaskRecord(
                        task_id=f"deg_chunk{idx}",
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
            with ctx.Pool(
                processes=effective_workers,
                initializer=_init_graph,
                initargs=(out_adj,),
            ) as pool:
                pool.map(_noop, range(effective_workers))
                startup_time = time.perf_counter() - setup_t0
                t_start = time.perf_counter()
                if run_bfs and not monitor.cancel_requested:
                    partials = []
                    if scheduling == SchedulingPolicy.STATIC:
                        buckets = assign_static_chunks(
                            source_chunks, effective_workers, load_balanced=load_balanced
                        )
                        tasks = [
                            (w_idx, [(c_idx, bfs_sources[s:e]) for c_idx, (s, e) in bucket])
                            for w_idx, bucket in enumerate(buckets)
                            if bucket
                        ]
                        for sublist in pool.map(_bfs_static_bucket_pool, tasks):
                            partials.extend(sublist)
                    else:
                        tasks = [(idx, bfs_sources[s:e]) for idx, (s, e) in enumerate(source_chunks)]
                        for res in pool.imap_unordered(_bfs_chunk_pool, tasks, chunksize=1):
                            partials.append(res)

                    compute_time_acc += sum(r["end_time"] - r["start_time"] for r in partials) / effective_workers
                    for res in partials:
                        bfs_distances.update(res["dists"])
                        rec = TaskRecord(
                            task_id=f"bfs_chunk{res['chunk_idx']}",
                            worker_id=str(res["worker_pid"]),
                            start_time=max(0.0, res["start_time"] - t_start),
                            end_time=max(0.0, res["end_time"] - t_start),
                            chunk_size=res["chunk_len"],
                        )
                        all_records.append(rec)
                        monitor.record_task(rec)

                if run_pr and not monitor.cancel_requested:
                    ranks = np.full(n_nodes, 1.0 / n_nodes, dtype=np.float64)
                    for it in range(pr_max_iter):
                        if monitor.cancel_requested:
                            break
                        dangling_sum = float(np.sum(ranks[dangling_mask]))
                        base_val = (1.0 - damping) / n_nodes + damping * dangling_sum / n_nodes
                        partials = []
                        if scheduling == SchedulingPolicy.STATIC:
                            buckets = assign_static_chunks(
                                node_chunks,
                                effective_workers,
                                weights=node_weights,
                                load_balanced=load_balanced,
                            )
                            tasks = [
                                (
                                    w_idx,
                                    [(c_idx, s, e, in_adj[s:e]) for c_idx, (s, e) in bucket],
                                    ranks,
                                    out_deg,
                                    damping,
                                    base_val,
                                    it,
                                )
                                for w_idx, bucket in enumerate(buckets)
                                if bucket
                            ]
                            for sublist in pool.map(_pagerank_static_bucket, tasks):
                                partials.extend(sublist)
                        else:
                            tasks = [
                                (idx, s, e, in_adj[s:e], ranks, out_deg, damping, base_val, it)
                                for idx, (s, e) in enumerate(node_chunks)
                            ]
                            for res in pool.imap_unordered(_pagerank_chunk_worker, tasks, chunksize=1):
                                partials.append(res)

                        compute_time_acc += (
                            sum(r["end_time"] - r["start_time"] for r in partials) / effective_workers
                        )
                        new_ranks = np.empty(n_nodes, dtype=np.float64)
                        for res in partials:
                            new_ranks[res["start"] : res["end"]] = res["local_ranks"]
                            rec = TaskRecord(
                                task_id=f"pr_iter{it}_chunk{res['chunk_idx']}",
                                worker_id=str(res["worker_pid"]),
                                start_time=max(0.0, res["start_time"] - t_start),
                                end_time=max(0.0, res["end_time"] - t_start),
                                chunk_size=res["chunk_len"],
                                iteration=it,
                            )
                            all_records.append(rec)
                            monitor.record_task(rec)
                        pr_iters = it + 1
                        err = float(np.sum(np.abs(new_ranks - ranks)))
                        ranks = new_ranks
                        if err < n_nodes * pr_tol:
                            break
                    pagerank_scores = ranks

                if run_deg and not monitor.cancel_requested:
                    partials = []
                    if scheduling == SchedulingPolicy.STATIC:
                        buckets = assign_static_chunks(
                            node_chunks,
                            effective_workers,
                            weights=node_weights,
                            load_balanced=load_balanced,
                        )
                        tasks = [
                            (w_idx, [(c_idx, s, e, out_adj[s:e]) for c_idx, (s, e) in bucket], n_nodes)
                            for w_idx, bucket in enumerate(buckets)
                            if bucket
                        ]
                        for sublist in pool.map(_degree_static_bucket, tasks):
                            partials.extend(sublist)
                    else:
                        tasks = [
                            (idx, s, e, out_adj[s:e], n_nodes) for idx, (s, e) in enumerate(node_chunks)
                        ]
                        for res in pool.imap_unordered(_degree_chunk_worker, tasks, chunksize=1):
                            partials.append(res)

                    compute_time_acc += sum(r["end_time"] - r["start_time"] for r in partials) / effective_workers
                    for res in partials:
                        degree_centrality[res["start"] : res["end"]] = res["local_deg"]
                        rec = TaskRecord(
                            task_id=f"deg_chunk{res['chunk_idx']}",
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

                if run_bfs and not monitor.cancel_requested:
                    out_adj_fut = client.scatter(out_adj, broadcast=True)
                    futures = []
                    if scheduling == SchedulingPolicy.STATIC and worker_addrs:
                        buckets = assign_static_chunks(
                            source_chunks, len(worker_addrs), load_balanced=load_balanced
                        )
                        for w_idx, bucket in enumerate(buckets):
                            for c_idx, (s, e) in bucket:
                                futures.append(
                                    client.submit(
                                        _bfs_chunk_dask,
                                        c_idx,
                                        bfs_sources[s:e],
                                        out_adj_fut,
                                        workers=[worker_addrs[w_idx]],
                                        allow_other_workers=False,
                                        pure=False,
                                    )
                                )
                    else:
                        for c_idx, (s, e) in enumerate(source_chunks):
                            futures.append(
                                client.submit(
                                    _bfs_chunk_dask, c_idx, bfs_sources[s:e], out_adj_fut, pure=False
                                )
                            )
                    partials = (
                        [f.result() for f in as_completed(futures)]
                        if scheduling == SchedulingPolicy.DYNAMIC
                        else client.gather(futures)
                    )
                    compute_time_acc += sum(r["end_time"] - r["start_time"] for r in partials) / effective_workers
                    for res in partials:
                        bfs_distances.update(res["dists"])
                        rec = TaskRecord(
                            task_id=f"bfs_chunk{res['chunk_idx']}",
                            worker_id=str(res["worker_pid"]),
                            start_time=max(0.0, res["start_time"] - t_start),
                            end_time=max(0.0, res["end_time"] - t_start),
                            chunk_size=res["chunk_len"],
                        )
                        all_records.append(rec)
                        monitor.record_task(rec)

                if run_pr and not monitor.cancel_requested:
                    in_slices = client.scatter([in_adj[s:e] for s, e in node_chunks], broadcast=False)
                    out_deg_fut = client.scatter(out_deg, broadcast=True)
                    ranks = np.full(n_nodes, 1.0 / n_nodes, dtype=np.float64)

                    for it in range(pr_max_iter):
                        if monitor.cancel_requested:
                            break
                        dangling_sum = float(np.sum(ranks[dangling_mask]))
                        base_val = (1.0 - damping) / n_nodes + damping * dangling_sum / n_nodes
                        ranks_fut = client.scatter(ranks, broadcast=True)
                        futures = []
                        if scheduling == SchedulingPolicy.STATIC and worker_addrs:
                            buckets = assign_static_chunks(
                                node_chunks,
                                len(worker_addrs),
                                weights=node_weights,
                                load_balanced=load_balanced,
                            )
                            for w_idx, bucket in enumerate(buckets):
                                for c_idx, (s, e) in bucket:
                                    futures.append(
                                        client.submit(
                                            _pagerank_chunk_dask,
                                            c_idx,
                                            s,
                                            e,
                                            in_slices[c_idx],
                                            ranks_fut,
                                            out_deg_fut,
                                            damping,
                                            base_val,
                                            it,
                                            workers=[worker_addrs[w_idx]],
                                            allow_other_workers=False,
                                            pure=False,
                                        )
                                    )
                        else:
                            for c_idx, (s, e) in enumerate(node_chunks):
                                futures.append(
                                    client.submit(
                                        _pagerank_chunk_dask,
                                        c_idx,
                                        s,
                                        e,
                                        in_slices[c_idx],
                                        ranks_fut,
                                        out_deg_fut,
                                        damping,
                                        base_val,
                                        it,
                                        pure=False,
                                    )
                                )
                        partials = (
                            [f.result() for f in as_completed(futures)]
                            if scheduling == SchedulingPolicy.DYNAMIC
                            else client.gather(futures)
                        )
                        compute_time_acc += (
                            sum(r["end_time"] - r["start_time"] for r in partials) / effective_workers
                        )
                        new_ranks = np.empty(n_nodes, dtype=np.float64)
                        for res in partials:
                            new_ranks[res["start"] : res["end"]] = res["local_ranks"]
                            rec = TaskRecord(
                                task_id=f"pr_iter{it}_chunk{res['chunk_idx']}",
                                worker_id=str(res["worker_pid"]),
                                start_time=max(0.0, res["start_time"] - t_start),
                                end_time=max(0.0, res["end_time"] - t_start),
                                chunk_size=res["chunk_len"],
                                iteration=it,
                            )
                            all_records.append(rec)
                            monitor.record_task(rec)
                        pr_iters = it + 1
                        err = float(np.sum(np.abs(new_ranks - ranks)))
                        ranks = new_ranks
                        if err < n_nodes * pr_tol:
                            break
                    pagerank_scores = ranks

                if run_deg and not monitor.cancel_requested:
                    out_slices = client.scatter([out_adj[s:e] for s, e in node_chunks], broadcast=False)
                    futures = []
                    if scheduling == SchedulingPolicy.STATIC and worker_addrs:
                        buckets = assign_static_chunks(
                            node_chunks,
                            len(worker_addrs),
                            weights=node_weights,
                            load_balanced=load_balanced,
                        )
                        for w_idx, bucket in enumerate(buckets):
                            for c_idx, (s, e) in bucket:
                                futures.append(
                                    client.submit(
                                        _degree_chunk_dask,
                                        c_idx,
                                        s,
                                        e,
                                        out_slices[c_idx],
                                        n_nodes,
                                        workers=[worker_addrs[w_idx]],
                                        allow_other_workers=False,
                                        pure=False,
                                    )
                                )
                    else:
                        for c_idx, (s, e) in enumerate(node_chunks):
                            futures.append(
                                client.submit(
                                    _degree_chunk_dask,
                                    c_idx,
                                    s,
                                    e,
                                    out_slices[c_idx],
                                    n_nodes,
                                    pure=False,
                                )
                            )
                    partials = (
                        [f.result() for f in as_completed(futures)]
                        if scheduling == SchedulingPolicy.DYNAMIC
                        else client.gather(futures)
                    )
                    compute_time_acc += sum(r["end_time"] - r["start_time"] for r in partials) / effective_workers
                    for res in partials:
                        degree_centrality[res["start"] : res["end"]] = res["local_deg"]
                        rec = TaskRecord(
                            task_id=f"deg_chunk{res['chunk_idx']}",
                            worker_id=str(res["worker_pid"]),
                            start_time=max(0.0, res["start_time"] - t_start),
                            end_time=max(0.0, res["end_time"] - t_start),
                            chunk_size=res["chunk_len"],
                        )
                        all_records.append(rec)
                        monitor.record_task(rec)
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
    n_edges = int(sum(len(nbrs) for nbrs in out_adj) // 2)
    return ExperimentResult(
        problem="graph",
        mode=mode.value,
        num_workers=effective_workers,
        chunk_size=chunk_size,
        scheduling=scheduling.value,
        load_balanced=load_balanced,
        dataset_size=n_nodes,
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
            "algorithm": algorithm,
            "n_nodes": n_nodes,
            "n_edges": n_edges,
            "pr_iterations": pr_iters,
            "bfs_sources_count": len(bfs_sources) if run_bfs else 0,
            "bfs_task_count": len(source_chunks) if run_bfs else 0,
            "bfs_distances": bfs_distances,
            "pagerank": pagerank_scores,
            "degree_centrality": degree_centrality,
        },
    )
