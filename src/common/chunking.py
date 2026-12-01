"""Chunking, static/dynamic scheduling, and load-balancing utilities."""

from __future__ import annotations

import heapq
from typing import Sequence


def make_index_chunks(total_items: int, chunk_size: int) -> list[tuple[int, int]]:
    """Split [0, total_items) into contiguous [start, end) index ranges.

    Handles non-divisible sizes without losing or double-counting any item.
    """
    if total_items <= 0:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    return [
        (start, min(start + chunk_size, total_items))
        for start in range(0, total_items, chunk_size)
    ]


def assign_static_chunks(
    chunks: Sequence[tuple[int, int]],
    num_workers: int,
    weights: Sequence[float] | None = None,
    load_balanced: bool = False,
) -> list[list[tuple[int, tuple[int, int]]]]:
    """Assign indexed chunks (chunk_idx, (start, end)) to workers before execution.

    When ``load_balanced`` is True, uses Longest Processing Time First (LPT)
    greedy bin-packing over ``weights`` (or chunk lengths if weights are omitted)
    so heavy and light chunks are balanced across workers.
    When ``load_balanced`` is False, uses contiguous block partitioning, which
    naturally exposes imbalance if chunk costs vary.
    """
    if num_workers <= 0:
        raise ValueError("num_workers must be >= 1")
    indexed = list(enumerate(chunks))
    buckets: list[list[tuple[int, tuple[int, int]]]] = [[] for _ in range(num_workers)]
    if not indexed:
        return buckets

    if not load_balanced:
        # Contiguous static split across workers
        per_worker = (len(indexed) + num_workers - 1) // num_workers
        for w in range(num_workers):
            buckets[w] = indexed[w * per_worker : (w + 1) * per_worker]
        return buckets

    # LPT greedy bin-packing using a min-heap of (current_load, worker_idx)
    if weights is None:
        item_weights = [float(end - start) for _, (start, end) in indexed]
    else:
        item_weights = [float(weights[i]) for i, _ in indexed]

    sorted_items = sorted(
        zip(indexed, item_weights),
        key=lambda pair: pair[1],
        reverse=True,
    )
    heap: list[tuple[float, int]] = [(0.0, w) for w in range(num_workers)]
    heapq.heapify(heap)
    for item, w_cost in sorted_items:
        load, worker_idx = heapq.heappop(heap)
        buckets[worker_idx].append(item)
        heapq.heappush(heap, (load + w_cost, worker_idx))

    # Preserve original chunk order within each worker for deterministic processing
    for b in buckets:
        b.sort(key=lambda pair: pair[0])
    return buckets
