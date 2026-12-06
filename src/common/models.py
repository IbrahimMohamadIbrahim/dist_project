"""Shared dataclasses and enums for the Distributed Processing application."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ExecutionMode(str, Enum):
    SEQUENTIAL = "sequential"
    MULTICORE = "multicore"
    DISTRIBUTED = "distributed"


class SchedulingPolicy(str, Enum):
    STATIC = "static"
    DYNAMIC = "dynamic"


@dataclass
class TaskRecord:
    """Timing and worker assignment for a single executed task/chunk."""

    task_id: str
    worker_id: str
    start_time: float
    end_time: float
    status: str = "completed"
    chunk_size: int = 0
    iteration: int = 0

    @property
    def duration(self) -> float:
        return max(0.0, self.end_time - self.start_time)


@dataclass
class MonitorSnapshot:
    """Point-in-time state exposed to the Live Monitor UI."""

    elapsed_time: float = 0.0
    cpu_percent: float = 0.0
    ram_mb: float = 0.0
    peak_ram_mb: float = 0.0
    active_workers: int = 0
    completed_tasks: int = 0
    failed_tasks: int = 0
    total_tasks: int = 0
    current_mode: str = "idle"
    status: str = "idle"
    events: list[str] = field(default_factory=list)


@dataclass
class ExperimentResult:
    """Complete result and telemetry of one experiment run."""

    problem: str
    mode: str
    num_workers: int
    chunk_size: int
    scheduling: str
    load_balanced: bool
    dataset_size: int
    repetition: int
    execution_time: float
    compute_time: float
    comm_overhead_est: float
    peak_ram_mb: float
    avg_cpu_percent: float
    completed_tasks: int
    failed_tasks: int
    task_records: list[TaskRecord] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    events: list[str] = field(default_factory=list)
    speedup: float = float("nan")
    efficiency: float = float("nan")
    startup_time: float = 0.0
    speedup_incl_setup: float = float("nan")

    @property
    def total_wall_time(self) -> float:
        return self.startup_time + self.execution_time

    def to_summary_dict(self) -> dict[str, Any]:
        """Return a flat dictionary suitable for CSV export and history tables."""
        row = {
            "problem": self.problem,
            "mode": self.mode,
            "num_workers": self.num_workers,
            "chunk_size": self.chunk_size,
            "scheduling": self.scheduling,
            "load_balanced": self.load_balanced,
            "dataset_size": self.dataset_size,
            "repetition": self.repetition,
            "execution_time_s": round(self.execution_time, 6),
            "startup_time_s": round(self.startup_time, 6),
            "total_wall_time_s": round(self.total_wall_time, 6),
            "compute_time_s": round(self.compute_time, 6),
            "comm_overhead_est_s": round(self.comm_overhead_est, 6),
            "speedup": round(self.speedup, 4),
            "speedup_incl_setup": round(self.speedup_incl_setup, 4),
            "efficiency": round(self.efficiency, 4),
            "peak_ram_mb": round(self.peak_ram_mb, 2),
            "avg_cpu_percent": round(self.avg_cpu_percent, 2),
            "completed_tasks": self.completed_tasks,
            "failed_tasks": self.failed_tasks,
        }
        for k, v in self.metrics.items():
            if isinstance(v, (int, float, str, bool)):
                row[f"metric_{k}"] = v
        return row
