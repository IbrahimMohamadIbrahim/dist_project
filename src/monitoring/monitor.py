"""Live monitoring engine for CPU, RAM, active workers, and task telemetry."""

from __future__ import annotations

import os
import threading
import time
import psutil

from src.common.models import MonitorSnapshot, TaskRecord


class MonitoringEngine:
    """Collects execution time, per-task timelines, CPU/RAM usage, and worker counts."""

    def __init__(self, sample_interval: float = 0.15) -> None:
        self.sample_interval = sample_interval
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._sampler_stop = threading.Event()
        self._sampler_thread: threading.Thread | None = None

        self._start_time: float = 0.0
        self._end_time: float | None = None
        self._current_mode: str = "idle"
        self._status: str = "idle"
        self._active_workers: int = 0
        self._completed_tasks: int = 0
        self._failed_tasks: int = 0
        self._total_tasks: int = 0

        self._cpu_samples: list[float] = []
        self._ram_samples: list[float] = []
        self._peak_ram_mb: float = 0.0
        self._task_records: list[TaskRecord] = []
        self._events: list[str] = []

    def start(self, mode: str, total_tasks: int = 0, active_workers: int = 1) -> None:
        """Start a monitoring session and background resource sampler."""
        with self._lock:
            self._stop_event.clear()
            self._sampler_stop.clear()
            self._start_time = time.perf_counter()
            self._end_time = None
            self._current_mode = mode
            self._status = "running"
            self._active_workers = active_workers
            self._completed_tasks = 0
            self._failed_tasks = 0
            self._total_tasks = total_tasks
            self._cpu_samples = []
            self._ram_samples = []
            self._peak_ram_mb = 0.0
            self._task_records = []
            self._events = [f"[{self._ts()}] Started {mode} run (workers={active_workers})"]

        self._sampler_thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._sampler_thread.start()

    def stop_monitoring(self, status: str = "completed") -> None:
        """Stop the background sampler and finalize elapsed time."""
        self._sampler_stop.set()
        if self._sampler_thread is not None and self._sampler_thread.is_alive():
            self._sampler_thread.join(timeout=1.0)
        with self._lock:
            self._end_time = time.perf_counter()
            self._status = status
            self._active_workers = 0
            self._events.append(f"[{self._ts()}] Run {status}")

    def request_cancel(self) -> None:
        """Signal the running computation to stop early."""
        self._stop_event.set()
        self.log_event("Stop requested by user")

    @property
    def cancel_requested(self) -> bool:
        return self._stop_event.is_set()

    def _ts(self) -> str:
        elapsed = time.perf_counter() - self._start_time if self._start_time else 0.0
        return f"{elapsed:6.2f}s"

    def _measure_process_tree_ram_mb(self) -> float:
        """Measure RSS of current process plus all child worker processes."""
        try:
            proc = psutil.Process(os.getpid())
            rss = proc.memory_info().rss
            for child in proc.children(recursive=True):
                try:
                    rss += child.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            return rss / (1024 * 1024)
        except Exception:
            return 0.0

    def _sample_loop(self) -> None:
        # Prime cpu_percent
        psutil.cpu_percent(interval=None)
        while not self._sampler_stop.is_set():
            cpu = psutil.cpu_percent(interval=None)
            ram_mb = self._measure_process_tree_ram_mb()
            with self._lock:
                self._cpu_samples.append(cpu)
                self._ram_samples.append(ram_mb)
                if ram_mb > self._peak_ram_mb:
                    self._peak_ram_mb = ram_mb
            self._sampler_stop.wait(self.sample_interval)

    def set_total_tasks(self, total_tasks: int) -> None:
        with self._lock:
            self._total_tasks = total_tasks

    def set_active_workers(self, active_workers: int) -> None:
        with self._lock:
            self._active_workers = active_workers

    def record_task(self, record: TaskRecord) -> None:
        with self._lock:
            self._task_records.append(record)
            if record.status == "failed":
                self._failed_tasks += 1
            else:
                self._completed_tasks += 1

    def record_failure(self, message: str) -> None:
        with self._lock:
            self._failed_tasks += 1
            self._events.append(f"[{self._ts()}] FAILURE: {message}")

    def log_event(self, message: str) -> None:
        with self._lock:
            self._events.append(f"[{self._ts()}] {message}")

    def get_snapshot(self) -> MonitorSnapshot:
        with self._lock:
            now = self._end_time if self._end_time is not None else time.perf_counter()
            elapsed = (now - self._start_time) if self._start_time else 0.0
            cpu = self._cpu_samples[-1] if self._cpu_samples else 0.0
            ram = self._ram_samples[-1] if self._ram_samples else 0.0
            return MonitorSnapshot(
                elapsed_time=elapsed,
                cpu_percent=cpu,
                ram_mb=ram,
                peak_ram_mb=self._peak_ram_mb,
                active_workers=self._active_workers,
                completed_tasks=self._completed_tasks,
                failed_tasks=self._failed_tasks,
                total_tasks=self._total_tasks,
                current_mode=self._current_mode,
                status=self._status,
                events=list(self._events[-50:]),
            )

    @property
    def avg_cpu_percent(self) -> float:
        with self._lock:
            return sum(self._cpu_samples) / len(self._cpu_samples) if self._cpu_samples else 0.0

    @property
    def peak_ram_mb(self) -> float:
        with self._lock:
            return max(self._peak_ram_mb, self._measure_process_tree_ram_mb())

    @property
    def task_records(self) -> list[TaskRecord]:
        with self._lock:
            return list(self._task_records)

    @property
    def events(self) -> list[str]:
        with self._lock:
            return list(self._events)

    @property
    def completed_tasks(self) -> int:
        with self._lock:
            return self._completed_tasks

    @property
    def failed_tasks(self) -> int:
        with self._lock:
            return self._failed_tasks
