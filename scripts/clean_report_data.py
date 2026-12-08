"""Step 1: Clean results/notebook_experiments.csv and generate aggregate tables in results/report_tables/."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
IN_CSV = ROOT / "results" / "notebook_experiments.csv"
OUT_DIR = ROOT / "results" / "report_tables"


def clean_and_aggregate() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(IN_CSV)

    # Flag rows where avg_cpu_percent == 0
    df["flag_zero_cpu"] = df["avg_cpu_percent"] == 0.0

    # Record original sequential speedup scatter before recomputation
    seq_orig = df[df["mode"] == "sequential"].copy()
    orig_seq_min = float(seq_orig["speedup"].min())
    orig_seq_max = float(seq_orig["speedup"].max())

    # Recompute sequential baseline per (problem, dataset_size, chunk_size)
    seq_baselines = (
        df[df["mode"] == "sequential"]
        .groupby(["problem", "dataset_size", "chunk_size"], as_index=False)
        .agg(
            seq_mean_exec_s=("execution_time_s", "mean"),
            seq_mean_wall_s=("total_wall_time_s", "mean"),
        )
    )
    df = df.merge(seq_baselines, on=["problem", "dataset_size", "chunk_size"], how="left")

    # Recompute speedup & efficiency cleanly:
    # For sequential rows, group baseline speedup is 1.000 (and efficiency 1.000)
    # For parallel rows, speedup = seq_mean_exec_s / execution_time_s
    is_seq = df["mode"] == "sequential"
    df["speedup_clean"] = np.where(is_seq, 1.0, df["seq_mean_exec_s"] / df["execution_time_s"])
    df["speedup_incl_setup_clean"] = np.where(
        is_seq, 1.0, df["seq_mean_wall_s"] / df["total_wall_time_s"]
    )
    df["efficiency_clean"] = np.where(
        is_seq, 1.0, df["speedup_clean"] / df["num_workers"].clip(lower=1)
    )

    df.to_csv(OUT_DIR / "cleaned_notebook_experiments.csv", index=False)

    # Noise summary table
    noise_rows = [
        {
            "metric": "individual_seq_speedup_min",
            "value": round(orig_seq_min, 4),
            "notes": "Minimum uncleaned sequential repetition speedup in notebook_experiments.csv",
        },
        {
            "metric": "individual_seq_speedup_max",
            "value": round(orig_seq_max, 4),
            "notes": "Maximum uncleaned sequential repetition speedup in notebook_experiments.csv",
        },
        {
            "metric": "zero_cpu_rows_count",
            "value": int(df["flag_zero_cpu"].sum()),
            "notes": "Rows with avg_cpu_percent == 0.0 (all fast kmeans sequential runs < 0.16s)",
        },
    ]
    pd.DataFrame(noise_rows).to_csv(OUT_DIR / "data_quality_flags.csv", index=False)

    # Helper for aggregating with mean, std, min, max
    def agg_group(sub: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
        return (
            sub.groupby(group_cols, as_index=False)
            .agg(
                n_reps=("repetition", "count"),
                exec_mean=("execution_time_s", "mean"),
                exec_std=("execution_time_s", "std"),
                exec_min=("execution_time_s", "min"),
                exec_max=("execution_time_s", "max"),
                startup_mean=("startup_time_s", "mean"),
                startup_std=("startup_time_s", "std"),
                wall_mean=("total_wall_time_s", "mean"),
                wall_std=("total_wall_time_s", "std"),
                compute_mean=("compute_time_s", "mean"),
                comm_mean=("comm_overhead_est_s", "mean"),
                speedup_mean=("speedup_clean", "mean"),
                speedup_std=("speedup_clean", "std"),
                speedup_incl_setup_mean=("speedup_incl_setup_clean", "mean"),
                efficiency_mean=("efficiency_clean", "mean"),
                ram_mean=("peak_ram_mb", "mean"),
                ram_max=("peak_ram_mb", "max"),
                cpu_mean=("avg_cpu_percent", "mean"),
                cpu_nonzero_mean=("avg_cpu_percent", lambda s: s[s > 0].mean() if (s > 0).any() else 0.0),
                zero_cpu_flags=("flag_zero_cpu", "sum"),
                tasks_mean=("completed_tasks", "mean"),
            )
        )

    # Table 1: Mode & Scheduling comparison (primary chunk sizes: kmeans=10000, graph=500, montecarlo=50000; 4 workers for parallel)
    # Note: in notebook_experiments.csv, Section 1 has rows 0..62 (first 63 rows)
    # Wait: chunk_size=10000 for kmeans also appears in Section 3 (dynamic, lb=False, 4w) -> filter to unique (problem, mode, scheduling, load_balanced) at primary chunk sizes, or separate matrix vs chunk study.
    # Let's check: Section 1 is rows 0..62 (9*3=27? No, 21*3=63 rows). Let's tag sections cleanly!
    # Actually, primary chunk sizes are kmeans=10000, graph=500, montecarlo=50000, num_workers in {1 (seq), 4 (par)}.
    primary_mask = (
        ((df["problem"] == "kmeans") & (df["chunk_size"] == 10000))
        | ((df["problem"] == "graph") & (df["chunk_size"] == 500))
        | ((df["problem"] == "montecarlo") & (df["chunk_size"] == 50000))
    ) & ((df["mode"] == "sequential") | (df["num_workers"] == 4))

    # Note: for kmeans chunk=10000 and montecarlo chunk=50000, Section 3 adds 3 extra reps for (seq, mc dyn, dist dyn).
    # Let's output BOTH the exact Section 1 (63 rows, 3 reps each) AND the full primary mask, clearly labeled.
    df_sec1 = df.iloc[:63].copy()
    t_mode = agg_group(df_sec1, ["problem", "mode", "scheduling", "load_balanced"])
    t_mode.to_csv(OUT_DIR / "mode_scheduling_comparison.csv", index=False)

    # Table 2: Worker scaling (1, 2, 4 workers, dynamic scheduling, lb=False, primary chunk sizes)
    # Section 2 (rows 63..98) has 1 and 2 workers; 4 workers dynamic lb=False is in Section 1.
    df_sec12 = df.iloc[:99].copy()
    ws_mask = (
        (df_sec12["mode"] != "sequential")
        & (df_sec12["scheduling"] == "dynamic")
        & (~df_sec12["load_balanced"])
    )
    t_workers = agg_group(df_sec12[ws_mask], ["problem", "mode", "num_workers"])
    t_workers.to_csv(OUT_DIR / "worker_scaling.csv", index=False)

    # Table 3: Chunk-size study (Section 3: rows 99..206, 108 rows)
    df_sec3 = df.iloc[99:].copy()
    t_chunks = agg_group(df_sec3, ["problem", "mode", "chunk_size"])
    t_chunks.to_csv(OUT_DIR / "chunk_size_study.csv", index=False)

    # Table 4: RAM & CPU summary per (problem, mode) across all 207 rows
    t_ram_cpu = agg_group(df, ["problem", "mode"])
    t_ram_cpu.to_csv(OUT_DIR / "ram_cpu_summary.csv", index=False)

    print("Saved cleaned tables to", OUT_DIR)
    print("mode_scheduling_comparison rows:", len(t_mode))
    print("worker_scaling rows:", len(t_workers))
    print("chunk_size_study rows:", len(t_chunks))
    print("ram_cpu_summary rows:", len(t_ram_cpu))
    print("data_quality_flags:", noise_rows)


if __name__ == "__main__":
    clean_and_aggregate()
