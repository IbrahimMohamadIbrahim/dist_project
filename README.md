# Distributed Processing: Final Project

A Python desktop-style Streamlit application and benchmarking suite that solves three large-scale computational problems in **Sequential**, **Multi-core (`multiprocessing`)**, and **Distributed (`dask.distributed`)** execution modes, measuring speedup, parallel efficiency, communication overhead, peak RAM, scheduling, load balancing, and fault tolerance.

## Implemented Problems

1. **Large-Scale K-Means Clustering** (up to 1,000,000 points)
   - Custom NumPy-based K-Means (scikit-learn used only in tests for verification).
   - Workers compute distances and return partial cluster sums and counts; the main process combines them.
   - All three modes start from the exact same initial centers.
2. **Large-Scale Graph Processing** (BFS, PageRank, Degree Centrality)
   - Custom implementations (NetworkX used only for graph generation and verification).
   - Because the generated and loaded graphs are unweighted, BFS is the exact shortest-path implementation.
   - Splits BFS source nodes (`bfs_sources_per_task=4`, yielding 8 tasks for the default 32 sources) and PageRank/Degree node chunks across workers; multiprocessing pools initialize the graph once per worker (`_init_graph`) and Dask workers scatter it once and receive updated rank vectors every PageRank iteration.
3. **Large-Scale Monte Carlo Portfolio Simulation** (up to 10,000,000 simulations)
   - Multi-asset correlated Geometric Brownian Motion portfolio simulation.
   - Computes average return, probability of loss, 95% Value at Risk (VaR), and expected worst-case (worst 1% CVaR).
   - Uses `numpy.random.SeedSequence.spawn` tied to **chunks** (not workers) so all three modes produce identical results.

## Advanced Features

- **Task Scheduling**: Static (pre-assigned) vs Dynamic (work-stealing / `as_completed`).
- **Load Balancing**: Longest Processing Time First (LPT) bin-packing vs unbalanced static assignment, visualized on the Worker Timeline chart. On Barabasi-Albert graphs, degree-based node weights make LPT balance skewed worker loads; on K-Means and Monte Carlo, uniform chunk sizes mean all chunks cost the same so `load_balanced=True` is a genuine no-op.
- **Timing Breakdown**: `startup_time` records process-pool / Dask cluster boot separately, `execution_time` measures computation work only (used for `speedup` and `efficiency`), and `total_wall_time = startup_time + execution_time` (used for `speedup_incl_setup`).
- **Chunk Size Study**: Configurable chunk sizes (100 to 50,000+) to study task creation overhead, communication overhead, and worker utilization.
- **Fault Tolerance (Dask Mode)**: Terminates a worker mid-computation, detects the failure, reschedules unfinished tasks onto remaining workers, and verifies correctness against the sequential baseline.

## Project Structure

```text
├── app/
│   └── streamlit_app.py          # 3-screen Streamlit GUI (Configure & Run, Live Monitor, Results)
├── data/
│   └── generators.py             # Synthetic dataset generators & CSV/edgelist loaders
├── notebook/
│   └── distributed_processing.ipynb  # End-to-end experiments & charts notebook
├── results/                      # CSV exports & generated PDF reports
├── scripts/
│   └── run_experiments.py        # Reproducible benchmark suite & CSV generator
├── src/
│   ├── common/
│   │   ├── chunking.py           # Index chunking & LPT load balancing
│   │   └── models.py             # Shared dataclasses & telemetry models
│   ├── engines/
│   │   ├── fault_tolerance.py    # Dask worker-failure & recovery demo
│   │   ├── graph.py              # BFS, PageRank, Degree Centrality engines
│   │   ├── kmeans.py             # K-Means engine
│   │   ├── montecarlo.py         # Monte Carlo engine
│   │   └── runner.py             # Unified experiment runner & speedup/efficiency
│   ├── monitoring/
│   │   └── monitor.py            # Live CPU, RAM, active worker & task monitor
│   └── results/
│       ├── charts.py             # 4 required Plotly & Matplotlib charts
│       └── export.py             # CSV export & ReportLab PDF report generator
├── tests/
│   └── test_engines.py           # Pytest correctness & edge-case suite
└── requirements.txt
```

## Setup & Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Running the Application

### 1. Launch the Streamlit GUI
```powershell
streamlit run app/streamlit_app.py
```

### 2. Run Automated Tests (`pytest`)
```powershell
pytest -v
```

### 3. Execute the Benchmark Suite (`scripts/run_experiments.py`)
```powershell
python scripts/run_experiments.py
```

### 4. Execute the Jupyter Notebook
```powershell
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebook/distributed_processing.ipynb
```
