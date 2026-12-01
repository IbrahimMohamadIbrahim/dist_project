"""Synthetic dataset generators and file loaders for K-Means, Graph, and Monte Carlo."""

from __future__ import annotations

from pathlib import Path
from typing import IO, Any
import numpy as np
import pandas as pd
import networkx as nx


def generate_kmeans_data(
    n_points: int,
    n_features: int = 4,
    n_centers: int = 5,
    seed: int = 42,
    cluster_std: float = 1.2,
) -> np.ndarray:
    """Generate synthetic clustered numerical points using NumPy."""
    rng = np.random.default_rng(seed)
    true_centers = rng.uniform(-20.0, 20.0, size=(n_centers, n_features))
    labels = rng.integers(0, n_centers, size=n_points)
    noise = rng.normal(0.0, cluster_std, size=(n_points, n_features))
    points = true_centers[labels] + noise
    return points.astype(np.float64)


def load_kmeans_csv(file_or_path: str | Path | IO[bytes]) -> np.ndarray:
    """Load numeric points from a CSV file (drops non-numeric columns)."""
    df = pd.read_csv(file_or_path)
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.empty:
        raise ValueError("CSV must contain at least one numeric column.")
    return numeric_df.to_numpy(dtype=np.float64)


def generate_graph(
    n_nodes: int = 2000,
    avg_degree: int = 6,
    graph_type: str = "barabasi_albert",
    seed: int = 42,
) -> tuple[list[list[int]], list[list[int]]]:
    """Generate a directed/undirected graph using NetworkX and return adjacency lists.

    Returns (out_adj, in_adj) where each is a list of neighbor lists indexed 0..n_nodes-1.
    """
    if n_nodes < 2:
        raise ValueError("n_nodes must be >= 2")
    if graph_type == "barabasi_albert":
        m = max(1, min(avg_degree // 2, n_nodes - 1))
        g = nx.barabasi_albert_graph(n_nodes, m, seed=seed)
    elif graph_type == "erdos_renyi":
        p = min(1.0, max(0.0001, avg_degree / max(1, n_nodes - 1)))
        g = nx.fast_gnp_random_graph(n_nodes, p, seed=seed, directed=False)
    elif graph_type == "watts_strogatz":
        k = max(2, min(avg_degree if avg_degree % 2 == 0 else avg_degree + 1, n_nodes - 1))
        g = nx.watts_strogatz_graph(n_nodes, k, 0.15, seed=seed)
    else:
        raise ValueError(f"Unknown graph_type: {graph_type}")

    out_adj: list[list[int]] = [[] for _ in range(n_nodes)]
    in_adj: list[list[int]] = [[] for _ in range(n_nodes)]
    for u, v in g.edges():
        out_adj[u].append(v)
        out_adj[v].append(u)
        in_adj[v].append(u)
        in_adj[u].append(v)
    return out_adj, in_adj


def load_graph_edgelist(file_or_path: str | Path | IO[bytes]) -> tuple[list[list[int]], list[list[int]]]:
    """Load an edge list CSV/TXT (two integer or string node columns) into (out_adj, in_adj)."""
    df = pd.read_csv(file_or_path, sep=None, engine="python", comment="#", header=None)
    if df.shape[1] < 2:
        raise ValueError("Edge list must have at least 2 columns (source, target).")
    nodes = pd.Index(pd.concat([df.iloc[:, 0], df.iloc[:, 1]]).unique())
    node_to_idx = {node: idx for idx, node in enumerate(nodes)}
    n_nodes = len(nodes)
    out_adj: list[list[int]] = [[] for _ in range(n_nodes)]
    in_adj: list[list[int]] = [[] for _ in range(n_nodes)]
    for u_raw, v_raw in zip(df.iloc[:, 0], df.iloc[:, 1]):
        u = node_to_idx[u_raw]
        v = node_to_idx[v_raw]
        out_adj[u].append(v)
        out_adj[v].append(u)
        in_adj[v].append(u)
        in_adj[u].append(v)
    return out_adj, in_adj


def default_portfolio_config(n_assets: int = 4) -> dict[str, Any]:
    """Return default portfolio parameters (weights, mean annual returns, volatilities, correlation)."""
    if n_assets < 3:
        raise ValueError("Portfolio must have at least 3 assets.")
    base_weights = np.linspace(1.0, 2.0, n_assets)
    weights = (base_weights / base_weights.sum()).tolist()
    mean_returns = np.linspace(0.06, 0.14, n_assets).tolist()
    volatilities = np.linspace(0.10, 0.28, n_assets).tolist()
    # Positive definite correlation matrix
    corr = np.full((n_assets, n_assets), 0.25)
    np.fill_diagonal(corr, 1.0)
    return {
        "weights": weights,
        "mean_returns": mean_returns,
        "volatilities": volatilities,
        "corr_matrix": corr.tolist(),
        "initial_value": 100_000.0,
        "horizon_years": 1.0,
    }
