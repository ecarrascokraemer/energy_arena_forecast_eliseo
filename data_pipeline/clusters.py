"""Eiser et al. ICON-D2 spatial clusters (C=1/5/25) and helpers to map other
weather sources (stations, point forecasts) onto the same clusters.

The clustering parquets are copied unchanged from the eiser-pipeline
repository (MIT licence, see ``clustering/LICENSE_eiser-pipeline.txt``).
Each row is one ICON-D2 regular-grid point (0.02 deg) inside Germany plus a
50 km buffer, with its KMeans cluster id (ordered north -> south).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from data_pipeline.config import CLUSTERING_DIR

GRID_STEP = 0.02


@lru_cache(maxsize=None)
def load_clustering(n_clusters: int) -> pd.DataFrame:
    path = CLUSTERING_DIR / f"icon_d2_clustering_c{n_clusters}.parquet"
    frame = pd.read_parquet(path)
    frame["ilon"] = np.rint(frame["lon"] / GRID_STEP).astype(int)
    frame["ilat"] = np.rint(frame["lat"] / GRID_STEP).astype(int)
    return frame


def cluster_columns(n_clusters: int) -> list[str]:
    return [f"cluster_{i}" for i in range(n_clusters)]


def cluster_for_points(lon, lat, n_clusters: int) -> np.ndarray:
    """Cluster id of the nearest ICON-D2 grid point, or -1 outside the domain."""
    clustering = load_clustering(n_clusters)
    lookup = pd.Series(
        clustering["cluster_id"].to_numpy(),
        index=pd.MultiIndex.from_arrays([clustering["ilon"], clustering["ilat"]]),
    )
    keys = pd.MultiIndex.from_arrays([
        np.rint(np.asarray(lon, dtype=float) / GRID_STEP).astype(int),
        np.rint(np.asarray(lat, dtype=float) / GRID_STEP).astype(int),
    ])
    positions = lookup.index.get_indexer(keys)
    result = np.full(len(keys), -1, dtype=int)
    found = positions >= 0
    result[found] = lookup.to_numpy()[positions[found]]
    return result


def representative_points(n_clusters: int = 25) -> pd.DataFrame:
    """One grid point per cluster: the member closest to the cluster mean.

    Using a real member (not the raw centroid) guarantees the point lies
    inside its cluster even for non-convex clusters.
    """
    clustering = load_clustering(n_clusters)
    rows = []
    for cluster_id, members in clustering.groupby("cluster_id"):
        centre_lon, centre_lat = members["lon"].mean(), members["lat"].mean()
        distance = (
            ((members["lon"] - centre_lon) * np.cos(np.radians(centre_lat))) ** 2
            + (members["lat"] - centre_lat) ** 2
        )
        best = members.loc[distance.idxmin()]
        rows.append({
            "cluster_id": int(cluster_id),
            "lon": round(float(best["lon"]), 2),
            "lat": round(float(best["lat"]), 2),
            "n_grid_points": int(len(members)),
        })
    return pd.DataFrame(rows).sort_values("cluster_id").reset_index(drop=True)


@lru_cache(maxsize=None)
def overlap_weights(source_clusters: int, target_clusters: int) -> np.ndarray:
    """Matrix W (target x source): share of each target cluster's grid points
    that belong to each source cluster.  ``values_target = W @ values_source``
    aggregates e.g. C=25 point forecasts to C=5 or C=1 area means."""
    source = load_clustering(source_clusters)[["ilon", "ilat", "cluster_id"]]
    target = load_clustering(target_clusters)[["ilon", "ilat", "cluster_id"]]
    merged = target.merge(source, on=["ilon", "ilat"], suffixes=("_t", "_s"))
    counts = pd.crosstab(merged["cluster_id_t"], merged["cluster_id_s"])
    counts = counts.reindex(
        index=range(target_clusters), columns=range(source_clusters), fill_value=0
    )
    matrix = counts.to_numpy(dtype=float)
    return matrix / matrix.sum(axis=1, keepdims=True)


def aggregate_from_source(values: np.ndarray, source_clusters: int, target_clusters: int) -> np.ndarray:
    """Aggregate a (time x source_clusters) array to target clusters,
    renormalising weights where source values are missing."""
    weights = overlap_weights(source_clusters, target_clusters)
    valid = ~np.isnan(values)
    filled = np.where(valid, values, 0.0)
    numerator = filled @ weights.T
    denominator = valid.astype(float) @ weights.T
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denominator > 0, numerator / denominator, np.nan)
