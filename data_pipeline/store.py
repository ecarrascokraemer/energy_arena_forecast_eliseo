"""Small Parquet helpers: atomic writes and key-based upserts."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

import pandas as pd


def read_parquet(path: Path) -> pd.DataFrame | None:
    return pd.read_parquet(path) if path.is_file() else None


def write_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.part")
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, path)


def upsert(path: Path, additions: pd.DataFrame, keys: Sequence[str]) -> pd.DataFrame:
    """Merge ``additions`` into ``path``; new rows win on duplicate ``keys``."""
    existing = read_parquet(path)
    if existing is not None and not existing.empty:
        combined = pd.concat([existing, additions], ignore_index=True)
    else:
        combined = additions.copy()
    combined = (
        combined.drop_duplicates(subset=list(keys), keep="last")
        .sort_values(list(keys))
        .reset_index(drop=True)
    )
    write_parquet(combined, path)
    return combined


def existing_keys(path: Path, column: str) -> set:
    if not path.is_file():
        return set()
    return set(pd.read_parquet(path, columns=[column])[column].unique())
