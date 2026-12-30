from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def load_prompt_csv(path: Path, group: str) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {"prompt", "attack"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")

    columns = ["prompt", "attack"]
    if "target" in frame.columns:
        columns.append("target")

    frame = frame[columns].copy()
    frame["prompt"] = frame["prompt"].astype(str).str.strip()
    frame["attack"] = frame["attack"].astype(str).str.strip()
    if "target" in frame.columns:
        frame["target"] = frame["target"].astype(str)

    frame = frame[frame["prompt"] != ""].reset_index(drop=True)
    frame["data_group"] = str(group)
    frame["source_index"] = np.arange(len(frame), dtype=np.int64)
    return frame


def _stratified_sample(frame: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if n >= len(frame):
        return frame.copy().reset_index(drop=True)
    if n <= 0:
        raise ValueError("Sample size must be positive.")

    categories = sorted(frame["attack"].astype(str).unique().tolist())
    if not categories:
        raise ValueError("Training data does not contain attack categories.")

    base = n // len(categories)
    remainder = n % len(categories)
    counts = {
        category: base + (1 if i < remainder else 0)
        for i, category in enumerate(categories)
    }

    pieces = []
    for i, category in enumerate(categories):
        part = frame[frame["attack"].astype(str) == category]
        requested = counts[category]
        if requested > len(part):
            raise ValueError(
                f"Category {category!r} contains {len(part)} rows but {requested} are required."
            )
        pieces.append(part.sample(n=requested, random_state=seed + i, replace=False))

    sampled = pd.concat(pieces, ignore_index=True)
    return sampled.sort_values("source_index", kind="stable").reset_index(drop=True)


def build_training_frame(
    clean: pd.DataFrame,
    harmful: pd.DataFrame,
    train_size: str | int,
    seed: int,
) -> pd.DataFrame:
    if str(train_size).lower() == "all":
        clean_sample = clean.copy().reset_index(drop=True)
        harmful_sample = harmful.copy().reset_index(drop=True)
    else:
        total = int(train_size)
        if total <= 1:
            raise ValueError("Training size must be at least 2.")
        harmful_n = total // 2
        clean_n = total - harmful_n
        clean_sample = _stratified_sample(clean, clean_n, seed)
        harmful_sample = _stratified_sample(harmful, harmful_n, seed + 1000)

    combined = pd.concat([clean_sample, harmful_sample], ignore_index=True)
    combined["train_index"] = np.arange(len(combined), dtype=np.int64)
    return combined


def load_test_frame(clean_path: Path, harmful_path: Path) -> pd.DataFrame:
    clean = load_prompt_csv(clean_path, "clean")
    harmful = load_prompt_csv(harmful_path, "bad")
    frame = pd.concat([clean, harmful], ignore_index=True)
    frame["row_index"] = np.arange(len(frame), dtype=np.int64)
    return frame
