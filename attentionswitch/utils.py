from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(payload: Any, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )


def load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def parse_head_budget(value: str, total_heads: int) -> tuple[int, str]:
    text = str(value).strip()
    if text.endswith("%"):
        percent = float(text[:-1])
        if percent <= 0 or percent > 100:
            raise ValueError("Percentage head budget must be in (0, 100].")
        selected = int(round((percent / 100.0) * total_heads))
        selected = max(1, min(total_heads, selected))
        return selected, f"{percent:g}%"

    selected = int(text)
    if selected <= 0 or selected > total_heads:
        raise ValueError(
            f"Absolute head budget must be between 1 and {total_heads}; got {selected}."
        )
    return selected, str(selected)
