"""Shared project utilities."""
from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any

import numpy as np


def configure_logging(level: int = logging.INFO) -> None:
    """Configure consistent console logging for command-line modules."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def set_seed(seed: int = 42) -> None:
    """Set deterministic random seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)


def ensure_parent(path: str | Path) -> Path:
    """Create a path's parent directory and return the normalized path."""
    normalized = Path(path)
    normalized.parent.mkdir(parents=True, exist_ok=True)
    return normalized


def save_json(payload: Any, path: str | Path) -> None:
    """Serialize a JSON-compatible payload with readable formatting."""
    destination = ensure_parent(path)
    destination.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def load_json(path: str | Path) -> Any:
    """Load a JSON document from disk."""
    return json.loads(Path(path).read_text(encoding="utf-8"))
