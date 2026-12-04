from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True, slots=True)
class DatasetFrame:
    index: int
    rgb_path: Path
    depth_path: Path | None
    c2w: np.ndarray
    timestamp: float | None = None
