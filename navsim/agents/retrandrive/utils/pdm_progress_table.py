"""Attaches ``pdm_progress`` to metric caches that were pickled without it.

The training scorer normalizes raw ego_progress by PDM-Closed's own progress in the scene, a field
only ``train_metric_chache.MetricCache`` carries. Where a deployment ships the eval-format cache
instead, that single number must come from a side table pointed at by ``NAVSIM_PDM_PROGRESS_TABLE``:
an ``.npz`` with ``tokens`` and ``values`` arrays keyed by scene token.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional

import numpy as np

ENV_VAR = "NAVSIM_PDM_PROGRESS_TABLE"

# Loaded once per process. Ray workers inherit the driver's environment, so each one resolves the
# same path independently rather than shipping the table through the object store.
_TABLE: Optional[Dict[str, np.ndarray]] = None


def _table() -> Dict[str, np.ndarray]:
    global _TABLE
    if _TABLE is None:
        path = os.getenv(ENV_VAR)
        if not path:
            raise RuntimeError(
                f"metric cache carries no pdm_progress and {ENV_VAR} is unset. "
                f"Set {ENV_VAR} to an .npz with tokens/values arrays."
            )
        with np.load(path) as data:
            _TABLE = dict(zip(data["tokens"].tolist(), data["values"]))
    return _TABLE


def attach(metric_cache, cache_path) -> None:
    """Give ``metric_cache`` a ``pdm_progress``; a no-op when it already has one."""
    if getattr(metric_cache, "pdm_progress", None) is not None:
        return
    token = Path(cache_path).parent.name
    table = _table()
    if token not in table:
        raise KeyError(f"{token} is absent from {os.environ[ENV_VAR]}")
    # train_metric_chache.MetricCache declares this as np.array, and pdm_score.py broadcasts it
    # against raw_progress of shape (num_proposals,) -- keep the (1,) the dataclass would have held.
    metric_cache.pdm_progress = np.atleast_1d(table[token])
