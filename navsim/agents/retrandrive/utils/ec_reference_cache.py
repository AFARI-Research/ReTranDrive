"""Stage-2 trajectory references for transition-aware DiffGRPO rewards."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import numpy.typing as npt


class ECReferenceCache:
    """Loads absolute simulated states and resolves each token's preceding frame."""

    def __init__(self, cache_path: str | Path, max_time_gap: float = 0.55):
        self.cache_path = Path(cache_path)
        manifest_path = self.cache_path / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"EC reference manifest not found: {manifest_path}")
        with manifest_path.open() as handle:
            self.manifest = json.load(handle)

        records = []
        states_by_token: Dict[str, npt.NDArray[np.float64]] = {}
        for shard_path in sorted(self.cache_path.glob("rank_*.npz")):
            with np.load(shard_path, allow_pickle=False) as shard:
                tokens = shard["tokens"].astype(str)
                log_names = shard["log_names"].astype(str)
                start_times = shard["start_times"].astype(np.float64)
                states = shard["states"].astype(np.float64, copy=False)
                if not (len(tokens) == len(log_names) == len(start_times) == len(states)):
                    raise ValueError(f"Mismatched arrays in EC reference shard: {shard_path}")
                for token, log_name, start_time, state in zip(tokens, log_names, start_times, states):
                    states_by_token[token] = state
                    records.append((log_name, float(start_time), token))

        if not records:
            raise ValueError(f"EC reference cache has no records: {self.cache_path}")

        self._previous: Dict[str, Tuple[npt.NDArray[np.float64], float]] = {}
        by_log: Dict[str, list[Tuple[float, str]]] = {}
        for log_name, start_time, token in records:
            by_log.setdefault(log_name, []).append((start_time, token))
        for log_records in by_log.values():
            log_records.sort()
            for (previous_time, previous_token), (current_time, current_token) in zip(
                log_records, log_records[1:]
            ):
                gap = current_time - previous_time
                if 0.0 < gap < max_time_gap:
                    self._previous[current_token] = (states_by_token[previous_token], gap)

        self.num_states = len(states_by_token)
        self.num_pairs = len(self._previous)
        self.paired_tokens = frozenset(self._previous)

    def previous(self, token: str) -> Optional[Tuple[npt.NDArray[np.float64], float]]:
        """Return ``(previous absolute states, frame gap seconds)`` or ``None``."""
        return self._previous.get(str(token))
