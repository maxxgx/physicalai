# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Recent latency samples by series, for the headset leader's dashboard: percentiles and a binned history."""

from __future__ import annotations

import threading
import time
from collections import deque

import numpy as np

LATENCY_WINDOW_S = 60.0
"""How much history the log keeps and the percentiles cover."""
SERIES: dict[str, str] = {
    "controller_to_studio": "Controller to Studio",
    "headset_rtt": "Headset round trip",
    "headset_gap": "Headset frame gap",
    "studio_gap": "Studio read gap",
    "follower_lag": "Follower lag",
}
"""The series the headset leader records, with their labels."""
PERCENTILES = (50, 95, 99)


class LatencyLog:
    """Thread-safe samples, in milliseconds, of each series over the last ``window`` seconds."""

    def __init__(self, window: float = LATENCY_WINDOW_S) -> None:
        """Keep samples for *window* seconds."""
        self.window = window
        self._lock = threading.Lock()
        self._samples: dict[str, deque[tuple[float, float]]] = {name: deque() for name in SERIES}

    def add(self, name: str, ms: float, now: float | None = None) -> None:
        """Record *ms* in series *name* at *now* (``time.monotonic()`` by default)."""
        now = time.monotonic() if now is None else now
        with self._lock:
            samples = self._samples[name]
            samples.append((now, float(ms)))
            while samples and now - samples[0][0] > self.window:
                samples.popleft()

    def _recent(self, now: float) -> dict[str, np.ndarray]:
        with self._lock:
            return {
                name: np.array([sample for sample in samples if now - sample[0] <= self.window]).reshape(-1, 2)
                for name, samples in self._samples.items()
            }

    def percentiles(self, now: float | None = None) -> dict[str, dict[str, float] | None]:
        """Return each series' p50, p95, p99, max and count over the window; ``None`` for an empty series.

        Returns:
            The figures by series name.
        """
        now = time.monotonic() if now is None else now
        figures: dict[str, dict[str, float] | None] = {}
        for name, samples in self._recent(now).items():
            if not len(samples):
                figures[name] = None
                continue
            values = samples[:, 1]
            p50, p95, p99 = np.percentile(values, PERCENTILES)
            figures[name] = {"p50": p50, "p95": p95, "p99": p99, "max": float(values.max()), "n": len(values)}
        return figures

    def binned(self, bin_s: float, now: float | None = None) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Return the window cut into *bin_s* bins: their ends in seconds before *now*, and each series' worst per bin.

        A bin without a sample repeats the bin before it (``NaN`` before the first sample).

        Returns:
            ``(seconds, values)``: times from ``-window`` to 0, and the values by series name.
        """
        now = time.monotonic() if now is None else now
        count = round(self.window / bin_s)
        ends = np.arange(-count + 1, 1) * bin_s
        values: dict[str, np.ndarray] = {}
        for name, samples in self._recent(now).items():
            worst = np.full(count, np.nan)
            if len(samples):
                index = np.clip(((samples[:, 0] - now) / bin_s + count).astype(int), 0, count - 1)
                np.fmax.at(worst, index, samples[:, 1])
                for bin_index in range(1, count):  # hold the last value through empty bins
                    if np.isnan(worst[bin_index]):
                        worst[bin_index] = worst[bin_index - 1]
            values[name] = worst
        return ends, values


__all__ = ["LATENCY_WINDOW_S", "PERCENTILES", "SERIES", "LatencyLog"]
