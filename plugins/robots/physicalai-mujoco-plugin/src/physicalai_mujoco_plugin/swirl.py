# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""A preprogrammed swirl of a held vial, played on one arm at the press of a headset button.

Swirling by hand through the headset leader is hard to do well, so the leader can play it instead:
joint offsets on top of where the arm's joint targets are when the button is pressed, ramped in and
out so the arm starts and ends at rest where it was.

The OpenArm swirl comes from the operators' own swirls in ``rhecker/openarm-tube-handling-v2``
(203 episodes, 50 fps): in 195 of 200 detected episodes the left wrist makes one wobble before the
pour, wrist yaw and wrist roll in phase (median peak to peak 65 and 44 degrees), wrist pitch a little
(9 degrees), about 0.9 s from swing to swing. The arm joints moved too (shoulder yaw 18 degrees), but
the swirl here keeps them still: only the wrist turns the vial. Details and plots:
``~/real2sim-data/openarm-real/swirl/`` on the machine that measured it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class SwirlMotion:
    """Sinusoidal joint offsets, all joints in phase, under a raised-cosine ramp in and out."""

    side: str
    """The arm that swirls, by its side (``left`` / ``right``)."""
    joints: tuple[tuple[str, float], ...]
    """``(joint name suffix, amplitude in rad)``: the joints of that arm whose name ends with the suffix."""
    period: float
    """Seconds per swing."""
    cycles: float
    """Swings per press."""
    ramp: float
    """Seconds the amplitude takes to grow at the start, and to fade at the end or after a stop."""

    @property
    def duration(self) -> float:
        """Seconds a swirl lasts when nothing stops it."""
        return self.period * self.cycles

    def envelope(self, t: float, stop_at: float | None = None) -> float | None:
        """Return the amplitude's share at *t*; ``None`` once the swirl is over.

        Args:
            t: Seconds since the swirl started.
            stop_at: When a stop was asked for; the swirl fades over ``ramp`` from then (or ends at
                its own end, whichever comes first).
        """
        end = self.duration if stop_at is None else min(self.duration, max(stop_at, 0.0) + self.ramp)
        if t >= end:
            return None
        share = self._unstopped(t)
        if stop_at is not None and t >= stop_at:
            # From the stop on, fade from where the swirl was then to nothing over ``ramp``.
            share = min(share, self._unstopped(stop_at) * _raised((stop_at + self.ramp - t) / self.ramp))
        return share

    def _unstopped(self, t: float) -> float:
        if self.ramp <= 0:
            return 1.0
        return min(_raised(t / self.ramp), _raised((self.duration - t) / self.ramp))

    def offsets(self, t: float, stop_at: float | None = None) -> np.ndarray | None:
        """Return each joint's offset at *t*, rad, in ``joints`` order; ``None`` once the swirl is over."""
        share = self.envelope(t, stop_at)
        if share is None:
            return None
        wave = math.sin(2.0 * math.pi * t / self.period)
        return np.array([amplitude * share * wave for _, amplitude in self.joints])

    def peaks(self) -> tuple[float, float]:
        """Return the fastest speed (rad/s) and acceleration (rad/s²) of any joint in an unstopped swirl.

        Sampled every millisecond.
        """
        step = 0.001
        times = np.arange(0.0, self.duration, step)
        values = np.array([offsets for t in times if (offsets := self.offsets(t)) is not None])
        if len(values) < 3:  # noqa: PLR2004
            return 0.0, 0.0
        velocity = np.diff(values, axis=0) / step
        return float(np.max(np.abs(velocity))), float(np.max(np.abs(np.diff(velocity, axis=0)))) / step

    def within(self, speed: float, accel: float = 0.0) -> SwirlMotion:
        """Return this swirl slowed down (a longer period, same swings) within *speed* and *accel* (0: no limit)."""
        peak_speed, peak_accel = self.peaks()
        factor = 1.0
        if speed > 0.0 and peak_speed > speed:
            factor = peak_speed / speed
        if accel > 0.0 and peak_accel > accel:
            factor = max(factor, math.sqrt(peak_accel / accel))
        if factor <= 1.0:
            return self
        return replace(self, period=self.period * factor, ramp=self.ramp * factor)


def _raised(x: float) -> float:
    """Return 0 at or below 0, 1 at or above 1, and a raised cosine between."""
    x = min(max(x, 0.0), 1.0)
    return 0.5 - 0.5 * math.cos(math.pi * x)


OPENARM_SWIRL = SwirlMotion(
    side="left",
    joints=(
        ("joint5", math.radians(32.0)),  # wrist yaw
        ("joint6", math.radians(4.5)),  # wrist pitch
        ("joint7", math.radians(22.0)),  # wrist roll
    ),
    period=0.95,
    cycles=1.0,
    ramp=0.25,
)
"""The left wrist's swirl of the tube-handling demos: one wobble, a swing each way, as the demos do."""

SWIRLS: dict[str, SwirlMotion] = {"openarm": OPENARM_SWIRL, "openarm_physicalai": OPENARM_SWIRL}
"""The swirl of each profile that has one, by profile name."""

__all__ = ["OPENARM_SWIRL", "SWIRLS", "SwirlMotion"]
