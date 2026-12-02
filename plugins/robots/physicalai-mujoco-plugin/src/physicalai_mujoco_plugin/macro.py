# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""A recorded two-arm motion, replayed by the headset leader at the press of a button.

Swirling one vial and pouring it into the other is the same every time, and hard to teleoperate, so
the leader replays it: it first moves both arms to where the recording starts (a min-jerk path,
within the joints' speed), then plays the recorded joint targets at their own pace, easing in and
out of the playback, and hands the arms back to the operator at the last frame. Both grippers close
fully for the whole replay, so the vials stay squeezed whatever the grip was when it started.

The OpenArm pour comes from the operators' own recording: Studio dataset ``vial-handling-v3``,
episode 5, from just after the right gripper closed on its vial and lifted it (9.8 s) to the end of
the pour (18.8 s), with the left vial still tilted over the right one: the operator turns it upright
and places both. Arm joints only, smoothed over 5 frames (see the file's ``source``).
"""

from __future__ import annotations

import importlib.resources as ir  # nosemgrep: python.lang.compatibility.python37.python37-compatibility-importlib2
import json
import math
from dataclasses import dataclass
from functools import cache

import numpy as np

MIN_APPROACH_S = 2.0
"""The shortest move to the recording's first frame, seconds."""
MAX_APPROACH_DEG = 90.0
"""A joint further than this from the recording's first frame refuses the replay: too far to move unasked."""
EASE_S = 0.4
"""Seconds over which the playback speeds up from rest at the start and slows to rest at the end."""
_MIN_JERK_PEAK_SPEED = 1.875
"""Peak speed of a min-jerk move, in units of distance over duration."""
_MIN_JERK_PEAK_ACCEL = 5.7735
"""Peak acceleration of a min-jerk move, in units of distance over duration squared."""


@dataclass(frozen=True)
class JointMacro:
    """Recorded joint positions of some channels, played back as a whole."""

    name: str
    fps: float
    joints: tuple[str, ...]
    """Public channel names (``left_shoulder_pitch`` ...), one per column of ``frames``."""
    frames: np.ndarray
    """``(n, len(joints))`` positions in the channels' public unit (degrees for the OpenArm)."""
    source: str = ""

    @property
    def duration(self) -> float:
        """Seconds the recorded frames span."""
        return (len(self.frames) - 1) / self.fps

    def at(self, t: float) -> np.ndarray:
        """Return the positions at *t* seconds into the recording, linearly between frames, held at both ends."""
        x = min(max(t * self.fps, 0.0), len(self.frames) - 1.0)
        i = min(math.floor(x), len(self.frames) - 2)
        w = x - i
        return self.frames[i] * (1.0 - w) + self.frames[i + 1] * w

    def peak_speed(self) -> float:
        """Return the fastest any joint moves in the recording, public units per second."""
        return float(np.max(np.abs(np.diff(self.frames, axis=0)))) * self.fps


def load_macro(name: str) -> JointMacro:
    """Load the macro ``macros/<name>.json`` shipped with the plugin.

    Returns:
        The macro.
    """
    return _load(name)


@cache
def _load(name: str) -> JointMacro:
    text = ir.files("physicalai_mujoco_plugin").joinpath("macros", f"{name}.json").read_text(encoding="utf-8")
    raw = json.loads(text)
    frames = np.asarray(raw["frames"], dtype=np.float64)
    if frames.ndim != 2 or frames.shape[1] != len(raw["joints"]) or len(frames) < 2:  # noqa: PLR2004
        msg = f"Macro {name}: frames {frames.shape} do not match {len(raw['joints'])} joints"
        raise ValueError(msg)
    frames.setflags(write=False)
    return JointMacro(
        name=raw["name"],
        fps=float(raw["fps"]),
        joints=tuple(raw["joints"]),
        frames=frames,
        source=raw.get("source", ""),
    )


def approach_duration(distance: float, speed: float, accel: float = 0.0) -> float:
    """Return how long a min-jerk move over *distance* takes to stay within *speed* (and *accel*, 0: none).

    Never shorter than :data:`MIN_APPROACH_S`.
    """
    duration = MIN_APPROACH_S
    if speed > 0.0:
        duration = max(duration, _MIN_JERK_PEAK_SPEED * distance / speed)
    if accel > 0.0:
        duration = max(duration, math.sqrt(_MIN_JERK_PEAK_ACCEL * distance / accel))
    return duration


def min_jerk(s: float) -> float:
    """Return the share of a min-jerk move done at its time share *s* (0 to 1)."""
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)


def eased_clock(t: float, duration: float, ease: float = EASE_S) -> float | None:
    """Return the recording's time at playback time *t*: from rest, at full pace, back to rest at its end.

    The pace ramps up linearly over *ease* seconds and down over the last *ease*, so the playback
    takes ``duration + ease`` seconds and starts and ends standing still. ``None`` once it is over.
    """
    ease = min(ease, duration / 2.0)
    total = duration + ease
    if t >= total:
        return None
    if ease <= 0.0:
        return t
    if t < ease:
        return t * t / (2.0 * ease)
    if t <= duration:
        return t - ease / 2.0
    left = total - t
    return duration - left * left / (2.0 * ease)


MACROS: dict[str, str] = {"openarm": "openarm_pour", "openarm_physicalai": "openarm_pour"}
"""The macro each profile's button plays, by profile name (the file name under ``macros/``)."""

__all__ = [
    "EASE_S",
    "MACROS",
    "MAX_APPROACH_DEG",
    "MIN_APPROACH_S",
    "JointMacro",
    "approach_duration",
    "eased_clock",
    "load_macro",
    "min_jerk",
]
