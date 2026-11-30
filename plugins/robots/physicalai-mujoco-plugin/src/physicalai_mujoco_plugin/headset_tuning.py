# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tune how the headset leader's controllers drive an arm: live knobs, a recording, and an offline replay.

The leader's dashboard offers the knobs of :class:`~physicalai_mujoco_plugin.teleop.HeadsetOptions`
(``KNOBS``) and a list of exercises (``EXERCISES``). With ``--record``, every tick goes to a JSON
lines file: the controllers in the robot's frame, the follower's joints and the leader's targets,
labelled with the exercise picked on the dashboard. The replay runs a recording's controllers through
the leader again with other options and a model of the follower (the reBot's driver limits how fast
its commands accelerate), and scores each set of options::

    python -m physicalai_mujoco_plugin.headset_tuning replay session.jsonl --sweep
    python -m physicalai_mujoco_plugin.headset_tuning replay session.jsonl --set joint_accel=800 --set smoothing=1
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest import mock

import numpy as np

from physicalai_mujoco_plugin.teleop import GRIP_ON, Controller, HeadsetOptions

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from physicalai_mujoco_plugin.headset_leader import HeadsetLeader


@dataclass(frozen=True)
class Knob:
    """A tunable option of :class:`HeadsetOptions`, shown in display units."""

    name: str
    label: str
    low: float
    high: float
    step: float
    degrees: bool = False
    """The option is in radians (or rad/s, rad/s²) and shows in degrees."""

    def shown(self, value: float) -> float:
        """Return the stored *value* in display units."""
        return math.degrees(value) if self.degrees else value

    def stored(self, value: float) -> float:
        """Return the displayed *value* in stored units."""
        return math.radians(value) if self.degrees else value


KNOBS: tuple[Knob, ...] = (
    Knob("motion_scale", "Motion scale", 0.2, 2.0, 0.05),
    Knob("joint_speed", "Joint speed, deg/s", 30.0, 300.0, 10.0, degrees=True),
    Knob("joint_accel", "Joint accel, deg/s² (0 off)", 0.0, 3000.0, 50.0, degrees=True),
    Knob("orientation_weight", "Orientation weight, m/rad", 0.02, 1.0, 0.01),
    Knob("rotation_scale", "Hand turn share", 0.0, 1.0, 0.05),
    Knob("twist_scale", "Hand twist share", 0.0, 1.0, 0.05),
    Knob("ik_damping", "IK damping", 0.005, 0.2, 0.005),
    Knob("smoothing", "Smoothing cutoff, Hz (0 off)", 0.0, 10.0, 0.1),
    Knob("smoothing_beta", "Smoothing speed gain", 0.0, 20.0, 0.5),
    Knob("stick_roll_speed", "Thumbstick roll, deg/s", 0.0, 360.0, 10.0, degrees=True),
)
KNOB_BY_NAME = {knob.name: knob for knob in KNOBS}

EXERCISES: tuple[tuple[str, str], ...] = (
    ("", "No exercise: pick one before doing it, so the recording is labelled."),
    (
        "1 hold still",
        (
            "Hold the grip and keep your hand still for 5 s with the gripper pointing down, let go, "
            "then 5 s pointing forward."
        ),
    ),
    ("2 slow lines", "Gripper pointing down: move slowly 30 cm left and right, then forward and back, twice each."),
    ("3 quick stops", "Move quickly 20 to 30 cm and stop dead, six times in different directions."),
    (
        "4 tilt",
        "Keep the gripper in place and tilt it slowly from pointing down to pointing forward and back, three times.",
    ),
    (
        "5 twist",
        (
            "Keep the gripper in place, twist your wrist about 45° each way twice, "
            "then roll with the thumbstick both ways."
        ),
    ),
    ("6 pick and place", "Pick the cube and put it on the target, three times, watching the follower."),
)

FOLLOWER_LIMITS: dict[str, tuple[tuple[float, ...], tuple[float, ...]]] = {
    # The reBot B601-RS driver's speed (deg/s) and acceleration (deg/s²) limits on each arm joint's
    # command, RS-06 shoulder and elbow then RS-00 wrist (``REBOT_B601_MAX_SPEED_DEG_S`` and
    # ``REBOT_B601_MAX_ACCEL_DEG_S2``); the gripper is not limited.
    "rebot_b601": ((150.0, 150.0, 150.0, 300.0, 300.0, 300.0), (1000.0, 1000.0, 1000.0, 2000.0, 2000.0, 2000.0)),
}
FOLLOWER_LAG_S = 0.03
"""Time constant of the follower's joints behind their commands, a first-order lag."""

SWEEP: dict[str, dict[str, float]] = {
    "recorded": {},
    "accel 800": {"joint_accel": 800.0},
    "smooth": {"smoothing": 1.0, "smoothing_beta": 4.0},
    "calm wrist": {"orientation_weight": 0.15, "ik_damping": 0.05},
    "half twist": {"twist_scale": 0.5},
    "slow 90": {"joint_speed": 90.0},
    "combined": {
        "joint_accel": 800.0,
        "smoothing": 1.0,
        "smoothing_beta": 4.0,
        "orientation_weight": 0.15,
        "ik_damping": 0.05,
        "twist_scale": 0.5,
    },
}
"""Option sets ``--sweep`` replays, in display units, on top of the recording's options."""


def tuned(options: HeadsetOptions, shown: Mapping[str, float]) -> HeadsetOptions:
    """Return *options* with the knobs in *shown* (display units) changed.

    Raises:
        KeyError: For a name that is not a knob.
    """  # noqa: DOC502 - KNOB_BY_NAME raises it
    stored: dict[str, Any] = {name: KNOB_BY_NAME[name].stored(value) for name, value in shown.items()}
    return dataclasses.replace(options, **stored)


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------


def _controller_row(controller: Controller) -> list[float]:
    return [
        *(float(v) for v in controller.position),
        *(float(v) for v in np.asarray(controller.rotation).reshape(9)),
        float(controller.trigger),
        float(controller.squeeze),
        float(controller.stick),
    ]


def _controller(row: list[float]) -> Controller:
    return Controller(np.array(row[:3]), np.array(row[3:12]).reshape(3, 3), row[12], row[13], row[14])


class Recorder:
    """Write the leader's ticks to a JSON lines file (one object a line; the first describes the leader)."""

    def __init__(self, path: str | Path, header: dict[str, Any]) -> None:
        """Open *path* for appending and write *header* as its first record."""
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("a", encoding="utf-8")
        self._lock = threading.Lock()
        self._lines = 0
        self._write({"type": "header", **header})
        self._file.flush()

    def _write(self, record: dict[str, Any]) -> None:
        with self._lock:
            if self._file.closed:
                return
            self._file.write(json.dumps(record, separators=(",", ":")) + "\n")
            self._lines += 1
            if self._lines % 200 == 0:
                self._file.flush()

    def tick(
        self,
        t: float,
        dt: float,
        exercise: str,
        controllers: Mapping[str, Controller],
        follower: np.ndarray | None,
        targets: np.ndarray | None,
    ) -> None:
        """Record one tick: the controllers, the follower's joints and the targets."""
        self._write({
            "type": "tick",
            "t": round(t, 5),
            "dt": round(dt, 5),
            "e": exercise,
            "c": {side: [round(v, 6) for v in _controller_row(c)] for side, c in controllers.items()},
            "f": None if follower is None else [round(float(v), 5) for v in follower],
            "x": None if targets is None else [round(float(v), 5) for v in targets],
        })

    def seed(self, t: float, follower: np.ndarray) -> None:
        """Record that the targets were seeded from the follower's joints."""
        self._write({"type": "seed", "t": round(t, 5), "f": [float(v) for v in follower]})

    def options(self, t: float, options: HeadsetOptions) -> None:
        """Record the options now in use."""
        self._write({"type": "options", "t": round(t, 5), "options": dataclasses.asdict(options)})

    def close(self) -> None:
        """Flush and close the file; later records are dropped."""
        with self._lock:
            if not self._file.closed:
                self._file.close()


def header(leader: HeadsetLeader) -> dict[str, Any]:
    """Return what a recording needs to rebuild *leader*: its profile, layout, options and joints."""
    return {
        "profile": leader.profile_name,
        "bimanual": leader.bimanual,
        "scene": leader.scene_id,
        "rate_hz": 1.0 / leader.period,
        "joint_names": leader.joint_names,
        "units": leader.units,
        "options": dataclasses.asdict(leader.options),
        "started": time.time(),
    }


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------


def add_tuning_gui(server: Any, leader: HeadsetLeader) -> None:  # noqa: ANN401 - viser's server
    """Add the exercises and the knobs to the dashboard, in a folder of their own."""
    with server.gui.add_folder("Tuning", expand_by_default=True):
        names = [name or "none" for name, _ in EXERCISES]
        exercise = server.gui.add_dropdown("Exercise", options=names, initial_value=names[0])
        instructions = server.gui.add_markdown(EXERCISES[0][1])
        recording = leader.recorder.path if leader.recorder is not None else None
        server.gui.add_markdown(f"Recording to `{recording}`" if recording else "Not recording (`--record`)")

        @exercise.on_update
        def _(_: Any) -> None:  # noqa: ANN401
            index = names.index(exercise.value)
            leader.exercise = EXERCISES[index][0]
            instructions.content = EXERCISES[index][1]

        sliders = {}
        for knob in KNOBS:
            slider = server.gui.add_slider(
                knob.label,
                min=knob.low,
                max=knob.high,
                step=knob.step,
                initial_value=min(max(knob.shown(getattr(leader.options, knob.name)), knob.low), knob.high),
            )
            sliders[knob.name] = slider

            def changed(_: Any, knob: Knob = knob, slider: Any = slider) -> None:  # noqa: ANN401
                leader.tune({knob.name: knob.stored(float(slider.value))})

            slider.on_update(changed)

        defaults = leader.options
        reset = server.gui.add_button("Reset knobs")

        @reset.on_click
        def _(_: Any) -> None:  # noqa: ANN401
            leader.tune({knob.name: getattr(defaults, knob.name) for knob in KNOBS})
            for knob in KNOBS:
                sliders[knob.name].value = knob.shown(getattr(defaults, knob.name))


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------


def load(path: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return a recording's header and its other records, in order.

    Raises:
        ValueError: If the file does not start with a header.
    """
    records = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records or records[0].get("type") != "header":
        msg = f"{path} is not a headset leader recording"
        raise ValueError(msg)
    return records[0], records[1:]


class FollowerModel:
    """A follower behind the leader's targets: its driver's motion limits, then a first-order lag.

    The limits follow the reBot driver's ``_limit_motion`` while it streams: below them the command is
    the target; a joint that falls behind catches up no faster than its target moves plus what it can
    still brake from, so it does not run past a target that stops.
    """

    def __init__(self, profile: str, start: np.ndarray, arm_joints: list[int]) -> None:
        """Start at rest at *start*, with the profile's speed and acceleration limits on *arm_joints*."""
        limits = FOLLOWER_LIMITS.get(profile)
        self.joints = np.array(arm_joints[: len(limits[0])] if limits else [], dtype=int)
        self.speed = np.array(limits[0][: len(self.joints)]) if limits else np.zeros(0)
        self.accel = np.array(limits[1][: len(self.joints)]) if limits else np.zeros(0)
        self.command = start.astype(np.float64).copy()
        self.velocity = np.zeros(len(self.joints))
        self.previous: np.ndarray | None = None
        self.measured = start.astype(np.float64).copy()
        self.limited = False

    def step(self, targets: np.ndarray, dt: float) -> None:
        """Advance the commanded and measured joints by *dt* towards *targets*."""
        command = targets.astype(np.float64).copy()
        self.limited = False
        if len(self.joints):
            arm = self.joints
            last = self.command[arm]
            previous = self.previous[arm] if self.previous is not None else last
            target_speed = np.minimum(np.abs(targets[arm] - previous) / dt, self.speed)
            error = targets[arm] - last
            half_step = 0.5 * self.accel * dt
            braking = np.sqrt(half_step**2 + 2.0 * self.accel * np.abs(error)) - half_step
            catch_up = np.minimum(target_speed + braking, self.speed)
            desired = np.clip(error / dt, -catch_up, catch_up)
            velocity = self.velocity + np.clip(desired - self.velocity, -self.accel * dt, self.accel * dt)
            step = velocity * dt
            landing = (
                (np.sign(step) == np.sign(error))
                & (np.abs(step) > np.abs(error))
                & (np.abs(velocity) <= self.accel * dt)
            )
            command[arm] = last + np.where(landing, error, step)
            self.velocity = (command[arm] - last) / dt
            self.limited = bool(np.any(np.abs(command[arm] - targets[arm]) > 0.5))  # noqa: PLR2004 - half a degree
        self.previous = targets.astype(np.float64).copy()
        self.command = command
        self.measured += (1.0 - math.exp(-dt / FOLLOWER_LAG_S)) * (self.command - self.measured)


@dataclass
class Trace:
    """What one replay produced, a row per tick."""

    t: list[float] = dataclasses.field(default_factory=list)
    exercise: list[str] = dataclasses.field(default_factory=list)
    held: list[bool] = dataclasses.field(default_factory=list)
    hand: list[np.ndarray] = dataclasses.field(default_factory=list)
    """The holding controller's position (the first arm's), NaN while nothing holds it."""
    hand_rotation: list[np.ndarray] = dataclasses.field(default_factory=list)
    target: list[np.ndarray] = dataclasses.field(default_factory=list)
    """The arm's tool target, where the hand asks the gripper to be."""
    follower_tool: list[np.ndarray] = dataclasses.field(default_factory=list)
    follower_joints: list[np.ndarray] = dataclasses.field(default_factory=list)
    limited: list[bool] = dataclasses.field(default_factory=list)


@contextlib.contextmanager
def _replaying(clock: list[float], controllers: list[dict[str, Controller]]) -> Iterator[None]:
    """Make the leader's tick read the recording's controllers and clock instead of a headset."""
    with (
        mock.patch("physicalai_mujoco_plugin.xr.robot_controllers", lambda _sample, _view: controllers[0]),  # noqa: PT008 - read per call
        mock.patch("physicalai_mujoco_plugin.headset_leader.time.monotonic", lambda: clock[0]),  # noqa: PT008 - read per call
    ):
        yield


class _ReplayXR:
    """Stands in for the XR server: a sample while the recording has controllers."""

    def __init__(self, controllers: list[dict[str, Controller]], clock: list[float]) -> None:
        self._controllers, self._clock = controllers, clock

    def latest(self) -> Any:  # noqa: ANN401
        if not self._controllers[0]:
            return None
        return argparse.Namespace(session=1, t=self._clock[0], frame=None)

    def metrics(self) -> dict[str, Any]:  # noqa: PLR6301
        return {}


def replay(
    header: dict[str, Any],
    records: list[dict[str, Any]],
    options: HeadsetOptions | None = None,
    *,
    follow_recorded_options: bool = False,
) -> Trace:
    """Run a recording's controllers through a fresh leader with *options* and a modelled follower.

    Args:
        header: The recording's header.
        records: Its other records.
        options: Options to replay with; ``None`` takes the recording's.
        follow_recorded_options: Apply the option changes made while recording (the recorded run).

    Returns:
        The trace of the first arm.

    Raises:
        ValueError: If the recording never gives the follower's joints.
    """
    from physicalai_mujoco_plugin.headset_leader import HeadsetLeader  # noqa: PLC0415

    options = options or HeadsetOptions(**header["options"])
    leader = HeadsetLeader(
        header["profile"],
        bimanual=header["bimanual"],
        scene=header.get("scene"),
        options=options,
        xr_port=None,
        dashboard_port=None,
    )
    leader._load()  # noqa: SLF001 - the replay drives the leader's tick without its servers
    seed = next((record["f"] for record in records if record.get("f")), None)
    if seed is None:
        msg = "The recording has no follower joints to start from"
        raise ValueError(msg)
    teleop, sim = leader.teleop, leader.sim
    assert teleop is not None and sim is not None  # noqa: S101, PT018 - loaded above
    arm = teleop.arms[0]
    arm_joints = list(arm.joint_channels)
    follower = FollowerModel(header["profile"], np.asarray(seed, dtype=np.float64), arm_joints)
    clock, controllers = [0.0], [{}]
    leader.xr = _ReplayXR(controllers, clock)  # type: ignore[assignment]
    trace = Trace()
    started = False
    with _replaying(clock, controllers):
        for record in records:
            kind = record.get("type")
            if kind == "options" and follow_recorded_options:
                leader.options = teleop.options = HeadsetOptions(**record["options"])
                continue
            if kind != "tick":
                continue
            clock[0] = record["t"]
            if not started:
                leader._take_follower(follower.measured.copy())  # noqa: SLF001
                started = True
            controllers[0] = {side: _controller(row) for side, row in record["c"].items()}
            leader.follower = follower.measured.copy()
            leader.tick(record["dt"])
            if leader.targets is not None:
                follower.step(np.asarray(leader.targets, dtype=np.float64), record["dt"])
            _trace_tick(trace, record, leader, follower)
    return trace


def _trace_tick(trace: Trace, record: dict[str, Any], leader: HeadsetLeader, follower: FollowerModel) -> None:
    teleop = leader.teleop
    assert teleop is not None  # noqa: S101
    arm = teleop.arms[0]
    side = next((side for side, row in record["c"].items() if side in arm.sides and row[13] > GRIP_ON), None)
    held = arm.name in teleop.held and side is not None
    nan = np.full(3, np.nan)
    trace.t.append(record["t"])
    trace.exercise.append(record.get("e", ""))
    trace.held.append(held)
    row = record["c"][side] if held else None
    trace.hand.append(np.array(row[:3]) if row else nan)
    trace.hand_rotation.append(np.array(row[3:12]).reshape(3, 3) if row else np.full((3, 3), np.nan))
    trace.target.append(arm.target_pos.copy() if held else nan)
    channels = arm.channels
    model = np.array([
        channels.to_model(channels.channels[index], float(follower.measured[index])) for index in arm.joint_channels
    ])
    trace.follower_tool.append(teleop._tool(arm, model)[0].copy())  # noqa: SLF001
    trace.follower_joints.append(np.degrees(model))
    trace.limited.append(follower.limited)


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------

STILL_M_S = 0.02
STOP_FROM_M_S, STOP_TO_M_S = 0.2, 0.03
FLIP_WINDOW_S, FLIP_JOINT_DEG, FLIP_HAND_DEG = 0.5, 60.0, 20.0
WRIST_JOINTS = slice(3, None)
"""The arm's wrist joints (the reBot's and the SO-101's after shoulder pan, lift and elbow)."""


def _speed(points: np.ndarray, t: np.ndarray, window_s: float = 0.1) -> np.ndarray:
    speeds = np.full(len(t), np.nan)
    j = 0
    for i in range(len(t)):
        while t[i] - t[j] > window_s:
            j += 1
        if i > j:
            speeds[i] = float(np.linalg.norm(points[i] - points[j])) / (t[i] - t[j])
    return speeds


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(a.T @ b)) - 1.0) / 2.0))))


def score(trace: Trace, exercise: str | None = None) -> dict[str, float]:  # noqa: C901, PLR0912, PLR0914, PLR0915
    """Score a replay, over one exercise (or all of it): lower is better for every figure.

    Returns:
        ``lag_ms`` (follower behind the hand), ``track_mm`` (RMS distance between them),
        ``jitter_mm`` (follower's wobble while the hand holds still), ``overshoot_mm`` (worst run
        past where the follower settles after a quick stop), ``wrist_ratio`` (wrist joint degrees
        per degree the hand turns), ``flips`` (wrist swings of 60° or more within 0.5 s while the
        hand turns under 20°), ``limited_pct`` (ticks the driver's acceleration limit bites) and
        ``held_s``.
    """
    pick = np.array([exercise is None or e == exercise for e in trace.exercise])
    t = np.array(trace.t)
    held = np.array(trace.held) & pick
    if held.sum() < 10:  # noqa: PLR2004
        return {"held_s": 0.0}
    hand, target = np.array(trace.hand), np.array(trace.target)
    tool, joints = np.array(trace.follower_tool), np.array(trace.follower_joints)
    dt = float(np.median(np.diff(t)))
    scores: dict[str, float] = {"held_s": float(held.sum() * dt)}
    error = np.linalg.norm(tool - target, axis=1)
    scores["track_mm"] = float(np.sqrt(np.nanmean(error[held] ** 2)) * 1000)
    best, lag = math.inf, 0.0
    for shift in range(int(0.5 / dt)):
        a, b = target[: len(t) - shift], tool[shift:]
        mask = held[: len(t) - shift] & held[shift:]
        if mask.sum() < 10:  # noqa: PLR2004
            break
        rms = float(np.sqrt(np.nanmean(np.sum((a[mask] - b[mask]) ** 2, axis=1))))
        if rms < best:
            best, lag = rms, shift * dt
    scores["lag_ms"] = lag * 1000
    hand_speed = _speed(np.where(np.isnan(hand), 0.0, hand), t)
    still = held & (hand_speed < STILL_M_S)
    if still.sum() > 10:  # noqa: PLR2004
        window = max(int(0.5 / dt), 1)
        kernel = np.ones(window) / window
        wobble = [tool[:, axis] - np.convolve(tool[:, axis], kernel, mode="same") for axis in range(3)]
        wobble_norm = np.linalg.norm(np.stack(wobble, axis=1), axis=1)
        scores["jitter_mm"] = float(np.sqrt(np.mean(wobble_norm[still] ** 2)) * 1000)
    overshoots = []
    fast, direction = False, np.zeros(3)
    for i in range(1, len(t)):
        if not held[i]:
            fast = False
            continue
        if hand_speed[i] > STOP_FROM_M_S:
            fast, direction = True, target[i] - target[max(i - int(0.1 / dt), 0)]
        elif fast and hand_speed[i] < STOP_TO_M_S:
            fast = False
            end = min(i + int(1.0 / dt), len(t) - 1)
            norm = float(np.linalg.norm(direction))
            if norm > 0:
                along = (tool[i:end] - tool[end]) @ (direction / norm)
                overshoots.append(max(float(np.max(along)), 0.0) * 1000)
    if overshoots:
        scores["overshoot_mm"] = float(np.max(overshoots))
        scores["stops"] = float(len(overshoots))
    rotations = np.array(trace.hand_rotation)
    hand_turn = sum(_angle(rotations[i - 1], rotations[i]) for i in range(1, len(t)) if held[i] and held[i - 1])
    wrist_travel = float(np.sum(np.abs(np.diff(joints[:, WRIST_JOINTS], axis=0))[held[1:] & held[:-1]]))
    if hand_turn > 1.0:
        scores["wrist_ratio"] = wrist_travel / hand_turn
    flips, window, i = 0, max(int(FLIP_WINDOW_S / dt), 1), 0
    while i + window < len(t):
        if held[i : i + window].all():
            swing = float(np.max(np.abs(joints[i + window, WRIST_JOINTS] - joints[i, WRIST_JOINTS])))
            if swing >= FLIP_JOINT_DEG and _angle(rotations[i], rotations[i + window]) < FLIP_HAND_DEG:
                flips += 1
                i += window
                continue
        i += 1
    scores["flips"] = float(flips)
    scores["limited_pct"] = float(np.mean(np.array(trace.limited)[held]) * 100)
    return scores


COLUMNS = ("held_s", "lag_ms", "track_mm", "jitter_mm", "overshoot_mm", "wrist_ratio", "flips", "limited_pct")


def table(rows: dict[str, dict[str, float]]) -> str:
    """Return the scores of each option set as a Markdown table."""
    lines = ["| options | " + " | ".join(COLUMNS) + " |", "|---" * (len(COLUMNS) + 1) + "|"]
    for name, scores in rows.items():
        cells = [f"{scores[column]:.1f}" if column in scores else "-" for column in COLUMNS]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _sets(args: argparse.Namespace) -> dict[str, dict[str, float]]:
    sets = dict(SWEEP) if args.sweep else {}
    if args.set:
        sets["custom"] = {name: float(value) for name, value in (item.split("=", 1) for item in args.set)}
    return sets or {"recorded": {}}


def main(argv: list[str] | None = None) -> None:
    """Replay a recording with option sets and print their scores, per exercise and overall."""
    parser = argparse.ArgumentParser(prog="python -m physicalai_mujoco_plugin.headset_tuning")
    sub = parser.add_subparsers(dest="command", required=True)
    replay_parser = sub.add_parser("replay", help="Score a recording replayed with other options")
    replay_parser.add_argument("recording")
    replay_parser.add_argument("--sweep", action="store_true", help="Replay the built-in option sets")
    replay_parser.add_argument(
        "--set",
        action="append",
        help="name=value in the dashboard's units (repeatable); names: " + ", ".join(KNOB_BY_NAME),
    )
    replay_parser.add_argument(
        "--exercise", action="append", help="Score only these exercises (default: each, and all)"
    )
    args = parser.parse_args(argv)
    head, records = load(args.recording)
    base = HeadsetOptions(**head["options"])
    traces: dict[str, Trace] = {}
    for name, shown in _sets(args).items():
        if name == "recorded":
            traces[name] = replay(head, records, base, follow_recorded_options=True)
        else:
            traces[name] = replay(head, records, tuned(base, shown))
    labels = args.exercise or sorted({e for trace in traces.values() for e in trace.exercise if e})
    for label in [*labels, None]:
        print(f"\n### {label or 'all'}\n")  # noqa: T201
        print(table({name: score(trace, label) for name, trace in traces.items()}))  # noqa: T201


if __name__ == "__main__":
    main()
