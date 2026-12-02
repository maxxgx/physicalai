# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Arm teleoperation inside the simulation: drag the grippers in the 3D viewer, or move the arms with VR controllers.

Every arm of the robot (one per attached robot and ``RobotProfile.end_effectors`` entry) has a
gripper target: a pose of its tool point. Damped least-squares inverse kinematics turns the targets
into joint targets, which each control tick writes to the arm's channels like an action would,
moving each joint at most ``MOUSE_JOINT_SPEED`` or ``HEADSET_JOINT_SPEED``. While teleoperation
drives the arms, actions from Studio or a policy are ignored. Two inputs move the targets:

* ``mouse``: the viewer shows a handle at each gripper (:meth:`Teleop.set_target`). Letting go of a
  target the arm cannot reach puts it back where the gripper got to.
* the headset: VR controllers over WebXR (:mod:`~physicalai_mujoco_plugin.xr`), whose poses arrive in
  the robot's world frame. Each arm offers grab points (:class:`GrabPoint`): its tool point, and
  the joints along it that the joints before them move. A controller within ``HOVER_RADIUS_M`` of
  one hovers it (the headset shows a ring there); holding the grip button then grabs it, and the
  point moves as the controller does from where it was gripped. A grip far from every point grabs
  the tool point of the controller's own arm (the left controller the left arm), so the operator
  need not reach for the gripper. Letting go leaves the arm holding.

  Holding the tool point moves and turns the gripper; the trigger closes it. Holding a joint moves
  that joint with the joints before it, and the joints after it keep their angles, so the arm
  beyond moves along rigidly. Holding the tool point with one controller and a joint (an elbow)
  with the other places both: the gripper's pose first, the joint as close as the arm allows.

The IK keeps each arm near a reference posture in the null space of the gripper pose, so the elbow of
a seven-joint arm stays where it was rather than drifting along the ways the arm could reach the same
pose. The reference starts at the home pose, and becomes the arm's pose whenever a joint is let go, so
an elbow the operator placed stays placed.
"""

# MuJoCo model/data attributes are supplied by the C extension at runtime.
# pyrefly: ignore-errors [missing-attribute]

from __future__ import annotations

import math
import operator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    import mujoco

    from physicalai_mujoco_plugin.channels import ArmChannels
    from physicalai_mujoco_plugin.compose import RobotBinding
    from physicalai_mujoco_plugin.profiles import EndEffector, RobotProfile

Side = Literal["left", "right"]
_OTHER_SIDE = {"left": "right", "right": "left"}
"""The arm side a controller drives with ``HeadsetOptions.swap_sides``, by the hand that holds it."""

MOUSE_JOINT_SPEED = 3.0
"""Fastest a joint target moves after a viewer handle, rad/s (m/s for slides)."""
_SWIRL_CLIP_RAD = 1e-9
"""A swirl target moved by more than this to stay in range counts as cut short."""
_MACRO_CLIP_RAD = 1e-3
"""A macro target moved by more than this (0.06 degrees) to stay in range is logged; the recording sits on
some joints' ends, where the follower stopped it."""
HEADSET_JOINT_SPEED = 1.5
"""Fastest a joint target moves after a VR controller, rad/s: slower, since a hand moves fast and far."""
LIMIT_MARGIN = math.radians(2.0)
"""How far inside its range teleoperation keeps each joint."""
MIN_TOOL_HEIGHT = 0.005
"""Lowest a gripper target goes: just above the table top, which scenes put at z = 0."""
ORIENTATION_WEIGHT = 0.3
"""Metres of position error that weigh as much as one radian of orientation error."""
IK_ITERATIONS = 12
IK_DAMPING = 0.02
IK_MAX_STEP = 0.1
"""Largest change of one joint in one IK iteration, rad."""
POSTURE_GAIN = 0.1
"""Share of the way back to the reference posture that each IK iteration takes, in the gripper pose's null space."""
GRIP_ON, GRIP_OFF = 0.6, 0.4
"""A controller's grip button grabs above the first value and lets go below the second."""
HOVER_RADIUS_M = 0.05
"""A controller this close to a grab point hovers it."""
GRAB_POINT_SPACING_M = 0.08
"""Least distance between an arm's grab points, and from the points no joint of the arm moves (its base)."""
COST_TOLERANCE = 1e-6
"""Squared task errors closer than this (a millimetre) count as equal, so the second task decides."""
MOVING_RAD = 1e-5
"""A step of every joint smaller than this ends the arm's motion."""
REACHED_POSITION_M = 0.01
REACHED_ANGLE_RAD = math.radians(5.0)
EYE_ABOVE_SHOULDERS = 0.27
"""How far above the arms' shoulders the headset puts the operator's eyes, about as on a person."""
EYE_ABOVE_ARM = 0.15
"""How far above the arm's highest joint at home the eyes stay at least (an arm whose elbow stands up)."""
GRIPPER_CATCH = 0.05
"""How close the trigger comes to the gripper's opening to take the gripper over at once (``gripper_takeover``)."""
GRIPPER_MOVE = 0.03
"""How far, as a share of its travel, the trigger moves from where it was when the grip closed before it takes the
gripper over anyway, easing the gripper to it (``gripper_takeover``)."""
GRIPPER_EASE_S = 0.25
"""Seconds an eased takeover takes over the gripper's full travel; a shorter way takes as much less."""


@dataclass(frozen=True)
class HeadsetOptions:
    """How the headset's controllers drive the arms.

    The defaults are the simulation's, where the operator sees the arms in the headset. A controller
    used as a tracker, with the operator looking at a real arm (``headset_leader``), cannot aim at a
    joint, so it grabs only its own arm's tool point, and the trigger takes the gripper over gently.
    """

    joint_grabs: bool = True
    """Controllers hover and grab the arms' joints; ``False``: a grip takes its own arm's tool point."""
    joint_speed: float = HEADSET_JOINT_SPEED
    """Fastest a joint target moves, rad/s (m/s for slides)."""
    motion_scale: float = 1.0
    """Metres the tool point moves per metre the controller moves."""
    gripper_takeover: bool = False
    """The trigger moves the gripper only while the grip holds the tool point, and only once it takes the
    gripper over: by meeting or passing its opening, or by moving more than ``GRIPPER_MOVE`` since the
    grip closed, when the gripper eases to it. Taking hold never snaps the gripper."""
    facing: float | None = None
    """Heading the operator faces in the robot's world frame, rad (0: along +x); ``None`` faces the workspace."""
    stick_roll_speed: float = 0.0
    """How fast the thumbstick, pushed fully sideways, turns a held tool point about the arm's last joint,
    rad/s; 0 leaves the thumbstick alone. A human wrist turns less than most robot wrists."""
    stop_on_release: bool = False
    """Letting go of a tool point (or losing its controller) stops the arm where its joint targets are,
    rather than finishing the way to the target the hand left behind, and leaves the gripper as it is.
    A real arm stops when the operator lets go; a simulated one may settle."""
    hold_posture: bool = False
    """The IK's reference posture is where the arm's joint targets are when it starts following and
    at each grab, not its home: on an arm with spare joints, a held but still hand leaves the elbow
    where it is instead of drawing it home."""
    joint_accel: float = 0.0
    """Largest change of a joint target's speed, rad/s²; 0: none. The targets brake in time to stop
    at the IK's solution, and letting go brakes too, so a follower that limits its own acceleration
    (the reBot's driver) never runs past them."""
    orientation_weight: float = ORIENTATION_WEIGHT
    """Metres of position error that weigh as much as one radian of orientation error in the IK."""
    rotation_scale: float = 1.0
    """Share of the hand's turn since the grip closed that turns the gripper (0: the gripper keeps its
    orientation; the thumbstick still rolls it)."""
    twist_scale: float = 1.0
    """Share of the hand's twist about the gripper's roll axis that rolls the gripper (0: only the
    thumbstick rolls it). A human wrist twists less, and less steadily, than it bends."""
    ik_damping: float = IK_DAMPING
    """Damping of the damped least-squares IK: higher is calmer near singular poses (a straight wrist)
    and less exact elsewhere."""
    smoothing: float = 0.0
    """Cutoff, Hz, of the One Euro filter on the controllers' poses while still; 0: unfiltered.
    Lower removes more hand tremor and tracking jitter, at some lag on slow moves."""
    smoothing_beta: float = 0.0
    """How much the filter's cutoff rises with the hand's speed, per m/s (rotation counts as
    ``orientation_weight`` metres per radian): fast moves get less lag."""
    swap_sides: bool = False
    """The controller in the operator's left hand drives the robot's right arm and the other the left:
    the hands take the arms on their own side for an operator who faces the robot (``facing`` = pi),
    as with a GELLO in front of the arms. Every per-controller path follows (grabs, hover, trigger,
    thumbstick roll); what the page is told about its controllers stays by the hand that holds them."""
    swirl: bool = True
    """A profile with a preprogrammed swirl (:data:`~physicalai_mujoco_plugin.swirl.SWIRLS`) plays it on
    :meth:`Teleop.toggle_swirl`."""
    macro: bool = True
    """A profile with a recorded macro (:data:`~physicalai_mujoco_plugin.macro.MACROS`) plays it on
    :meth:`Teleop.toggle_swirl` instead of the swirl."""


@dataclass
class _SwirlRun:
    """A swirl being played: the swirling arm's joint targets when it started, and its clock."""

    base: np.ndarray
    t: float = 0.0
    stop_at: float | None = None
    """When a second press asked it to stop early; it fades from then."""
    clipped: bool = False
    """A joint hit its range during this swirl (logged once)."""


@dataclass
class _MacroRun:
    """A macro being played: where the arms' joint targets were when it started, and its clock."""

    start: np.ndarray
    """Model targets of the macro's columns at the press."""
    approach_s: float
    t: float = 0.0
    clipped: bool = False
    """A joint hit its range during this macro (logged once)."""


@dataclass(frozen=True)
class _MacroColumn:
    """Where one column of the macro goes: an arm, the joint's index in its chain, and its channel."""

    arm: TeleopArm
    joint: int
    channel: int


def _vector(values: np.ndarray) -> tuple[float, float, float]:
    return float(values[0]), float(values[1]), float(values[2])


def _quat(matrix: np.ndarray) -> np.ndarray:
    import mujoco  # noqa: PLC0415

    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.asarray(matrix, dtype=np.float64).reshape(9))
    return quat


def _matrix(wxyz: tuple[float, ...] | np.ndarray) -> np.ndarray:
    import mujoco  # noqa: PLC0415

    matrix = np.zeros(9)
    mujoco.mju_quat2Mat(matrix, np.asarray(wxyz, dtype=np.float64))
    return matrix.reshape(3, 3)


@dataclass(frozen=True)
class Controller:
    """A VR controller in the robot's world frame: its grip pose, trigger and grip button (0 to 1)."""

    position: np.ndarray
    rotation: np.ndarray
    """3x3 rotation matrix."""
    trigger: float
    squeeze: float
    stick: float = 0.0
    """The thumbstick's sideways tilt, -1 (left) to 1 (right)."""


@dataclass(frozen=True)
class OperatorView:
    """Where the headset puts the operator: the eye point and the way they face, in the robot's world frame."""

    eye: tuple[float, float, float]
    yaw: float
    """Heading of the operator's ahead about the world's z axis, rad (0: along +x)."""


@dataclass(frozen=True)
class GrabPoint:
    """A point of an arm that a VR controller can grab: its tool point, or one of its joints."""

    arm: str
    joint: int | None
    """Index of the joint in the arm's chain; ``None`` for the tool point."""
    body: int
    offset: tuple[float, float, float]
    """The point in the body's frame."""


@dataclass(frozen=True)
class Gripper:
    """An arm's gripper channel and its targets, in model units, at closed and fully open."""

    channel: int
    """Index of the channel in its ``ArmChannels``."""
    closed: float
    opened: float


@dataclass
class TeleopArm:
    """One teleoperated arm: an end effector of one attached robot, its joint chain and its targets."""

    name: str
    """The end effector's site or body name, with the robot's prefix."""
    sides: frozenset[Side]
    """The controllers that grab its tool point from afar: its own side, or both for a robot with one arm."""
    channels: ArmChannels
    body: int
    """The body that carries the tool point."""
    tool_offset: np.ndarray
    """The tool point in ``body``'s frame."""
    tool_rotation: np.ndarray
    """The tool frame's orientation in ``body``'s frame."""
    joints: tuple[str, ...]
    """The arm's hinge and slide joints from the base to the end effector, each driven by a channel."""
    joint_ids: tuple[int, ...]
    joint_channels: tuple[int, ...]
    qpos_adr: np.ndarray
    dof_adr: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    home: np.ndarray
    gripper: Gripper | None
    points: tuple[GrabPoint, ...] = ()
    """The tool point, then the joints a controller can grab, base first."""
    posture: np.ndarray = field(default_factory=lambda: np.zeros(0))
    """The IK's reference posture: the home pose, or the pose a held joint was let go at."""
    target_pos: np.ndarray = field(default_factory=lambda: np.zeros(3))
    target_rot: np.ndarray = field(default_factory=lambda: np.eye(3))
    joint_targets: dict[int, np.ndarray] = field(default_factory=dict)
    """Targets of the held joints' positions, by index in the chain."""
    tool_held: bool = False
    """A controller holds the tool point."""
    opening: float | None = None
    """Gripper target from 0 (closed) to 1 (open); ``None`` leaves the gripper alone."""
    reached: bool = True
    """The IK meets the targets within ``REACHED_POSITION_M`` and ``REACHED_ANGLE_RAD``."""
    goal: np.ndarray | None = None
    """This tick's joint targets: the IK's step toward the targets, within the joints' speed."""
    dirty: bool = False
    """A target moved since the IK last solved them."""
    moving: bool = False
    """The joints are still on their way: the last solve took a full step."""
    released: bool = False
    """The tool point was just let go."""
    snap: bool = False
    """The tool point was let go: if the arm stops short of the target, the target goes to where it stopped."""
    written: np.ndarray | None = None
    """Joint targets this arm wrote last tick; anything else means something else moved the arm."""
    gripper_caught: bool = False
    """The trigger has taken the gripper over since the tool point was grabbed (``gripper_takeover``)."""
    gripper_side: int = 0
    """Which side of the gripper's opening the trigger was on last tick, until it catches: +1 more open, -1 less."""
    gripper_start: float | None = None
    """The opening the trigger asked for when the grip closed (or since the takeover was reset), until it catches."""
    gripper_easing: bool = False
    """The trigger took the gripper over by moving, away from its opening: the gripper eases to it, then follows."""
    velocity: np.ndarray | None = None
    """Speed of each joint target over the last tick, rad/s, while ``HeadsetOptions.joint_accel`` limits it."""


@dataclass(frozen=True)
class _Grab:
    """A controller holding a grab point: the controller's pose and the point's target when the grip closed."""

    arm: TeleopArm
    point: int
    """Index of the point in ``Teleop.grab_points``."""
    joint: int | None
    position: np.ndarray
    rotation: np.ndarray
    target_pos: np.ndarray
    target_rot: np.ndarray
    roll_axis: np.ndarray | None = None
    """The axis the thumbstick turns a held tool point about, in the tool frame; ``None``: the stick does nothing."""
    twist_axis: np.ndarray | None = None
    """The arm's last joint's axis in the world frame when the grip closed, for ``twist_scale``; ``None``: no hinge."""


def _axis_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    """Return the rotation by *angle* rad about the unit vector *axis* (Rodrigues)."""
    x, y, z = axis / np.linalg.norm(axis)
    cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(angle) * cross + (1.0 - math.cos(angle)) * (cross @ cross)


def _rotation_vector(rotation: np.ndarray) -> np.ndarray:
    """Return *rotation* as its axis times its angle, rad (the inverse of :func:`_axis_rotation`)."""
    angle = math.acos(max(-1.0, min(1.0, (float(np.trace(rotation)) - 1.0) / 2.0)))
    axis = np.array([
        rotation[2, 1] - rotation[1, 2],
        rotation[0, 2] - rotation[2, 0],
        rotation[1, 0] - rotation[0, 1],
    ])
    norm = float(np.linalg.norm(axis))
    if angle < 1e-9:  # noqa: PLR2004
        return np.zeros(3)
    if norm < 1e-9:  # noqa: PLR2004 - a half turn: the axis is the column of R + I with the most length
        columns = rotation + np.eye(3)
        axis = columns[:, int(np.argmax(np.linalg.norm(columns, axis=0)))]
        norm = float(np.linalg.norm(axis))
    return axis / norm * angle


def _rotated(rotation: np.ndarray, scale: float) -> np.ndarray:
    """Return *rotation* with its angle scaled by *scale*, about the same axis."""
    if scale == 1.0:  # noqa: RUF069 - exactly no scaling
        return rotation
    vector = _rotation_vector(rotation)
    angle = float(np.linalg.norm(vector))
    return np.eye(3) if angle == 0.0 else _axis_rotation(vector, angle * scale)  # noqa: RUF069 - exactly no turn


def _without_twist(rotation: np.ndarray, axis: np.ndarray, keep: float) -> np.ndarray:
    """Return *rotation* with only *keep* of its twist about the unit *axis* (swing-twist decomposition)."""
    if keep == 1.0:  # noqa: RUF069 - exactly all of the twist
        return rotation
    quat = _quat(rotation)
    along = float(quat[1:] @ axis)
    twist_angle = 2.0 * math.atan2(along, quat[0])
    twist = _axis_rotation(axis, twist_angle)
    return rotation @ twist.T @ _axis_rotation(axis, keep * twist_angle)


def _smoothing_alpha(cutoff: float, dt: float) -> float:
    return 1.0 / (1.0 + 1.0 / (2.0 * math.pi * cutoff * dt))


@dataclass
class _PoseFilter:
    """A One Euro filter of one controller's pose: smooth while still, little lag while moving fast."""

    position: np.ndarray
    rotation: np.ndarray
    speed: float = 0.0
    """The pose's filtered speed, m/s, a radian counting as ``orientation_weight`` metres."""

    def update(self, position: np.ndarray, rotation: np.ndarray, dt: float, options: HeadsetOptions) -> None:
        if dt <= 0.0:
            return
        turn = _rotation_vector(self.rotation.T @ rotation)
        raw_speed = (
            float(np.linalg.norm(position - self.position)) + options.orientation_weight * float(np.linalg.norm(turn))
        ) / dt
        self.speed += _smoothing_alpha(1.0, dt) * (raw_speed - self.speed)
        alpha = _smoothing_alpha(options.smoothing + options.smoothing_beta * self.speed, dt)
        self.position += alpha * (position - self.position)
        angle = float(np.linalg.norm(turn))
        if angle > 0.0:
            self.rotation @= _axis_rotation(turn, alpha * angle)


def _side(prefix: str, effector: EndEffector) -> Side | None:
    for text in (prefix, effector.site or effector.body or ""):
        if "left" in text.lower():
            return "left"
        if "right" in text.lower():
            return "right"
    return None


def _chain(model: mujoco.MjModel, body: int) -> list[int]:
    """Return the hinge and slide joints from the root to *body*, root first."""
    import mujoco  # noqa: PLC0415

    joints: list[int] = []
    moving = {int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)}
    while body > 0:
        start, count = model.body_jntadr[body], model.body_jntnum[body]
        joints[:0] = [joint for joint in range(start, start + count) if int(model.jnt_type[joint]) in moving]
        body = int(model.body_parentid[body])
    return joints


def _gripper(model: mujoco.MjModel, channels: ArmChannels, effector: EndEffector, prefix: str) -> Gripper | None:
    """Return the end effector's gripper channel (``EndEffector.gripper``) and its closed and open targets.

    The targets are the ends of the channel's joint range, or, for a tendon, of its actuator's
    control range in model units.

    Returns:
        The gripper; ``None`` without one, or when the channel has no range to close and open over.
    """
    if effector.gripper is None:
        return None
    # Two attached robots name their channels after their anchors (``left_gripper``).
    name = next((name for name in (effector.gripper, f"{prefix}{effector.gripper}") if name in channels.names), None)
    if name is None:
        return None
    index = channels.names.index(name)
    member = channels.channels[index].first
    if member.range is not None:
        low, high = member.range
    elif model.actuator_ctrllimited[member.actuator_id] and member.ctrl_per_unit > 0:
        low, high = (float(v) / member.ctrl_per_unit for v in model.actuator_ctrlrange[member.actuator_id])
    else:
        return None
    return Gripper(index, low, high) if effector.gripper_opens_up else Gripper(index, high, low)


def _scaled_step(q: np.ndarray, step: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Return *step* shortened as a whole to stay within the bounds and ``IK_MAX_STEP``.

    Shortening the whole step keeps its direction, which clipping each joint would bend, taking
    the gripper off its pose.
    """
    moving = np.abs(step) > 1e-12  # noqa: PLR2004
    if not moving.any():
        return step
    largest = float(np.max(np.abs(step)))
    room = np.where(step > 0, upper - q, lower - q)
    ratios = np.maximum(room[moving] / step[moving], 0.0)
    return step * min(1.0, IK_MAX_STEP / largest, float(np.min(ratios)))


def _better(cost: tuple[float, float], best: tuple[float, float]) -> bool:
    """Return whether *cost* (first task, second task) beats *best*: on the first, else on the second."""
    if cost[0] < best[0] - COST_TOLERANCE:
        return True
    return cost[0] <= best[0] + COST_TOLERANCE and cost[1] < best[1]


def _damped_inverse(jacobian: np.ndarray, damping: float = IK_DAMPING) -> np.ndarray:
    """Return the damped least-squares inverse of *jacobian*."""
    rows = jacobian.shape[0]
    return jacobian.T @ np.linalg.inv(jacobian @ jacobian.T + damping**2 * np.eye(rows))


def _posture_error(arm: TeleopArm, q: np.ndarray) -> np.ndarray:
    """Return the way from *q* to the arm's reference posture; an unlimited joint goes the shorter way round."""
    error = arm.posture - q
    unlimited = np.isinf(arm.lower)
    error[unlimited] = (error[unlimited] + math.pi) % (2 * math.pi) - math.pi
    return error


def _tool_frame(model: mujoco.MjModel, prefix: str, effector: EndEffector) -> tuple[int, np.ndarray, np.ndarray] | None:
    """Return the body carrying the end effector's tool point, the point and the tool's orientation in it."""
    import mujoco  # noqa: PLC0415

    if effector.site is not None:
        site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}{effector.site}")
        if site < 0:
            return None
        return int(model.site_bodyid[site]), model.site_pos[site].copy(), _matrix(model.site_quat[site])
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}{effector.body}")
    return (body, np.asarray(effector.pos, dtype=np.float64), np.eye(3)) if body >= 0 else None


def build_arms(
    model: mujoco.MjModel,
    bindings: tuple[RobotBinding, ...],
    channels: tuple[ArmChannels, ...],
    profile: RobotProfile,
) -> tuple[TeleopArm, ...]:
    """Return one teleoperated arm per robot and end effector whose joints all have channels.

    An arm's side comes from its robot's prefix or its end effector's name; failing that, the first
    of two arms is the left one, and a robot with one arm answers both controllers.

    Returns:
        The arms, in anchor order and then end-effector order, without grab points yet.
    """
    found = []
    for binding, arm_channels in zip(bindings, channels, strict=True):
        by_joint = {channel.first.joint for channel in arm_channels.channels}
        for effector in profile.end_effectors:
            tool = _tool_frame(model, binding.prefix, effector)
            if tool is None:
                continue  # a custom model without the profile's end effector
            chain = [joint for joint in _chain(model, tool[0]) if model.joint(joint).name in by_joint]
            if chain:
                found.append((binding, arm_channels, effector, tool, chain))
    arms: list[TeleopArm] = []
    for index, (binding, arm_channels, effector, (body, offset, rotation), chain) in enumerate(found):
        side = _side(binding.prefix, effector) or ("left" if index == 0 else "right")
        sides: frozenset[Side] = frozenset(("left", "right")) if len(found) == 1 else frozenset((side,))
        names = tuple(model.joint(joint).name for joint in chain)
        # A joint without limits (a continuous wrist) keeps its winding: no bounds, and the posture's
        # pull on it takes the way round that is shorter (``_posture_error``).
        limited = model.jnt_limited[chain].astype(bool)
        lower = np.where(limited, model.jnt_range[chain, 0] + LIMIT_MARGIN, -np.inf)
        upper = np.where(limited, model.jnt_range[chain, 1] - LIMIT_MARGIN, np.inf)
        home_qpos = binding.layout.home_qpos
        home = np.clip(
            [home_qpos[name][0] if len(home_qpos.get(name, ())) == 1 else 0.0 for name in names], lower, upper
        )
        by_joint = {channel.first.joint: position for position, channel in enumerate(arm_channels.channels)}
        arms.append(
            TeleopArm(
                name=f"{binding.prefix}{effector.site or effector.body}",
                sides=sides,
                channels=arm_channels,
                body=body,
                tool_offset=offset,
                tool_rotation=rotation,
                joints=names,
                joint_ids=tuple(chain),
                joint_channels=tuple(by_joint[name] for name in names),
                qpos_adr=model.jnt_qposadr[chain].copy(),
                dof_adr=model.jnt_dofadr[chain].copy(),
                lower=lower,
                upper=upper,
                home=home,
                gripper=_gripper(model, arm_channels, effector, binding.prefix),
                posture=home.copy(),
            )
        )
    return tuple(arms)


class Teleop:
    """Targets of every arm, and the IK that drives the arms toward them (simulation thread only)."""

    def __init__(
        self,
        model: mujoco.MjModel,
        bindings: tuple[RobotBinding, ...],
        channels: tuple[ArmChannels, ...],
        profile: RobotProfile,
        workspace: tuple[float, float] | None = None,
        options: HeadsetOptions | None = None,
    ) -> None:
        """Find the arms of the attached robots and their grab points; nothing drives them until an input does.

        Args:
            model: The composed model.
            bindings: The attached robots.
            channels: Each robot's channels.
            profile: The robots' profile, with their end effectors.
            workspace: Where on the table the arms work, in world metres (the scene's spawn centre),
                for the way the operator faces; ``None`` takes the way the arms reach at home.
            options: How the headset drives the arms; ``None`` uses the simulation's defaults.
        """
        import mujoco  # noqa: PLC0415

        self.model = model
        self.options = options or HeadsetOptions()
        self.arms = build_arms(model, bindings, channels, profile)
        self.mouse = False
        """The viewer's gripper handles drive the arms."""
        self.headset = False
        """A headset session runs (set by the simulation every tick)."""
        self._data = mujoco.MjData(model)
        for arm in self.arms:
            points = self._grab_points(arm)
            arm.points = points if self.options.joint_grabs else points[:1]
        self.grab_points: tuple[GrabPoint, ...] = tuple(point for arm in self.arms for point in arm.points)
        """Every arm's grab points; the headset's page and :meth:`grab_state` number them in this order."""
        self._grabs: dict[str, _Grab] = {}
        """What each controller holds, by its side."""
        self._rolls: dict[str, float] = {}
        """The thumbstick's turn of each held tool point since its grip closed, rad, by side."""
        self._hover: dict[str, int] = {}
        """The grab point each free controller hovers, by its side."""
        self._filters: dict[str, _PoseFilter] = {}
        """Each controller's smoothed pose, by side, while ``HeadsetOptions.smoothing`` is on."""
        self._held: frozenset[str] = frozenset()
        """Names of the arms a controller holds, for :meth:`status` on other threads."""
        self._synced = False
        self.swirl_motion, self.swirl_arm, self._swirl_index = self._find_swirl(profile)
        self._swirl: _SwirlRun | None = None
        self._after_swirl: set[str] = set()
        """Arm sides whose grip was held as a swirl ended: not heard until the grip opens (no surprise grab)."""
        self.swirls_finished = 0
        """Counts the swirls that ended (played out or stopped), for the page's buzz."""
        self.macro, self._macro_columns, self._macro_frames = self._find_macro(profile)
        self._macro: _MacroRun | None = None
        self.macro_refusals = 0
        """Counts presses that refused to start the macro (an arm too far from its start), for the page's buzz."""
        view = self._operator_view(workspace)
        self.view = view if self.options.facing is None else OperatorView(view.eye, self.options.facing)

    @property
    def drives(self) -> bool:
        """Whether teleoperation drives the arms (and actions are ignored)."""
        return bool(self.arms) and (self.mouse or self.headset)

    @property
    def held(self) -> frozenset[str]:
        """Names of the arms a controller holds."""
        return self._held

    def set_inputs(self, *, mouse: bool | None = None, headset: bool | None = None) -> None:
        """Switch the inputs given; teleoperation that starts takes the targets from where the arms are."""
        was_driving = self.drives
        if mouse is not None:
            self.mouse = mouse
        if headset is not None:
            self.headset = headset
            if not headset:
                for side in list(self._grabs):
                    self._release(side)
                self._hover.clear()
        if self.drives and not was_driving:
            self._synced = False

    def arm(self, name: str) -> TeleopArm | None:
        """Return the arm called *name*, or ``None``."""
        return next((arm for arm in self.arms if arm.name == name), None)

    def set_target(self, name: str, position: tuple[float, ...], wxyz: tuple[float, ...], *, dragging: bool) -> None:
        """Move an arm's gripper target (a viewer drag); letting go of an unreachable target puts it back."""
        arm = self.arm(name)
        if arm is None or not self.mouse:
            return
        self._move_tool(arm, np.asarray(position, dtype=np.float64), _matrix(wxyz))
        arm.released = not dragging
        arm.snap = arm.snap and not dragging  # a new drag keeps its target

    def tick(self, data: mujoco.MjData, dt: float, controllers: Mapping[str, Controller] | None = None) -> None:
        """Move the targets after the controllers and write every arm's joint targets.

        Args:
            data: The simulation's data, its kinematics computed by the last step.
            dt: Control period, seconds.
            controllers: The headset's controllers in the robot's world frame, by side, while its
                session runs.
        """
        if not self.drives:
            return
        self._data.qpos[:] = data.qpos
        if not self._synced:
            self.sync()
            self._synced = True
        for arm in self.arms:
            if arm.written is not None and not np.allclose(self._targets(arm), arm.written, atol=1e-6):
                self._sync_arm(arm)  # a reset, home or scene command moved the arm
        if self.headset:
            self._follow_controllers(data, controllers or {}, dt)
        speed = self.options.joint_speed if self.headset else MOUSE_JOINT_SPEED
        replaying = self._macro_arms() if self._macro is not None else ()
        if replaying:
            self._macro_step(dt)
        for arm in self.arms:
            if any(arm is other for other in replaying):
                continue
            if self._swirl is not None and arm is self.swirl_arm:
                self._swirl_step(arm, dt)
                continue
            current = self._targets(arm)
            if arm.dirty or arm.released or arm.moving:
                self._solve_targets(arm, current, speed * dt)
            if self.headset and self.options.joint_accel > 0.0 and dt > 0.0:
                self._limit_acceleration(arm, current, speed, dt)
            if arm.goal is not None:
                arm.channels.write_model_targets(dict(zip(arm.joints, arm.goal, strict=True)))
            if arm.gripper is not None and arm.opening is not None:
                gripper = arm.gripper
                value = gripper.closed + arm.opening * (gripper.opened - gripper.closed)
                arm.channels.write_model_target(gripper.channel, value)
            arm.written = self._targets(arm)

    def sync(self) -> None:
        """Put every target where its arm's joint targets put the gripper, and the posture back home."""
        for arm in self.arms:
            self._sync_arm(arm)

    def grab_state(self) -> dict[str, dict[str, int]]:
        """Return the grab point each controller hovers and holds, by side, as indices into :attr:`grab_points`.

        Returns:
            ``{"hover": {side: index}, "held": {side: index}}``.
        """
        hand = _OTHER_SIDE if self.options.swap_sides else {}
        return {
            "hover": {hand.get(side, side): point for side, point in self._hover.items()},
            "held": {hand.get(side, side): grab.point for side, grab in self._grabs.items()},
        }

    def status(self) -> dict[str, Any]:
        """Return the inputs and each arm's target, for the viewer panel and ``GET /health``.

        Returns:
            A JSON-friendly snapshot.
        """
        held = self._held
        return {
            "mouse": self.mouse,
            "headset": self.headset,
            "swirling": self._swirl is not None,
            "pouring": self._macro is not None,
            "arms": [
                {
                    "name": arm.name,
                    "sides": sorted(arm.sides),
                    "position": [float(v) for v in arm.target_pos],
                    "wxyz": [float(v) for v in _quat(arm.target_rot)],
                    "reached": arm.reached,
                    "held": arm.name in held,
                    "gripper": arm.gripper is not None,
                }
                for arm in self.arms
            ],
        }

    # ------------------------------------------------------------------
    # Swirl
    # ------------------------------------------------------------------

    @property
    def swirling(self) -> bool:
        """Whether an arm plays its preprogrammed swirl, or the arms replay the macro."""
        return self._swirl is not None or self._macro is not None

    @property
    def button_side(self) -> str | None:
        """The arm whose driving hand's A/X button plays the swirl or the macro; ``None``: no such button."""
        if self.macro is not None:
            return "left"
        return self.swirl_motion.side if self.swirl_motion is not None else None

    def toggle_swirl(self) -> str:
        """Start the profile's swirl on its arm, or stop the one playing early (it fades out).

        The swirling arm lets go of any hand that held it and stays where its joint targets were when
        the swirl started; its hand is ignored until the swirl ends, then grabs again to move it. The
        gripper keeps its target throughout.

        Returns:
            ``started``, ``stopping``, or ``unavailable`` (no swirl for this robot, or nothing drives the arms).
        """
        if self.macro is not None:
            return self.toggle_macro()
        if self.swirl_motion is None or self.swirl_arm is None or not self.drives:
            return "unavailable"
        if self._swirl is not None:
            if self._swirl.stop_at is None:
                self._swirl.stop_at = self._swirl.t
            return "stopping"
        arm = self.swirl_arm
        for side in [side for side, grab in self._grabs.items() if grab.arm is arm]:
            self._release(side)
        self._stop_arm(arm)
        self._swirl = _SwirlRun(base=self._targets(arm).copy())
        return "started"

    def _swirl_step(self, arm: TeleopArm, dt: float) -> None:
        """Write the swirl's joint targets for this tick; at its end, the arm stands where it started."""
        from loguru import logger  # noqa: PLC0415

        run, motion = self._swirl, self.swirl_motion
        assert run is not None  # noqa: S101 - only called while a swirl plays
        assert motion is not None  # noqa: S101
        run.t += dt
        offsets = motion.offsets(run.t, run.stop_at)
        goal = run.base.copy()
        if offsets is not None:
            goal[list(self._swirl_index)] += offsets
        # Keep inside the range teleoperation keeps; a start already outside it is not pulled in.
        low, high = np.minimum(arm.lower, run.base), np.maximum(arm.upper, run.base)
        clipped = np.clip(goal, low, high)
        cut = np.abs(clipped - goal) > _SWIRL_CLIP_RAD
        if not run.clipped and np.any(cut):
            run.clipped = True
            names = [arm.joints[i] for i in np.flatnonzero(cut)]
            logger.warning("Swirl: {} at the end of its range; the swirl is cut short there", ", ".join(names))
        arm.channels.write_model_targets(dict(zip(arm.joints, clipped, strict=True)))
        arm.written = self._targets(arm)
        if offsets is None:
            self._swirl = None
            self._after_swirl |= set(arm.sides)
            self.swirls_finished += 1
            self._sync_arm(arm)
            arm.written = self._targets(arm)

    def _heard(self, controllers: Mapping[str, Controller]) -> Mapping[str, Controller]:
        """Return the controllers without the swirling arm's, nor one whose grip was still held as a swirl ended."""
        for side in list(self._after_swirl):
            if (controller := controllers.get(side)) is None or controller.squeeze < GRIP_OFF:
                self._after_swirl.discard(side)
        quiet = set(self._after_swirl)
        if self._swirl is not None and self.swirl_arm is not None:
            quiet |= set(self.swirl_arm.sides)
        for arm in self._macro_arms() if self._macro is not None else ():
            quiet |= set(arm.sides)
        return {side: c for side, c in controllers.items() if side not in quiet} if quiet else controllers

    def _find_swirl(self, profile: RobotProfile) -> tuple[Any, TeleopArm | None, tuple[int, ...]]:
        """Return the profile's swirl (slowed to the joints' speed), its arm and its joints' indices in the chain."""
        from physicalai_mujoco_plugin.swirl import SWIRLS  # noqa: PLC0415

        motion = SWIRLS.get(profile.name) if self.options.swirl else None
        if motion is None:
            return None, None, ()
        arm = next((arm for arm in self.arms if arm.sides == frozenset((motion.side,))), None)
        if arm is None:
            return None, None, ()
        index = []
        for suffix, _ in motion.joints:
            found = [i for i, name in enumerate(arm.joints) if name.endswith(suffix)]
            if len(found) != 1:
                return None, None, ()
            index.append(found[0])
        return motion.within(0.95 * self.options.joint_speed, self.options.joint_accel), arm, tuple(index)

    # ------------------------------------------------------------------
    # Macro
    # ------------------------------------------------------------------

    def toggle_macro(self) -> str:
        """Start the profile's recorded macro on its arms, or stop the one playing where it is.

        The arms let go of the hands that held them, move to the recording's first frame (min-jerk,
        within the joints' speed and acceleration), replay it and hold its last frame; their hands are
        ignored until then, and a grip held or closed afterwards drives them again. Both grippers close
        fully as it starts (eased) and stay closed.
        A joint further than :data:`~physicalai_mujoco_plugin.macro.MAX_APPROACH_DEG` from the first
        frame refuses the macro.

        Returns:
            ``started``, ``stopped``, ``refused`` or ``unavailable``.
        """
        from loguru import logger  # noqa: PLC0415

        from physicalai_mujoco_plugin.macro import MAX_APPROACH_DEG, approach_duration  # noqa: PLC0415

        if self.macro is None or not self.drives:
            return "unavailable"
        if self._macro is not None:
            self._end_macro()
            return "stopped"
        start = self._macro_targets()
        distance = np.abs(self._macro_frames[0] - start)
        far = np.flatnonzero(distance > math.radians(MAX_APPROACH_DEG))
        if far.size:
            self.macro_refusals += 1
            names = ", ".join(f"{self.macro.joints[i]} {math.degrees(distance[i]):.0f} deg" for i in far)
            logger.warning("Macro {} refused: too far from its start ({})", self.macro.name, names)
            return "refused"
        for arm in self._macro_arms():
            for side in [side for side, grab in self._grabs.items() if grab.arm is arm]:
                self._release(side)
            self._stop_arm(arm)
        approach = approach_duration(float(distance.max()), 0.95 * self.options.joint_speed, self.options.joint_accel)
        self._macro = _MacroRun(start=start, approach_s=approach)
        logger.info(
            "Macro {}: {:.1f} s to its start, then {:.1f} s of playback", self.macro.name, approach, self.macro.duration
        )
        return "started"

    def _macro_arms(self) -> tuple[TeleopArm, ...]:
        arms: list[TeleopArm] = []
        for column in self._macro_columns:
            if not any(column.arm is arm for arm in arms):
                arms.append(column.arm)
        return tuple(arms)

    def _macro_targets(self) -> np.ndarray:
        """Return the macro's columns' current joint targets, model units."""
        return np.array([self._targets(column.arm)[column.joint] for column in self._macro_columns])

    def _macro_goal(self, run: _MacroRun) -> np.ndarray | None:
        """Return the columns' targets at the run's time; ``None`` once the playback is over."""
        from physicalai_mujoco_plugin.macro import eased_clock, min_jerk  # noqa: PLC0415

        assert self.macro is not None  # noqa: S101 - only called while a macro plays
        first = self._macro_frames[0]
        if run.t < run.approach_s:
            return run.start + (first - run.start) * min_jerk(run.t / run.approach_s)
        clock = eased_clock(run.t - run.approach_s, self.macro.duration)
        if clock is None:
            return None
        x = min(max(clock * self.macro.fps, 0.0), len(self._macro_frames) - 1.0)
        i = min(math.floor(x), len(self._macro_frames) - 2)
        w = x - i
        return self._macro_frames[i] * (1.0 - w) + self._macro_frames[i + 1] * w

    def _macro_step(self, dt: float) -> None:
        """Write the macro's joint targets for this tick; at its end the arms hold its last frame."""
        from loguru import logger  # noqa: PLC0415

        run = self._macro
        assert run is not None  # noqa: S101 - only called while a macro plays
        run.t += dt
        goal = self._macro_goal(run)
        done = goal is None
        if goal is None:
            goal = self._macro_frames[-1]
        by_arm: dict[int, dict[str, float]] = {}
        for column, start, value in zip(self._macro_columns, run.start, goal, strict=True):
            arm = column.arm
            low = min(float(arm.lower[column.joint]), float(start))
            high = max(float(arm.upper[column.joint]), float(start))
            clipped = min(max(float(value), low), high)
            if abs(clipped - float(value)) > _MACRO_CLIP_RAD and not run.clipped:
                run.clipped = True
                logger.warning("Macro: {} at the end of its range; held there", arm.joints[column.joint])
            by_arm.setdefault(id(arm), {})[arm.joints[column.joint]] = clipped
        for arm in self._macro_arms():
            arm.channels.write_model_targets(by_arm[id(arm)])
            self._close_gripper(arm, dt)
            arm.written = self._targets(arm)
        if done:
            self._end_macro()

    @staticmethod
    def _close_gripper(arm: TeleopArm, dt: float) -> None:
        """Move the arm's gripper target toward fully closed, its full travel in ``GRIPPER_EASE_S``.

        The vials stay squeezed through the swirl and the pour, whatever the grip was at the hand-over.
        """
        if arm.gripper is None:
            return
        gripper = arm.gripper
        now = float(arm.channels.model_targets()[gripper.channel])
        step = abs(gripper.opened - gripper.closed) * dt / GRIPPER_EASE_S
        value = gripper.closed if abs(gripper.closed - now) <= step else now + (step if gripper.closed > now else -step)
        arm.channels.write_model_target(gripper.channel, value)

    def _end_macro(self) -> None:
        """Stop the macro and hand the arms back: they hold where their joint targets are, grippers closed.

        A grip held as it ends takes its arm's tool point at once, from where the hand is then (no
        jump), so the operator carries on straight from the pour; the trigger takes the gripper over
        by the usual rules.
        """
        self._macro = None
        for arm in self._macro_arms():
            self._sync_arm(arm)
            arm.written = self._targets(arm)
        self.swirls_finished += 1

    def _find_macro(self, profile: RobotProfile) -> tuple[Any, tuple[_MacroColumn, ...], np.ndarray]:
        """Return the profile's macro, where each of its columns goes, and its frames in model units."""
        from loguru import logger  # noqa: PLC0415

        from physicalai_mujoco_plugin.macro import MACROS, load_macro  # noqa: PLC0415

        name = MACROS.get(profile.name) if self.options.macro else None
        if name is None:
            return None, (), np.zeros((0, 0))
        macro = load_macro(name)
        columns: list[_MacroColumn] = []
        for joint in macro.joints:
            found = [
                _MacroColumn(arm, index, channel)
                for arm in self.arms
                for index, channel in enumerate(arm.joint_channels)
                if arm.channels.channels[channel].name == joint
            ]
            if len(found) != 1:
                logger.warning("Macro {}: no single arm joint for channel {}; the button plays the swirl", name, joint)
                return None, (), np.zeros((0, 0))
            columns.append(found[0])
        frames = np.array([
            [
                column.arm.channels.to_model(column.arm.channels.channels[column.channel], float(value))
                for column, value in zip(columns, row, strict=True)
            ]
            for row in macro.frames
        ])
        return macro, tuple(columns), frames

    # ------------------------------------------------------------------
    # Controllers
    # ------------------------------------------------------------------

    def _follow_controllers(self, data: mujoco.MjData, controllers: Mapping[str, Controller], dt: float) -> None:  # noqa: PLR0912
        """Hover, grab, move and let go of grab points after the controllers; the triggers close the grippers.

        With ``stick_roll_speed``, the thumbstick of a controller holding a tool point turns it about
        the arm's last joint, on top of the controller's own turn.
        """
        controllers = self._smoothed(self._by_arm_side(controllers), dt)
        controllers = self._heard(controllers)
        for side in list(self._grabs):
            controller = controllers.get(side)
            if controller is None or controller.squeeze < GRIP_OFF:
                self._release(side)
        self._hover = {}
        openings: dict[str, float] = {}
        takeover = self.options.gripper_takeover
        for side, controller in sorted(controllers.items()):
            grab = self._grabs.get(side)
            if grab is None:
                hovered = self._nearest_point(data, controller.position) if self.options.joint_grabs else None
                if hovered is not None:
                    self._hover[side] = hovered
                if controller.squeeze > GRIP_ON:
                    grab = self._grab(data, side, controller, hovered)
            if grab is None:
                arm = self._free_arm(side)
                if arm is not None and not arm.tool_held and not takeover:
                    # An arm both controllers drive and neither holds closes as far as either trigger asks.
                    openings[arm.name] = min(openings.get(arm.name, 1.0), 1.0 - controller.trigger)
                continue
            position = grab.target_pos + self.options.motion_scale * (controller.position - grab.position)
            if grab.joint is None:
                turn = _rotated(controller.rotation @ grab.rotation.T, self.options.rotation_scale)
                if grab.twist_axis is not None:
                    turn = _without_twist(turn, grab.twist_axis, self.options.twist_scale)
                rotation = turn @ grab.target_rot
                self._move_tool(grab.arm, position, rotation @ self._stick_roll(side, grab, controller.stick, dt))
                openings.update(self._held_opening(grab.arm, 1.0 - controller.trigger, dt))
            else:
                grab.arm.joint_targets[grab.joint] = position
                grab.arm.dirty = True
        for arm in self.arms:
            if arm.name in openings:
                arm.opening = openings[arm.name]

    def _by_arm_side(self, controllers: Mapping[str, Controller]) -> Mapping[str, Controller]:
        """Return the controllers keyed by the arm side they drive: their own, or the other with ``swap_sides``."""
        if not self.options.swap_sides:
            return controllers
        return {_OTHER_SIDE.get(side, side): controller for side, controller in controllers.items()}

    def _smoothed(self, controllers: Mapping[str, Controller], dt: float) -> Mapping[str, Controller]:
        """Return the controllers with their poses through the One Euro filter (``smoothing``); as given without it."""
        if not self.options.smoothing:
            self._filters.clear()
            return controllers
        smoothed = {}
        for side, controller in controllers.items():
            state = self._filters.get(side)
            if state is None:
                state = self._filters[side] = _PoseFilter(controller.position.copy(), controller.rotation.copy())
            else:
                state.update(controller.position, controller.rotation, dt, self.options)
            smoothed[side] = Controller(
                state.position.copy(),
                state.rotation.copy(),
                controller.trigger,
                controller.squeeze,
                controller.stick,
            )
        for side in set(self._filters) - set(controllers):
            del self._filters[side]  # a controller lost: start afresh where it comes back
        return smoothed

    def _stick_roll(self, side: str, grab: _Grab, stick: float, dt: float) -> np.ndarray:
        """Return the turn, in the tool frame, the thumbstick on *side* has added since the grip closed.

        The turn grows only while the arm meets its targets, so pushing on at a joint limit stores nothing.
        """
        roll = self._rolls.get(side, 0.0)
        if grab.roll_axis is None:
            return np.eye(3)
        if stick and grab.arm.reached:
            # Right turns the tool clockwise, seen from behind it, like a screwdriver.
            roll -= stick * self.options.stick_roll_speed * dt
            self._rolls[side] = roll
        return _axis_rotation(grab.roll_axis, roll)

    def _roll_axis(self, arm: TeleopArm, data: mujoco.MjData) -> np.ndarray | None:
        """Return the arm's last joint's axis in the tool frame, pointing out to the tool point; ``None`` if no hinge.

        The joint carries the tool rigidly, so the axis stays put in the tool frame whatever the pose.
        """
        import mujoco  # noqa: PLC0415

        if not arm.joint_ids:
            return None
        joint = arm.joint_ids[-1]
        if int(self.model.jnt_type[joint]) != mujoco.mjtJoint.mjJNT_HINGE:
            return None
        axis = np.array(data.xaxis[joint], dtype=np.float64)
        tool_pos, tool_rot = self._tool_now(arm, data)
        if float(axis @ (tool_pos - data.xanchor[joint])) < 0.0:
            axis = -axis
        return tool_rot.T @ axis

    def _held_opening(self, arm: TeleopArm, wanted: float, dt: float) -> dict[str, float]:
        """Return the opening the trigger of the controller holding *arm*'s tool point sets, by arm name.

        With ``gripper_takeover``, none until the trigger has caught up with the gripper.
        """
        if not self.options.gripper_takeover:
            return {arm.name: wanted}
        opening = self._take_gripper(arm, wanted, dt)
        return {} if opening is None else {arm.name: opening}

    @staticmethod
    def _take_gripper(arm: TeleopArm, wanted: float, dt: float) -> float | None:
        """Return the gripper opening the trigger sets once it has taken the gripper over, else ``None``.

        The trigger takes the gripper at once when it comes within ``GRIPPER_CATCH`` of its opening or
        passes it from either side between two ticks. It also takes it as soon as it moves more than
        ``GRIPPER_MOVE`` from where it was when the grip closed: the gripper then eases from its opening
        to the trigger (its full travel in ``GRIPPER_EASE_S``) and follows it from there, so it never
        snaps. A trigger left where it was leaves the gripper alone, so a squeezing gripper keeps its
        squeeze when the hand takes the arm over.
        """
        if arm.gripper is None:
            return None
        gripper = arm.gripper
        span = gripper.opened - gripper.closed
        target = float(arm.channels.model_targets()[gripper.channel])
        now = min(max((target - gripper.closed) / span, 0.0), 1.0) if span else 0.0
        if not arm.gripper_caught:
            if arm.gripper_start is None:
                arm.gripper_start = wanted
            side = 1 if wanted > now else -1
            crossed = arm.gripper_side not in {0, side}
            if crossed or abs(wanted - now) <= GRIPPER_CATCH:
                arm.gripper_caught = True
            elif abs(wanted - arm.gripper_start) > GRIPPER_MOVE:
                arm.gripper_caught = arm.gripper_easing = True
            arm.gripper_side = side
            if not arm.gripper_caught:
                return None
        if not arm.gripper_easing:
            return wanted
        step = dt / GRIPPER_EASE_S
        if abs(wanted - now) <= step:
            arm.gripper_easing = False
            return wanted
        return now + (step if wanted > now else -step)

    def _nearest_point(self, data: mujoco.MjData, position: np.ndarray) -> int | None:
        """Return the free grab point nearest *position* within ``HOVER_RADIUS_M``, or ``None``."""
        held = {grab.point for grab in self._grabs.values()}
        best, best_distance = None, HOVER_RADIUS_M
        for index, point in enumerate(self.grab_points):
            if index in held:
                continue
            distance = float(np.linalg.norm(self._point_position(data, point) - position))
            if distance <= best_distance:
                best, best_distance = index, distance
        return best

    def _grab(self, data: mujoco.MjData, side: str, controller: Controller, hovered: int | None) -> _Grab | None:
        """Grab the hovered point, else the tool point of the controller's own arm while it is free.

        Returns:
            The grab, or ``None`` when there is nothing to grab.
        """
        if hovered is not None:
            point = self.grab_points[hovered]
            arm = self.arm(point.arm)
        else:
            arm = self._free_arm(side)
            if arm is None or arm.tool_held:
                return None
            hovered = self.grab_points.index(arm.points[0])
            point = arm.points[0]
        assert arm is not None  # noqa: S101 - every grab point names one of the arms
        roll_axis = twist_axis = None
        if point.joint is None:
            target_pos, target_rot = arm.target_pos.copy(), arm.target_rot.copy()
            if self.options.hold_posture:
                arm.posture = self._targets(arm).copy()
            arm.tool_held = True
            arm.snap = False
            arm.gripper_caught = arm.gripper_easing = False
            arm.gripper_side = 0
            arm.gripper_start = None
            roll_axis = self._roll_axis(arm, data)
            twist_axis = None if roll_axis is None else target_rot @ roll_axis
            roll_axis = roll_axis if self.options.stick_roll_speed else None
        else:
            target_pos, target_rot = self._point_position(data, point), np.eye(3)
            arm.joint_targets[point.joint] = target_pos
        grab = _Grab(
            arm,
            hovered,
            point.joint,
            controller.position,
            controller.rotation,
            target_pos,
            target_rot,
            roll_axis,
            twist_axis,
        )
        self._rolls.pop(side, None)
        self._grabs[side] = grab
        self._hover.pop(side, None)
        self._held = frozenset(grab.arm.name for grab in self._grabs.values())
        return grab

    def _free_arm(self, side: str) -> TeleopArm | None:
        """Return the arm whose tool point the controller on *side* grabs from afar."""
        return next((arm for arm in self.arms if side in arm.sides), None)

    def _release(self, side: str) -> None:
        self._rolls.pop(side, None)
        grab = self._grabs.pop(side, None)
        if grab is None:
            return
        arm = grab.arm
        if grab.joint is None and self.options.stop_on_release:
            arm.tool_held = False
            self._stop_arm(arm)
        elif grab.joint is None:
            arm.tool_held = False
            arm.released = True
        else:
            arm.joint_targets.pop(grab.joint, None)
            # The joint stays where it is now, which the joint targets lag behind the IK's goal to.
            arm.posture = self._targets(arm)
            if arm.tool_held or arm.joint_targets:
                arm.dirty = True  # solve again toward the new posture, from where the arm is
            else:
                arm.target_pos, arm.target_rot = self._tool(arm, arm.posture)
                arm.goal = None  # nothing holds the arm: it stops here
        self._held = frozenset(grab.arm.name for grab in self._grabs.values())

    def _stop_arm(self, arm: TeleopArm) -> None:
        """Stop the arm where its joint targets are now: the target goes there and nothing is left to solve."""
        arm.target_pos, arm.target_rot = self._tool(arm, self._targets(arm))
        arm.goal = None
        arm.opening = None  # the gripper keeps its target
        arm.gripper_caught = arm.gripper_easing = False
        arm.gripper_side = 0
        arm.gripper_start = None
        arm.dirty = arm.released = arm.moving = arm.snap = False
        arm.reached = True

    def reset(self, arms: Iterable[TeleopArm] | None = None) -> None:
        """Let go of *arms* (all by default) and take their targets from where their joint targets are.

        For when something other than the controllers set the joint targets, such as the follower's
        measured pose: nothing held, no gripper takeover and no thumbstick turn survive it.
        """
        chosen = list(self.arms if arms is None else arms)
        for side in [side for side, grab in self._grabs.items() if any(grab.arm is arm for arm in chosen)]:
            self._rolls.pop(side, None)  # _sync_arm drops the grab itself
        for arm in chosen:
            self._sync_arm(arm)
            arm.gripper_caught = arm.gripper_easing = False
            arm.gripper_side = 0
            arm.gripper_start = None
        self._hover.clear()

    # ------------------------------------------------------------------
    # Targets and IK
    # ------------------------------------------------------------------

    @staticmethod
    def _move_tool(arm: TeleopArm, position: np.ndarray, rotation: np.ndarray) -> None:
        arm.target_pos = np.array([position[0], position[1], max(position[2], MIN_TOOL_HEIGHT)])
        arm.target_rot = rotation
        arm.dirty = True

    def _solve_targets(self, arm: TeleopArm, current: np.ndarray, limit: float) -> None:
        """Take this tick's step toward the arm's targets: the IK within *limit* of each joint's target.

        Solving within the step, rather than clipping a step toward a far solution, keeps the task
        order on the way too: a joint pulled away never takes the held gripper off its pose.
        With joints held and the tool point free, the gripper goes where the joints take it. A
        released tool target stays while the arm still makes its way toward it; only if the arm
        stops short does the target go to where the gripper got to.
        """
        tool = arm.tool_held or not arm.joint_targets
        arm.snap = (arm.snap or arm.released) and tool
        arm.goal, met = self._solve(arm, current, tool=tool, limit=limit)
        arm.moving = float(np.max(np.abs(arm.goal - current))) > MOVING_RAD
        arm.reached = met or arm.moving  # out of reach only once the arm stops short
        if not tool or (arm.snap and not arm.moving and not met):
            arm.target_pos, arm.target_rot = self._tool(arm, arm.goal)
            arm.reached = arm.reached or tool  # the gripper is at its snapped target
        if not arm.moving:
            arm.snap = False
        arm.dirty = arm.released = False

    def _limit_acceleration(self, arm: TeleopArm, current: np.ndarray, speed: float, dt: float) -> None:
        """Hold the change of each joint target's speed within ``joint_accel``, braking in time to stop.

        While the arm makes its way, the targets head for the IK's full solution and slow down so they
        stop on it; once let go, they brake to a halt (a few degrees on) and the target goes where they stop.
        """
        accel = self.options.joint_accel
        velocity = arm.velocity if arm.velocity is not None else np.zeros(len(current))
        braking = arm.goal is None
        if not braking and arm.moving:
            final, _ = self._solve(arm, current, tool=arm.tool_held or not arm.joint_targets)
        elif not braking:
            final = arm.goal
        elif np.any(velocity):
            final = current + velocity * np.abs(velocity) / (2.0 * accel)
        else:
            arm.velocity = None
            return
        error = final - current

        def stopping(distance: np.ndarray) -> np.ndarray:
            # Fastest speed from which this tick's step and braking at ``accel`` still stop within *distance*.
            return np.sqrt((accel * dt) ** 2 + 2.0 * accel * np.maximum(distance, 0.0)) - accel * dt

        desired = np.sign(error) * np.minimum(speed, stopping(np.abs(error)))
        # Slow down in time for the joints' range too, whatever the solution does next tick.
        desired = np.clip(desired, -stopping(current - arm.lower), stopping(arm.upper - current))
        new = np.clip(desired, velocity - accel * dt, velocity + accel * dt)
        # Land on the solution once the last step there stays within the acceleration.
        landing = (np.abs(new * dt) >= np.abs(error)) & (np.abs(error / dt - velocity) <= accel * dt)
        # A joint outside the range teleoperation keeps (a home at a limit) eases back in, not in one jump.
        goal = np.clip(
            current + np.where(landing, error, new * dt),
            np.minimum(arm.lower, current),
            np.maximum(arm.upper, current),
        )
        arm.velocity = (goal - current) / dt
        arm.goal = goal
        if braking:
            arm.target_pos, arm.target_rot = self._tool(arm, goal)  # the arm stops here, not where it was let go
        elif float(np.max(np.abs(goal - final))) > MOVING_RAD:
            arm.moving = True  # still on its way: solve again next tick

    def _sync_arm(self, arm: TeleopArm) -> None:
        arm.target_pos, arm.target_rot = self._tool(arm, self._targets(arm))
        arm.posture = self._targets(arm).copy() if self.options.hold_posture else arm.home.copy()
        arm.joint_targets.clear()
        arm.tool_held = False
        arm.opening = None
        arm.goal = None
        arm.velocity = None
        arm.reached = True
        arm.dirty = arm.released = arm.moving = arm.snap = False
        arm.written = None
        for side in [side for side, grab in self._grabs.items() if grab.arm is arm]:
            del self._grabs[side]
        self._held = frozenset(grab.arm.name for grab in self._grabs.values())

    @staticmethod
    def _targets(arm: TeleopArm) -> np.ndarray:
        targets = arm.channels.model_targets()
        return np.array([targets[index] for index in arm.joint_channels])

    def _forward(self, arm: TeleopArm, q: np.ndarray) -> None:
        import mujoco  # noqa: PLC0415

        self._data.qpos[arm.qpos_adr] = q
        mujoco.mj_kinematics(self.model, self._data)
        mujoco.mj_comPos(self.model, self._data)

    def _tool(self, arm: TeleopArm, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the tool point and the tool frame's orientation at joint positions *q*."""
        self._forward(arm, q)
        return self._tool_now(arm, self._data)

    @staticmethod
    def _tool_now(arm: TeleopArm, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        rotation = data.xmat[arm.body].reshape(3, 3)
        return data.xpos[arm.body] + rotation @ arm.tool_offset, rotation @ arm.tool_rotation

    @staticmethod
    def _point_position(data: mujoco.MjData, point: GrabPoint) -> np.ndarray:
        return data.xpos[point.body] + data.xmat[point.body].reshape(3, 3) @ np.asarray(point.offset)

    def _solve(
        self, arm: TeleopArm, q0: np.ndarray, *, tool: bool, limit: float | None = None
    ) -> tuple[np.ndarray, bool]:
        """Damped least squares from *q0* toward the arm's targets.

        The tool point's pose comes first. Held joints come second, in its null space, so a joint
        held where the arm cannot follow never pulls the gripper off its pose; without a held
        joint, the reference posture pulls there instead.

        Args:
            arm: The arm.
            q0: The joint positions to start from.
            tool: Whether the tool point's pose is a target. Without it, only the joints before the
                held joints move.
            limit: How far each joint may move from *q0* (back inside its range at most this far);
                ``None``: as far as its range.

        Returns:
            The joint positions, and whether they meet the first targets (the tool point's pose, or
            the held joints without it): the last iterate when it does, else the best one.
        """
        free = np.ones(len(q0), dtype=bool)
        if not tool:
            free = np.arange(len(q0)) < max(arm.joint_targets)  # the joints before the farthest held joint
        lower, upper = arm.lower, arm.upper
        if limit is not None:
            lower = np.minimum(np.maximum(lower, q0 - limit), q0 + limit)
            upper = np.maximum(np.minimum(upper, q0 + limit), q0 - limit)
        q = np.clip(q0, lower, upper)
        best, best_cost, best_reached = q.copy(), (math.inf, math.inf), False
        reached = False
        for iteration in range(IK_ITERATIONS + 1):
            self._forward(arm, q)
            (first, first_jacobian, reached), second = self._tasks(arm, tool=tool)
            cost = (float(first @ first), float(second[0] @ second[0]) if second is not None else 0.0)
            if _better(cost, best_cost):
                best, best_cost, best_reached = q.copy(), cost, reached
            if iteration == IK_ITERATIONS:
                break
            # Joints held at a bound drop out of both tasks, so the others make up for them.
            active = free.copy()
            for _ in range(len(q)):
                step = self._step(
                    arm, q, (first, first_jacobian), second, active, posture=tool, damping=self.options.ik_damping
                )
                pushing = active & (((q <= lower + 1e-9) & (step < 0)) | ((q >= upper - 1e-9) & (step > 0)))
                if not pushing.any():
                    break
                active &= ~pushing
            if float(np.max(np.abs(step))) < 1e-5:  # noqa: PLR2004
                break
            q = np.clip(q + _scaled_step(q, step, lower, upper), lower, upper)
        return (q, True) if reached else (best, best_reached)

    @staticmethod
    def _step(
        arm: TeleopArm,
        q: np.ndarray,
        first: tuple[np.ndarray, np.ndarray],
        second: tuple[np.ndarray, np.ndarray] | None,
        active: np.ndarray,
        *,
        posture: bool,
        damping: float = IK_DAMPING,
    ) -> np.ndarray:
        """Return one step over the *active* joints: toward the first task, then the second in its null space.

        Without a second task (and with *posture*), the reference posture pulls in the null space.
        """
        rows, jacobian = first[0], first[1] * active
        inverse = _damped_inverse(jacobian, damping)
        step = inverse @ rows
        null = (np.eye(len(q)) - inverse @ jacobian) * active
        if second is not None:
            rows, jacobian = second[0], second[1] * active
            step += null @ _damped_inverse(jacobian @ null, damping) @ (rows - jacobian @ step)
        elif posture:
            step += null @ (POSTURE_GAIN * _posture_error(arm, q) * active)
        return step

    def _tasks(
        self, arm: TeleopArm, *, tool: bool
    ) -> tuple[tuple[np.ndarray, np.ndarray, bool], tuple[np.ndarray, np.ndarray] | None]:
        """Return the first task (errors, Jacobian over the arm's joints, whether met) and the second, if any.

        The first is the tool point's pose and the second the held joints' positions; without the
        tool point, the held joints are the first.

        Returns:
            ``((errors, jacobian, met), (errors, jacobian) or None)``.
        """
        joints = self._joint_task(arm)
        if not tool:
            assert joints is not None  # noqa: S101 - without the tool point, a joint is held
            return joints, None
        return self._tool_task(arm), joints[:2] if joints is not None else None

    def _joint_task(self, arm: TeleopArm) -> tuple[np.ndarray, np.ndarray, bool] | None:
        """Return the held joints' position errors, their Jacobian and whether they are met; ``None`` without any."""
        import mujoco  # noqa: PLC0415

        if not arm.joint_targets:
            return None
        jacp = np.zeros((3, self.model.nv))
        rows, jacobians, met = [], [], True
        for index, target in arm.joint_targets.items():
            joint = arm.joint_ids[index]
            anchor = self._data.xanchor[joint].copy()
            rows.append(target - anchor)
            mujoco.mj_jac(self.model, self._data, jacp, None, anchor, int(self.model.jnt_bodyid[joint]))
            jacobians.append(jacp[:, arm.dof_adr].copy())
            met = met and bool(np.linalg.norm(rows[-1]) <= REACHED_POSITION_M)
        return np.concatenate(rows), np.vstack(jacobians), met

    def _tool_task(self, arm: TeleopArm) -> tuple[np.ndarray, np.ndarray, bool]:
        """Return the tool point's weighted pose error, its Jacobian and whether it is met."""
        import mujoco  # noqa: PLC0415

        jacp, jacr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        point, current = self._tool_now(arm, self._data)
        local = np.zeros(3)
        mujoco.mju_subQuat(local, _quat(arm.target_rot), _quat(current))
        position_error, angle_error = arm.target_pos - point, current @ local
        mujoco.mj_jac(self.model, self._data, jacp, jacr, point, arm.body)
        weight = self.options.orientation_weight
        errors = np.concatenate([position_error, weight * angle_error])
        jacobian = np.vstack([jacp[:, arm.dof_adr], weight * jacr[:, arm.dof_adr]])
        met = bool(np.linalg.norm(position_error) <= REACHED_POSITION_M)
        return errors, jacobian, met and float(np.linalg.norm(angle_error)) <= REACHED_ANGLE_RAD

    # ------------------------------------------------------------------
    # Grab points and the headset's viewpoint
    # ------------------------------------------------------------------

    def _grab_points(self, arm: TeleopArm) -> tuple[GrabPoint, ...]:
        """Return the arm's tool point and the joints worth grabbing, measured at home.

        A joint is worth grabbing when the joints before it move it, and it stands at least
        ``GRAB_POINT_SPACING_M`` from the joints no joint moves, from the joints already taken and
        from the tool point: of joints closer together (a wrist's), the one nearest the base.

        Returns:
            The grab points, the tool point first.
        """
        import mujoco  # noqa: PLC0415

        self._forward(arm, arm.home)
        data = self._data
        tool = GrabPoint(arm.name, None, arm.body, _vector(arm.tool_offset))
        tool_position = self._point_position(data, tool)
        taken: list[np.ndarray] = []
        points = [tool]
        jacp = np.zeros((3, self.model.nv))
        for index, joint in enumerate(arm.joint_ids):
            anchor = data.xanchor[joint].copy()
            body = int(self.model.jnt_bodyid[joint])
            mujoco.mj_jac(self.model, data, jacp, None, anchor, body)
            if index == 0 or np.linalg.norm(jacp[:, arm.dof_adr[:index]]) < 1e-3:  # noqa: PLR2004 - fixed
                taken.append(anchor)
                continue
            nearest = min(float(np.linalg.norm(anchor - other)) for other in [*taken, tool_position])
            if nearest < GRAB_POINT_SPACING_M:
                continue
            taken.append(anchor)
            rotation = data.xmat[body].reshape(3, 3)
            offset = rotation.T @ (anchor - data.xpos[body])
            points.append(GrabPoint(arm.name, index, body, _vector(offset)))
        return tuple(points)

    def _operator_view(self, workspace: tuple[float, float] | None) -> OperatorView:
        """Return where the operator stands: above the arms' shoulders at home, facing their workspace.

        A shoulder is the higher of an arm's first two joints. Ahead is the level direction from the
        shoulders to *workspace*, else to the tool points at home (an arm folded at home can point
        them backwards); +x when that is under 5 cm (arms that face each other). The
        eyes stand ``EYE_ABOVE_SHOULDERS`` above the shoulders, and ``EYE_ABOVE_ARM`` above every
        joint of the arms at home.

        Returns:
            The view; for a robot without arms, 1 m behind and 1.2 m above the world origin, along +x.
        """
        if not self.arms:
            return OperatorView((-1.0, 0.0, 1.2), 0.0)
        shoulders, tools, tops = [], [], []
        for arm in self.arms:
            self._forward(arm, arm.home)
            anchors = [self._data.xanchor[joint].copy() for joint in arm.joint_ids]
            shoulders.append(max(anchors[:2], key=operator.itemgetter(2)))
            tops.append(max(float(anchor[2]) for anchor in anchors))
            tools.append(self._tool_now(arm, self._data)[0])
        shoulder = np.mean(shoulders, axis=0)
        reach = (np.asarray(workspace) if workspace is not None else np.mean(tools, axis=0)[:2]) - shoulder[:2]
        yaw = math.atan2(reach[1], reach[0]) if np.linalg.norm(reach) >= 0.05 else 0.0  # noqa: PLR2004
        height = max(max(float(point[2]) for point in shoulders) + EYE_ABOVE_SHOULDERS, max(tops) + EYE_ABOVE_ARM)
        return OperatorView((float(shoulder[0]), float(shoulder[1]), height), yaw)


__all__ = [
    "HEADSET_JOINT_SPEED",
    "HOVER_RADIUS_M",
    "MOUSE_JOINT_SPEED",
    "Controller",
    "GrabPoint",
    "Gripper",
    "HeadsetOptions",
    "OperatorView",
    "Teleop",
    "TeleopArm",
    "build_arms",
]
