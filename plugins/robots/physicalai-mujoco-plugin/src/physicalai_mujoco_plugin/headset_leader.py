# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""A leader arm for real robots driven by VR controllers: the headset tracks the hands, nothing is simulated.

The operator looks at the real arm, not into the headset: it can hang around the neck, its cameras
still tracking the controllers in front of the chest. Holding a controller's grip button is the
clutch: while it is held, the arm's tool point follows the controller's motion from where it was
gripped (the left controller drives the left arm of a two-arm robot), and the trigger closes the
gripper once it has caught up with it. Letting go leaves the arm holding.

The headset's page and WebSocket are :mod:`~physicalai_mujoco_plugin.xr`'s, without the 3D scene.
The arm's kinematics come from its MuJoCo twin profile, whose channels carry the real driver's joint
frame, and the targets come from the twin's inverse kinematics (:mod:`~physicalai_mujoco_plugin.teleop`)
on a model that is never stepped: the joint targets are the leader's pose.

Physical AI Studio reads the pose through ``MuJoCoHeadsetLeader``
(:mod:`~physicalai_mujoco_plugin.virtual_leader`) on this machine: every read posts the follower's
measured joints and returns the targets. The first read, and the first after a pause of more than
``READ_GAP_S`` (Studio reads only while it teleoperates), sets the targets to where the follower is,
so starting teleoperation moves nothing. While no controller holds an arm for ``RESYNC_AFTER_S``
and the follower stands more than ``RESYNC_DEG`` from the targets on any joint (a policy or a
person moved it), the targets jump to the follower, so teleoperation always resumes from where the
arm is.

A dashboard (``headset_dashboard``) shows the targets as a ghost arm over the measured arm, the
controllers, and latency figures.
"""

# MuJoCo model/data attributes are supplied by the C extension at runtime.
# pyrefly: ignore-errors [missing-attribute]

from __future__ import annotations

import contextlib
import json
import math
import socket
import threading
import time
import uuid
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING, Any

import numpy as np
from loguru import logger

from physicalai_mujoco_plugin.latency import LatencyLog
from physicalai_mujoco_plugin.teleop import HeadsetOptions
from physicalai_mujoco_plugin.virtual_leader import DEFAULT_HEADSET_LEADER_NAME, HEADSET_OWNER_HEADER

if TYPE_CHECKING:
    from physicalai_mujoco_plugin.adb_link import AdbLink
    from physicalai_mujoco_plugin.channels import ArmChannels
    from physicalai_mujoco_plugin.headset_tuning import Recorder
    from physicalai_mujoco_plugin.sim import Sim
    from physicalai_mujoco_plugin.teleop import Controller, Teleop
    from physicalai_mujoco_plugin.xr import XRServer

DEFAULT_LEADER_NAME = DEFAULT_HEADSET_LEADER_NAME
"""The name ``GET /`` answers with by default."""
DEFAULT_LEADER_PORT = 8097
"""Loopback HTTP port Studio's headset leader reads the pose from."""
DEFAULT_DASHBOARD_PORT = 8098
DEFAULT_XR_PORT = 8443
LEADER_RATE_HZ = 100.0
"""How often the leader follows the controllers and solves the arm's targets."""
DEFAULT_JOINT_SPEED_DEG_S = 150.0
"""Fastest a joint target moves by default: the reBot B601 RS driver's limit on its large joints."""
DEFAULT_STICK_ROLL_DEG_S = 90.0
"""How fast a thumbstick pushed fully sideways turns the held tool about the wrist, by default."""
LAG_SAMPLE_S = 0.25
"""How often the leader estimates the follower's lag for the latency log."""
RESYNC_DEG = 5.0
RESYNC_AFTER_S = 1.0
READ_GAP_S = 0.5
"""Studio reads the leader only while it teleoperates: reads that resume after a longer gap start from the follower.
It is also the lease of the follower that reads: another follower is refused until it lapses."""
SEED_FROM_COMMAND = 2.0
"""A takeover starts a joint from the follower's last command when that lies within this (public units) of
the measured joint: an arm without gravity compensation hangs a little below its command, and starting
from the measured pose would let it sag at the takeover. Further off (pushed, blocked), it starts measured."""
SEED_TOLERANCE = 1.0
"""Furthest, in public units (degrees, or normalized units of ±100), a follower's measured joint may lie
outside what the twin can take: the targets start where the twin puts it, so a larger gap would be a jump."""
SEED_TOLERANCES = {"metres": 0.001}
"""``SEED_TOLERANCE`` for the units where one unit is far too much, such as a gripper's metres."""
OWNER_HEADER = HEADSET_OWNER_HEADER
"""Header naming the reader (one Studio driver connection) that posts the follower's joints."""
HISTORY_S = 3.0
"""How much of the targets' and the follower's history the leader keeps, for the lag estimate."""
MAX_BODY_BYTES = 65536
WINDOW_S = 2.0
"""Span of the rate and timing figures."""


def place(channels: ArmChannels, qpos: np.ndarray, public: np.ndarray) -> None:
    """Put one robot's joints in *qpos* (a model's ``qpos`` array) at the public positions *public*.

    Channels that cannot be placed exactly (a tendon gripper, a value outside the model's range)
    place their first joint only.
    """
    try:
        placements = channels.replay_placements(np.asarray(public, dtype=np.float64)[None, :])
    except ValueError:
        placements = [
            (channel.first, np.array([channels.to_model(channel, float(value))]))
            for channel, value in zip(channels.channels, public, strict=True)
            if channel.first.qpos_adr is not None
        ]
    for member, values in placements:
        qpos[member.qpos_adr] = values[0]


class _Rate:
    """Event times over the last ``WINDOW_S``: their rate and the longest gap."""

    def __init__(self) -> None:
        self._times: deque[float] = deque()

    def add(self, now: float) -> None:
        self._times.append(now)
        while self._times and now - self._times[0] > WINDOW_S:
            self._times.popleft()

    def rate(self) -> float | None:
        times = list(self._times)
        if len(times) < 2 or times[-1] <= times[0]:  # noqa: PLR2004
            return None
        return (len(times) - 1) / (times[-1] - times[0])

    def last_age(self, now: float) -> float | None:
        return now - self._times[-1] if self._times else None


class HeadsetLeader:
    """The kinematic arm model, the headset server, the IK loop and Studio's loopback endpoint."""

    def __init__(  # noqa: PLR0915 - one field per piece of state
        self,
        profile: str,
        *,
        bimanual: bool = False,
        scene: str | None = None,
        options: HeadsetOptions | None = None,
        xr_host: str = "0.0.0.0",  # noqa: S104 - the headset is another device
        xr_port: int | None = DEFAULT_XR_PORT,
        http_port: int = DEFAULT_LEADER_PORT,
        dashboard_port: int | None = DEFAULT_DASHBOARD_PORT,
        dashboard_host: str = "127.0.0.1",
        rate_hz: float = LEADER_RATE_HZ,
        name: str = DEFAULT_LEADER_NAME,
        http_port_fallback: bool = False,
        dashboard_theme: str = "default",
        adb: bool = False,
        record: str | None = None,
    ) -> None:
        """Configure the leader; :meth:`start` loads the model and starts the services.

        Args:
            profile: The robot's MuJoCo twin profile (its joint names and frame are the real driver's).
            bimanual: Two arms, ``left_`` and ``right_``, as the profile's two-arm twin.
            scene: Scene to lay the arms out in, for the way the operator faces; ``None`` takes the
                profile's default.
            options: How the controllers drive the arms; ``None`` uses tracker defaults (tool point
                only, gripper takeover, ``DEFAULT_JOINT_SPEED_DEG_S``).
            xr_host: Address the headset's page is served on.
            xr_port: HTTPS port of the headset's page; ``None`` serves none (tests).
            http_port: Loopback port Studio reads the pose from; 0 picks a free one.
            dashboard_port: Port of the dashboard; ``None`` for none, 0 for a free one (viser moves to
                the next free port when it is taken).
            dashboard_host: Address the dashboard is served on.
            rate_hz: How often the leader solves the targets.
            name: The name ``GET /`` answers with, which Studio checks before it attaches the leader.
            http_port_fallback: Take a free port when *http_port* is taken.
            dashboard_theme: ``default``, or ``studio`` for a dashboard embedded in Studio.
            adb: Keep a headset on USB forwarding the page's port and on the page (:class:`AdbLink`).
            record: JSON lines file to append every tick to, for tuning
                (:mod:`~physicalai_mujoco_plugin.headset_tuning`); ``None`` records nothing.

        Raises:
            ValueError: If *rate_hz* is not positive.
        """
        if not rate_hz > 0:
            msg = f"rate_hz must be positive, got {rate_hz}"
            raise ValueError(msg)
        self.profile_name = profile
        self.bimanual = bimanual
        self.scene_id = scene
        self.options = options or HeadsetOptions(
            joint_grabs=False,
            joint_speed=math.radians(DEFAULT_JOINT_SPEED_DEG_S),
            gripper_takeover=True,
            stick_roll_speed=math.radians(DEFAULT_STICK_ROLL_DEG_S),
            stop_on_release=True,
            hold_posture=True,
        )
        self.xr_host, self.xr_port = xr_host, xr_port
        self.http_port = http_port
        self.http_port_fallback = http_port_fallback
        self.dashboard_port, self.dashboard_host = dashboard_port, dashboard_host
        self.dashboard_theme = dashboard_theme
        self.name = name
        self.adb_enabled = adb
        self.adb: AdbLink | None = None
        self.period = 1.0 / rate_hz
        self.sim: Sim | None = None
        self.teleop: Teleop | None = None
        self.xr: XRServer | None = None
        self.joint_names: list[str] = []
        self.units: list[str] = []
        self.lock = threading.Lock()
        """Guards the model, the targets and the follower; the loop, Studio's reads and the dashboard take it."""
        self.seq = 0
        """Counts the leader's ticks; a pose that stops counting is a stalled leader."""
        self.targets: np.ndarray | None = None
        """Public joint targets, in ``joint_names`` order; ``None`` until the follower's first reading."""
        self.follower: np.ndarray | None = None
        """The follower's newest measured joints, public units."""
        self.controllers: dict[str, Controller] = {}
        """The controllers in the robot's world frame, by side, as the last tick saw them."""
        self.history: deque[tuple[float, np.ndarray, np.ndarray]] = deque()
        """``(time, targets, follower)`` at each of Studio's reads, over ``HISTORY_S``."""
        self.resyncs = 0
        self.fault: str | None = None
        """Why the leader serves no pose (a follower pose the twin cannot take, a failed tick); ``None`` when fine."""
        self._owner: str | None = None
        """The reader that posts the follower's joints, while its lease (``READ_GAP_S``) holds."""
        self.epoch = uuid.uuid4().hex
        """This process's pose identity, beside ``seq``: a restarted leader counts from zero again."""
        self._latched = False
        """A tick failed: no pose until Studio's reads start over (a lapsed lease or a new reader)."""
        self.record_path = record
        self.recorder: Recorder | None = None
        self.exercise = ""
        """The exercise the dashboard has picked, which labels the recording."""
        self._init_figures()
        self._free_since: dict[str, float] = {}
        self._session: int | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._http: ThreadingHTTPServer | None = None
        self._dashboard: Any = None

    def _init_figures(self) -> None:
        self.latency = LatencyLog()
        """Headset round trips and frame gaps, Studio's read gaps and the follower's lag, for the dashboard."""
        self._tick_sample_t: float | None = None
        """When the headset sample the last tick followed arrived; how old the pose is that Studio reads."""
        self.last_lag_ms: float | None = None
        self.tick_s: deque[float] = deque(maxlen=200)
        self._ticks = _Rate()
        self._reads = _Rate()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Load the arm model, then serve the headset's page, Studio's endpoint and the dashboard, and run the loop.

        Raises:
            OSError: If Studio's port is taken (and ``http_port_fallback`` is off) or a server cannot start.
        """
        self._load()
        if self.record_path is not None:
            from physicalai_mujoco_plugin.headset_tuning import Recorder, header  # noqa: PLC0415

            self.recorder = Recorder(self.record_path, header(self))
            logger.info("Headset leader records to {}", self.record_path)
        if self.xr_port is not None:
            from physicalai_mujoco_plugin.xr import XRServer  # noqa: PLC0415

            self.xr = XRServer(self.xr_host, self.xr_port, latency=self.latency)
            self.xr.start()
            if self.adb_enabled:
                from physicalai_mujoco_plugin.adb_link import AdbLink  # noqa: PLC0415

                xr = self.xr
                self.adb = AdbLink(self.xr_port, page_connected=lambda: bool(xr.status()["connected"]))
                self.adb.start()
        try:
            self._http = _serve(self)
        except OSError:
            if not self.http_port_fallback or not self.http_port:
                raise
            logger.warning("Port {} is taken; the headset leader takes a free port", self.http_port)
            self.http_port = 0
            self._http = _serve(self)
        self.http_port = self._http.server_address[1]
        threading.Thread(target=self._http.serve_forever, name="headset-leader-http", daemon=True).start()
        self._thread = threading.Thread(target=self._loop, name="headset-leader", daemon=True)
        self._thread.start()
        if self.dashboard_port is not None:
            from physicalai_mujoco_plugin.headset_dashboard import Dashboard  # noqa: PLC0415

            self._dashboard = Dashboard(self, self.dashboard_host, self.dashboard_port, theme=self.dashboard_theme)
            self._dashboard.start()
            self.dashboard_port = self._dashboard.port
        logger.info("Headset leader for Studio: {}/leader", self.http_url)

    @property
    def http_url(self) -> str:
        """Studio's endpoint, once started."""
        return f"http://127.0.0.1:{self.http_port}"

    @property
    def dashboard_url(self) -> str | None:
        """The dashboard's address, once started; ``None`` without one."""
        if self._dashboard is None:
            return None
        return f"http://{self.dashboard_host}:{self._dashboard.port}"

    def describe(self) -> dict[str, Any]:
        """Return what ``GET /`` answers: who serves here and where the dashboard and the page are.

        Returns:
            ``service`` (the name), ``kind``, ``profile``, ``bimanual``, ``viewer_url`` and ``headset_url``.
        """
        return {
            "service": self.name,
            "kind": "headset_leader",
            "epoch": self.epoch,
            "profile": self.profile_name,
            "bimanual": self.bimanual,
            "viewer_url": self.dashboard_url,
            "headset_url": self.adb.url if self.adb is not None else None,
        }

    def stop(self) -> None:
        """Stop the loop and every server."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._http is not None:
            self._http.shutdown()
            self._http.server_close()
        if self._dashboard is not None:
            self._dashboard.stop()
        if self.adb is not None:
            self.adb.stop()
        if self.xr is not None:
            self.xr.stop()
        if self.recorder is not None:
            self.recorder.close()

    def tune(self, changes: dict[str, Any]) -> None:
        """Change options of the teleoperation while it runs (the dashboard's knobs), and record the change."""
        import dataclasses  # noqa: PLC0415

        with self.lock:
            self.options = dataclasses.replace(self.options, **changes)
            if self.teleop is not None:
                self.teleop.options = self.options
            if self.recorder is not None:
                self.recorder.options(time.monotonic(), self.options)

    def _load(self) -> None:
        from physicalai_mujoco_plugin.profiles.registry import get_profile  # noqa: PLC0415
        from physicalai_mujoco_plugin.robot import _arm_count  # noqa: PLC0415
        from physicalai_mujoco_plugin.scene_objects import SpawnArea  # noqa: PLC0415
        from physicalai_mujoco_plugin.sim import load_sim, resolve_scene  # noqa: PLC0415
        from physicalai_mujoco_plugin.teleop import Teleop  # noqa: PLC0415

        profile = get_profile(self.profile_name)
        scene = resolve_scene(profile, self.scene_id, None)
        arms = _arm_count(profile, scene, None, bimanual=self.bimanual)
        sim = load_sim(
            scene.scene_xml_path,  # type: ignore[union-attr]
            scene,
            profile,
            unit=profile.default_unit,
            torque_mode="pd",
            rng=np.random.default_rng(0),
            reseed=lambda: None,
            arms=arms,
        )
        workspace = SpawnArea.from_scene(scene.for_profile(profile, len(sim.bindings))).spawn_center  # type: ignore[union-attr]
        self.sim = sim
        self.teleop = Teleop(sim.model, sim.bindings, sim.channels, profile, workspace, self.options)
        if not self.teleop.arms:
            msg = f"Profile {profile.name!r} has no arm with an end effector to drive"
            raise ValueError(msg)
        self.joint_names = sim.joint_names
        self.units = [unit for channels in sim.channels for unit in channels.units]

    # ------------------------------------------------------------------
    # Studio's reads
    # ------------------------------------------------------------------

    def exchange(
        self, follower: list[float] | None, owner: str | None = None, commanded: list[float] | None = None
    ) -> dict[str, Any]:
        """Take the follower's measured joints (if given) and return the pose for Studio.

        Reads that resume after ``READ_GAP_S``, or come from a new *owner*, start the targets at the
        follower's pose and let go of everything the controllers held.

        Args:
            follower: The follower's measured joints, public units; ``None`` only reads the pose.
            owner: Who posts them (one Studio driver connection); another owner is refused while
                this one's reads keep coming.
            commanded: The action last sent to the follower, public units, if Studio passes it: a fresh
                start takes the grippers from it, so one squeezing an object keeps squeezing.

        Returns:
            ``seq``, ``joint_names``, ``units``, ``joint_positions`` (``None`` until a follower
            reading set the targets, or while the leader is at fault) and ``error`` (the fault).

        Raises:
            ValueError: If *follower* does not have one finite value per joint.
            LeaderBusyError: If another owner's follower holds the leader.
        """
        now = time.monotonic()
        with self.lock:
            if follower is not None:
                values = np.asarray(follower, dtype=np.float64)
                if values.shape != (len(self.joint_names),) or not np.all(np.isfinite(values)):
                    msg = f"Expected {len(self.joint_names)} finite follower positions, got {values.shape}"
                    raise ValueError(msg)
                gap = self._reads.last_age(now)
                lapsed = gap is None or gap > READ_GAP_S
                if owner != self._owner and not lapsed:
                    msg = "Another follower is teleoperated with this headset leader; stop it first"
                    raise LeaderBusyError(msg)
                restart = lapsed or owner != self._owner
                if restart:
                    self._latched = False
                fresh = restart or (self.targets is None and not self._latched)
                self._owner = owner
                self.follower = values
                if fresh:
                    self._take_follower(values, commanded)
                    if self.targets is not None:
                        logger.info("Headset leader: Studio reads again; the targets start at the follower's pose")
                else:
                    self.latency.add("studio_gap", gap * 1000, now)  # type: ignore[operator]
                    self._log_pose_age(now)
                self._reads.add(now)
                if self.targets is not None:
                    self.history.append((now, self.targets.copy(), values))
                while self.history and now - self.history[0][0] > HISTORY_S:
                    self.history.popleft()
            return {
                "seq": self.seq,
                "epoch": self.epoch,
                "mode": "headset",
                "joint_names": self.joint_names,
                "units": self.units,
                "joint_positions": None if self.targets is None else [float(v) for v in self.targets],
                "error": self.fault,
            }

    # ------------------------------------------------------------------
    # The loop
    # ------------------------------------------------------------------

    def _loop(self) -> None:
        next_tick = time.monotonic()
        next_lag = next_tick
        while not self._stop.is_set():
            started = time.monotonic()
            self.step(self.period)
            self.tick_s.append(time.monotonic() - started)
            if started >= next_lag:
                self._record_lag(started)
                next_lag = started + LAG_SAMPLE_S
            next_tick += self.period
            delay = next_tick - time.monotonic()
            if delay < -self.period:
                next_tick = time.monotonic()  # fell behind: don't catch up in a burst
            self._stop.wait(max(delay, 0.0))

    def step(self, dt: float) -> None:
        """Run one :meth:`tick` with the lock held; a failing one stops the leader serving targets."""
        try:
            with self.lock:
                self.tick(dt)
        except Exception as exc:  # noqa: BLE001 - stop serving targets, keep the loop
            logger.exception("Headset leader tick failed")
            with self.lock:
                self._fail(f"The headset leader's tick failed: {exc}; start teleoperation again")
                self._latched = True

    def tick(self, dt: float) -> None:
        """Follow the controllers and update the targets (with :attr:`lock` held)."""
        from physicalai_mujoco_plugin.xr import robot_controllers  # noqa: PLC0415

        now = time.monotonic()
        self._ticks.add(now)
        teleop, sim = self.teleop, self.sim
        if teleop is None or sim is None or self.targets is None:
            return
        sample = self.xr.latest() if self.xr is not None else None
        if sample is not None and sample.session != self._session:
            teleop.set_inputs(headset=False)  # another page took over: what the last one held is let go
        self._session = sample.session if sample is not None else None
        teleop.set_inputs(headset=sample is not None)
        self.controllers = robot_controllers(sample, teleop.view) if sample is not None else {}
        self._tick_sample_t = sample.t if sample is not None else None
        self._resync(now)
        if self.targets is None:
            return  # the follower moved where the twin cannot follow: no pose until it is back
        if self.xr is not None:
            for _ in range(self.xr.take_swirl_presses()):
                logger.info("Swirl button: {}", teleop.toggle_swirl())
        if teleop.drives:
            teleop.tick(sim.data, dt, self.controllers)  # type: ignore[arg-type]
        if self.xr is not None:
            self.xr.set_swirl(self.swirl_hand(), active=teleop.swirling, refused=teleop.macro_refusals)
        self.targets = self._public_targets()
        self._place_ghost()
        if self.recorder is not None:
            self.recorder.tick(now, dt, self.exercise, self.controllers, self.follower, self.targets)
        self.seq += 1  # only a tick that updated the targets counts: a failing one reads as stalled

    def swirl_hand(self) -> str | None:
        """Return the controller whose A/X button plays the swirl or the macro: the hand that drives its (left) arm.

        ``None`` when the robot has no swirl; then both buttons bring the robot back in front.
        """
        teleop = self.teleop
        side = teleop.button_side if teleop is not None else None
        if side is None:
            return None
        return {"left": "right", "right": "left"}[side] if self.options.swap_sides else side

    def _log_pose_age(self, now: float) -> None:
        """Log how long ago the controllers were where the pose Studio reads now puts the arm.

        The headset sample's age at this read, plus half the WebSocket round trip for its way from
        the headset: the controller-to-Studio latency, with the IK's speed limit left out.
        """
        if self._tick_sample_t is None:
            return
        rtt = (self.xr.metrics().get("rtt_ms") if self.xr is not None else None) or 0.0
        self.latency.add("controller_to_studio", (now - self._tick_sample_t) * 1000 + rtt / 2, now)

    def _record_lag(self, now: float) -> None:
        """Estimate the follower's lag, outside the lock, and log it while the targets move."""
        with self.lock:
            history = list(self.history)
            mask = self._arm_joint_mask() if self.sim is not None and self.teleop is not None else None
        lag = None if mask is None else estimate_lag_ms(history, mask)
        self.last_lag_ms = lag
        if lag is not None:
            self.latency.add("follower_lag", lag, now)

    def _take_follower(self, follower: np.ndarray, commanded: list[float] | None = None) -> None:
        """Set every target, and the ghost, to the follower's pose, and let go of everything held.

        A pose the twin cannot take within ``SEED_TOLERANCE`` (outside its joint ranges) gives no
        targets and a fault instead: the twin would clip it, and the arm would jump to the clipped pose.
        With *commanded* (the follower's last action), each gripper starts from its command instead: a
        gripper squeezing an object measures more open than it is told, and starting there lets go. Each
        other joint starts from its command too when that lies within ``SEED_FROM_COMMAND`` of the measured
        joint (the arm holds where it is held, without sagging by its tracking error), else from the
        measured joint.
        """
        sim, teleop = self.sim, self.teleop
        assert sim is not None  # noqa: S101 - loaded before serving
        seed, grippers = follower, []
        if commanded is not None and len(commanded) == len(follower):
            command = np.asarray(commanded, dtype=np.float64)
            grippers = self._gripper_indices()
            seed = follower.copy()
            close = np.isfinite(command) & (np.abs(command - follower) <= SEED_FROM_COMMAND)
            seed[close] = command[close]
            seed[grippers] = command[grippers]
        for channels, values in self._split(seed):
            channels.write(values)
        taken = self._public_targets()
        # A gripper's command may lie past what the twin can show (squeezing past closed); only the other
        # joints must be within reach of where they were seeded.
        joints = [i for i in range(len(follower)) if i not in set(grippers)]
        if self._unreachable(seed[joints], taken[joints], indices=joints):
            return
        self.fault = None
        self.targets = taken
        if teleop is not None:
            teleop.reset()
        self._place_ghost()
        self.seq += 1  # a new pose: a reader must not keep the one it read before

    def _gripper_indices(self) -> list[int]:
        """Return the public index of every arm's gripper (none without teleop)."""
        if self.sim is None or self.teleop is None:
            return []
        offsets, offset = {}, 0
        for channels in self.sim.channels:
            offsets[id(channels)] = offset
            offset += len(channels)
        return sorted(
            offsets[id(arm.channels)] + arm.gripper.channel for arm in self.teleop.arms if arm.gripper is not None
        )

    def _public_targets(self) -> np.ndarray:
        return np.concatenate([channels.targets_to_public(channels.model_targets()) for channels in self.sim.channels])  # type: ignore[union-attr]

    def _unreachable(
        self, follower: np.ndarray, taken: np.ndarray, offset: int = 0, indices: list[int] | None = None
    ) -> bool:
        """Fail when the twin took a joint of *follower* further than its unit's tolerance from it.

        Args:
            follower: Measured joints, public units: all of them, or some of one robot's.
            taken: The same joints as the twin took them.
            offset: Index of the robot's first joint among all the joints, for the names and units.
            indices: The joints' indices within the robot; ``None`` for all of them, in order.

        Returns:
            Whether it failed.
        """
        for local in range(len(follower)):
            index = offset + (local if indices is None else indices[local])
            name, unit = self.joint_names[index], self.units[index]
            measured, nearest = float(follower[local]), float(taken[local])
            if abs(nearest - measured) > SEED_TOLERANCES.get(unit, SEED_TOLERANCE):
                self._fail(
                    f"The follower's {name} is at {measured:g} {unit}, outside the {self.profile_name} "
                    f"twin's range (nearest {nearest:g}); move it into range and start teleoperation again"
                )
                return True
        return False

    def _fail(self, reason: str) -> None:
        """Stop serving targets and let go of everything (with :attr:`lock` held); the next reads start over."""
        if self.fault != reason:
            logger.error("Headset leader: {}", reason)
        self.fault = reason
        self.targets = None
        if self.teleop is not None:
            with contextlib.suppress(Exception):
                self.teleop.reset()

    def _resync(self, now: float) -> None:
        """Move an arm's targets to the follower when nobody holds it and it stands too far from them.

        Arm by arm, also when two arms share one model binding (OpenArm): holding one leaves the
        other free to follow its follower. Only the arm's own joints and gripper move.
        """
        teleop, follower, targets = self.teleop, self.follower, self.targets
        if teleop is None or follower is None or targets is None:
            return
        held = teleop.held
        offsets, offset = {}, 0
        for channels in self.sim.channels:  # type: ignore[union-attr]
            offsets[id(channels)] = offset
            offset += len(channels)
        for arm in teleop.arms:
            if arm.name in held:
                self._free_since.pop(arm.name, None)
                continue
            if now - self._free_since.setdefault(arm.name, now) < RESYNC_AFTER_S:
                continue
            channels, start = arm.channels, offsets[id(arm.channels)]
            gap = [
                abs(
                    channels.to_model(channels.channels[i], follower[start + i])
                    - channels.to_model(channels.channels[i], targets[start + i])
                )
                for i in arm.joint_channels
            ]
            if not gap or max(gap) <= math.radians(RESYNC_DEG):
                continue
            own = [*arm.joint_channels, *([arm.gripper.channel] if arm.gripper is not None else [])]
            for i in own:
                channels.write_model_target(i, channels.to_model(channels.channels[i], follower[start + i]))
            taken = channels.targets_to_public(channels.model_targets())
            if self._unreachable(follower[[start + i for i in own]], taken[own], offset=start, indices=own):
                return
            teleop.reset([arm])  # no takeover or turn survives: the gripper may have moved too
            self.resyncs += 1
            logger.info(
                "Headset leader: the follower's {} moved {:.1f} deg away; its targets follow it",
                arm.name,
                math.degrees(max(gap)),
            )

    def _split(self, values: np.ndarray) -> list[tuple[ArmChannels, np.ndarray]]:
        parts, offset = [], 0
        for channels in self.sim.channels:  # type: ignore[union-attr]
            parts.append((channels, values[offset : offset + len(channels)]))
            offset += len(channels)
        return parts

    def _place_ghost(self) -> None:
        import mujoco  # noqa: PLC0415

        sim = self.sim
        if sim is None or self.targets is None:
            return
        for channels, values in self._split(self.targets):
            place(channels, sim.data.qpos, values)
        mujoco.mj_kinematics(sim.model, sim.data)

    # ------------------------------------------------------------------
    # Figures
    # ------------------------------------------------------------------

    def status(self) -> dict[str, Any]:
        """Return the figures the dashboard and ``GET /status`` show (with :attr:`lock` held).

        Returns:
            A JSON-friendly snapshot.
        """
        now = time.monotonic()
        teleop = self.teleop
        ticks = list(self.tick_s)
        error = None
        if self.targets is not None and self.follower is not None:
            arm_joints = self._arm_joint_mask()
            difference = np.abs(self.targets - self.follower)[arm_joints]
            error = float(np.max(difference)) if difference.size else None
        return {
            "profile": self.profile_name,
            "joint_names": self.joint_names,
            "ready": self.targets is not None,
            "loop_hz": self._ticks.rate(),
            "tick_ms_max": max(ticks) * 1000 if ticks else None,
            "studio_hz": self._reads.rate(),
            "studio_age_ms": None if (age := self._reads.last_age(now)) is None else age * 1000,
            "tracking_error_deg": error,
            "lag_ms": self.last_lag_ms,
            "latency": self.latency.percentiles(now),
            "resyncs": self.resyncs,
            "fault": self.fault,
            "teleop": teleop.status() if teleop is not None else None,
            "xr": self.xr.status() if self.xr is not None else None,
            "headset": self.xr.metrics() if self.xr is not None else None,
            "usb": self.adb.status() if self.adb is not None else None,
        }

    def _arm_joint_mask(self) -> np.ndarray:
        mask = np.zeros(len(self.joint_names), dtype=bool)
        offset = 0
        for channels in self.sim.channels:  # type: ignore[union-attr]
            for arm in self.teleop.arms:  # type: ignore[union-attr]
                if arm.channels is channels:
                    mask[[offset + index for index in arm.joint_channels]] = True
            offset += len(channels)
        return mask

    def lag_ms(self) -> float | None:
        """Estimate how far the follower trails the targets now (with :attr:`lock` held); see :func:`estimate_lag_ms`.

        Returns:
            The delay in milliseconds; ``None`` while the targets have barely moved.
        """
        return estimate_lag_ms(list(self.history), self._arm_joint_mask())


def estimate_lag_ms(history: list[tuple[float, np.ndarray, np.ndarray]], mask: np.ndarray) -> float | None:
    """Return the delay that best lines the follower up with the targets over *history*, in milliseconds.

    Args:
        history: ``(time, targets, follower)`` at each of Studio's reads.
        mask: The arm joints to compare (grippers left out).

    Returns:
        The delay; ``None`` while the targets have barely moved.
    """
    if len(history) < 20:  # noqa: PLR2004
        return None
    times = np.array([entry[0] for entry in history])
    targets = np.array([entry[1] for entry in history])[:, mask]
    follower = np.array([entry[2] for entry in history])[:, mask]
    moving = np.ptp(targets, axis=0) > 2.0  # noqa: PLR2004 - degrees (or units) of travel worth timing
    if not moving.any():
        return None
    targets, follower = targets[:, moving], follower[:, moving]
    best, best_cost = None, math.inf
    for delay in np.arange(0.0, 0.5, 0.005):
        shifted = np.stack([np.interp(times - delay, times, targets[:, j]) for j in range(targets.shape[1])], axis=1)
        valid = times - delay >= times[0]
        if valid.sum() < 10:  # noqa: PLR2004
            break
        cost = float(np.mean((follower[valid] - shifted[valid]) ** 2))
        if cost < best_cost:
            best, best_cost = delay, cost
    return None if best is None else best * 1000


class LeaderBusyError(RuntimeError):
    """Another follower is teleoperated with the headset leader."""


class _Handler(BaseHTTPRequestHandler):
    """Studio's endpoint: ``GET /leader``, ``POST /leader`` (with the follower's joints) and ``GET /status``."""

    protocol_version = "HTTP/1.1"  # keep-alive: Studio reads every control tick
    leader: HeadsetLeader

    def setup(self) -> None:
        super().setup()
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002, ANN401, PLR6301
        _ = format, args

    def _refusal(self) -> str | None:
        """Return why a request is refused: one from a browser page (cross-site, or a rebound host name)."""
        if self.headers.get("Origin") is not None:
            return "Requests from web pages are not accepted"
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]")
        if host not in {"127.0.0.1", "localhost", "::1"}:
            return f"Unexpected Host {host!r}: the headset leader answers on this machine's loopback address"
        return None

    def do_GET(self) -> None:
        refusal = self._refusal()
        if refusal is not None:
            self._reply(403, {"error": refusal})
            return
        if self.path == "/leader":
            # Names and units only: the pose goes to the reader that posts its follower's joints (the lease).
            self._reply(200, {**self.leader.exchange(None), "joint_positions": None})
        elif self.path == "/status":
            with self.leader.lock:
                self._reply(200, self.leader.status())
        elif self.path == "/":
            self._reply(200, self.leader.describe())
        elif self.path == "/health":
            with self.leader.lock:
                ready = self.leader.targets is not None
            self._reply(200, {"status": "ok", "ready": ready, "scene": None})
        elif self.path == "/cameras":
            self._reply(200, [])  # Studio's simulation probe asks; the leader has none
        else:
            self._reply(404, {"error": "not found"})

    def do_POST(self) -> None:
        # Refused before its body is read: close the connection, or the body would be read as the next request.
        refusal = self._refusal()
        if refusal is not None:
            self._reply(403, {"error": refusal}, close=True)
            return
        if self.path != "/leader":
            self._reply(404, {"error": "not found"}, close=True)
            return
        if (self.headers.get("Content-Type") or "").split(";")[0].strip() != "application/json":
            self._reply(415, {"error": "expected Content-Type: application/json"}, close=True)
            return
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 < length <= MAX_BODY_BYTES:
            self._reply(400, {"error": "expected a JSON body"}, close=True)
            return
        owner = self.headers.get(OWNER_HEADER)
        if not owner:
            self._reply(400, {"error": f"name the reader in {OWNER_HEADER}"}, close=True)
            return
        try:
            body = json.loads(self.rfile.read(length))
            follower = body.get("follower") if isinstance(body, dict) else None
            if not isinstance(follower, list):
                self._reply(400, {"error": 'expected {"follower": [...]}: the pose answers the follower\'s joints'})
                return
            self._reply(200, self.leader.exchange(follower, owner=owner, commanded=_commanded(body)))
        except LeaderBusyError as exc:
            self._reply(409, {"error": str(exc)})
        except (ValueError, TypeError) as exc:
            self._reply(400, {"error": str(exc)})

    def _reply(self, status: int, payload: dict[str, Any] | list[Any], *, close: bool = False) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        if close:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        self.wfile.write(body)


def _commanded(body: dict[str, Any]) -> list[float] | None:
    """Return the action last sent to the follower, when Studio passed one (``commanded``)."""
    commanded = body.get("commanded")
    return commanded if isinstance(commanded, list) else None


def _serve(leader: HeadsetLeader) -> ThreadingHTTPServer:
    """Return Studio's endpoint on loopback, bound but not yet serving."""
    handler = type("HeadsetLeaderHandler", (_Handler,), {"leader": leader})
    server = ThreadingHTTPServer(("127.0.0.1", leader.http_port), handler)
    server.daemon_threads = True
    return server


__all__ = [
    "DEFAULT_DASHBOARD_PORT",
    "DEFAULT_JOINT_SPEED_DEG_S",
    "DEFAULT_LEADER_NAME",
    "DEFAULT_LEADER_PORT",
    "DEFAULT_STICK_ROLL_DEG_S",
    "DEFAULT_XR_PORT",
    "OWNER_HEADER",
    "READ_GAP_S",
    "RESYNC_AFTER_S",
    "RESYNC_DEG",
    "SEED_TOLERANCE",
    "HeadsetLeader",
    "LeaderBusyError",
    "estimate_lag_ms",
    "place",
]
