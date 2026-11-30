# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""A virtual leader arm that reads its joint positions from the simulation.

The simulation publishes a leader pose on ``GET /leader`` every control tick:
the autopilot's targets when it runs in ``leader`` mode, otherwise the arm's
current joints (so teleoperation holds still). Physical AI Studio builds this
class for the *MuJoCo Virtual Leader* catalog entry and records what it reads as
the follower's actions. The leader takes its joint names from the simulation, so
it leads any profile and arm layout; Studio checks they match the follower's.

Physical AI Studio also builds it to record the autopilot (``studio_catalog.autopilot_leader``). Every
sample carries the simulation's current or last autopilot episode (``episode_id`` and ``phase``), which
the leader exposes, so Studio can tell that the targets it records belong to its episode.

This module must not import MuJoCo: Studio's environment may not carry the
simulator's version, and a leader needs only HTTP.
"""

from __future__ import annotations

import contextlib
import http.client
import json
import socket
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from physicalai.config import export_config

if TYPE_CHECKING:
    from physicalai.capture.frame import Frame

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
DEFAULT_HTTP_PORT = 8080
DEFAULT_HEADSET_LEADER_PORT = 8097
"""``physicalai-mujoco headset``'s default ``--http-port`` (``headset_leader.DEFAULT_LEADER_PORT``)."""
DEFAULT_HEADSET_LEADER_NAME = "headset-leader"
"""The name a headset leader answers ``GET /`` with by default, which Studio checks."""
HEADSET_OWNER_HEADER = "X-Leader-Owner"
"""Names the reader that posts the follower's joints (``headset_leader.OWNER_HEADER``)."""


@dataclass
class VirtualLeaderObservation:
    """Leader pose read from the simulation."""

    joint_positions: np.ndarray
    timestamp: float
    sensor_data: dict[str, np.ndarray] | None = None
    images: dict[str, Frame] | None = None
    episode_id: str | None = None
    """The simulation's current or last autopilot episode when the sample was read; ``None`` before the first."""
    phase: str | None = None
    """That episode's phase (``preparing``, ``ready``, ``running`` or ``ended``)."""

    @property
    def state(self) -> np.ndarray:
        """Joint positions represented as the robot state."""
        return self.joint_positions


@export_config(class_path="physicalai_mujoco_plugin.virtual_leader.MuJoCoVirtualLeader")
class MuJoCoVirtualLeader:
    """Read-only leader arm backed by the simulation's ``GET /leader`` endpoint."""

    def __init__(
        self,
        http_port: int = DEFAULT_HTTP_PORT,
        host: str = "127.0.0.1",
        timeout_s: float = 1.0,
    ) -> None:
        """Point at a simulation's HTTP server on this machine.

        Raises:
            ValueError: If `host` is not a loopback address or `http_port` is out of range.
        """
        if host not in LOOPBACK_HOSTS:
            msg = f"The virtual leader only reads from this machine; got host {host!r}"
            raise ValueError(msg)
        if not 1 <= int(http_port) <= 65535:  # noqa: PLR2004
            msg = f"http_port must be 1..65535, got {http_port}"
            raise ValueError(msg)
        self.http_port = int(http_port)
        self.host = host
        self.timeout_s = float(timeout_s)
        self.joint_names: list[str] = []
        """The simulation's joint names, read on `connect`."""
        self._conn: http.client.HTTPConnection | None = None
        self._last_seq: tuple[object, int] | None = None
        """``(epoch, seq)`` of the cached pose: a restarted leader's sequence starts over."""
        self._last: VirtualLeaderObservation | None = None
        self.episode_id: str | None = None
        """The autopilot episode of the last sample read (see :attr:`VirtualLeaderObservation.episode_id`)."""
        self.phase: str | None = None
        """Its phase."""

    @property
    def device_ids(self) -> tuple[str, ...]:
        """The simulation, not this reader, owns the arm."""
        return ()

    def connect(self) -> None:
        """Open the connection and take the joint names the simulation publishes.

        Raises:
            ConnectionError: If the simulation is unreachable or publishes no joint names.
        """
        self._conn = http.client.HTTPConnection(self.host, self.http_port, timeout=self.timeout_s)
        try:
            payload = self._fetch()
        except ConnectionError:
            self.disconnect()
            raise
        names = payload.get("joint_names")
        if not isinstance(names, list) or not names or not all(isinstance(name, str) for name in names):
            self.disconnect()
            msg = f"The simulation publishes no leader joint names, got {names!r}"
            raise ConnectionError(msg)
        self.joint_names = list(names)

    def disconnect(self) -> None:
        """Close the connection."""
        if self._conn is not None:
            self._conn.close()
        self._conn = None
        self._last_seq = None
        self._last = None
        self.episode_id = self.phase = None

    def is_connected(self) -> bool:
        """Report whether `connect` succeeded and `disconnect` was not called since.

        Returns:
            ``True`` while connected.
        """
        return self._conn is not None

    def get_observation(self) -> VirtualLeaderObservation:
        """Return the latest leader pose.

        The timestamp only advances when the simulation has ticked since the
        last read, so a frozen simulation reads as a stalled leader. The
        autopilot episode's id and phase are those of this read.

        Returns:
            The pose, in the follower's joint units.

        Raises:
            ConnectionError: If not connected, or the simulation stopped answering.
        """
        if self._conn is None:
            msg = "Virtual leader is not connected. Call connect() first."
            raise ConnectionError(msg)
        payload = self._fetch()
        error = payload.get("error")
        if payload.get("joint_positions") is None and isinstance(error, str) and error:
            raise ConnectionError(error)  # the leader's own reason it serves no pose
        self._accept(payload)
        seq = payload.get("seq")
        if not isinstance(seq, int):
            msg = "Leader pose has no sequence number; is the simulation up to date?"
            raise ConnectionError(msg)
        episode_id, phase = payload.get("episode_id"), payload.get("phase")
        self.episode_id = episode_id if isinstance(episode_id, str) else None
        self.phase = phase if isinstance(phase, str) else None
        key = (payload.get("epoch"), seq)
        if self._last is not None and key == self._last_seq:
            if (self._last.episode_id, self._last.phase) != (self.episode_id, self.phase):
                self._last = replace(self._last, episode_id=self.episode_id, phase=self.phase)
            return self._last
        try:
            positions = np.asarray(payload.get("joint_positions"), dtype=np.float32)
        except (TypeError, ValueError) as exc:
            msg = "Leader pose has no numeric joint positions"
            raise ConnectionError(msg) from exc
        if positions.shape != (len(self.joint_names),):
            msg = f"Leader pose has shape {positions.shape}, expected ({len(self.joint_names)},)"
            raise ConnectionError(msg)
        self._last_seq = key
        self._last = VirtualLeaderObservation(
            joint_positions=positions,
            timestamp=time.monotonic(),
            sensor_data={"autopilot": np.asarray([payload.get("mode") == "leader"], dtype=np.float32)},
            episode_id=self.episode_id,
            phase=self.phase,
        )
        return self._last

    def send_action(self, action: np.ndarray, *, goal_time: float = 0.1) -> None:  # noqa: PLR6301
        """Ignore actions: a leader arm is only read."""
        _ = action, goal_time

    _source = "Simulation"

    def _request(self) -> tuple[str, bytes | None, dict[str, str]]:  # noqa: PLR6301 - overridden
        """Return the method, body and headers of the request for the pose."""
        return "GET", None, {}

    def _accept(self, payload: dict[str, object]) -> None:
        """Check a pose reply before it is used; raise ``ConnectionError`` to refuse it (subclasses)."""

    def _get_json(self, path: str) -> dict[str, object]:
        """Return the JSON object ``GET path`` answers.

        Raises:
            ConnectionError: If not connected, nothing answers, or the answer is not a JSON object.
        """
        conn = self._conn
        if conn is None:
            msg = "Virtual leader is not connected. Call connect() first."
            raise ConnectionError(msg)
        try:
            conn.request("GET", path)
            response = conn.getresponse()
            body = response.read()
        except (OSError, http.client.HTTPException) as exc:
            conn.close()
            msg = f"{self._source} at {self.host}:{self.http_port} is not answering: {exc}"
            raise ConnectionError(msg) from exc
        try:
            payload = json.loads(body)
        except ValueError:
            payload = None
        if response.status != 200 or not isinstance(payload, dict):  # noqa: PLR2004
            msg = f"GET {path} returned HTTP {response.status}"
            raise ConnectionError(msg)
        return payload

    def _fetch(self) -> dict[str, object]:
        conn = self._conn
        if conn is None:
            msg = "Virtual leader is not connected. Call connect() first."
            raise ConnectionError(msg)
        method, body, headers = self._request()
        try:
            conn.request(method, "/leader", body=body, headers=headers)
            if conn.sock is not None:
                # A small request every control tick: don't let Nagle hold it for the last one's ACK.
                conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            response = conn.getresponse()
            body = response.read()
        except (OSError, http.client.HTTPException) as exc:
            conn.close()  # reconnects on the next request
            self._last_seq, self._last = None, None  # whatever answers next is read afresh
            msg = f"{self._source} at {self.host}:{self.http_port} is not answering: {exc}"
            raise ConnectionError(msg) from exc
        if response.status != 200:  # noqa: PLR2004
            reason = ""
            with contextlib.suppress(ValueError, AttributeError):
                reason = str(json.loads(body).get("error") or "")
            msg = f"{method} /leader returned HTTP {response.status}" + (f": {reason}" if reason else "")
            raise ConnectionError(msg)
        try:
            payload = json.loads(body)
        except ValueError as exc:
            msg = f"{method} /leader returned invalid JSON"
            raise ConnectionError(msg) from exc
        if not isinstance(payload, dict):
            msg = f"{method} /leader did not return a JSON object"
            raise ConnectionError(msg)
        return payload


@export_config(class_path="physicalai_mujoco_plugin.virtual_leader.MuJoCoHeadsetLeader")
class MuJoCoHeadsetLeader(MuJoCoVirtualLeader):
    """Leader arm driven by VR controllers, read from ``physicalai-mujoco headset`` on this machine.

    The headset leader solves the follower's joint targets from the controllers
    (:mod:`~physicalai_mujoco_plugin.headset_leader`), so it needs to know where the follower is:
    Studio passes the follower's observation to :meth:`observe_follower` before every read, and each
    read posts it. Until the first observation the leader has no pose, and reading it raises.
    """

    _source = "Headset leader"

    def __init__(
        self,
        http_port: int = DEFAULT_HEADSET_LEADER_PORT,
        host: str = "127.0.0.1",
        timeout_s: float = 0.5,
        follower_unit: str | None = None,
        expect: dict[str, object] | None = None,
    ) -> None:
        """Point at a headset leader's HTTP port on this machine (``physicalai-mujoco headset --http-port``).

        Args:
            http_port: The leader's ``--http-port``.
            host: A loopback address.
            timeout_s: How long a read may take.
            follower_unit: The joint unit of the twin the leader solves for (``normalized``,
                ``degrees``); :meth:`check_follower` refuses a follower driver set to another.
            expect: What the leader answering at the port must say about itself in ``GET /``
                (``service``, ``profile``, ``bimanual``); :meth:`connect` refuses another, such as
                a leader for another robot left running on the port.
        """
        super().__init__(http_port=http_port, host=host, timeout_s=timeout_s)
        self.follower_unit = follower_unit
        self.expect = dict(expect or {})
        self._verified_epoch: str | None = None
        """The leader process whose identity was checked; a pose from another is checked first."""
        self._follower: list[float] | None = None
        self._commanded: list[float] | None = None
        self._owner = uuid.uuid4().hex
        """This reader's name for the leader's lease: one follower at a time."""

    def check_follower(self, follower: object) -> None:
        """Refuse a follower driver whose joint unit is not the twin's (an SO-101 set to degrees, say).

        Studio calls it with the follower's driver before teleoperation: the leader reads the
        follower's joints and answers targets in the twin's unit, so another unit would move the
        arm wrong. A driver that names no ``unit`` passes.

        Raises:
            ValueError: If the follower's driver names another unit.
        """
        if self.follower_unit is None:
            return
        for unit in _driver_units(follower):
            if unit != self.follower_unit:
                msg = (
                    f"The headset leader works in {self.follower_unit} joint units, but the follower is set to "
                    f"{unit}; set the follower to {self.follower_unit}"
                )
                raise ValueError(msg)

    def connect(self) -> None:
        """Open the connection, and check that the leader answering is the one this robot names.

        Raises:
            ConnectionError: If nothing answers, or a leader for another robot (or arm count) does.
        """
        super().connect()
        try:
            self._verify(None)
        except ConnectionError:
            self.disconnect()
            raise

    def _accept(self, payload: dict[str, object]) -> None:
        """Check the identity again whenever a pose comes from a leader process not checked yet.

        A reader reconnects by itself after a failed read: whatever then answers at the port, a
        restarted leader or one for another robot, is checked before its pose is used.

        Raises:
            ConnectionError: If the reply names no leader process, or the leader is not this robot's.
        """
        if not self.expect:
            return
        epoch = payload.get("epoch")
        if not isinstance(epoch, str) or not epoch:
            msg = f"The leader at {self.host}:{self.http_port} names no process (epoch): not a headset leader"
            raise ConnectionError(msg)
        if epoch != self._verified_epoch:
            self._verify(epoch)

    def _verify(self, epoch: str | None) -> None:
        """Check ``GET /`` against :attr:`expect`, for the leader process *epoch* (``None``: whichever answers).

        Raises:
            ConnectionError: If a leader for another robot answers, or another process than *epoch*.
        """
        if not self.expect:
            return
        about = self._get_json("/")
        wrong = {key: about.get(key) for key, value in self.expect.items() if about.get(key) != value}
        if about.get("kind") != "headset_leader" or wrong:
            self._verified_epoch = None
            msg = (
                f"The leader at {self.host}:{self.http_port} is not the headset leader this robot names "
                f"(expected {self.expect}, it says {wrong or {'kind': about.get('kind')}})"
            )
            raise ConnectionError(msg)
        answered = about.get("epoch")
        if not isinstance(answered, str) or not answered:
            msg = f"The leader at {self.host}:{self.http_port} names no process (epoch): not a headset leader"
            raise ConnectionError(msg)
        if epoch is not None and answered != epoch:
            msg = f"The leader at {self.host}:{self.http_port} restarted while it was checked; read again"
            raise ConnectionError(msg)
        self._verified_epoch = answered

    def observe_follower(self, observation: object, commanded: object = None) -> None:
        """Take the follower's newest measured joints (or an observation with ``joint_positions``) for the next read.

        *commanded*, the action last sent to the follower, lets a takeover start a gripper from what it was told
        (a squeeze on an object) rather than from where it measures, which would let go of the object.
        """
        positions = getattr(observation, "joint_positions", observation)  # an observation, or the joints themselves
        self._follower = None if positions is None else [float(v) for v in np.asarray(positions).ravel()]
        self._commanded = None if commanded is None else [float(v) for v in np.asarray(commanded).ravel()]

    def disconnect(self) -> None:
        """Close the connection and forget the follower."""
        super().disconnect()
        self._follower = None
        self._verified_epoch = None

    def get_observation(self) -> VirtualLeaderObservation:
        """Return the latest pose the controllers ask for.

        Returns:
            The pose, in the follower's joint units.

        Raises:
            ConnectionError: Before Studio passed the follower's joints, or if the leader stopped answering.
        """
        if self._conn is not None and self._follower is None:
            msg = "The headset leader needs the follower's joints first; this Studio does not pass them"
            raise ConnectionError(msg)
        return super().get_observation()

    def _request(self) -> tuple[str, bytes | None, dict[str, str]]:
        if self._follower is None:
            return "GET", None, {}
        payload: dict[str, list[float]] = {"follower": self._follower}
        if self._commanded is not None and len(self._commanded) == len(self._follower):
            payload["commanded"] = self._commanded
        body = json.dumps(payload).encode()
        return "POST", body, {"Content-Type": "application/json", HEADSET_OWNER_HEADER: self._owner}


def _driver_units(driver: object, depth: int = 2) -> list[str]:
    """Return the joint units a follower driver names: its ``unit``, and its arms' (``left``, ``right``, ``robots``)."""
    units = [unit] if isinstance(unit := getattr(driver, "unit", None), str) else []
    if depth > 0:
        children = [getattr(driver, side, None) for side in ("left", "right")]
        robots = getattr(driver, "robots", None)
        if isinstance(robots, Mapping):  # the runtime's CompositeRobot: component name to driver
            children += list(robots.values())
        elif isinstance(robots, (list, tuple)):
            children += list(robots)
        for child in children:
            if child is not None and child is not driver:
                units += _driver_units(child, depth - 1)
    return units
