# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The headset leader: VR controllers as hand trackers driving a real arm's targets, read by Studio."""

# MuJoCo model/data attributes are supplied by the C extension at runtime.
# pyrefly: ignore-errors [missing-attribute]

from __future__ import annotations

import dataclasses
import http.client
import json
import threading
import time
from collections import deque
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import patch

import numpy as np
import pytest

from physicalai_mujoco_plugin import headset_leader, teleop
from physicalai_mujoco_plugin.headset_dashboard import latency_markdown, panel_markdown
from physicalai_mujoco_plugin.headset_leader import HeadsetLeader
from physicalai_mujoco_plugin.virtual_leader import MuJoCoHeadsetLeader
from physicalai_mujoco_plugin.latency import LatencyLog
from physicalai_mujoco_plugin.xr import XRController, XRPose, XRSample, parse_frame

if TYPE_CHECKING:
    from collections.abc import Iterator

DT = 0.01
FRAME = XRPose(np.zeros(3), np.eye(3))


class _FakeHeadset:
    def __init__(self) -> None:
        self.sample: XRSample | None = None
        self.presses = 0
        self.swirl: tuple[str | None, bool] | None = None
        self.refused = 0

    def take_swirl_presses(self) -> int:
        presses, self.presses = self.presses, 0
        return presses

    def set_swirl(self, hand: str | None, *, active: bool, refused: int = 0) -> None:
        self.swirl = (hand, active)
        self.refused = refused

    def hold(
        self,
        position: tuple[float, float, float],
        *,
        squeeze: float = 1.0,
        trigger: float = 0.0,
        side: str = "right",
        stick: float = 0.0,
    ) -> None:
        controller = XRController(XRPose(np.asarray(position, dtype=np.float64), np.eye(3)), trigger, squeeze, stick)
        self.sample = XRSample(time.monotonic(), XRPose(np.zeros(3), np.eye(3)), {side: controller}, FRAME, 1)

    def latest(self, max_age: float = 0.5) -> XRSample | None:  # noqa: ARG002
        return self.sample

    def status(self) -> dict:
        return {"urls": [], "code": None, "connected": True, "session": self.sample is not None, "controllers": []}

    def metrics(self) -> dict:
        return {"rate_hz": None, "max_gap_ms": None, "rtt_ms": None}

    def stop(self) -> None:
        pass


def _leader(profile: str = "rebot_b601", *, bimanual: bool = False) -> tuple[HeadsetLeader, _FakeHeadset]:
    leader = HeadsetLeader(profile, bimanual=bimanual, xr_port=None, dashboard_port=None)
    leader._load()  # noqa: SLF001 - the model without the servers; the tests tick by hand
    headset = _FakeHeadset()
    leader.xr = headset  # type: ignore[assignment]
    return leader, headset


@pytest.fixture
def rebot() -> tuple[HeadsetLeader, _FakeHeadset]:
    return _leader()


def _ticks(leader: HeadsetLeader, count: int) -> None:
    for _ in range(count):
        leader.tick(DT)


def _pose(leader: HeadsetLeader) -> np.ndarray:
    return np.asarray(leader.exchange(None)["joint_positions"])


def test_targets_start_where_the_follower_is(rebot: tuple[HeadsetLeader, _FakeHeadset]) -> None:
    leader, _ = rebot
    assert leader.exchange(None)["joint_positions"] is None  # no pose before the follower's first reading
    follower = np.array([10.0, -40.0, -60.0, 20.0, 5.0, -15.0, -100.0])
    reply = leader.exchange(follower.tolist())
    assert reply["joint_names"] == leader.joint_names
    np.testing.assert_allclose(reply["joint_positions"], follower, atol=1e-6)
    _ticks(leader, 20)  # no session: nothing moves
    np.testing.assert_allclose(_pose(leader), follower, atol=1e-6)


def test_the_grip_is_a_clutch_and_the_arm_holds_when_let_go(rebot: tuple[HeadsetLeader, _FakeHeadset]) -> None:
    leader, headset = rebot
    start = np.array([0.0, -60.0, -90.0, 30.0, 0.0, 0.0, -100.0])
    leader.exchange(start.tolist())
    headset.hold((0.0, 1.0, -0.3), squeeze=0.0)  # tracked, not gripped: nothing moves
    _ticks(leader, 5)
    headset.hold((0.0, 1.2, -0.3), squeeze=0.0)
    _ticks(leader, 20)
    np.testing.assert_allclose(_pose(leader), start, atol=1e-6)
    tool = leader.teleop.arms[0].target_pos.copy()
    headset.hold((0.0, 1.2, -0.3))  # grip: the gripper moves as the controller does from here
    _ticks(leader, 2)
    headset.hold((0.0, 1.25, -0.3))  # 5 cm up
    _ticks(leader, 100)
    np.testing.assert_allclose(leader.teleop.arms[0].target_pos - tool, [0.0, 0.0, 0.05], atol=1e-6)
    moved = _pose(leader)
    assert np.abs(moved - start).max() > 1.0
    headset.hold((0.0, 1.5, -0.3), squeeze=0.0)  # let go and move on: the arm stays
    _ticks(leader, 50)
    np.testing.assert_allclose(_pose(leader), moved, atol=1e-6)


def test_a_grip_near_a_joint_takes_the_gripper_not_the_joint(rebot: tuple[HeadsetLeader, _FakeHeadset]) -> None:
    leader, headset = rebot
    arm = leader.teleop.arms[0]
    assert len(arm.points) == 1  # the tool point only: the operator can't see where the joints are
    leader.exchange([0.0, -60.0, -90.0, 30.0, 0.0, 0.0, -100.0])
    headset.hold((0.0, 1.0, -0.3))
    _ticks(leader, 2)
    assert leader.teleop.grab_state() == {"hover": {}, "held": {"right": 0}}
    assert arm.tool_held


def test_the_trigger_takes_the_gripper_over_only_once_it_catches_up(rebot: tuple[HeadsetLeader, _FakeHeadset]) -> None:
    leader, headset = rebot
    closed_ish = -60.0  # degrees of the driver's gripper: -270 open, 0 closed
    leader.exchange([0.0, -60.0, -90.0, 30.0, 0.0, 0.0, closed_ish])
    headset.hold((0.0, 1.0, -0.3), trigger=1.0, squeeze=0.0)  # a trigger without the grip does nothing
    _ticks(leader, 5)
    assert _pose(leader)[-1] == pytest.approx(closed_ish)
    headset.hold((0.0, 1.0, -0.3), trigger=0.0)  # gripped with the trigger loose: open would snap
    _ticks(leader, 5)
    assert _pose(leader)[-1] == pytest.approx(closed_ish)
    opening = closed_ish / -270.0
    headset.hold((0.0, 1.0, -0.3), trigger=1.0 - opening)  # the trigger meets the gripper: it takes over
    _ticks(leader, 2)
    headset.hold((0.0, 1.0, -0.3), trigger=1.0)  # and closes it
    _ticks(leader, 2)
    assert _pose(leader)[-1] == pytest.approx(0.0, abs=1e-6)


def test_a_squeeze_jumping_past_the_gripper_takes_it_over(rebot: tuple[HeadsetLeader, _FakeHeadset]) -> None:
    leader, headset = rebot
    closed_ish = -60.0  # degrees of the driver's gripper: -270 open, 0 closed
    leader.exchange([0.0, -60.0, -90.0, 30.0, 0.0, 0.0, closed_ish])
    headset.hold((0.0, 1.0, -0.3), trigger=0.0)  # gripped with the trigger loose: the gripper waits
    _ticks(leader, 3)
    assert _pose(leader)[-1] == pytest.approx(closed_ish)
    headset.hold((0.0, 1.0, -0.3), trigger=1.0)  # one quick squeeze, past the gripper in a single tick
    _ticks(leader, 3)
    assert _pose(leader)[-1] == pytest.approx(0.0, abs=1e-6)  # caught on the way: it follows the trigger


def test_a_trigger_that_moves_takes_the_gripper_over_and_eases_it_there(
    rebot: tuple[HeadsetLeader, _FakeHeadset],
) -> None:
    leader, headset = rebot
    closed_ish = -60.0  # degrees of the driver's gripper: -270 open, 0 closed
    leader.exchange([0.0, -60.0, -90.0, 30.0, 0.0, 0.0, closed_ish])
    headset.hold((0.0, 1.0, -0.3), trigger=0.0)  # gripped with the trigger loose, far from the gripper: it waits
    _ticks(leader, 5)
    assert _pose(leader)[-1] == pytest.approx(closed_ish)
    headset.hold((0.0, 1.0, -0.3), trigger=0.02)  # a twitch inside the deadband: still nothing
    _ticks(leader, 3)
    assert _pose(leader)[-1] == pytest.approx(closed_ish)
    headset.hold((0.0, 1.0, -0.3), trigger=0.1)  # the trigger moves: it takes over, no full press needed
    _ticks(leader, 1)
    first = _pose(leader)[-1]
    step = 270.0 * DT / teleop.GRIPPER_EASE_S
    assert first == pytest.approx(closed_ish - step, abs=1e-6)  # one step of the ease toward the trigger, no snap
    _ticks(leader, 60)
    assert _pose(leader)[-1] == pytest.approx(-0.9 * 270.0, abs=1e-6)  # there: it follows the trigger
    headset.hold((0.0, 1.0, -0.3), trigger=1.0)
    _ticks(leader, 1)
    assert _pose(leader)[-1] == pytest.approx(0.0, abs=1e-6)


def test_a_takeover_starts_the_gripper_from_its_command_not_its_reading(
    rebot: tuple[HeadsetLeader, _FakeHeadset],
) -> None:
    leader, _ = rebot
    measured = [10.0, -40.0, -60.0, 20.0, 5.0, -15.0, -80.0]  # the fingers stop on an object at -80
    commanded = [11.0, -41.0, -61.0, 21.0, 6.0, -14.0, 0.0]  # while the model squeezes it closed
    reply = leader.exchange(measured, commanded=commanded)
    # The gripper keeps squeezing, so the object is not let go; the arm, 1 deg below its command, keeps its
    # command too, so it does not sag at the takeover.
    np.testing.assert_allclose(reply["joint_positions"][:6], commanded[:6], atol=1e-6)
    assert reply["joint_positions"][-1] == pytest.approx(0.0, abs=1e-6)


def test_a_takeover_starts_a_joint_far_from_its_command_where_it_measures(
    rebot: tuple[HeadsetLeader, _FakeHeadset],
) -> None:
    leader, _ = rebot
    measured = [10.0, -40.0, -60.0, 20.0, 5.0, -15.0, -80.0]
    commanded = [11.0, -30.0, -61.0, 21.0, 6.0, -14.0, 0.0]  # the shoulder was pushed 10 deg off its command
    reply = leader.exchange(measured, commanded=commanded)
    assert reply["joint_positions"][1] == pytest.approx(-40.0, abs=1e-6)  # measured: far from the command
    assert reply["joint_positions"][0] == pytest.approx(11.0, abs=1e-6)  # commanded: within 2 deg


def test_targets_follow_a_follower_moved_by_something_else(
    rebot: tuple[HeadsetLeader, _FakeHeadset], monkeypatch: pytest.MonkeyPatch
) -> None:
    leader, headset = rebot
    monkeypatch.setattr(headset_leader, "RESYNC_AFTER_S", 0.0)
    start = np.array([0.0, -60.0, -90.0, 30.0, 0.0, 0.0, -100.0])
    leader.exchange(start.tolist())
    pushed = start + [3.0, 0, 0, 0, 0, 0, 0]
    leader.exchange(pushed.tolist())
    _ticks(leader, 3)
    np.testing.assert_allclose(_pose(leader), start, atol=1e-6)  # within tracking error: the targets hold
    policy = start + [0, 20.0, 0, 0, 0, 0, 0]  # a policy or a person moved it
    leader.exchange(policy.tolist())
    _ticks(leader, 3)
    np.testing.assert_allclose(_pose(leader), policy, atol=1e-6)
    assert leader.resyncs == 1
    headset.hold((0.0, 1.0, -0.3))  # held: the arm trails the targets, which stay the operator's
    _ticks(leader, 2)
    headset.hold((0.0, 1.1, -0.3))
    _ticks(leader, 20)
    leader.exchange(policy.tolist())
    _ticks(leader, 3)
    assert leader.resyncs == 1


def test_reads_that_resume_after_a_pause_start_from_the_follower(
    rebot: tuple[HeadsetLeader, _FakeHeadset], monkeypatch: pytest.MonkeyPatch
) -> None:
    leader, _ = rebot
    start = np.array([0.0, -60.0, -90.0, 30.0, 0.0, 0.0, -100.0])
    leader.exchange(start.tolist())
    monkeypatch.setattr(headset_leader, "READ_GAP_S", 0.0)  # Studio stopped teleoperating; a policy ran
    elsewhere = start + [30.0, 10.0, 0, 0, 0, 0, 0]
    np.testing.assert_allclose(leader.exchange(elsewhere.tolist())["joint_positions"], elsewhere, atol=1e-6)


def test_each_controller_drives_its_own_arm_of_two() -> None:
    leader, headset = _leader("so101", bimanual=True)
    names = leader.joint_names
    assert names[0].startswith("left_") and names[-1].startswith("right_")
    start = np.zeros(len(names))
    leader.exchange(start.tolist())
    headset.hold((0.0, 1.0, -0.3), side="left")
    _ticks(leader, 2)
    headset.hold((0.0, 1.05, -0.3), side="left")
    _ticks(leader, 50)
    moved = np.abs(_pose(leader) - start)
    left = np.array([name.startswith("left_") for name in names])
    assert moved[left].max() > 1.0
    assert moved[~left].max() == pytest.approx(0.0, abs=1e-9)


def test_the_follower_trails_by_the_lag_the_leader_estimates(rebot: tuple[HeadsetLeader, _FakeHeadset]) -> None:
    leader, _ = rebot
    leader.exchange([0.0] * 7)
    leader.history.clear()
    now = time.monotonic()
    times = now - 2.0 + np.arange(0, 2.0, 1 / 30)
    for t in times:
        targets = np.array([20 * np.sin(3 * t), 0, 0, 0, 0, 0, 0])
        follower = np.array([20 * np.sin(3 * (t - 0.1)), 0, 0, 0, 0, 0, 0])  # 100 ms behind
        leader.history.append((t, targets, follower))
    assert leader.lag_ms() == pytest.approx(100.0, abs=10.0)
    status = leader.status()
    assert "lag" in panel_markdown(status)
    json.dumps(status)  # GET /status serves it


@pytest.fixture
def served() -> Iterator[HeadsetLeader]:
    leader = HeadsetLeader("rebot_b601", xr_port=None, dashboard_port=None, http_port=0)
    leader.start()
    try:
        yield leader
    finally:
        leader.stop()


def test_studio_reads_the_leader_over_loopback_posting_the_follower(served: HeadsetLeader) -> None:
    client = MuJoCoHeadsetLeader(http_port=served.http_port)
    client.connect()
    try:
        assert client.joint_names == served.joint_names
        with pytest.raises(ConnectionError, match="follower"):
            client.get_observation()  # a Studio that doesn't pass the follower gets no pose
        follower = np.array([5.0, -30.0, -45.0, 10.0, 0.0, 0.0, -50.0])
        client.observe_follower(SimpleNamespace(joint_positions=follower))
        np.testing.assert_allclose(client.get_observation().joint_positions, follower, atol=1e-4)
        client.observe_follower(follower)  # the joints themselves, as Studio's teleop passes them
        first = client.get_observation().timestamp
        time.sleep(0.05)
        assert client.get_observation().timestamp > first  # the leader keeps ticking: not stalled
    finally:
        client.disconnect()


def test_studio_passes_the_last_command_so_a_takeover_keeps_the_squeeze(served: HeadsetLeader) -> None:
    client = MuJoCoHeadsetLeader(http_port=served.http_port)
    client.connect()
    try:
        measured = np.array([5.0, -30.0, -45.0, 10.0, 0.0, 0.0, -80.0])  # the fingers stop on an object
        commanded = np.array([5.0, -30.0, -45.0, 10.0, 0.0, 0.0, 0.0])  # squeezed closed
        client.observe_follower(measured, commanded=commanded)
        pose = client.get_observation().joint_positions
        np.testing.assert_allclose(pose[:6], measured[:6], atol=1e-4)
        assert pose[-1] == pytest.approx(0.0, abs=1e-4)
    finally:
        client.disconnect()


def test_the_endpoint_refuses_bad_bodies_and_serves_its_status(served: HeadsetLeader) -> None:
    connection = http.client.HTTPConnection("127.0.0.1", served.http_port, timeout=2)
    try:
        for body in (b"not json", json.dumps({"follower": [1.0, 2.0]}).encode()):
            connection.request("POST", "/leader", body=body, headers={"Content-Type": "application/json"})
            response = connection.getresponse()
            response.read()
            assert response.status == 400  # noqa: PLR2004
        connection.request("GET", "/status")
        status = json.loads(connection.getresponse().read())
        assert status["profile"] == "rebot_b601"
        assert not status["ready"]
    finally:
        connection.close()


def test_the_thumbstick_turns_the_held_gripper_about_the_wrist(rebot: tuple[HeadsetLeader, _FakeHeadset]) -> None:
    leader, headset = rebot
    start = np.array([0.0, -60.0, -90.0, 30.0, 0.0, 0.0, -100.0])
    leader.exchange(start.tolist())
    headset.hold((0.0, 1.0, -0.3), squeeze=0.0, stick=1.0)  # not held: the stick does nothing
    _ticks(leader, 50)
    np.testing.assert_allclose(_pose(leader), start, atol=1e-6)
    arm = leader.teleop.arms[0]
    headset.hold((0.0, 1.0, -0.3))
    _ticks(leader, 2)
    tool = arm.target_pos.copy()
    headset.hold((0.0, 1.0, -0.3), stick=1.0)  # half a second fully right: 45 degrees at the default speed
    _ticks(leader, 50)
    headset.hold((0.0, 1.0, -0.3))
    _ticks(leader, 50)
    turned = _pose(leader) - start
    np.testing.assert_allclose(arm.target_pos, tool, atol=1e-6)  # the gripper turns in place
    assert abs(turned[5]) == pytest.approx(45.0, abs=3.0)  # the wrist roll does the turning
    assert np.abs(turned[:5]).max() < 3.0
    headset.hold((0.0, 1.0, -0.3), stick=-1.0)  # left turns it back
    _ticks(leader, 50)
    headset.hold((0.0, 1.0, -0.3))
    _ticks(leader, 50)
    np.testing.assert_allclose(_pose(leader)[:6], start[:6], atol=1.0)


def test_the_page_sends_the_thumbsticks_sideways_tilt() -> None:
    pose = {"p": [0.0, 1.0, 0.0], "q": [1.0, 0.0, 0.0, 0.0]}
    sample = parse_frame({"left": {**pose, "stick": -0.4}, "right": {**pose, "stick": 7}}, 0.0)
    assert (sample.controllers["left"].stick, sample.controllers["right"].stick) == (-0.4, 1.0)
    assert parse_frame({"right": {**pose, "stick": "nan"}}, 0.0).controllers["right"].stick == 0.0
    assert parse_frame({"right": pose}, 0.0).controllers["right"].stick == 0.0


def test_the_latency_log_gives_percentiles_and_the_worst_per_bin() -> None:
    log = LatencyLog(window=10.0)
    for index in range(100):
        log.add("studio_gap", 10.0 + (index == 99) * 90.0, now=index * 0.05)  # 5 s of 10 ms, then one 100 ms
    figures = log.percentiles(now=5.0)
    assert figures["headset_rtt"] is None
    gap = figures["studio_gap"]
    assert (gap["p50"], gap["max"], gap["n"]) == (10.0, 100.0, 100)
    assert 10.0 < gap["p99"] < 100.0
    seconds, values = log.binned(1.0, now=5.0)
    assert seconds[0] == -9.0 and seconds[-1] == 0.0
    assert np.isnan(values["studio_gap"][:4]).all()  # nothing before the first sample
    assert values["studio_gap"][-1] == 100.0  # the last bin's worst
    assert np.isnan(values["follower_lag"]).all()
    assert log.percentiles(now=20.0)["studio_gap"] is None  # all older than the window
    assert "| Studio read gap | 10.0 |" in latency_markdown(figures)


def test_the_leader_logs_studios_read_gaps(rebot: tuple[HeadsetLeader, _FakeHeadset]) -> None:
    leader, _ = rebot
    follower = [0.0, -60.0, -90.0, 30.0, 0.0, 0.0, -100.0]
    for _ in range(3):
        leader.exchange(follower)
        time.sleep(0.01)
    gaps = leader.latency.percentiles()["studio_gap"]
    assert gaps is not None and gaps["n"] == 2  # the first read starts the targets, it has no gap
    assert 5.0 < gaps["p50"] < 200.0
    assert "latency" in leader.status()


def test_studio_finds_the_leader_by_name_and_reads_the_pose_age(rebot: tuple[HeadsetLeader, _FakeHeadset]) -> None:
    leader, headset = rebot
    leader.name, leader.http_port = "vr-1", 0
    leader._http = headset_leader._serve(leader)  # noqa: SLF001 - Studio's endpoint alone
    port = leader._http.server_address[1]  # noqa: SLF001
    leader.http_port = port
    threading.Thread(target=leader._http.serve_forever, daemon=True).start()  # noqa: SLF001
    try:
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=2)

        def get(path: str) -> object:
            connection.request("GET", path)
            return json.loads(connection.getresponse().read())

        root = get("/")
        assert (root["service"], root["kind"], root["profile"], root["viewer_url"]) == (  # type: ignore[index]
            "vr-1", "headset_leader", "rebot_b601", None,
        )  # fmt: skip
        assert get("/health") == {"status": "ok", "ready": False, "scene": None}
        assert get("/cameras") == []
        follower = [0.0, -60.0, -90.0, 30.0, 0.0, 0.0, -100.0]
        leader.exchange(follower)
        headset.hold((0.0, 1.0, -0.3), squeeze=0.0)
        headset.sample = dataclasses.replace(headset.sample, t=time.monotonic() - 0.02)  # type: ignore[arg-type]
        _ticks(leader, 1)
        leader.exchange(follower)
        age = leader.latency.percentiles()["controller_to_studio"]
        assert age is not None and 20.0 <= age["p50"] < 200.0  # the sample's age when Studio read the pose
        assert leader.status()["usb"] is None  # no adb link in the tests
    finally:
        leader._http.shutdown()  # noqa: SLF001
        leader._http.server_close()  # noqa: SLF001


START = [0.0, -60.0, -90.0, 30.0, 0.0, 0.0, -100.0]


def _pause_reads(leader: HeadsetLeader) -> None:
    """Make Studio's last read older than the read gap, as after teleoperation stopped."""
    leader._reads._times = deque([time.monotonic() - 2 * headset_leader.READ_GAP_S])  # noqa: SLF001


def test_letting_go_stops_the_arm_where_it_is(rebot: tuple[HeadsetLeader, _FakeHeadset]) -> None:
    leader, headset = rebot
    leader.exchange(START)
    headset.hold((0.0, 1.0, -0.3))
    _ticks(leader, 2)
    headset.hold((0.0, 1.25, -0.3))  # a fast 25 cm: the joints need many ticks to get there
    _ticks(leader, 1)
    headset.hold((0.0, 1.25, -0.3), squeeze=0.0)  # let go long before they arrive
    _ticks(leader, 1)
    stopped = _pose(leader)
    _ticks(leader, 30)
    np.testing.assert_allclose(_pose(leader), stopped, atol=1e-6)  # no more motion once let go
    headset.hold((0.0, 1.0, -0.3))
    _ticks(leader, 2)
    headset.hold((0.0, 1.25, -0.3))
    _ticks(leader, 1)
    headset.sample = None  # the controllers' tracking (or the page) went away
    _ticks(leader, 1)
    lost = _pose(leader)
    _ticks(leader, 30)
    np.testing.assert_allclose(_pose(leader), lost, atol=1e-6)


def test_resuming_reads_takes_the_gripper_over_again(rebot: tuple[HeadsetLeader, _FakeHeadset]) -> None:
    leader, headset = rebot
    leader.exchange(START)
    arm = leader.teleop.arms[0]
    headset.hold((0.0, 1.0, -0.3), trigger=1.0 - 100.0 / 270.0)  # the trigger meets the gripper: it catches
    _ticks(leader, 2)
    headset.hold((0.0, 1.0, -0.3), trigger=1.0)  # and closes it
    _ticks(leader, 2)
    assert arm.gripper_caught
    assert _pose(leader)[6] == pytest.approx(0.0, abs=1e-6)
    _pause_reads(leader)
    moved = [*START[:6], -250.0]  # a policy moved only the gripper in the meantime
    assert leader.exchange(moved)["joint_positions"][6] == pytest.approx(-250.0)
    _ticks(leader, 2)  # the trigger still fully pressed, the grip still held
    assert not arm.gripper_caught
    assert _pose(leader)[6] == pytest.approx(-250.0)  # not snapped to the trigger


def test_a_follower_outside_the_twin_gets_no_targets(rebot: tuple[HeadsetLeader, _FakeHeadset]) -> None:
    leader, _ = rebot
    beyond = [0.0, 20.0, -90.0, 30.0, 0.0, 0.0, -100.0]  # shoulder lift past the twin's limit
    reply = leader.exchange(beyond)
    assert reply["joint_positions"] is None
    assert "shoulder" in reply["error"]
    _ticks(leader, 3)
    assert leader.exchange(beyond)["joint_positions"] is None  # never the clipped pose
    reply = leader.exchange(START)  # moved back into range
    assert reply["error"] is None
    np.testing.assert_allclose(reply["joint_positions"], START, atol=1e-6)


def test_one_follower_at_a_time(rebot: tuple[HeadsetLeader, _FakeHeadset]) -> None:
    leader, _ = rebot
    leader.exchange(START, owner="a")
    other = [30.0, *START[1:]]
    with pytest.raises(headset_leader.LeaderBusyError):
        leader.exchange(other, owner="b")
    leader.exchange(START, owner="a")  # the first keeps reading
    _pause_reads(leader)
    np.testing.assert_allclose(leader.exchange(other, owner="b")["joint_positions"], other, atol=1e-6)


def test_a_failing_tick_stops_serving_targets(rebot: tuple[HeadsetLeader, _FakeHeadset]) -> None:
    leader, headset = rebot
    leader.exchange(START, owner="studio")
    headset.hold((0.0, 1.0, -0.3))
    seq = leader.exchange(None)["seq"]
    with patch.object(leader.teleop, "tick", side_effect=RuntimeError("singular")):
        leader.step(DT)
        leader.step(DT)
    reply = leader.exchange(None)
    assert reply["joint_positions"] is None
    assert "singular" in reply["error"]
    assert reply["seq"] == seq  # a failing tick does not read as a fresh pose
    assert not leader.teleop.held
    moved = [30.0, *START[1:]]
    reply = leader.exchange(moved, owner="studio")  # the same reads carry on: still no pose
    assert reply["joint_positions"] is None and "singular" in reply["error"]
    _pause_reads(leader)  # teleoperation starts again
    reply = leader.exchange(moved, owner="studio")
    assert reply["error"] is None
    assert reply["seq"] > seq  # a new pose, not the one a reader kept from before
    np.testing.assert_allclose(reply["joint_positions"], moved, atol=1e-6)


def test_a_reader_never_keeps_a_pose_from_before_a_fault(rebot: tuple[HeadsetLeader, _FakeHeadset]) -> None:
    leader, headset = rebot
    leader.http_port = 0
    server = headset_leader._serve(leader)  # noqa: SLF001
    threading.Thread(target=server.serve_forever, daemon=True).start()
    reader = MuJoCoHeadsetLeader(http_port=server.server_address[1])
    try:
        reader.connect()
        reader.observe_follower(START)
        assert reader.get_observation().joint_positions[0] == pytest.approx(0.0)
        headset.hold((0.0, 1.0, -0.3))
        with patch.object(leader.teleop, "tick", side_effect=RuntimeError("singular")):
            leader.step(DT)
        reader.observe_follower([30.0, *START[1:]])
        with pytest.raises(ConnectionError, match="singular"):
            reader.get_observation()  # not the pose it read before the fault
        _pause_reads(leader)
        assert reader.get_observation().joint_positions[0] == pytest.approx(30.0)
    finally:
        reader.disconnect()
        server.shutdown()
        server.server_close()


def test_browser_pages_cannot_post_to_the_leader(rebot: tuple[HeadsetLeader, _FakeHeadset]) -> None:
    leader, _ = rebot
    leader.http_port = 0
    server = headset_leader._serve(leader)  # noqa: SLF001
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    body = json.dumps({"follower": START})
    try:
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
        cases = [
            ({"Content-Type": "application/json", "Origin": "https://untrusted.example"}, 403),
            ({"Content-Type": "text/plain"}, 415),  # a "simple" request a page may send without asking
            ({"Content-Type": "application/json", "Host": "evil.example:8097"}, 403),  # a rebound name
        ]
        for headers, status in cases:
            connection.request("POST", "/leader", body=body, headers=headers)
            response = connection.getresponse()
            response.read()
            assert response.status == status, headers
        assert leader.follower is None and leader.targets is None
        connection.request("POST", "/leader", body=body, headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        assert response.status == 400  # the reader must say who it is: the leader leases to one
        response.read()
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
        connection.request(
            "POST", "/leader", body=body, headers={"Content-Type": "application/json", "X-Leader-Owner": "studio"}
        )
        response = connection.getresponse()
        assert response.status == 200
        assert json.loads(response.read())["joint_positions"] is not None
    finally:
        server.shutdown()
        server.server_close()


def test_studio_hears_why_the_leader_serves_no_pose(rebot: tuple[HeadsetLeader, _FakeHeadset]) -> None:
    leader, _ = rebot
    leader.http_port = 0
    server = headset_leader._serve(leader)  # noqa: SLF001
    threading.Thread(target=server.serve_forever, daemon=True).start()
    reader = MuJoCoHeadsetLeader(http_port=server.server_address[1])
    other = MuJoCoHeadsetLeader(http_port=server.server_address[1])
    try:
        reader.connect()
        reader.observe_follower([0.0, 20.0, -90.0, 30.0, 0.0, 0.0, -100.0])
        with pytest.raises(ConnectionError, match="outside the rebot_b601 twin's range"):
            reader.get_observation()
        reader.observe_follower(START)
        reader.get_observation()
        other.connect()
        other.observe_follower(START)
        with pytest.raises(ConnectionError, match="HTTP 409: Another follower"):
            other.get_observation()
    finally:
        reader.disconnect()
        other.disconnect()
        server.shutdown()
        server.server_close()


def test_the_command_studio_runs_stops_the_arm_on_letting_go() -> None:
    from physicalai_mujoco_plugin.__main__ import _build_parser, headset_options  # noqa: PLC0415

    options = headset_options(_build_parser().parse_args(["headset", "--profile", "rebot_b601"]))
    assert (options.stop_on_release, options.gripper_takeover, options.joint_grabs) == (True, True, False)
    leader = HeadsetLeader("rebot_b601", options=options, xr_port=None, dashboard_port=None)
    leader._load()  # noqa: SLF001
    headset = _FakeHeadset()
    leader.xr = headset  # type: ignore[assignment]
    leader.exchange(START)
    headset.hold((0.0, 1.0, -0.3))
    _ticks(leader, 2)
    headset.hold((0.0, 1.25, -0.3))
    _ticks(leader, 1)
    headset.hold((0.0, 1.25, -0.3), squeeze=0.0)
    _ticks(leader, 1)
    stopped = _pose(leader)
    _ticks(leader, 30)
    np.testing.assert_allclose(_pose(leader), stopped, atol=1e-6)


def test_reading_the_pose_takes_posting_the_follower(rebot: tuple[HeadsetLeader, _FakeHeadset]) -> None:
    leader, _ = rebot
    leader.exchange(START, owner="studio")
    leader.http_port = 0
    server = headset_leader._serve(leader)  # noqa: SLF001
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=2)
        connection.request("GET", "/leader")
        reply = json.loads(connection.getresponse().read())
        assert reply["joint_names"] == leader.joint_names
        assert reply["joint_positions"] is None  # another reader can't lead a second follower with it
    finally:
        server.shutdown()
        server.server_close()


def test_a_gripper_in_metres_may_not_be_clipped_by_a_centimetre() -> None:
    leader, _ = _leader("trossen_wxai")
    start = leader.exchange(None)
    names = start["joint_names"]
    gripper = next(i for i, unit in enumerate(start["units"]) if unit == "metres")
    pose = [0.0] * len(names)
    pose[gripper] = 0.065  # past the twin's 45 mm
    reply = leader.exchange(pose)
    assert reply["joint_positions"] is None
    assert names[gripper] in reply["error"]


def test_a_resync_fault_names_the_arm_that_moved() -> None:
    leader, _ = _leader("so101", bimanual=True)
    names = leader.joint_names
    start = [0.0] * len(names)
    leader.exchange(start)
    _ticks(leader, 1)
    leader._free_since = dict.fromkeys(leader._free_since, time.monotonic() - 2.0)  # noqa: SLF001 - free a while
    moved = list(start)
    moved[names.index("right_shoulder_lift")] = 150.0  # beyond normalized ±100
    leader.exchange(moved)
    _ticks(leader, 1)
    fault = leader.exchange(None)["error"]
    assert fault is not None and "right_shoulder_lift" in fault


def test_the_leader_refuses_a_follower_in_other_units() -> None:
    from types import SimpleNamespace  # noqa: PLC0415

    reader = MuJoCoHeadsetLeader(follower_unit="normalized")
    reader.check_follower(SimpleNamespace(unit="normalized"))
    reader.check_follower(object())  # a driver that names no unit
    with pytest.raises(ValueError, match="set the follower to normalized"):
        reader.check_follower(SimpleNamespace(unit="degrees"))  # an SO-101 set to degrees


def test_a_still_hand_leaves_a_redundant_arm_where_it_is() -> None:
    leader, headset = _leader("franka_fr3")
    start = [30.0, 0.0, 0.0, -90.0, 0.0, 90.0, 45.0, 0.08]  # the first joint away from home
    leader.exchange(start, owner="studio")
    headset.hold((0.0, 1.0, -0.3))
    for _ in range(100):  # a second of the grip held and the hand still
        headset.hold((0.0, 1.0, -0.3))
        _ticks(leader, 1)
        leader.exchange(start, owner="studio")
    np.testing.assert_allclose(_pose(leader)[:7], start[:7], atol=0.5)  # no elbow drawn home


def test_a_leader_for_another_robot_on_the_port_is_refused(rebot: tuple[HeadsetLeader, _FakeHeadset]) -> None:
    leader, _ = rebot
    leader.http_port = 0
    server = headset_leader._serve(leader)  # noqa: SLF001
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    try:
        wrong = MuJoCoHeadsetLeader(http_port=port, expect={"profile": "trossen_wxai", "bimanual": False})
        with pytest.raises(ConnectionError, match="not the headset leader this robot names"):
            wrong.connect()  # same seven joint names, other units and gripper
        assert not wrong.is_connected()
        right = MuJoCoHeadsetLeader(
            http_port=port, expect={"service": "headset-leader", "profile": "rebot_b601", "bimanual": False}
        )
        right.connect()
        right.disconnect()
    finally:
        server.shutdown()
        server.server_close()


def test_a_restarted_leader_is_never_mistaken_for_the_last_one() -> None:
    first, _ = _leader()
    second, _ = _leader()
    servers = []
    for leader in (first, second):
        leader.http_port = 0
        servers.append(headset_leader._serve(leader))  # noqa: SLF001
        threading.Thread(target=servers[-1].serve_forever, daemon=True).start()
    reader = MuJoCoHeadsetLeader(http_port=servers[0].server_address[1])
    try:
        reader.connect()
        reader.observe_follower(START)
        assert reader.get_observation().joint_positions[0] == pytest.approx(0.0)
        # The leader restarts: the same port, a new process whose sequence counts from zero again.
        reader._conn = http.client.HTTPConnection("127.0.0.1", servers[1].server_address[1], timeout=1)  # noqa: SLF001
        reader.observe_follower([30.0, *START[1:]])
        assert reader.get_observation().joint_positions[0] == pytest.approx(30.0)
    finally:
        reader.disconnect()
        for server in servers:
            server.shutdown()
            server.server_close()


def test_a_reader_without_a_follower_gets_no_pose(rebot: tuple[HeadsetLeader, _FakeHeadset]) -> None:
    leader, _ = rebot
    leader.exchange(START, owner="a")
    leader.http_port = 0
    server = headset_leader._serve(leader)  # noqa: SLF001
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        for body in ('{"follower": null}', "{}", "[]"):
            connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=2)
            headers = {"Content-Type": "application/json", "X-Leader-Owner": "b"}
            connection.request("POST", "/leader", body=body, headers=headers)
            response = connection.getresponse()
            assert response.status == 400, body
            assert "joint_positions" not in json.loads(response.read())
    finally:
        server.shutdown()
        server.server_close()


def test_holding_one_arm_leaves_the_other_free_to_resync() -> None:
    leader, headset = _leader("openarm")
    names = leader.joint_names
    start = list(leader._public_targets())  # noqa: SLF001 - the twin's own home pose
    leader.exchange(start, owner="studio")
    headset.hold((0.0, 1.0, -0.3), side="left")
    _ticks(leader, 2)
    assert leader.teleop.held == frozenset({"openarm_left_ee_base_link"})
    right = "openarm_right_ee_base_link"
    leader._free_since[right] = time.monotonic() - 2.0  # noqa: SLF001 - free a while
    moved = list(start)
    moved[names.index("right_joint_1")] = 20.0  # someone moved the free right arm
    leader.exchange(moved, owner="studio")
    _ticks(leader, 1)
    assert _pose(leader)[names.index("right_joint_1")] == pytest.approx(20.0, abs=1e-6)
    assert leader.resyncs == 1
    assert leader.teleop.held == frozenset({"openarm_left_ee_base_link"})  # the left arm still held


def test_the_physicalai_openarm_leader_publishes_that_followers_joints_and_moves_from_its_pose() -> None:
    leader, headset = _leader("openarm_physicalai")
    names = leader.joint_names
    assert names[:8] == [
        "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow",
        "left_wrist_yaw", "left_wrist_pitch", "left_wrist_roll", "left_gripper",
    ]  # fmt: skip
    assert names[8:] == [name.replace("left_", "right_") for name in names[:8]]
    follower = [10.0, 5.0, 0.0, 60.0, 0.0, 0.0, 0.0, 30.0, -10.0, -5.0, 0.0, 60.0, 0.0, 0.0, 0.0, -30.0]
    leader.exchange(follower, owner="studio")
    _ticks(leader, 1)
    np.testing.assert_allclose(_pose(leader), follower, atol=1e-6)  # nothing held: the targets stay at the follower
    headset.hold((0.0, 1.0, -0.3), side="right")
    _ticks(leader, 2)
    assert leader.teleop.held == frozenset({"openarm_right_ee_base_link"})
    np.testing.assert_allclose(_pose(leader)[:8], follower[:8], atol=1e-6)  # the free left arm does not move


def test_in_front_each_hand_drives_the_arm_on_its_side_and_moves_as_seen_from_the_front() -> None:
    from physicalai_mujoco_plugin.__main__ import _build_parser, headset_options  # noqa: PLC0415

    options = headset_options(_build_parser().parse_args(["headset", "--profile", "openarm_physicalai", "--front"]))
    assert options.swap_sides and options.facing == pytest.approx(np.pi)
    with pytest.raises(SystemExit):  # one way to say where the operator stands
        _build_parser().parse_args(["headset", "--front", "--facing", "90"])
    leader = HeadsetLeader("openarm_physicalai", options=options, xr_port=None, dashboard_port=None)
    leader._load()  # noqa: SLF001
    headset = _FakeHeadset()
    leader.xr = headset  # type: ignore[assignment]
    follower = [10.0, 5.0, 0.0, 60.0, 0.0, 0.0, 0.0, 30.0, -10.0, -5.0, 0.0, 60.0, 0.0, 0.0, 0.0, -30.0]
    leader.exchange(follower, owner="studio")
    # WebXR: +x is the operator's right, -z ahead (toward the robot), +y up.
    headset.hold((0.3, 1.0, -0.3), side="right")
    _ticks(leader, 2)
    tele = leader.teleop
    assert tele.held == frozenset({"openarm_left_ee_base_link"})  # the right hand takes the robot's left arm
    assert set(tele.grab_state()["held"]) == {"right"}  # the page still hears about the hand that holds it
    arm = tele.arm("openarm_left_ee_base_link")
    assert arm is not None
    start = arm.target_pos.copy()
    headset.hold((0.3, 1.0, -0.35), side="right")  # 5 cm toward the robot
    _ticks(leader, 1)
    np.testing.assert_allclose(arm.target_pos - start, [-0.05, 0.0, 0.0], atol=1e-6)  # toward its base
    headset.hold((0.25, 1.0, -0.35), side="right")  # and 5 cm to the operator's left
    _ticks(leader, 1)
    np.testing.assert_allclose(arm.target_pos - start, [-0.05, -0.05, 0.0], atol=1e-6)  # the robot's -y


def test_the_leader_refuses_a_two_arm_follower_in_raw_ticks() -> None:
    so101 = pytest.importorskip("physicalai_so101_plugin")
    pair = so101.BimanualSO101(so101.SO101.uncalibrated("/dev/null"), so101.SO101.uncalibrated("/dev/null"))
    with pytest.raises(ValueError, match="set to ticks"):
        MuJoCoHeadsetLeader(follower_unit="normalized").check_follower(pair)


def test_a_reconnect_to_another_robot_s_leader_is_refused() -> None:
    wxai, _ = _leader("trossen_wxai")
    rebot, _ = _leader("rebot_b601")  # the same seven joint names; its gripper in degrees, not metres
    servers = []
    for leader in (wxai, rebot):
        leader.http_port = 0
        servers.append(headset_leader._serve(leader))  # noqa: SLF001
        threading.Thread(target=servers[-1].serve_forever, daemon=True).start()
    expect = {"service": "headset-leader", "profile": "trossen_wxai", "bimanual": False}
    reader = MuJoCoHeadsetLeader(http_port=servers[0].server_address[1], expect=expect)
    follower = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.02]
    try:
        reader.connect()
        reader.observe_follower(follower)
        assert reader.get_observation().joint_positions[-1] == pytest.approx(0.02)
        # The leader process dies and a reBot one takes the port; the reader reconnects by itself.
        reader._conn = http.client.HTTPConnection("127.0.0.1", servers[1].server_address[1], timeout=1)  # noqa: SLF001
        with pytest.raises(ConnectionError, match="not the headset leader this robot names"):
            reader.get_observation()
    finally:
        reader.disconnect()
        for server in servers:
            server.shutdown()
            server.server_close()


def test_the_leader_refuses_a_runtime_composite_in_raw_ticks() -> None:
    so101 = pytest.importorskip("physicalai_so101_plugin")
    from physicalai.robot.composite import CompositeRobot  # noqa: PLC0415

    pair = CompositeRobot({
        "left": so101.SO101.uncalibrated("/dev/null"),
        "right": so101.SO101.uncalibrated("/dev/null"),
    })
    with pytest.raises(ValueError, match="set to ticks"):
        MuJoCoHeadsetLeader(follower_unit="normalized").check_follower(pair)


def test_a_leader_that_names_no_process_is_refused_every_time() -> None:
    wxai, _ = _leader("trossen_wxai")
    rebot, _ = _leader("rebot_b601")
    rebot.epoch = None  # type: ignore[assignment] - an older leader, before epochs
    servers = []
    for leader in (wxai, rebot):
        leader.http_port = 0
        servers.append(headset_leader._serve(leader))  # noqa: SLF001
        threading.Thread(target=servers[-1].serve_forever, daemon=True).start()
    expect = {"service": "headset-leader", "profile": "trossen_wxai", "bimanual": False}
    reader = MuJoCoHeadsetLeader(http_port=servers[0].server_address[1], expect=expect)
    try:
        reader.connect()
        reader.observe_follower([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.02])
        reader.get_observation()
        reader._conn = http.client.HTTPConnection("127.0.0.1", servers[1].server_address[1], timeout=1)  # noqa: SLF001
        for _ in range(2):  # a refusal never leaves it trusted the next time
            with pytest.raises(ConnectionError, match="names no process"):
                reader.get_observation()
    finally:
        reader.disconnect()
        for server in servers:
            server.shutdown()
            server.server_close()


def _openarm(*, front: bool, macro: bool = False) -> tuple[HeadsetLeader, _FakeHeadset, list[float]]:
    """The OpenArm leader; ``macro=False`` puts the swirl back on the button (the tests of the swirl)."""
    from dataclasses import replace  # noqa: PLC0415

    from physicalai_mujoco_plugin.__main__ import _build_parser, headset_options  # noqa: PLC0415

    argv = ["headset", "--profile", "openarm_physicalai", *(["--front"] if front else [])]
    options = replace(headset_options(_build_parser().parse_args(argv)), macro=macro)
    leader = HeadsetLeader(
        "openarm_physicalai",
        options=options,
        xr_port=None,
        dashboard_port=None,
    )
    leader._load()  # noqa: SLF001
    headset = _FakeHeadset()
    leader.xr = headset  # type: ignore[assignment]
    follower = [10.0, 5.0, 0.0, 60.0, 0.0, 0.0, 0.0, 30.0, -10.0, -5.0, 0.0, 60.0, 0.0, 0.0, 0.0, -30.0]
    leader.exchange(follower, owner="studio")
    return leader, headset, follower


def test_the_swirl_button_is_on_the_hand_that_drives_the_left_arm() -> None:
    front, headset, _ = _openarm(front=True)
    headset.hold((0.3, 1.0, -0.3), side="left")
    _ticks(front, 1)
    assert headset.swirl == ("right", False)  # facing the robot: A on the right controller
    pour, headset, _ = _openarm(front=True, macro=True)
    headset.hold((0.3, 1.0, -0.3), side="left")
    _ticks(pour, 1)
    assert headset.swirl == ("right", False)  # the macro takes the same button
    behind, headset, _ = _openarm(front=False)
    headset.hold((0.3, 1.0, -0.3), side="left")
    _ticks(behind, 1)
    assert headset.swirl == ("left", False)  # behind it: X on the left controller
    rebot, _ = _leader()
    assert rebot.swirl_hand() is None  # no swirl for this robot: both buttons recenter


def test_the_swirl_plays_on_the_left_wrist_and_ends_where_it_started() -> None:
    leader, headset, follower = _openarm(front=True)
    headset.hold((0.3, 1.0, -0.3), side="right")  # the right hand holds the robot's left arm
    _ticks(leader, 2)
    tele = leader.teleop
    assert tele.held == frozenset({"openarm_left_ee_base_link"})
    start = _pose(leader)
    headset.presses = 1
    _ticks(leader, 1)
    assert tele.swirling and headset.swirl == ("right", True)
    assert tele.held == frozenset()  # the swirl lets go of the hand
    motion = tele.swirl_motion
    names = leader.joint_names
    wrist = [names.index(f"left_{joint}") for joint in ("wrist_yaw", "wrist_pitch", "wrist_roll")]
    still = [i for i in range(len(names)) if i not in wrist]
    peak = np.zeros(len(names))
    previous = start
    steps = int(motion.duration / DT) + 5
    for _ in range(steps):
        headset.hold((0.5, 1.2, -0.6), side="right")  # the hand moves and grips: ignored while it swirls
        _ticks(leader, 1)
        pose = _pose(leader)
        peak = np.maximum(peak, np.abs(pose - start))
        # Never faster than the leader's joint speed (degrees here), and only the left wrist moves.
        assert np.max(np.abs(pose - previous)[wrist]) <= np.degrees(leader.options.joint_speed) * DT + 1e-6
        np.testing.assert_allclose(pose[still], start[still], atol=1e-6)
        previous = pose
    assert not tele.swirling and headset.swirl == ("right", False)
    np.testing.assert_allclose(_pose(leader), start, atol=1e-6)  # back where it started
    _ticks(leader, 20)  # the grip still held: nothing grabs until it opens
    np.testing.assert_allclose(_pose(leader), start, atol=1e-6)
    headset.hold((0.5, 1.2, -0.6), side="right", squeeze=0.0)
    _ticks(leader, 1)
    headset.hold((0.5, 1.2, -0.6), side="right")
    _ticks(leader, 1)
    assert tele.held == frozenset({"openarm_left_ee_base_link"})  # a new grip takes it again
    assert peak[wrist[0]] > 20.0 and peak[wrist[2]] > 12.0  # wrist yaw and roll swing (degrees)
    _ = follower


def test_a_second_press_stops_the_swirl_early() -> None:
    leader, headset, _ = _openarm(front=True)
    headset.hold((0.3, 1.0, -0.3), side="left", squeeze=0.0)  # a session, nothing held
    _ticks(leader, 2)
    start = _pose(leader)
    headset.presses = 1
    _ticks(leader, 50)  # 0.5 s in
    assert leader.teleop.swirling
    headset.presses = 1
    ramp = leader.teleop.swirl_motion.ramp
    _ticks(leader, int(ramp / DT) + 3)
    assert not leader.teleop.swirling  # it faded out within one ramp, well before its full length
    np.testing.assert_allclose(_pose(leader), start, atol=1e-6)


def test_the_swirl_offsets_are_smooth_within_limits_and_end_at_zero() -> None:
    from physicalai_mujoco_plugin.swirl import OPENARM_SWIRL  # noqa: PLC0415

    motion = OPENARM_SWIRL.within(np.radians(142.0))
    speed, _ = motion.peaks()
    assert speed <= np.radians(142.0) * 1.01
    assert np.allclose(motion.offsets(0.0), 0.0)
    assert np.allclose(motion.offsets(motion.duration - 1e-4), 0.0, atol=1e-4)
    assert motion.offsets(motion.duration) is None
    stopped = [motion.offsets(t, stop_at=1.0) for t in np.arange(1.0, 1.0 + motion.ramp + 0.02, 0.001)]
    assert stopped[-1] is None
    tail = np.array([o for o in stopped if o is not None])
    assert np.max(np.abs(np.diff(tail, axis=0))) < np.radians(1.0)  # no jump when it stops


def test_the_swirl_stays_inside_a_joint_s_range() -> None:
    leader, headset, _ = _openarm(front=True)
    headset.hold((0.3, 1.0, -0.3), side="left", squeeze=0.0)  # a session, nothing held
    _ticks(leader, 2)
    arm = leader.teleop.swirl_arm
    index = leader.teleop._swirl_index  # noqa: SLF001
    yaw = arm.joints[index[0]]
    # Put the wrist yaw near its upper end, where the swirl's first swing would leave the range.
    targets = arm.channels.model_targets()
    channel = arm.joint_channels[index[0]]
    targets[channel] = arm.upper[index[0]] - np.radians(5.0)
    arm.channels.write_model_target(channel, targets[channel])
    leader.teleop.reset([arm])
    headset.presses = 1
    for _ in range(int(leader.teleop.swirl_motion.duration / DT) + 5):
        _ticks(leader, 1)
        assert arm.channels.model_targets()[channel] <= arm.upper[index[0]] + 1e-9, yaw


# ----------------------------------------------------------------------
# Recorded macro (swirl + pour)
# ----------------------------------------------------------------------


def _macro_columns(leader: HeadsetLeader) -> list[int]:
    return [leader.joint_names.index(joint) for joint in leader.teleop.macro.joints]


def _grippers(leader: HeadsetLeader) -> list[int]:
    return [i for i, name in enumerate(leader.joint_names) if "gripper" in name]


def test_the_macro_moves_to_its_start_replays_it_with_closed_grippers_and_hands_over() -> None:
    from physicalai_mujoco_plugin.macro import eased_clock  # noqa: PLC0415

    leader, headset, _ = _openarm(front=True, macro=True)
    headset.hold((0.3, 1.0, -0.3), side="right")  # the right hand holds the robot's left arm
    _ticks(leader, 2)
    tele = leader.teleop
    macro = tele.macro
    columns, grippers = _macro_columns(leader), _grippers(leader)
    headset.presses = 1
    _ticks(leader, 1)
    assert tele.swirling and tele.status()["pouring"] and headset.swirl == ("right", True)
    assert tele.held == frozenset()  # the macro lets go of the hand
    run = tele._macro  # noqa: SLF001
    approach = run.approach_s
    assert approach >= 2.0
    speed = np.degrees(leader.options.joint_speed) * DT
    previous = _pose(leader)
    for _ in range(int(approach / DT) - 1):
        headset.hold((0.5, 1.2, -0.6), side="right")  # the hand moves and grips: ignored
        _ticks(leader, 1)
        pose = _pose(leader)
        assert np.max(np.abs(pose[columns] - previous[columns])) <= speed + 1e-6  # within the joints' speed
        previous = pose
    _ticks(leader, 2)
    np.testing.assert_allclose(_pose(leader)[columns], macro.frames[0], atol=0.5)  # at the recording's start
    closed = np.array([arm.gripper.closed for arm in tele.arms if arm.gripper is not None])
    model = np.array([arm.channels.model_targets()[arm.gripper.channel] for arm in tele.arms if arm.gripper])
    np.testing.assert_allclose(model, closed, atol=1e-6)  # both grippers squeeze fully
    # Playback: the recorded frames, on the eased clock.
    played = 0.0
    while tele._macro is not None:  # noqa: SLF001
        headset.hold((0.5, 1.2, -0.6), side="right")
        _ticks(leader, 1)
        pose = _pose(leader)
        np.testing.assert_allclose(pose[grippers], previous[grippers], atol=1e-6)  # and stay closed
        played = tele._macro.t - approach if tele._macro is not None else played  # noqa: SLF001
        clock = eased_clock(played, macro.duration)
        if tele._macro is not None and clock is not None:  # noqa: SLF001
            np.testing.assert_allclose(pose[columns], macro.at(clock), atol=1e-3)
    assert not tele.swirling and headset.swirl == ("right", False)
    end = _pose(leader)
    np.testing.assert_allclose(end[columns], macro.frames[-1], atol=1e-3)  # stops at the end of the pour
    np.testing.assert_allclose(end[grippers], previous[grippers], atol=1e-6)  # grippers still closed
    headset.hold((0.5, 1.2, -0.6), side="right")  # the grip still held takes the arm at once
    _ticks(leader, 1)
    assert tele.held == frozenset({"openarm_left_ee_base_link"})
    np.testing.assert_allclose(_pose(leader), end, atol=1e-3)  # from where the hand is: no jump
    headset.hold((0.5, 1.25, -0.6), side="right")
    _ticks(leader, 10)
    assert np.max(np.abs(_pose(leader)[columns] - end[columns])) > 0.1  # and the hand drives it


def test_a_second_press_stops_the_macro_where_it_is() -> None:
    leader, headset, _ = _openarm(front=True, macro=True)
    headset.hold((0.3, 1.0, -0.3), side="left", squeeze=0.0)
    _ticks(leader, 2)
    headset.presses = 1
    _ticks(leader, 80)
    assert leader.teleop.status()["pouring"]
    headset.presses = 1
    _ticks(leader, 1)
    held = _pose(leader)
    assert not leader.teleop.swirling
    _ticks(leader, 30)
    np.testing.assert_allclose(_pose(leader), held, atol=1e-6)  # it holds there


def test_the_macro_refuses_to_start_far_from_its_first_frame() -> None:
    leader, headset, _ = _openarm(front=True, macro=True)
    headset.hold((0.3, 1.0, -0.3), side="left", squeeze=0.0)
    _ticks(leader, 2)
    tele = leader.teleop
    column = tele._macro_columns[3]  # noqa: SLF001 - the left elbow
    arm = column.arm
    channel = arm.joint_channels[column.joint]
    first = tele._macro_frames[0][3]  # noqa: SLF001
    far = first - np.radians(100.0)
    arm.channels.write_model_target(channel, max(far, arm.lower[column.joint]))
    tele.reset([arm])
    if abs(arm.channels.model_targets()[channel] - first) <= np.radians(90.0):
        pytest.skip("the elbow's range does not reach 90 degrees from the macro's start")
    _ticks(leader, 1)
    start = _pose(leader)
    headset.presses = 1
    _ticks(leader, 5)
    assert not tele.swirling and tele.macro_refusals == 1 and headset.refused == 1
    np.testing.assert_allclose(_pose(leader), start, atol=1e-6)


def test_the_macro_clock_and_approach_stay_within_the_speed() -> None:
    from physicalai_mujoco_plugin.macro import approach_duration, eased_clock, load_macro, min_jerk  # noqa: PLC0415

    macro = load_macro("openarm_pour")
    assert macro.frames.shape[1] == 14 and macro.fps == 30.0
    assert macro.peak_speed() <= 0.95 * 150.0  # the recording plays at its own pace within the leader's speed
    times = np.arange(0.0, macro.duration + 1.0, 0.001)
    clock = np.array([c if (c := eased_clock(t, macro.duration)) is not None else np.nan for t in times])
    pace = np.diff(clock) / 0.001
    assert np.nanmax(pace) <= 1.0 + 1e-6 and pace[0] < 0.01  # starts at rest, never faster than recorded
    assert eased_clock(macro.duration + 0.4, macro.duration) is None
    distance, speed = np.radians(80.0), np.radians(140.0)
    duration = approach_duration(distance, speed)
    s = np.arange(0.0, 1.0, 0.0005)
    peak = np.max(np.diff([min_jerk(x) for x in s]) / (0.0005 * duration)) * distance
    assert peak <= speed * 1.001 and duration >= 2.0
