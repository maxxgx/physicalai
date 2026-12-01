# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The headset leader's dashboard (viser): a ghost arm at the targets over the measured arm, the controllers, figures.

The ghost is the arm at the leader's joint targets, see-through; the solid arm is at the follower's
measured joints as Studio last reported them, so the gap between the two is the follower's lag. Each
controller shows as a small frame where the leader maps it in the robot's world, with a ball that
turns orange while its grip holds an arm. The panel lists the headset's sample rate, its longest
gap and the WebSocket round trip, how often Studio reads the leader, the loop's rate and slowest
tick, and the follower's tracking error and estimated lag. Below it, a chart of the last minute's
latencies (the worst per half second) and a table of their percentiles.
"""

# MuJoCo model/data attributes are supplied by the C extension at runtime.
# pyrefly: ignore-errors [missing-attribute]

from __future__ import annotations

import socket
import threading
import time
from typing import TYPE_CHECKING, Any

import numpy as np

from physicalai_mujoco_plugin.headset_leader import place
from physicalai_mujoco_plugin.latency import SERIES
from physicalai_mujoco_plugin.studio_urdf import quat_to_matrix
from physicalai_mujoco_plugin.xr_scene import geom_color, geom_mesh, shown

if TYPE_CHECKING:
    from physicalai_mujoco_plugin.headset_leader import HeadsetLeader

POSE_HZ = 30.0
PANEL_HZ = 4.0
LATENCY_TABLE_WINDOW = "minute"
GHOST_COLOR = (0, 160, 255)
GHOST_OPACITY = 0.45
IDLE_COLOR = (170, 170, 170)
HELD_COLOR = (255, 150, 40)
CHART_HZ = 2.0
CHART_BIN_S = 0.5
SERIES_COLORS = {
    "headset_rtt": "#2a78d6",
    "headset_gap": "#eb6834",
    "studio_gap": "#1baf7a",
    "follower_lag": "#eda100",
    "controller_to_studio": "#e87ba4",
}
"""Fixed per series, so a series that has no samples yet never repaints the others."""
DARK_SERIES_COLORS = {
    "headset_rtt": "#3987e5",
    "headset_gap": "#d95926",
    "studio_gap": "#199e70",
    "follower_lag": "#c98500",
    "controller_to_studio": "#d55181",
}
"""The same hues stepped for the dark surface of the ``studio`` theme."""


def _figure(value: float | None, unit: str, digits: int = 0) -> str:
    return "-" if value is None else f"{value:.{digits}f} {unit}"


def _headset_line(xr: dict[str, Any]) -> str:
    if not xr:
        return "off"
    if xr.get("session"):
        return "tracking " + (" and ".join(xr.get("controllers") or []) or "no controllers")
    return "page open, press Start" if xr.get("connected") else "page not open"


def _percentiles(figures: dict[str, float] | None) -> str:
    if not figures:
        return "-"
    return f"{figures['p50']:.0f} ms (p95 {figures['p95']:.0f} ms)"


def panel_markdown(status: dict[str, Any]) -> str:
    """Return the dashboard's status as Markdown: what the operator needs to know, briefly.

    Returns:
        The panel text.
    """
    xr = status.get("xr") or {}
    usb = status.get("usb")
    latency = status.get("latency") or {}
    arms = (status.get("teleop") or {}).get("arms") or []
    held = ", ".join(arm["name"] for arm in arms if arm.get("held")) or "none"
    lines = [f"**Stopped:** {status['fault']}"] if status.get("fault") else []
    if (status.get("teleop") or {}).get("pouring"):
        lines.append("**Pouring** (press the button again to stop and hold)")
    elif (status.get("teleop") or {}).get("swirling"):
        lines.append("**Swirling** (press the swirl button again to stop)")
    lines.append(f"**Headset:** {_headset_line(xr)}")
    if usb is not None:
        lines.append(f"**Cable:** {usb['text']}" + (f", open {usb['url']}" if usb["state"] == "connected" else ""))
    if (usb is None or usb["state"] != "connected") and xr.get("urls"):
        lines.append(f"**Wi-Fi:** open {xr['urls'][0]} (code {xr.get('code')})")
    if status.get("ready"):
        lines.append(
            f"**Studio:** controls at {_figure(status.get('studio_hz'), 'Hz')}, "
            f"controller to Studio {_percentiles(latency.get('controller_to_studio'))}"
        )
    else:
        lines.append("**Studio:** waiting for teleoperation to start")
    lines.append(
        f"**Arm:** held by {held}, {_figure(status.get('tracking_error_deg'), '°', 1)} from the targets, "
        f"lag {_figure(status.get('lag_ms'), 'ms')}"
    )
    return "\n\n".join(lines)


def details_markdown(status: dict[str, Any]) -> str:
    """Return the figures behind the status, for the details folder.

    Returns:
        The text.
    """
    headset = status.get("headset") or {}
    return "\n\n".join([
        (
            f"Headset samples {_figure(headset.get('rate_hz'), 'Hz')}, longest gap "
            f"{_figure(headset.get('max_gap_ms'), 'ms')}, round trip {_figure(headset.get('rtt_ms'), 'ms')}"
        ),
        (
            f"Leader {_figure(status.get('loop_hz'), 'Hz')}, "
            f"slowest tick {_figure(status.get('tick_ms_max'), 'ms', 1)}, resyncs {status.get('resyncs', 0)}"
        ),
    ])


def latency_markdown(latency: dict[str, Any]) -> str:
    """Return the latency percentiles over the last minute as a Markdown table.

    Returns:
        The table, one row per series.
    """
    rows = [
        f"**Latency, last {LATENCY_TABLE_WINDOW}**",
        "",
        "| | p50 | p95 | p99 | max | n |",
        "|---|--:|--:|--:|--:|--:|",
    ]
    for name, label in SERIES.items():
        figures = latency.get(name)
        if not figures:
            rows.append(f"| {label} | - | - | - | - | 0 |")
            continue
        cells = " | ".join(f"{figures[key]:.1f}" for key in ("p50", "p95", "p99", "max"))
        rows.append(f"| {label} | {cells} | {int(figures['n'])} |")
    rows.extend((
        "",
        (
            "Milliseconds. Controller to Studio: how old the controller pose is when Studio reads it, its way from "
            "the headset included. Gaps are between consecutive frames or reads; lag is how far the follower trails."
        ),
    ))
    return "\n".join(rows)


class Dashboard:
    """The viser server and the thread that keeps it current."""

    def __init__(self, leader: HeadsetLeader, host: str, port: int, *, theme: str = "default") -> None:
        """Configure the dashboard of *leader* on *host*:*port* (started by :meth:`start`).

        Port 0 takes a free port; viser takes the next free one when *port* is taken. *theme*
        ``studio`` is dark and without viser's share button, for embedding in Studio.
        """
        self.leader = leader
        self.host, self.port = host, port
        self.theme = theme
        self._details: Any = None
        self._server: Any = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._ghost: dict[int, Any] = {}
        self._measured: dict[int, Any] = {}
        self._controllers: dict[str, tuple[Any, Any]] = {}
        self._tools: list[Any] = []
        self._panel: Any = None
        self._latency_table: Any = None
        self._chart: Any = None
        self._data: Any = None

    def start(self) -> None:
        """Start serving and updating.

        Raises:
            RuntimeError: If the leader has not loaded its model yet.
        """
        import mujoco  # noqa: PLC0415
        import viser  # noqa: PLC0415
        from loguru import logger  # noqa: PLC0415

        sim, teleop = self.leader.sim, self.leader.teleop
        if sim is None or teleop is None:
            msg = "Start the headset leader before its dashboard"
            raise RuntimeError(msg)
        server = viser.ViserServer(host=self.host, port=self.port or _free_port(self.host), verbose=False)
        self._server = server
        self.port = server.get_port()
        if self.theme == "studio":
            server.gui.configure_theme(show_share_button=False, dark_mode=True)
        self._data = mujoco.MjData(sim.model)
        server.scene.add_grid("/grid", width=2.0, height=2.0, cell_size=0.1, position=(0.0, 0.0, 0.0))
        roots = set(sim.robot_roots)
        bodies = [body for body in range(1, sim.model.nbody) if int(sim.model.body_rootid[body]) in roots]
        for body in bodies:
            self._ghost[body] = self._add_body(f"/target/b{body}", body, ghost=True)
            self._measured[body] = self._add_body(f"/measured/b{body}", body, ghost=False)
        for side in ("left", "right"):
            frame = server.scene.add_frame(f"/controllers/{side}", axes_length=0.06, axes_radius=0.004, visible=False)
            ball = server.scene.add_icosphere(f"/controllers/{side}/grip", radius=0.012, color=IDLE_COLOR)
            self._controllers[side] = (frame, ball)
        self._tools = [
            server.scene.add_icosphere(f"/tools/{index}", radius=0.01, color=GHOST_COLOR)
            for index in range(len(teleop.arms))
        ]
        self._panel = server.gui.add_markdown("Starting…")
        self._add_latency(server)
        if self.leader.record_path is not None:
            from physicalai_mujoco_plugin.headset_tuning import add_tuning_gui  # noqa: PLC0415

            add_tuning_gui(server, self.leader)
        yaw = teleop.view.yaw
        ahead, left = np.array([np.cos(yaw), np.sin(yaw), 0.0]), np.array([-np.sin(yaw), np.cos(yaw), 0.0])
        bases = np.array([sim.data.xpos[root] for root in sim.robot_roots])
        middle = bases.mean(axis=0) + 0.15 * ahead + np.array([0.0, 0.0, 0.2])
        # Behind the operator's right shoulder, looking over the arms.
        camera = middle - 0.75 * ahead - 0.4 * left + np.array([0.0, 0.0, 0.35])

        server.initial_camera.position = camera
        server.initial_camera.look_at = middle
        server.initial_camera.up = (0.0, 0.0, 1.0)

        self._thread = threading.Thread(target=self._loop, name="headset-dashboard", daemon=True)
        self._thread.start()
        logger.info("Headset leader dashboard: http://{}:{}", self.host, self.port)

    def _add_latency(self, server: Any) -> None:  # noqa: ANN401 - viser's server
        from viser import uplot  # noqa: PLC0415

        colors = DARK_SERIES_COLORS if self.theme == "studio" else SERIES_COLORS
        seconds, values = self.leader.latency.binned(CHART_BIN_S)
        series = [uplot.Series(label="seconds ago")]
        series += [
            uplot.Series(label=label, stroke=colors[name], width=2, spanGaps=True) for name, label in SERIES.items()
        ]
        with server.gui.add_folder("Latency details", expand_by_default=False):
            self._details = server.gui.add_markdown("")
            self._chart = server.gui.add_uplot(
                data=(seconds, *_plotted(values)),
                series=tuple(series),
                title="Latency, ms (worst per 0.5 s, log scale)",
                scales={"x": uplot.Scale(time=False, auto=True), "y": uplot.Scale(distr=3, log=10, auto=True)},
                axes=(uplot.Axis(label="seconds ago"), uplot.Axis(label="ms")),
                legend=uplot.Legend(show=True, live=True),
                aspect=1.4,
            )
            self._latency_table = server.gui.add_markdown(latency_markdown({}))

    def stop(self) -> None:
        """Stop updating and serving."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._server is not None:
            self._server.stop()

    def _add_body(self, name: str, body: int, *, ghost: bool) -> Any:  # noqa: ANN401
        """Add one body's shown geoms under a frame named *name*, merged by colour.

        Returns:
            The body's frame handle.
        """
        model = self.leader.sim.model  # type: ignore[union-attr]
        frame = self._server.scene.add_frame(name, show_axes=False)
        groups: dict[tuple[float, ...], list[tuple[np.ndarray, np.ndarray]]] = {}
        for geom in range(model.ngeom):
            if int(model.geom_bodyid[geom]) != body or not shown(model, geom):
                continue
            mesh = geom_mesh(model, geom)
            if mesh is None:
                continue
            positions, _, triangles = mesh
            # macOS's Accelerate warns spuriously on some small float products; a bad mesh is skipped below.
            with np.errstate(all="ignore"):
                vertices = positions @ quat_to_matrix(model.geom_quat[geom]).T + model.geom_pos[geom]
            if not np.isfinite(vertices).all():
                continue
            color = tuple(round(float(c), 3) for c in geom_color(model, geom)[:3])
            groups.setdefault(color, []).append((vertices, triangles))
        for index, (color, parts) in enumerate(groups.items()):
            offsets = np.cumsum([0] + [len(vertices) for vertices, _ in parts[:-1]])
            vertices = np.concatenate([vertices for vertices, _ in parts]).astype(np.float32)
            faces = np.concatenate([triangles + offset for (_, triangles), offset in zip(parts, offsets, strict=True)])
            self._server.scene.add_mesh_simple(
                f"{name}/m{index}",
                vertices,
                faces.astype(np.uint32),
                color=GHOST_COLOR if ghost else tuple(int(255 * c) for c in color),
                opacity=GHOST_OPACITY if ghost else None,
                cast_shadow=False,
                receive_shadow=False,
            )
        return frame

    def _loop(self) -> None:
        import mujoco  # noqa: PLC0415

        leader = self.leader
        sim, teleop = leader.sim, leader.teleop
        next_panel = next_chart = 0.0
        while not self._stop.wait(1.0 / POSE_HZ):
            with leader.lock:
                ghost = {body: (sim.data.xpos[body].copy(), sim.data.xquat[body].copy()) for body in self._ghost}  # type: ignore[union-attr]
                follower = None if leader.follower is None else leader.follower.copy()
                controllers = dict(leader.controllers)
                held = set(teleop.grab_state()["held"])  # type: ignore[union-attr]
                tools = [arm.target_pos.copy() for arm in teleop.arms]  # type: ignore[union-attr]
                status = leader.status() if time.monotonic() >= next_panel else None
            measured = None
            if follower is not None:
                offset = 0
                for channels in sim.channels:  # type: ignore[union-attr]
                    place(channels, self._data.qpos, follower[offset : offset + len(channels)])
                    offset += len(channels)
                mujoco.mj_kinematics(sim.model, self._data)  # type: ignore[union-attr]
                measured = {body: (self._data.xpos[body], self._data.xquat[body]) for body in self._measured}
            self._update(ghost, measured, controllers, held, tools)
            if status is not None:
                self._panel.content = panel_markdown(status)
                self._latency_table.content = latency_markdown(status.get("latency") or {})
                self._details.content = details_markdown(status)
                next_panel = time.monotonic() + 1.0 / PANEL_HZ
            if time.monotonic() >= next_chart:
                seconds, values = leader.latency.binned(CHART_BIN_S)
                self._chart.data = (seconds, *_plotted(values))
                next_chart = time.monotonic() + 1.0 / CHART_HZ

    def _update(
        self,
        ghost: dict[int, tuple[np.ndarray, np.ndarray]],
        measured: dict[int, tuple[np.ndarray, np.ndarray]] | None,
        controllers: dict[str, Any],
        held: set[str],
        tools: list[np.ndarray],
    ) -> None:
        import mujoco  # noqa: PLC0415

        with self._server.atomic():
            for body, (position, wxyz) in ghost.items():
                self._ghost[body].position, self._ghost[body].wxyz = position, wxyz
            for body, frame in self._measured.items():
                frame.visible = measured is not None
                if measured is not None:
                    frame.position, frame.wxyz = measured[body]
            for side, (frame, ball) in self._controllers.items():
                controller = controllers.get(side)
                frame.visible = controller is not None
                if controller is not None:
                    wxyz = np.zeros(4)
                    mujoco.mju_mat2Quat(wxyz, np.asarray(controller.rotation, dtype=np.float64).reshape(9))
                    frame.position, frame.wxyz = controller.position, wxyz
                    ball.color = HELD_COLOR if side in held else IDLE_COLOR
            for handle, position in zip(self._tools, tools, strict=True):
                handle.position = position


def _free_port(host: str) -> int:
    with socket.socket() as probe:
        probe.bind((host, 0))
        return int(probe.getsockname()[1])


def _plotted(values: dict[str, np.ndarray]) -> list[np.ndarray]:
    """Return the series in ``SERIES`` order, floored at a tenth of a millisecond for the log scale."""
    return [np.maximum(values[name], 0.1) for name in SERIES]  # NaN (no sample yet) stays NaN


__all__ = ["Dashboard", "details_markdown", "latency_markdown", "panel_markdown"]
