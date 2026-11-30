# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The headset's USB cable link: adb forwards the headset page to the headset and keeps it there.

Over a USB cable the headset reaches the page as ``https://localhost:<port>/`` through
``adb reverse``, with lower and steadier latency than Wi-Fi. :class:`AdbLink` watches ``adb devices``
and, for a headset that allowed USB debugging, forwards the page's port, keeps tracking on with the
headset off the face (the proximity sensor reads "worn"), and opens the page in the headset's browser
when no page is connected. It does all of it again after the cable or adb reconnects.

The headset asks "Allow USB debugging?" itself, the first time a computer's adb talks to it;
:meth:`AdbLink.status` says when it waits for that.
"""

from __future__ import annotations

import os
import shutil
import subprocess  # noqa: S404 - runs adb with fixed arguments  # nosec B404
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from loguru import logger

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

AdbState = Literal["no_adb", "no_headset", "unauthorized", "connected"]
POLL_S = 2.0
"""How often the link checks the headset and the forwarding."""
ADB_TIMEOUT_S = 5.0
BROWSER = "com.oculus.browser"
PROXIMITY_WORN = "com.oculus.vrpowermanager.prox_close"
"""Broadcast that makes the headset act worn until it sleeps: tracking runs with it around the neck."""
ADB_PLACES = (
    "/opt/homebrew/bin/adb",
    "/usr/local/bin/adb",
    "~/Library/Android/sdk/platform-tools/adb",
    "~/Android/Sdk/platform-tools/adb",
    "/usr/bin/adb",
)
INSTALL_HINT = "install adb: brew install --cask android-platform-tools (macOS), sudo apt install adb (Ubuntu)"
STATE_TEXT: dict[str, str] = {
    "no_adb": f"adb not found; {INSTALL_HINT}",
    "no_headset": "no headset on USB: connect it with a data cable and turn on its developer mode",
    "unauthorized": 'put the headset on and allow USB debugging (tick "Always allow from this computer")',
    "connected": "connected over USB",
}


@dataclass(frozen=True)
class AdbDevice:
    """One line of ``adb devices -l``."""

    serial: str
    state: str
    """``device`` once authorized, ``unauthorized`` while the headset asks, ``offline``..."""
    model: str = ""


def find_adb() -> str | None:
    """Return the adb executable: on ``PATH``, else where the platform tools usually go; ``None`` if missing."""
    found = shutil.which("adb")
    if found:
        return found
    for place in ADB_PLACES:
        path = Path(place).expanduser()
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    return None


def parse_devices(text: str) -> list[AdbDevice]:
    """Return the devices in ``adb devices -l`` output.

    Returns:
        The devices, in the listed order.
    """
    devices = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 2 or line.startswith(("List of devices", "*")):  # noqa: PLR2004
            continue
        model = next((part.split(":", 1)[1] for part in parts[2:] if part.startswith("model:")), "")
        devices.append(AdbDevice(parts[0], parts[1], model.replace("_", " ")))
    return devices


def pick_headset(devices: Sequence[AdbDevice]) -> AdbDevice | None:
    """Return the Quest among *devices*, else the only device, else ``None``.

    An unauthorized device shows no model, so a lone one counts as the headset.

    Returns:
        The headset, or ``None``.
    """
    quests = [device for device in devices if "quest" in device.model.lower()]
    if quests:
        return quests[0]
    return devices[0] if len(devices) == 1 else None


def _run(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 - adb with arguments built here  # nosec B603
        list(argv), capture_output=True, text=True, timeout=ADB_TIMEOUT_S, check=False
    )


class AdbLink:
    """Keeps a headset on USB forwarding the page's port, tracking off the face, and on the page."""

    def __init__(
        self,
        port: int,
        *,
        page_connected: Callable[[], bool] | None = None,
        adb: str | None = None,
        run: Callable[[Sequence[str]], subprocess.CompletedProcess[str]] = _run,
    ) -> None:
        """Forward *port* to the headset; *page_connected* says whether a page is open (to not open another).

        Args:
            port: The headset page's HTTPS port, forwarded to the same port on the headset.
            page_connected: Returns whether a headset page is connected; ``None``: never open the page.
            adb: The adb executable; ``None`` finds it.
            run: Runs one adb command (tests replace it).
        """
        self.port = port
        self._page_connected = page_connected
        self._adb = adb if adb is not None else find_adb()
        self._run = run
        self._lock = threading.Lock()
        self._state: AdbState = "no_adb" if self._adb is None else "no_headset"
        self._device: AdbDevice | None = None
        self._ready: str | None = None
        """Serial of the headset the forwarding was last set up for."""
        self._opened: str | None = None
        """Serial of the headset the page was last opened on."""
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        """The address the headset opens the page at over the cable."""
        return f"https://localhost:{self.port}/"

    def start(self) -> None:
        """Check now, then every ``POLL_S`` on a thread."""
        self.check()
        self._thread = threading.Thread(target=self._loop, name="adb-link", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop checking (the forwarding stays until adb or the cable drops it)."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=ADB_TIMEOUT_S)

    def status(self) -> dict[str, str | None]:
        """Return the link's state, what it means for the operator, the headset and the page's address.

        Returns:
            ``state``, ``text``, ``device`` (its model) and ``url``.
        """
        with self._lock:
            state, device = self._state, self._device
        return {
            "state": state,
            "text": STATE_TEXT[state],
            "device": device.model or device.serial if device is not None else None,
            "url": self.url,
        }

    def _loop(self) -> None:
        while not self._stop.wait(POLL_S):
            try:
                self.check()
            except Exception:  # noqa: BLE001 - keep watching
                logger.exception("Checking the headset's USB link failed")

    def check(self) -> AdbState:
        """Look at the headset once and set up what is missing.

        Returns:
            The link's state.
        """
        if self._adb is None:
            self._adb = find_adb()
            if self._adb is None:
                return self._set("no_adb", None)
        try:
            listing = self._run([self._adb, "devices", "-l"])
        except (OSError, subprocess.TimeoutExpired) as error:
            logger.warning("adb devices failed: {}", error)
            return self._set("no_headset", None)
        device = pick_headset(parse_devices(listing.stdout))
        if device is None or device.state != "device":
            self._ready = self._opened = None  # set it all up again, and open the page, once it is back
            return self._set(
                "unauthorized" if device is not None and device.state == "unauthorized" else "no_headset", device
            )
        if self._ready != device.serial or not self._forwarded(device):
            self._set_up(device)
        if self._page_connected is not None and not self._page_connected() and self._opened != device.serial:
            self._open_page(device)
        return self._set("connected", device)

    def _set(self, state: AdbState, device: AdbDevice | None) -> AdbState:
        with self._lock:
            changed = state != self._state
            self._state, self._device = state, device
        if changed:
            logger.info("Headset USB link: {}", STATE_TEXT[state])
        return state

    def _adb_on(self, device: AdbDevice, *argv: str) -> subprocess.CompletedProcess[str]:
        return self._run([self._adb or "adb", "-s", device.serial, *argv])

    def _forwarded(self, device: AdbDevice) -> bool:
        listing = self._adb_on(device, "reverse", "--list")
        return f"tcp:{self.port} tcp:{self.port}" in listing.stdout

    def _set_up(self, device: AdbDevice) -> None:
        """Forward the page's port and keep tracking on off the face."""
        forward = self._adb_on(device, "reverse", f"tcp:{self.port}", f"tcp:{self.port}")
        if forward.returncode != 0:
            logger.warning("adb reverse failed: {}", (forward.stderr or forward.stdout).strip())
            return
        self._adb_on(device, "shell", "am", "broadcast", "-a", PROXIMITY_WORN)
        self._ready = device.serial
        logger.info("Headset USB link: {} opens {}", device.model or device.serial, self.url)

    def _open_page(self, device: AdbDevice) -> None:
        """Open the page in the headset's browser, once per headset connection."""
        opened = self._adb_on(
            device, "shell", "am", "start", "-a", "android.intent.action.VIEW", "-d", self.url, BROWSER
        )
        if opened.returncode == 0:
            self._opened = device.serial


__all__ = ["STATE_TEXT", "AdbDevice", "AdbLink", "AdbState", "find_adb", "parse_devices", "pick_headset"]
