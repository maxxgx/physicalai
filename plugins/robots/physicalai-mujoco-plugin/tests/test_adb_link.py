# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The headset's USB link: adb forwards the page to a headset that allowed USB debugging, and keeps it there."""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING
from unittest.mock import patch

from physicalai_mujoco_plugin.adb_link import AdbDevice, AdbLink, parse_devices, pick_headset

if TYPE_CHECKING:
    from collections.abc import Sequence

QUEST = "1WMHHB60WD1371         device usb:1048576X product:hollywood model:Quest_2 device:hollywood transport_id:1"


class _FakeAdb:
    """adb with one headset whose state the test sets, recording the commands it gets."""

    def __init__(self, listing: str) -> None:
        self.listing = listing
        self.reversed: set[str] = set()
        self.commands: list[list[str]] = []

    def __call__(self, argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        argv = list(argv)
        self.commands.append(argv)
        out = ""
        if argv[1:] == ["devices", "-l"]:
            out = f"List of devices attached\n{self.listing}\n"
        elif argv[3:] == ["reverse", "--list"]:
            out = "".join(f"UsbFfs {rule}\n" for rule in sorted(self.reversed))
        elif argv[3] == "reverse":
            self.reversed.add(f"{argv[4]} {argv[5]}")
        return subprocess.CompletedProcess(argv, 0, out, "")

    def sent(self, *words: str) -> int:
        return sum(1 for command in self.commands if all(word in command for word in words))


def test_adb_devices_lines_name_the_headset() -> None:
    devices = parse_devices(f"* daemon started successfully\nList of devices attached\n{QUEST}\nABC unauthorized usb:1\n")
    assert devices == [AdbDevice("1WMHHB60WD1371", "device", "Quest 2"), AdbDevice("ABC", "unauthorized", "")]
    assert pick_headset(devices) == devices[0]
    assert pick_headset(devices[1:]) == devices[1]  # an unauthorized headset shows no model yet
    assert pick_headset([AdbDevice("A", "device", "Pixel 8"), AdbDevice("B", "device", "Pixel 9")]) is None


def test_the_link_waits_for_usb_debugging_then_forwards_and_opens_the_page() -> None:
    adb = _FakeAdb("")
    page_open = False
    link = AdbLink(8443, page_connected=lambda: page_open, adb="adb", run=adb)
    assert link.check() == "no_headset"
    adb.listing = "1WMHHB60WD1371 unauthorized usb:1"
    assert link.check() == "unauthorized"
    assert "allow USB debugging" in str(link.status()["text"])
    adb.listing = QUEST
    assert link.check() == "connected"
    assert adb.reversed == {"tcp:8443 tcp:8443"}
    assert adb.sent("com.oculus.vrpowermanager.prox_close") == 1  # tracking runs with the headset off the face
    assert adb.sent("android.intent.action.VIEW", "https://localhost:8443/") == 1
    assert link.status() == {
        "state": "connected",
        "text": "connected over USB",
        "device": "Quest 2",
        "url": "https://localhost:8443/",
    }
    page_open = True
    link.check()
    link.check()
    assert adb.sent("reverse", "tcp:8443", "tcp:8443") == 1  # set up once while it holds
    assert adb.sent("android.intent.action.VIEW") == 1  # the page opens once


def test_the_link_sets_up_again_after_the_cable_or_adb_dropped_it() -> None:
    adb = _FakeAdb(QUEST)
    link = AdbLink(8443, page_connected=lambda: False, adb="adb", run=adb)
    link.check()
    adb.reversed.clear()  # adb's server restarted: the forwarding is gone
    link.check()
    assert adb.reversed == {"tcp:8443 tcp:8443"}
    assert adb.sent("reverse", "tcp:8443", "tcp:8443") == 2
    adb.listing = ""  # unplugged
    assert link.check() == "no_headset"
    adb.listing = QUEST
    link.check()
    assert adb.sent("android.intent.action.VIEW") == 2  # back on the cable: the page opens again
    assert adb.sent("com.oculus.vrpowermanager.prox_close") == 3


def test_without_adb_the_link_says_how_to_install_it() -> None:
    with patch("physicalai_mujoco_plugin.adb_link.find_adb", return_value=None):
        link = AdbLink(8443, run=_FakeAdb(QUEST))
        assert link.check() == "no_adb"
    assert "apt install adb" in str(link.status()["text"])
