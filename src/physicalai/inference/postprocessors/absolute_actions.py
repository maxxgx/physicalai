# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Convert denormalized action offsets to absolute joint positions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from typing_extensions import override

from physicalai.inference.constants import ACTION
from physicalai.inference.postprocessors.base import StatePostprocessor

if TYPE_CHECKING:
    from collections.abc import Sequence

_BATCHED_ACTION_NDIM = 3


class AbsoluteActionsPostprocessor(StatePostprocessor):
    """Add the same raw joint state to every step on the relative channels."""

    def __init__(self, relative_mask: Sequence[bool]) -> None:
        """Mark which action channels are relative, in state/action vector order.

        Raises:
            ValueError: If the mask is empty or contains non-boolean entries.
        """
        if not relative_mask or any(not isinstance(value, bool) for value in relative_mask):
            msg = "relative_mask must be a non-empty sequence of booleans"
            raise ValueError(msg)
        self._mask = np.asarray(relative_mask, dtype=bool)

    @override
    def __call__(
        self,
        outputs: dict[str, np.ndarray],
        *,
        state: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Restore absolute actions without modifying the inputs.

        Returns:
            The outputs with the absolute action chunk.

        Raises:
            ValueError: If state or actions are missing, malformed, or non-finite.
        """
        actions = outputs.get(ACTION)
        if actions is None or actions.ndim not in {2, _BATCHED_ACTION_NDIM} or actions.shape[-1] != self._mask.size:
            msg = f"Expected action shape (H, {self._mask.size}) or (B, H, {self._mask.size})"
            raise ValueError(msg)
        batched = actions.ndim == _BATCHED_ACTION_NDIM
        batch_size = actions.shape[0] if batched else 1
        if state is None or np.atleast_2d(state).shape != (batch_size, self._mask.size) or not np.isfinite(state).all():
            msg = f"Expected finite raw state with shape ({batch_size}, {self._mask.size})"
            raise ValueError(msg)

        anchor = np.atleast_2d(state)[:, None, :] if batched else state.reshape(-1)
        targets = np.where(self._mask, actions + anchor, actions)
        if not np.isfinite(targets).all():
            msg = "Absolute action targets must be finite"
            raise ValueError(msg)
        return {**outputs, ACTION: targets}
