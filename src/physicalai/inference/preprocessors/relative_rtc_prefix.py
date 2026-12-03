# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Re-express the previous RTC chunk in the new prediction's joint frame."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from typing_extensions import override

from physicalai.inference.constants import PREV_CHUNK_LEFT_OVER, STATE
from physicalai.inference.preprocessors.base import Preprocessor

if TYPE_CHECKING:
    from collections.abc import Sequence

_CHUNK_NDIM = 3


class RelativeRTCPrefixPreprocessor(Preprocessor):
    """Convert queued absolute joint targets into offsets before normalization."""

    def __init__(self, relative_mask: Sequence[bool]) -> None:
        """Mark the relative channels in state/action vector order.

        Raises:
            ValueError: If the mask is empty or contains non-boolean entries.
        """
        if not relative_mask or any(not isinstance(value, bool) for value in relative_mask):
            msg = "relative_mask must be a non-empty sequence of booleans"
            raise ValueError(msg)
        self._mask = np.asarray(relative_mask, dtype=bool)

    @override
    def __call__(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Subtract the current raw state on relative channels without mutating inputs.

        Returns:
            Inputs with the RTC prefix in unnormalized relative action space.

        Raises:
            ValueError: If state or RTC prefix is missing, malformed, or non-finite.
        """
        prefix = inputs.get(PREV_CHUNK_LEFT_OVER)
        if not isinstance(prefix, np.ndarray) or prefix.ndim != _CHUNK_NDIM or prefix.shape[-1] != self._mask.size:
            msg = f"Expected RTC prefix shape (B, H, {self._mask.size})"
            raise ValueError(msg)
        state = inputs.get(STATE)
        if not isinstance(state, np.ndarray) or state.shape != (prefix.shape[0], self._mask.size):
            msg = f"Expected raw state shape ({prefix.shape[0]}, {self._mask.size}) for RTC"
            raise ValueError(msg)
        relative = np.where(self._mask, prefix - state[:, None, :], prefix)
        if not np.isfinite(relative).all() or not np.isfinite(state).all():
            msg = "RTC prefix and raw state must produce finite relative targets"
            raise ValueError(msg)
        return {**inputs, PREV_CHUNK_LEFT_OVER: relative}
