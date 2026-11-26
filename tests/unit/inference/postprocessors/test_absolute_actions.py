# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for chunk-relative action restoration."""

import numpy as np
import pytest

from physicalai.inference.postprocessors import AbsoluteActionsPostprocessor


def test_adds_one_anchor_per_chunk() -> None:
    """Restore all steps from the same raw state, leaving excluded joints alone."""
    processor = AbsoluteActionsPostprocessor([True, False])
    offsets = np.array([[[1., 3.], [2., 4.]], [[5., 7.], [6., 8.]]])
    state = np.array([[10., 50.], [20., 60.]])
    result = processor({"action": offsets}, state=state)["action"]
    np.testing.assert_array_equal(result, [[[11, 3], [12, 4]], [[25, 7], [26, 8]]])
    np.testing.assert_array_equal(processor({"action": offsets[0]}, state=state[0])["action"], result[0])
    np.testing.assert_array_equal(offsets[0, 0], [1, 3])


def test_rejects_bad_state_and_actions() -> None:
    """Reject incorrect batches and non-finite targets."""
    processor = AbsoluteActionsPostprocessor([True, False])
    actions = {"action": np.ones((2, 3, 2))}
    with pytest.raises(ValueError, match="finite raw state"):
        processor(actions, state=np.zeros((1, 2)))
    with pytest.raises(ValueError, match="finite raw state"):
        processor(actions, state=np.full((2, 2), np.nan))
    with pytest.raises(ValueError, match="targets must be finite"):
        processor({"action": np.full((2, 3, 2), np.inf)}, state=np.zeros((2, 2)))
