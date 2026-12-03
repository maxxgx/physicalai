# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for the relative RTC manifest preprocessor."""

import numpy as np
import pytest

from physicalai.inference.preprocessors.relative_rtc_prefix import RelativeRTCPrefixPreprocessor


def test_reanchors_each_batch_without_shifting_grippers() -> None:
    """Use each request's state, without modifying the absolute queue data."""
    processor = RelativeRTCPrefixPreprocessor([True, False])
    tail = np.array([[[0.50, 0.2], [0.55, 0.3]], [[0.50, 0.2], [0.55, 0.3]]])
    state = np.array([[0.46, 0.9], [0.40, 0.8]])
    result = processor({"state": state, "prev_chunk_left_over": tail})

    np.testing.assert_allclose(result["prev_chunk_left_over"], [[[0.04, 0.2], [0.09, 0.3]], [[0.10, 0.2], [0.15, 0.3]]])
    np.testing.assert_array_equal(tail[:, 0], [[0.50, 0.2], [0.50, 0.2]])
    assert result["state"] is state


def test_rejects_bad_rtc_inputs() -> None:
    """Fail rather than silently broadcasting invalid state or sending NaNs to the model."""
    processor = RelativeRTCPrefixPreprocessor([True, False])
    with pytest.raises(ValueError, match="prefix shape"):
        processor({"state": np.zeros((1, 2))})
    with pytest.raises(ValueError, match="raw state shape"):
        processor({"state": np.zeros((2,)), "prev_chunk_left_over": np.zeros((1, 3, 2))})
    with pytest.raises(ValueError, match="finite"):
        processor({"state": np.full((1, 2), np.nan), "prev_chunk_left_over": np.zeros((1, 3, 2))})
