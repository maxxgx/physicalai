# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Inference postprocessors.

Postprocessors transform inference outputs after the runner returns.
"""

from physicalai.inference.postprocessors.absolute_actions import AbsoluteActionsPostprocessor
from physicalai.inference.postprocessors.action_chunk_trimmer import ActionChunkTrimmer
from physicalai.inference.postprocessors.action_normalizer import ActionNormalizer
from physicalai.inference.postprocessors.base import Postprocessor, StatePostprocessor
from physicalai.inference.postprocessors.joint_frame import JointFramePostprocessor
from physicalai.inference.postprocessors.molmoact2 import MolmoAct2Postprocessor
from physicalai.inference.postprocessors.stats_denormalizer import StatsDenormalizer
from physicalai.inference.postprocessors.xr0 import XR0Postprocessor

__all__ = [
    "AbsoluteActionsPostprocessor",
    "ActionChunkTrimmer",
    "ActionNormalizer",
    "JointFramePostprocessor",
    "MolmoAct2Postprocessor",
    "Postprocessor",
    "StatePostprocessor",
    "StatsDenormalizer",
    "XR0Postprocessor",
]
