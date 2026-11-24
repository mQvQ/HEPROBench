"""Construction of the official HEX model from ``hex/official_utils.py``.

``official_utils.CustomModel`` is the upstream HEX model with one FDS module per
output marker. Its constructor always loads the pretrained MUSK weights from
``HEX_MUSK_CKPT`` (default ``hf_hub:xiangjx/musk``). ``pretrained=False`` skips
that load and leaves the backbone randomly initialized; this is meant for
offline smoke tests and for loading a full HEX checkpoint afterwards.
"""

from __future__ import annotations

import torch.nn as nn

from hex import official_utils


def build_official_model(num_outputs: int, *, pretrained: bool = True) -> nn.Module:
    num_outputs = int(num_outputs)
    markers = list(range(num_outputs))
    if pretrained:
        return official_utils.CustomModel(1024, num_outputs, fds_active_markers=markers)

    loader = official_utils.utils.load_model_and_may_interpolate
    official_utils.utils.load_model_and_may_interpolate = lambda *args, **kwargs: None
    try:
        return official_utils.CustomModel(1024, num_outputs, fds_active_markers=markers)
    finally:
        official_utils.utils.load_model_and_may_interpolate = loader
