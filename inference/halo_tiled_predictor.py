"""Moved to `cellsam3.tiling.halo_tiled_predictor`. This name is the same module object, so every name
(underscore names too) keeps working for the training code."""

import sys

from cellsam3.tiling import halo_tiled_predictor as _moved

sys.modules[__name__] = _moved
