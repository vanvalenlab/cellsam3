"""Moved to `cellsam3.tiling.tile_generator`. This name is the same module object, so every name
(underscore names too) keeps working for the training code."""

import sys

from cellsam3.tiling import tile_generator as _moved

sys.modules[__name__] = _moved
