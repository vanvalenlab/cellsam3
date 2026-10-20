"""Moved to `cellsam3.tiling.stitcher`. This name is the same module object, so every name
(underscore names too) keeps working for the training code."""

import sys

from cellsam3.tiling import stitcher as _moved

sys.modules[__name__] = _moved
