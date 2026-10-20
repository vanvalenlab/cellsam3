"""Moved to `cellsam3._fa3`. This name is the same module object, so `fa3_patch._applied`
and every other name (underscore names too) keep working for the training code."""

import sys

from cellsam3 import _fa3

sys.modules[__name__] = _fa3
