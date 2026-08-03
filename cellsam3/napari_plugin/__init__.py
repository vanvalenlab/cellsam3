"""napari integration for CellSAM3.

Two ways in:

    cellsam3 napari                      # launch a viewer with the widget docked
    napari -> Plugins -> CellSAM3        # if the package is pip-installed (npe2 manifest)

The import is kept out of this module's top level so that ``import cellsam3`` on a
machine without Qt does not explode -- napari is an optional extra.
"""

from ._widget import CellSAM3Widget

__all__ = ["CellSAM3Widget"]
