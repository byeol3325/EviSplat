"""Import path setup for the vendored 3DGS / LaGa code in ``evisplat/gs``.

The vendored modules keep their original top-level imports (``from scene import Scene``,
``from gaussian_renderer import render``), so entry points call ``add_gs_path()`` once before importing them.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
GS = Path(__file__).resolve().parent / 'gs'


def add_gs_path():
    """Make the vendored modules in ``evisplat/gs`` importable by their original top-level names."""
    if str(GS) not in sys.path:
        sys.path.insert(0, str(GS))
