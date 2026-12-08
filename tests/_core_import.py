# SPDX-License-Identifier: GPL-3.0-or-later
"""Expose DotAnim's pure-Python modules without running the Blender entry point."""

from importlib.machinery import ModuleSpec
from importlib.util import module_from_spec
from pathlib import Path
import sys


def expose_dotanim() -> None:
    if 'dotanim' not in sys.modules:
        spec = ModuleSpec('dotanim', loader=None, is_package=True)
        spec.submodule_search_locations = [str(Path(__file__).resolve().parents[1] / 'dotanim')]
        sys.modules['dotanim'] = module_from_spec(spec)
