# SPDX-License-Identifier: GPL-3.0-or-later
"""Expose DotAnim's pure-Python modules without running the Blender entry point."""

from importlib.machinery import ModuleSpec
from importlib.util import module_from_spec
from pathlib import Path
import sys


def expose_dotanim() -> None:
    root = Path(__file__).resolve().parents[1] / 'dotanim'
    # Skip the Blender entry points while importing standalone core and platform services.
    for name, directory in (('dotanim', root), ('dotanim.platform', root / 'platform')):
        if name not in sys.modules:
            spec = ModuleSpec(name, loader=None, is_package=True)
            spec.submodule_search_locations = [str(directory)]
            sys.modules[name] = module_from_spec(spec)


expose_dotanim()
