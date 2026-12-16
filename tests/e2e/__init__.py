# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender integration tests, excluded from ordinary Python discovery."""

from pathlib import Path


def load_tests(loader, tests, pattern):
    try:
        import bpy
    except ImportError:
        return tests
    if not hasattr(bpy, 'context'):
        return tests
    return loader.discover(str(Path(__file__).parent), pattern=pattern or 'test_*.py')
