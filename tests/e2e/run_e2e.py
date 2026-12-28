# SPDX-License-Identifier: GPL-3.0-or-later
"""blender --background --factory-startup --python-exit-code 1 --python tests/e2e/run_e2e.py"""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


def main() -> int:
    e2e = Path(__file__).resolve().parent
    sys.path[:0] = [str(e2e.parent), str(e2e.parents[1])]
    import blender_dotanim_e2e_test as legacy

    loader = unittest.TestLoader()
    suite = loader.discover(str(e2e), pattern='test_*.py', top_level_dir=str(e2e.parent))
    # Run registration reloads and SnapshotUndo's file replacements last.
    suite.addTests(loader.loadTestsFromModule(legacy))
    with TemporaryDirectory() as temp, patch.object(legacy.bpy.utils, 'extension_path_user', return_value=temp):
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.testsRun and result.wasSuccessful() else 1


if __name__ == '__main__':
    if code := main():
        sys.exit(code)
