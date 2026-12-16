# SPDX-License-Identifier: GPL-3.0-or-later
"""Run the additional H8/H9 Blender regressions without repeating the original suite."""

from pathlib import Path
import sys
import unittest


if __name__ == '__main__':
    directory = Path(__file__).resolve().parent
    sys.path.insert(0, str(directory))
    from e2e.clip_export import ClipExport

    suite = unittest.defaultTestLoader.discover(str(directory / 'e2e'), top_level_dir=str(directory))
    suite.addTest(ClipExport('test_humanoid_authored_limb_defaults_and_clip_settings'))
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        sys.exit(1)
