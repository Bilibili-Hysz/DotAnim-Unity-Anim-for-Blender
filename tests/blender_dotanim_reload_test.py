# SPDX-License-Identifier: GPL-3.0-or-later
"""Run with blender --factory-startup --python-exit-code 1 --python this_file.py."""

import importlib
import os
from pathlib import Path
from shutil import copytree, ignore_patterns
import sys
from tempfile import TemporaryDirectory
import traceback
from unittest.mock import patch

import addon_utils
import bpy


def main():
    source = Path(__file__).resolve().parents[1] / 'dotanim'
    temp = TemporaryDirectory()
    copytree(source, Path(temp.name) / 'dotanim', ignore=ignore_patterns('__pycache__'))
    repos = bpy.context.preferences.extensions.repos
    repo = repos.new(name='DotAnim Reload Test', module='dotanim_reload_test', custom_directory=temp.name)
    name = f'bl_ext.{repo.module}.dotanim'

    def cleanup():
        addon_utils.disable(name, default_set=True)
        repos.remove(repo)
        temp.cleanup()

    module = addon_utils.enable(name, default_set=True)
    assert module is not None and addon_utils.check(name) == (True, True)
    assert module.platform.namespace.EXTENSION_MODULE == name
    old_handler = module._on_load_post
    old_classes = module._classes()
    expected_modules = sorted(
        key for key in sys.modules if key == name or key.startswith(name + '.')
    )
    assert len(expected_modules) == len(list(source.rglob('*.py')))
    load_scripts = bpy.utils.load_scripts

    def finish_reload():
        cleanup()
        print(f'DotAnim Reload Scripts passed for all {len(expected_modules)} modules', flush=True)
        bpy.ops.wm.quit_blender()

    def observe_reload(*args, **kwargs):
        # The native operator queues the reload for the event loop, after this script returns.
        bpy.utils.load_scripts = load_scripts
        try:
            assert kwargs.get('reload_scripts') is True
            with patch.object(importlib, 'reload', wraps=importlib.reload) as reload_module:
                result = load_scripts(*args, **kwargs)
            reloaded = [call.args[0].__name__ for call in reload_module.call_args_list]
            assert sorted(key for key in reloaded if key == name or key.startswith(name + '.')) == expected_modules
            assert addon_utils.check(name) == (True, True)
            assert all(cls.is_registered for cls in module._classes())
            assert hasattr(bpy.types.Object, 'dotanim_settings')
            assert not any(cls.is_registered for cls in old_classes)
            assert old_handler not in bpy.app.handlers.load_post
            assert bpy.app.handlers.load_post.count(module._on_load_post) == 1
            assert module.core.AnimClipIR is module.core.ir.AnimClipIR
            assert module.core.codec.parse_anim_file is module.core.codec.yaml_parser.parse_anim_file
            assert module.core.humanoid.HumanoidCalibration is module.core.humanoid.calibration.HumanoidCalibration
            assert bpy.ops.dotanim.export_clip.get_rna_type()
            assert bpy.ops.dotanim.inspect_export_plan.get_rna_type()
            assert module.core.ExportPlan is module.core.export_plan.ExportPlan
            assert module.pipeline.humanoid_pipeline.import_humanoid_clip is module.pipeline.humanoid_import.import_humanoid_clip
        except Exception:
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)
        # Let Blender rebuild its UI after the native operator before disabling classes again.
        if bpy.app.background:
            cleanup()
            print(f'DotAnim background reload passed for all {len(expected_modules)} modules', flush=True)
        else:
            bpy.app.timers.register(finish_reload, first_interval=0.25)
        return result

    if bpy.app.background:
        # The native operator queues this same call on the window event loop.
        observe_reload(reload_scripts=True)
        return
    with bpy.context.temp_override(window=bpy.context.window_manager.windows[0]):
        bpy.utils.load_scripts = observe_reload
        assert bpy.ops.script.reload() == {'FINISHED'}


if __name__ == '__main__':
    main()
