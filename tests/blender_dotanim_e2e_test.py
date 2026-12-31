# SPDX-License-Identifier: GPL-3.0-or-later
"""blender --background --factory-startup --python tests/blender_dotanim_e2e_test.py"""

import importlib
import json
from math import atan2, cos, degrees, hypot, pi, radians, sin
from os import sep, utime
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

try:
    import bpy
    from bpy import context  # A bpy namespace package alone does not provide a Blender runtime.
except ImportError:
    raise unittest.SkipTest('Requires Blender')

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dotanim
from dotanim.core.codec import parse_anim_file, write_anim_file, write_anim_stream
from dotanim.core.evaluator import evaluate_curve
from dotanim.core.ir import AnimClipIR, AnimEvent, ClipSettings, ClipType, FloatTrack, Keyframe, TransformTrack
from dotanim.pipeline.options import ExportOptions, ImportOptions
from dotanim.pipeline.service import export_anim_file, import_anim_file
from dotanim.platform import session_state
from dotanim.ui import preferences  # Load preferences before registering the adapter.


def setUpModule():
    # Exercise Blender's extension-path boundary without writing backups to a user's profile.
    temp = unittest.enterModuleContext(TemporaryDirectory())
    unittest.enterModuleContext(patch.object(bpy.utils, 'extension_path_user', return_value=temp))


class RecordingLayout:
    """Validate UI bindings with real RNA when Blender has no drawable regions."""

    def __init__(self):
        self.properties = []
        self.labels = []
        self.label_options = []
        self.searches = []
        self.lists = []
        self.operators = []
        self.operator_options = []
        self.open_panels = set()

    def panel(self, panel_id, *, default_closed):
        opened = not default_closed or panel_id in self.open_panels
        return self, self if opened else None

    def row(self, *, align=False):
        return self

    column = row
    box = row

    def split(self, *, factor):
        assert factor == 0.38
        return self

    def menu(self, idname, **options):
        assert issubclass(getattr(bpy.types, idname), bpy.types.Menu)

    def label(self, *, text, **options):
        self.labels.append(text)
        self.label_options.append(options)

    def prop(self, owner, name, **options):
        if isinstance(owner, bpy.types.Operator):
            owner.properties.bl_rna.properties[name]
        else:
            owner.bl_rna.properties[name]
        getattr(owner, name)
        self.properties.append((name, options))

    def prop_search(self, owner, name, search_owner, search_name, *, text):
        self.prop(owner, name, text=text)
        assert search_owner.bl_rna.properties[search_name].type == 'COLLECTION'
        self.searches.append((name, search_name))

    def template_list(self, type_name, list_id, data, propname, active_data, active_propname, *, rows):
        assert issubclass(getattr(bpy.types, type_name), bpy.types.UIList)
        assert data.bl_rna.properties[propname].type == 'COLLECTION'
        assert active_data.bl_rna.properties[active_propname].type == 'INT'
        self.lists.append(type_name)

    def operator(self, idname, **options):
        namespace, name = idname.split('.')
        getattr(getattr(bpy.ops, namespace), name).get_rna_type()
        self.operators.append(idname)
        self.operator_options.append((idname, options))
        return SimpleNamespace()


def draw_with_layout(owner_type, layout):
    """Supply a layout for an RNA instance created outside a native draw callback."""
    original = owner_type.__getattribute__

    def getattribute(owner, name):
        return layout if name == 'layout' else original(owner, name)

    return patch.object(owner_type, '__getattribute__', getattribute)


class Registration(unittest.TestCase):
    def _menus(self):
        return (
            (bpy.types.TOPBAR_MT_file_import, dotanim.ui.ops_import.draw_import_menu),
            (bpy.types.TOPBAR_MT_file_export, dotanim.ui.ops_export.draw_export_menu),
        )

    def _assert_registration(self, enabled, *, external_property=False):
        self.assertEqual(dotanim._registered, enabled)
        self.assertEqual(dotanim._registration_stack is not None, enabled)
        for cls in dotanim._classes():
            self.assertEqual(cls.is_registered, enabled, cls.__name__)
        self.assertEqual(hasattr(bpy.types.Object, 'dotanim_settings'), enabled or external_property)
        for menu, draw in self._menus():
            self.assertEqual(getattr(menu.draw, '_draw_funcs', ()).count(draw), int(enabled))
        handlers = bpy.app.handlers
        self.assertEqual(handlers.load_post.count(dotanim._on_load_post), int(enabled))
        for items in (handlers.undo_post, handlers.redo_post):
            self.assertEqual(items.count(dotanim._on_history_post), int(enabled))
        if enabled:
            self.assertIs(dotanim.pipeline.track_codec._rotation_cache_hook, session_state.watch_history)
        else:
            self.assertIsNone(dotanim.pipeline.track_codec._rotation_cache_hook)
            self.assertIsNone(session_state._history_hook)
            # Blender rejects a second catalog registered under the same package.
            bpy.app.translations.register(dotanim.__package__, dotanim.platform.i18n_catalog.TRANSLATIONS_DICT)
            bpy.app.translations.unregister(dotanim.__package__)

    def test_passthrough_cache_lifecycle(self):
        codec = dotanim.pipeline.passthrough_codec
        self.addCleanup(dotanim.unregister)
        dotanim.register()
        action = bpy.data.actions.new('Passthrough history')
        self.addCleanup(bpy.data.actions.remove, action)
        key = dotanim.pipeline.clip_metadata.PASSTHROUGH_FLOATS
        payloads = [codec.encode_passthrough([FloatTrack('Rig', 'speed', 114, [Keyframe(0, value)])], compact=True)
                    for value in (1, 2)]
        handlers = bpy.app.handlers
        for index, callbacks in enumerate((handlers.undo_post, handlers.redo_post, handlers.load_post)):
            action[key] = payloads[index % 2]
            tracks, malformed = codec.decode_passthrough(action[key], transform=False)
            self.assertFalse(malformed)
            self.assertEqual(tracks[0].keyframes[0].value, index % 2 + 1)
            self.assertTrue(codec._CACHE)
            callback = dotanim._on_load_post if callbacks is handlers.load_post else dotanim._on_history_post
            self.assertIn(callback, callbacks)
            callback(None)
            self.assertFalse(codec._CACHE)
        codec.decode_passthrough(action[key], transform=False)
        self.assertTrue(codec._CACHE)
        dotanim.unregister()
        self.assertFalse(codec._CACHE)
        codec.decode_passthrough(action[key], transform=False)
        self.assertTrue(codec._CACHE)
        importlib.reload(dotanim)
        self.assertFalse(codec._CACHE)

    def test_double_register_and_unregister(self):
        self.addCleanup(dotanim.unregister)
        dotanim.register()
        dotanim.register()
        self._assert_registration(True)
        dotanim.unregister()
        revision = session_state.cache_revision()
        dotanim.unregister()
        self.assertEqual(session_state.cache_revision(), revision)
        self._assert_registration(False)

    def test_registration_preserves_external_property(self):
        bpy.types.Object.dotanim_settings = bpy.props.IntProperty(default=37)
        self.addCleanup(delattr, bpy.types.Object, 'dotanim_settings')
        self.addCleanup(dotanim.unregister)
        prop = bpy.types.Object.bl_rna.properties['dotanim_settings']
        with self.assertRaisesRegex(RuntimeError, r'Object\.dotanim_settings is already registered'):
            dotanim.register()
        dotanim.unregister()
        self.assertEqual(bpy.types.Object.bl_rna.properties['dotanim_settings'], prop)
        self.assertEqual(prop.default, 37)
        self._assert_registration(False, external_property=True)

    def _assert_external_class_preserved(self, cls):
        bpy.utils.register_class(cls)
        self.addCleanup(bpy.utils.unregister_class, cls)
        self.addCleanup(dotanim.unregister)
        identifier = cls.bl_rna.identifier
        with patch.object(bpy.utils, 'register_class', wraps=bpy.utils.register_class) as register_class:
            with self.assertRaisesRegex(RuntimeError, f'{identifier} is already registered'):
                dotanim.register()
            register_class.assert_not_called()
        dotanim.unregister()
        self.assertTrue(cls.is_registered)
        self.assertIs(getattr(bpy.types, identifier), cls)
        self._assert_registration(False)

    def test_registration_preserves_external_operator_by_rna_id(self):
        class DOTANIM_OT_import_clip(bpy.types.Operator):
            bl_idname = 'dotanim.import_clip'
            bl_label = 'External import'

            def execute(self, context):
                return {'FINISHED'}

        self._assert_external_class_preserved(DOTANIM_OT_import_clip)

    def test_registration_preserves_external_file_handler(self):
        class DOTANIM_FH_anim_import(bpy.types.FileHandler):
            bl_idname = 'DOTANIM_FH_anim_import'
            bl_label = 'External file handler'
            bl_import_operator = 'wm.open_mainfile'
            bl_file_extensions = '.blend'

            @classmethod
            def poll_drop(cls, context):
                return False

        self._assert_external_class_preserved(DOTANIM_FH_anim_import)

    def test_registration_rolls_back_after_installing_hooks_and_can_retry(self):
        self.addCleanup(dotanim.unregister)
        codec = dotanim.pipeline.track_codec
        set_hook = codec.set_rotation_cache_hook

        def fail_after_install(hook):
            set_hook(hook)
            if hook is not None:
                raise RuntimeError('injected hook failure')

        with patch.object(codec, 'set_rotation_cache_hook', side_effect=fail_after_install):
            with self.assertRaisesRegex(RuntimeError, 'injected hook failure'):
                dotanim.register()
        self._assert_registration(False)
        dotanim.register()
        self._assert_registration(True)

    def test_unregister_releases_resources_even_if_cache_cleanup_fails(self):
        self.addCleanup(dotanim.unregister)
        dotanim.register()
        with patch.object(dotanim, '_clear_session_caches', side_effect=RuntimeError('cache failure')):
            with self.assertRaisesRegex(RuntimeError, 'cache failure'):
                dotanim.unregister()
        self._assert_registration(False)

    def test_io_module_registration_contract(self):
        from dotanim.ui import ops_batch_io, ops_export, ops_import

        dotanim.register()
        self.addCleanup(dotanim.unregister)
        expected = {
            ops_import: (
                'dotanim.import_unity_fbx', 'dotanim.capture_fbx_names', 'dotanim.edit_unity_name',
                'dotanim.clear_unity_names', 'dotanim.import_clip', 'dotanim.dismiss_notice',
                'dotanim.select_notice_target', 'dotanim.import_drop_dispatch', 'DOTANIM_FH_anim_import',
            ),
            ops_export: (
                'dotanim.export_clip', 'dotanim.quick_reexport', 'dotanim.inspect_export_plan',
                'dotanim.restore_previous_export',
            ),
            ops_batch_io: ('dotanim.batch_export_clips',),
        }
        for module, identifiers in expected.items():
            self.assertEqual(tuple(cls.bl_idname for cls in module.CLASSES), identifiers)
            self.assertEqual(hasattr(module, '_last_import_summary'), module is ops_import)
            for cls in module.CLASSES:
                self.assertTrue(cls.is_registered)
                self.assertEqual(cls.__module__, module.__name__)
                base = bpy.types.FileHandler if cls is ops_import.DOTANIM_FH_anim_import else bpy.types.Operator
                self.assertTrue(issubclass(cls, base))

    def test_io_directory_prefers_existing_source_parent(self):
        folder = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.addCleanup(session_state.clear_io_directory)
        remembered = folder / 'remembered'
        linked = folder / 'linked'
        remembered.mkdir()
        linked.mkdir()
        session_state.remember_io_directory(str(remembered / 'last.anim'))
        session_state.remember_io_directory(None)
        self.assertEqual(session_state.last_io_directory(), remembered)
        self.assertEqual(session_state.preferred_io_directory(linked / 'clip.anim'), linked)
        self.assertEqual(session_state.preferred_io_directory(folder / 'missing' / 'clip.anim'), remembered)
        remembered.rmdir()
        self.assertIsNone(session_state.last_io_directory())
        self.assertIsNone(session_state.preferred_io_directory())

    def test_reload_and_unregister(self):
        from dotanim.pipeline import service

        handlers = bpy.app.handlers
        history = (handlers.undo_post, handlers.redo_post, handlers.depsgraph_update_post)
        before = tuple(tuple(items) for items in (handlers.load_post, *history))
        old_import = service.import_anim_file
        dotanim.register()
        try:
            self.assertTrue(hasattr(bpy.types.Object, 'dotanim_settings'))
            self.assertEqual(tuple(handlers.load_post), (*before[0], dotanim._on_load_post))
            self.assertEqual(tuple(handlers.undo_post), (*before[1], dotanim._on_history_post))
            self.assertEqual(tuple(handlers.redo_post), (*before[2], dotanim._on_history_post))
            self.assertEqual(tuple(handlers.depsgraph_update_post), before[3])
            session_state.remember_io_directory(Path(__file__))
            revision = session_state.cache_revision()
            dotanim._on_load_post('')
            self.assertEqual(session_state.cache_revision(), revision + 1)
            self.assertIsNone(session_state.last_io_directory())
        finally:
            dotanim.unregister()
        importlib.reload(dotanim)
        self.assertIsNot(service.import_anim_file, old_import)
        self.assertFalse(any(cls.is_registered for cls in dotanim._classes()))
        dotanim.register()
        classes = dotanim._classes()
        try:
            self.assertTrue(all(cls.is_registered for cls in classes))
            self.assertTrue(bpy.ops.dotanim.export_clip.get_rna_type())
        finally:
            dotanim.unregister()
        self.assertFalse(hasattr(bpy.types.Object, 'dotanim_settings'))
        self.assertFalse(any(cls.is_registered for cls in classes))
        self.assertEqual(tuple(tuple(items) for items in (handlers.load_post, *history)), before)

    def test_unregister_reload_reregister_cycle_releases_all_resources(self):
        handlers = bpy.app.handlers.load_post
        original_handlers = tuple(handlers)
        translations = bpy.app.translations

        def unregister_if_enabled():
            if dotanim._on_load_post in handlers:
                dotanim.unregister()

        def assert_released(classes, menus):
            self.assertFalse(any(cls.is_registered for cls in classes))
            self.assertFalse(hasattr(bpy.types.Object, 'dotanim_settings'))
            self.assertEqual(tuple(handlers), original_handlers)
            for menu, draw in menus:
                self.assertNotIn(draw, menu.draw._draw_funcs)
            # A leaked catalog would make registering the same package fail.
            translations.register(dotanim.__package__, dotanim.platform.i18n_catalog.TRANSLATIONS_DICT)
            translations.unregister(dotanim.__package__)

        self.addCleanup(unregister_if_enabled)
        dotanim.register()
        old_classes = dotanim._classes()
        old_menus = self._menus()
        old_handler = dotanim._on_load_post
        self.assertTrue(all(cls.is_registered for cls in old_classes))
        self.assertTrue(hasattr(bpy.types.Object, 'dotanim_settings'))
        self.assertEqual(tuple(handlers), (*original_handlers, old_handler))
        for menu, draw in old_menus:
            self.assertEqual(menu.draw._draw_funcs.count(draw), 1)
        dotanim.unregister()
        assert_released(old_classes, old_menus)

        importlib.reload(dotanim)
        classes = dotanim._classes()
        new_menus = self._menus()
        self.assertIsNot(dotanim._on_load_post, old_handler)
        assert_released((*old_classes, *classes), (*old_menus, *new_menus))

        dotanim.register()
        self.assertTrue(all(cls.is_registered for cls in classes))
        self.assertFalse(any(cls.is_registered for cls in old_classes))
        self.assertTrue(hasattr(bpy.types.Object, 'dotanim_settings'))
        self.assertEqual(tuple(handlers), (*original_handlers, dotanim._on_load_post))
        for menu, draw in old_menus:
            self.assertNotIn(draw, menu.draw._draw_funcs)
        for menu, draw in new_menus:
            self.assertEqual(menu.draw._draw_funcs.count(draw), 1)

        dotanim.unregister()
        assert_released((*old_classes, *classes), (*old_menus, *new_menus))

    def test_copy_diagnostic_info_leaves_fresh_armature_unconfigured(self):
        from dotanim.state.rig_profile import peek_stored_bone_map

        dotanim.register()
        self.addCleanup(dotanim.unregister)
        data = bpy.data.armatures.new('Diagnostic Probe Bones')
        rig = bpy.data.objects.new('Diagnostic Probe Rig', data)
        context.scene.collection.objects.link(rig)
        self.addCleanup(bpy.data.armatures.remove, data)
        self.addCleanup(bpy.data.objects.remove, rig, do_unlink=True)
        keys_before = tuple(rig.keys())
        self.assertFalse(rig.is_property_set('dotanim_settings'))
        with context.temp_override(active_object=rig):
            self.assertEqual(bpy.ops.dotanim.copy_diagnostic_info(), {'FINISHED'})
        self.assertFalse(rig.is_property_set('dotanim_settings'))
        self.assertEqual(peek_stored_bone_map(rig), {})
        self.assertEqual(tuple(rig.keys()), keys_before)

    def test_labels_and_notices_use_native_translations(self):
        from dotanim.platform.i18n_catalog import CONTEXT, TRANSLATIONS_DICT
        from dotanim.state.session_notice import clear_notice, get_notice, set_notice
        from dotanim.ui.common import label_joined, label_multiline, set_io_notice
        from dotanim.pipeline.service import INT_CURVE_DOWNGRADE_WARNING
        from dotanim.ui import panels
        from dotanim.ui.ops_export import report_export_messages
        from dotanim.ui.panels import _draw_notice

        dotanim.register()
        self.addCleanup(dotanim.unregister)
        self.addCleanup(clear_notice)
        view = context.preferences.view
        for setting in ('language', 'use_translate_interface', 'use_translate_reports'):
            self.addCleanup(setattr, view, setting, getattr(view, setting))
        for locale in ('zh_HANS', 'zh_HANT', 'ja_JP'):
            with self.subTest(locale=locale):
                view.language = locale
                view.use_translate_interface = True
                view.use_translate_reports = False
                entries = TRANSLATIONS_DICT[locale]
                formatted = bpy.app.translations.pgettext_iface('{count} bones', CONTEXT).format(count=5)
                self.assertEqual(formatted, entries[CONTEXT, '{count} bones'].format(count=5))
                layout = RecordingLayout()
                label_joined(layout, iter(('Import',)))
                label_multiline(layout, 'Import', 600)
                label_joined(layout, [formatted], translate=False)
                self.assertEqual(layout.labels, [entries[CONTEXT, 'Import']] * 2 + [formatted])
                self.assertTrue(all(options.get('translate') is False for options in layout.label_options))
                set_notice('INFO', 'Import')
                layout = RecordingLayout()
                _draw_notice(layout, context)
                self.assertIn(entries[CONTEXT, 'Import'], layout.labels)
                error = 'Invalid path {literal}'
                operator = SimpleNamespace(report=lambda levels, text: self.assertEqual((levels, text), ({'ERROR'}, error)))
                report_export_messages(operator, (), error=ValueError(error))
                self.assertEqual(get_notice().details, error)
                layout = RecordingLayout()
                _draw_notice(layout, context)
                self.assertIn(entries[CONTEXT, 'Export failed\n{details}'].splitlines()[0], ' '.join(layout.labels))
                self.assertIn(error, ' '.join(layout.labels))
                messages = (
                    'Humanoid sync requires Hips mapped to an existing rig bone',
                    'This armature has bone constraints. F-Curve export reads direct bone keyframes only.',
                    'Preview Range is disabled. Exporting the Scene Range.',
                    'This Action uses a newer clip metadata version',
                    'Cannot Quick Re-Export: the original clip had skipped sections. Export to a new file.',
                    INT_CURVE_DOWNGRADE_WARNING,
                    'Cannot overwrite the linked source with Unity YAML v6 because it drops isIntCurve.',
                )
                for message in messages:
                    with self.subTest(notice=message):
                        summary = 'Export warning\n{details}'
                        set_io_notice('WARNING', message, summary=summary)
                        self.assertEqual((get_notice().text, get_notice().details), (summary, message))
                        layout = RecordingLayout()
                        lookup = Mock(wraps=bpy.app.translations.pgettext_iface)
                        translations = SimpleNamespace(pgettext_iface=lookup)
                        with patch.object(panels, 'bpy', SimpleNamespace(app=SimpleNamespace(translations=translations))):
                            _draw_notice(layout, context)
                        self.assertEqual([call.args for call in lookup.call_args_list],
                                         [(summary, CONTEXT), (message, CONTEXT)])
                        self.assertNotEqual(entries[CONTEXT, message], message)
                        self.assertEqual(''.join(''.join(layout.labels[1:]).split()),
                                         ''.join(entries[CONTEXT, summary].format(
                                             details=entries[CONTEXT, message]).split()))
                        if message.startswith('This armature has bone constraints'):
                            self.assertIn('dotanim.export_clip', layout.operators)
                view.use_translate_reports = True
                for message in (
                    'Confirm the partial copy before saving', 'Choose an existing Action',
                    INT_CURVE_DOWNGRADE_WARNING,
                    'Cannot overwrite the linked source with Unity YAML v6 because it drops isIntCurve.',
                    'Activation tracks require at least one keyframe',
                    "Activation track '{path}' must use binary 0/1 keyframes", '{path} ({count} keys)',
                ):
                    expected = entries[CONTEXT, message]
                    self.assertNotEqual(expected, message)
                    for ctx in (CONTEXT, '*'):
                        with self.subTest(message=message, context=ctx):
                            self.assertEqual(bpy.app.translations.pgettext_iface(message, ctx), expected)
                            self.assertEqual(bpy.app.translations.pgettext_rpt(message, ctx), expected)
                reports = Mock()
                report_export_messages(reports, (INT_CURVE_DOWNGRADE_WARNING,))
                reports.report.assert_called_once_with({'WARNING'}, INT_CURVE_DOWNGRADE_WARNING)
                self.assertEqual(bpy.app.translations.pgettext_rpt(INT_CURVE_DOWNGRADE_WARNING),
                                 entries['*', INT_CURVE_DOWNGRADE_WARNING])
                view.use_translate_interface = False
                view.use_translate_reports = True
                self.assertEqual(bpy.app.translations.pgettext_rpt('Name copied to the clipboard'),
                                 entries['*', 'Name copied to the clipboard'])
                self.assertEqual(bpy.app.translations.pgettext_rpt('AnimationClip path must be a regular file'),
                                 entries['*', 'AnimationClip path must be a regular file'])
                set_notice('INFO', 'Import')
                layout = RecordingLayout()
                _draw_notice(layout, context)
                self.assertIn('Import', layout.labels)
                view.use_translate_interface = True
                layout = RecordingLayout()
                _draw_notice(layout, context)
                self.assertIn(entries[CONTEXT, 'Import'], layout.labels)

    def test_native_translations(self):
        view = context.preferences.view
        self.addCleanup(setattr, view, 'language', view.language)
        self.addCleanup(setattr, view, 'use_translate_interface', view.use_translate_interface)
        dotanim.register()
        self.addCleanup(dotanim.unregister)
        self.addCleanup(setattr, view, 'use_translate_tooltips', view.use_translate_tooltips)
        view.use_translate_interface = view.use_translate_tooltips = True
        from dotanim.state.rig_settings import CLIP_FPS_TOOLTIP
        from dotanim.platform.i18n_catalog import TRANSLATIONS_DICT
        for locale, label in (('zh_HANS', '\u5bfc\u5165'), ('ja_JP', '\u30a4\u30f3\u30dd\u30fc\u30c8')):
            view.language = locale
            self.assertEqual(bpy.app.translations.locale, locale)
            self.assertEqual(bpy.app.translations.pgettext_iface('Import', 'DotAnim'), label)
            self.assertEqual(bpy.app.translations.pgettext_tip(CLIP_FPS_TOOLTIP),
                             TRANSLATIONS_DICT[locale]['*', CLIP_FPS_TOOLTIP])


def render_silhouette_offscreen(tab: str = 'BODY', width: int = 320, height: int = 400,
                                mapped_bones=None,
                                selected_bones=None) -> tuple[int, int, bytes] | None:
    """Return bottom-up RGBA8 pixels, or None when Blender has no usable GPU context."""
    import gpu
    from mathutils import Matrix
    from dotanim.core.humanoid import HUD_ASPECT_RATIO, HUMAN_BONES, REQUIRED_HUMAN_BONES, silhouette_nodes
    from dotanim.platform.gpu_hud import HudRenderSnapshot, _build_hud, _draw_hud

    silhouette_nodes(tab)
    if min(width, height) <= 4:
        raise ValueError('HUD target must be larger than its border')
    mapping = tuple((human, bone) for human, bone in (mapped_bones or {}).items() if human in HUMAN_BONES and bone)
    snapshot = HudRenderSnapshot(
        rig_uid=0, rig_name='', rig_mode='OBJECT', tab=tab, corner='BOTTOM_LEFT', scale=1., opacity=.86,
        show_labels=True, mapping=mapping, states=(), selected_bones=tuple(selected_bones or ()), active_bone='',
        active_human_bone='', required_mapped=sum(human in REQUIRED_HUMAN_BONES for human, _ in mapping),
        required_total=len(REQUIRED_HUMAN_BONES), total_mapped=len(mapping), total_bones=len(HUMAN_BONES),
    )
    card_height = min(height - 4, (width - 4) / HUD_ASPECT_RATIO)
    card_width = card_height * HUD_ASPECT_RATIO
    rect = ((width - card_width) / 2, (height - card_height) / 2, card_width, card_height)
    try:
        if bpy.app.background:
            if not hasattr(gpu, 'init'):
                return None
            gpu.init()
        viewport = gpu.state.viewport_get()
        surface = gpu.types.GPUOffScreen(width, height)
    except (RuntimeError, SystemError):
        return None
    try:
        with surface.bind(), gpu.matrix.push_pop(), gpu.matrix.push_pop_projection():
            gpu.state.viewport_set(0, 0, width, height)
            gpu.matrix.load_identity()
            gpu.matrix.load_projection_matrix(Matrix(((2 / width, 0, 0, -1), (0, 2 / height, 0, -1),
                                                      (0, 0, 1, 0), (0, 0, 0, 1))))
            framebuffer = gpu.state.active_framebuffer_get()
            framebuffer.clear(color=(0., 0., 0., 0.))
            _draw_hud(_build_hud(snapshot, rect))
            pixels = framebuffer.read_color(0, 0, width, height, 4, 0, 'UBYTE')
            pixels.dimensions = width * height * 4
            return width, height, bytes(pixels)
    finally:
        gpu.state.viewport_set(*viewport)
        surface.free()


class HumanoidHUD(unittest.TestCase):
    def setUp(self):
        dotanim.register()
        self.addCleanup(dotanim.unregister)
        data = bpy.data.armatures.new('HUD Armature')
        self.addCleanup(bpy.data.armatures.remove, data)
        self.rig = bpy.data.objects.new('HUD Rig', data)
        context.scene.collection.objects.link(self.rig)
        self.addCleanup(bpy.data.objects.remove, self.rig, do_unlink=True)
        context.view_layer.objects.active = self.rig
        self.rig.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        for index, name in enumerate(('Pelvis', 'Arm.L', 'Arm.R')):
            bone = data.edit_bones.new(name)
            bone.head, bone.tail = (index, 0, 0), (index, 0, 1)
            if index:
                bone.parent = data.edit_bones['Pelvis']
        bpy.ops.object.mode_set(mode='OBJECT')
        self.settings = self.rig.dotanim_settings
        from dotanim.platform import gpu_hud
        self.area = next(area for area in context.screen.areas if area.type == 'VIEW_3D')
        self.region = next(region for region in self.area.regions if region.type == 'WINDOW')
        self.enterContext(context.temp_override(area=self.area, region=self.region))
        self.enterContext(patch.object(gpu_hud, 'interactive_region', return_value=self.region))
        self.modal_add = self.enterContext(patch.object(gpu_hud, '_start_modal', return_value=True))

    def test_snapshot_observes_renamed_mapped_bone(self):
        from dotanim.platform import gpu_hud
        from dotanim.state.rig_profile import set_stored_bone_map
        from dotanim.ui.common import mapping_status
        from dotanim.ui.ops_hud import build_hud_snapshot
        from dotanim.ui.preferences import prepare_rig

        prepare_rig(self.rig)
        set_stored_bone_map(self.rig, {'Hips': 'Pelvis'})
        with patch.object(gpu_hud, 'is_overlay_active', return_value=True):
            self.assertEqual(dict(build_hud_snapshot(context).states)['Hips'], 'MAPPED')
            self.rig.data.bones['Pelvis'].name = 'Renamed Pelvis'
            self.assertEqual(mapping_status(self.rig, self.settings.bone_mappings)[0]['Hips'], 'INVALID')
            self.assertEqual(dict(build_hud_snapshot(context).states)['Hips'], 'INVALID')

    def invoke_picker(self, u, v, *, key='LEFTMOUSE', area_type='VIEW_3D', region_type='WINDOW', **modifiers):
        from dotanim.platform.gpu_hud import hud_rect
        from dotanim.ui.ops_hud import DOTANIM_OT_silhouette_picker

        area = next(area for area in context.screen.areas if area.type == 'VIEW_3D')
        region = next(region for region in area.regions if region.type == 'WINDOW')
        left, bottom, width, height = hud_rect(
            region, self.settings.hud_scale * (context.preferences.system.ui_scale or 1.), self.settings.hud_dock_corner,
            area=area, overlap=context.preferences.system.use_region_overlap,
        )
        event = SimpleNamespace(type=key, mouse_region_x=round(left + u * width), mouse_region_y=round(bottom + v * height),
                                **({'shift': False, 'ctrl': False, 'alt': False} | modifiers))
        operator = SimpleNamespace(report=lambda _level, message: self.fail(message))
        with context.temp_override(area=area, region=region):
            picker_context = context
            if area_type != area.type or region_type != region.type:
                picker_context = SimpleNamespace(active_object=self.rig, mode=context.mode, window=context.window,
                                                 window_manager=context.window_manager,
                                                 area=SimpleNamespace(type=area_type),
                                                 region=SimpleNamespace(type=region_type))
            return DOTANIM_OT_silhouette_picker.invoke(operator, picker_context, event)

    def click_joint(self, human, **options):
        from dotanim.core.humanoid import silhouette_nodes

        node = next(node for node in silhouette_nodes(self.settings.hud_tab) if node.human_bone == human)
        return self.invoke_picker(node.x, node.y, **options)

    def test_direct_picker_rejects_a_different_window(self):
        from dotanim.platform import gpu_hud

        bpy.ops.dotanim.toggle_hud()
        self.assertTrue(gpu_hud.is_overlay_active(context=context))
        fake_window = SimpleNamespace(as_pointer=lambda: -1, workspace=context.workspace)
        foreign = SimpleNamespace(window=fake_window, area=context.area, window_manager=context.window_manager)
        self.assertFalse(gpu_hud.is_overlay_active(context=foreign))
        self.assertEqual(self.click_joint('Hips'), {'FINISHED'})

    def test_idle_overlay_modal_validates_owner(self):
        from dotanim.ui import ops_hud

        bpy.ops.dotanim.toggle_hud()
        operator = SimpleNamespace(_overlay=ops_hud.gpu_hud.overlay_handle())
        modal = ops_hud.DOTANIM_OT_toggle_hud.modal
        for event in (SimpleNamespace(type='MOUSEMOVE'), SimpleNamespace(type='LEFTMOUSE', value='RELEASE')):
            self.assertEqual(modal(operator, context, event), {'PASS_THROUGH'})

    def test_overlay_defaults_and_tab_operators(self):
        from dotanim.platform import gpu_hud
        from dotanim.ui.ops_hud import build_hud_snapshot

        self.assertFalse(gpu_hud.is_overlay_active())
        self.assertIsNone(build_hud_snapshot(context))
        self.assertEqual(self.settings.hud_tab, 'BODY')
        self.assertEqual(self.settings.hud_dock_corner, 'BOTTOM_LEFT')
        self.assertEqual(self.settings.hud_scale, 1.0)
        self.assertAlmostEqual(self.settings.hud_opacity, .86)
        self.assertTrue(self.settings.hud_labels)
        for tab in ('BODY', 'HANDS', 'FACE'):
            self.assertEqual(bpy.ops.dotanim.silhouette_tab(tab=tab), {'FINISHED'})
            self.assertTrue(gpu_hud.is_overlay_active(self.rig.session_uid))
            self.assertEqual(self.settings.hud_tab, tab)
            self.assertEqual(build_hud_snapshot(context).tab, tab)
        self.assertEqual(bpy.ops.dotanim.silhouette_tab(tab='OFF'), {'FINISHED'})
        self.assertFalse(gpu_hud.is_overlay_active())
        self.assertEqual(bpy.ops.dotanim.toggle_hud(), {'RUNNING_MODAL'})
        self.assertEqual(build_hud_snapshot(context).tab, 'FACE')
        self.assertEqual(bpy.ops.dotanim.toggle_hud(), {'FINISHED'})
        self.assertFalse(gpu_hud.is_overlay_active())

    def test_modal_joint_click_requests_undo(self):
        from dotanim.ui import ops_hud

        bpy.ops.dotanim.toggle_hud()
        operator = SimpleNamespace(_overlay=ops_hud.gpu_hud.overlay_handle(), _window_ptr=context.window.as_pointer())
        area = next(area for area in context.window.screen.areas if area.type == 'VIEW_3D')
        region = next(region for region in area.regions if region.type == 'WINDOW')
        self.enterContext(patch.object(ops_hud, '_hud_hit', return_value=('', 'Hips')))
        fake_bpy = SimpleNamespace(app=bpy.app, ops=Mock())
        self.enterContext(patch.object(ops_hud, 'bpy', fake_bpy))
        picker = fake_bpy.ops.dotanim.silhouette_picker
        for button, bind_active in (('LEFTMOUSE', False), ('RIGHTMOUSE', True)):
            with self.subTest(button=button):
                event = SimpleNamespace(
                    type=button, value='PRESS', mouse_x=region.x + region.width // 2,
                    mouse_y=region.y + region.height // 2, shift=True, ctrl=False, alt=False,
                )
                picker.reset_mock()
                self.assertEqual(ops_hud.DOTANIM_OT_toggle_hud.modal(operator, context, event), {'RUNNING_MODAL'})
                picker.assert_called_once_with(
                    'EXEC_DEFAULT', True, human_bone='Hips', bind_active=bind_active,
                    shift=True, ctrl=False, alt=False,
                )

    def test_header_clicks_and_viewport_pass_through(self):
        from dotanim.core.humanoid import hud_header_controls
        from dotanim.platform import gpu_hud

        def click_control(name):
            rect = next(control for control in hud_header_controls() if control.control_id == name)
            return self.invoke_picker((rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2)

        self.assertEqual(click_control('HANDS'), {'PASS_THROUGH'})
        bpy.ops.dotanim.toggle_hud()
        self.settings.hud_dock_corner = 'TOP_RIGHT'
        self.settings.hud_scale = 1.25
        self.assertEqual(self.invoke_picker(-.5, .5), {'PASS_THROUGH'})
        self.assertEqual(self.click_joint('Hips', key='RIGHTMOUSE'), {'PASS_THROUGH'})
        self.assertEqual(self.invoke_picker(.5, .5, area_type='PROPERTIES'), {'PASS_THROUGH'})
        self.assertEqual(self.invoke_picker(.5, .5, region_type='UI'), {'PASS_THROUGH'})
        with patch.object(gpu_hud, '_rig_uid', self.rig.session_uid + 1):
            self.assertEqual(click_control('HANDS'), {'PASS_THROUGH'})
        bpy.ops.dotanim.silhouette_tab(tab='BODY')
        self.assertEqual(click_control('HANDS'), {'FINISHED'})
        self.assertEqual(gpu_hud.overlay_tab(), 'HANDS')
        self.assertEqual(self.settings.hud_tab, 'HANDS')
        self.assertEqual(click_control('CLOSE'), {'FINISHED'})
        self.assertFalse(gpu_hud.is_overlay_active())

    def test_left_click_initializes_and_syncs_unmapped_and_mapped_rows(self):
        from dotanim.state.rig_profile import set_stored_bone_map
        from dotanim.ui.common import active_bone, selection_bone
        from dotanim.ui.ops_hud import build_hud_snapshot

        bpy.ops.dotanim.toggle_hud()
        self.assertFalse(self.settings.bone_mappings)
        self.assertEqual(self.click_joint('Neck'), {'FINISHED'})
        index = self.settings.bone_mappings.find('Neck')
        self.assertGreaterEqual(index, 0)
        self.assertEqual(self.settings.bone_mapping_index, index)
        self.assertEqual(self.rig.mode, 'OBJECT')
        set_stored_bone_map(self.rig, {'Hips': 'Pelvis', 'LeftUpperArm': 'Arm.L', 'RightUpperArm': 'Arm.R'})
        arm = self.rig.pose.bones['Arm.L']
        visibility = arm if hasattr(arm, 'hide') else arm.bone
        visibility.hide = True
        self.assertEqual(self.click_joint('LeftUpperArm'), {'FINISHED'})
        self.assertEqual(self.rig.mode, 'POSE')
        self.assertEqual(active_bone(self.rig).name, 'Arm.L')
        self.assertFalse(visibility.hide)
        self.assertTrue(selection_bone(active_bone(self.rig)).select)
        self.assertEqual(self.settings.bone_mapping_index, self.settings.bone_mappings.find('LeftUpperArm'))
        self.assertEqual(self.click_joint('Hips', shift=True), {'FINISHED'})
        self.assertEqual(set(build_hud_snapshot(context).selected_bones), {'Pelvis', 'Arm.L'})
        self.assertEqual(self.click_joint('LeftUpperArm', ctrl=True), {'FINISHED'})
        self.assertEqual(build_hud_snapshot(context).selected_bones, ('Pelvis',))
        self.assertEqual(self.click_joint('LeftUpperArm', alt=True), {'FINISHED'})
        self.assertEqual(set(build_hud_snapshot(context).selected_bones), {'Arm.L', 'Arm.R'})
        self.assertEqual(active_bone(self.rig).name, 'Arm.L')
        self.settings.bone_mapping_index = self.settings.bone_mappings.find('Hips')
        snapshot = build_hud_snapshot(context)
        self.assertEqual(snapshot.active_human_bone, 'Hips')
        self.assertEqual(snapshot.required_mapped, 3)
        self.assertEqual(snapshot.total_mapped, 3)

    def test_right_click_binds_directly_and_shift_binds_mirrored_bone(self):
        from dotanim.ui import ops_hud

        bpy.ops.dotanim.toggle_hud()
        self.rig.data.bones.active = self.rig.data.bones['Arm.L']
        with patch.object(ops_hud, 'bpy', SimpleNamespace()):
            self.assertEqual(self.click_joint('LeftUpperArm', key='RIGHTMOUSE'), {'FINISHED'})
            self.assertEqual(self.settings.bone_mapping_index, self.settings.bone_mappings.find('LeftUpperArm'))
            self.assertEqual(self.click_joint('RightUpperArm', key='RIGHTMOUSE', shift=True), {'FINISHED'})
        self.assertEqual(self.settings.bone_mappings['LeftUpperArm'].rig_bone, 'Arm.L')
        self.assertEqual(self.settings.bone_mappings['RightUpperArm'].rig_bone, 'Arm.R')
        self.assertEqual(self.settings.bone_mapping_index, self.settings.bone_mappings.find('RightUpperArm'))

    def test_rig_setup_draws_with_hud_off_and_on(self):
        from dotanim.ui.panels import DOTANIM_PT_rig_setup

        for enabled in (False, True):
            if enabled:
                bpy.ops.dotanim.silhouette_tab(tab='HANDS')
            layout = RecordingLayout()
            DOTANIM_PT_rig_setup.draw(SimpleNamespace(layout=layout), context)
            self.assertEqual(layout.operator_options[0][1]['depress'], enabled)
            tabs = [options['depress'] for op, options in layout.operator_options if op == 'dotanim.silhouette_tab']
            self.assertEqual(tabs, [False, enabled, False])
            style = {name for name, _ in layout.properties if name.startswith('hud_')}
            self.assertEqual(style, {'hud_dock_corner', 'hud_scale', 'hud_opacity', 'hud_labels'} if enabled else set())

    def test_unregister_reload_and_file_load_release_hud_resources(self):
        from dotanim.platform import gpu_hud

        addon = context.window_manager.keyconfigs.addon

        def keymap_items():
            return [(keymap.name, item.type, item.value, item.any) for keymap in addon.keymaps
                    for item in keymap.keymap_items if item.idname == 'dotanim.silhouette_picker'] if addon else []

        self.assertFalse(keymap_items())
        view = bpy.types.SpaceView3D
        with patch.object(view, 'draw_handler_add', wraps=view.draw_handler_add) as add, \
                patch.object(view, 'draw_handler_remove', wraps=view.draw_handler_remove) as remove:
            bpy.ops.dotanim.silhouette_tab(tab='HANDS')
            bpy.ops.dotanim.silhouette_tab(tab='FACE')
            add.assert_called_once()
            dotanim.unregister()
            remove.assert_called_once()
            self.assertFalse(gpu_hud.is_overlay_active())
            self.assertFalse(gpu_hud._hint_workspace)
            importlib.reload(dotanim)
            dotanim.register()
            self.assertTrue(all(cls.is_registered for cls in dotanim._classes()))
            self.assertFalse(keymap_items())
            with (patch.object(gpu_hud, 'interactive_region', return_value=self.region),
                  patch.object(gpu_hud, '_start_modal', return_value=True)):
                bpy.ops.dotanim.toggle_hud()
                dotanim._on_load_post('')
                self.assertFalse(gpu_hud.is_overlay_active())
                self.assertIsNone(gpu_hud._hint_workspace)
                bpy.ops.dotanim.toggle_hud()
            self.assertEqual(remove.call_count, 2)
        self.assertTrue(gpu_hud.is_overlay_active())
        self.assertFalse(keymap_items())

    def test_offscreen_renders_all_tabs_when_gpu_is_available(self):
        for tab in ('BODY', 'HANDS', 'FACE'):
            rendered = render_silhouette_offscreen(tab, mapped_bones={'Hips': 'Pelvis'}, selected_bones=('Jaw',))
            if rendered is None:
                self.skipTest('Blender has no background GPU context')
            with self.subTest(tab=tab):
                width, height, pixels = rendered
                self.assertEqual((width, height, len(pixels)), (320, 400, 320 * 400 * 4))
                self.assertEqual(pixels[:4], bytes(4))
                self.assertTrue(any(pixels[3::4]))


    def test_snapshot_skips_unset_rna_and_exec_requires_modal_owner(self):
        from dotanim.platform import gpu_hud
        from dotanim.ui.ops_hud import build_hud_snapshot

        self.rig.property_unset('dotanim_settings')
        with patch.object(gpu_hud, 'is_overlay_active', return_value=True):
            self.assertIsNone(build_hud_snapshot(context))
        self.assertFalse(self.rig.is_property_set('dotanim_settings'))
        with patch.object(gpu_hud, 'interactive_region', return_value=None):
            self.assertEqual(bpy.ops.dotanim.toggle_hud('EXEC_DEFAULT'), {'CANCELLED'})
        self.modal_add.return_value = False
        self.assertEqual(bpy.ops.dotanim.toggle_hud('EXEC_DEFAULT'), {'CANCELLED'})
        self.assertIsNone(gpu_hud.overlay_handle())
        self.modal_add.return_value = True
        self.assertEqual(bpy.ops.dotanim.toggle_hud('EXEC_DEFAULT'), {'RUNNING_MODAL'})
        self.assertIsNotNone(gpu_hud.overlay_handle())
        _, owner = self.modal_add.call_args.args
        self.assertEqual(owner._overlay, gpu_hud.overlay_handle())

    def test_all_body_nodes_avoid_the_sidebar_and_remain_hittable(self):
        from dotanim.core.humanoid import silhouette_nodes
        from dotanim.platform import gpu_hud
        from dotanim.ui.ops_hud import _hud_hit

        region = SimpleNamespace(type='WINDOW', x=7, y=19, width=800, height=600)
        sidebar = SimpleNamespace(type='UI', x=537, y=19, width=270, height=600)
        header = SimpleNamespace(type='HEADER', x=7, y=593, width=800, height=26)
        area = SimpleNamespace(type='VIEW_3D', regions=(region, sidebar, header))
        left, bottom, width, height = gpu_hud.hud_rect(region, 1., 'TOP_RIGHT', area=area, overlap=True)
        self.assertLess(left + width, sidebar.x - region.x)
        self.assertLess(bottom + height, header.y - region.y)
        self.settings.hud_dock_corner = 'TOP_RIGHT'
        self.settings.hud_scale = 1.
        self.rig.dotanim_settings.hud_tab = 'BODY'
        fake_context = SimpleNamespace(active_object=self.rig, area=area, region=region, mode='OBJECT',
                                       preferences=SimpleNamespace(system=SimpleNamespace(ui_scale=1., use_region_overlap=True)))
        event = SimpleNamespace(type='LEFTMOUSE')
        nodes = silhouette_nodes('BODY')
        self.assertEqual(len(nodes), 22)
        with patch.object(gpu_hud, 'is_overlay_active', return_value=True):
            for node in nodes:
                with self.subTest(node=node.human_bone):
                    self.assertEqual(_hud_hit(fake_context, event, left + node.x * width, bottom + node.y * height),
                                     ('', node.human_bone))

    def test_workspace_change_and_window_removal_release_owner_and_hint(self):
        from dotanim.platform import gpu_hud
        from dotanim.ui.ops_hud import DOTANIM_OT_toggle_hud

        original_window = context.window
        workspace = Mock()
        changed_workspace = SimpleNamespace(as_pointer=original_window.as_pointer, screen=original_window.screen,
                                            workspace=SimpleNamespace(as_pointer=lambda: -1))
        missing_area = SimpleNamespace(as_pointer=original_window.as_pointer, workspace=context.workspace,
                                       screen=SimpleNamespace(areas=[]))
        for window_list in ([], [changed_workspace], [missing_area]):
            with self.subTest(windows=window_list):
                self.assertEqual(bpy.ops.dotanim.toggle_hud('EXEC_DEFAULT'), {'RUNNING_MODAL'})
                _, owner = self.modal_add.call_args.args
                handle = gpu_hud.overlay_handle()
                tab = gpu_hud.overlay_tab()
                gpu_hud.set_status_hint(workspace, 'HUD hint')
                workspace.reset_mock()
                changed = SimpleNamespace(window_manager=SimpleNamespace(windows=window_list))
                view = bpy.types.SpaceView3D
                with (patch.object(view, 'draw_handler_remove', wraps=view.draw_handler_remove) as remove,
                      patch.object(gpu_hud, 'redraw_viewports') as redraw,
                      patch.object(gpu_hud, 'bpy', SimpleNamespace(context=changed, types=bpy.types))):
                    self.assertIsNone(gpu_hud.overlay_area(changed))
                    self.assertFalse(gpu_hud.is_overlay_active(context=changed))
                    gpu_hud._draw_callback()
                    self.assertEqual(gpu_hud.overlay_handle(), handle)
                    self.assertEqual(gpu_hud.overlay_tab(), tab)
                    self.assertIs(gpu_hud._hint_workspace, workspace)
                    workspace.status_text_set.assert_not_called()
                    remove.assert_not_called()
                    redraw.assert_not_called()
                with patch.object(view, 'draw_handler_remove', wraps=view.draw_handler_remove) as remove:
                    self.assertEqual(DOTANIM_OT_toggle_hud.modal(owner, changed, None), {'FINISHED'})
                    remove.assert_called_once_with(handle, 'WINDOW')
                self.assertIsNone(gpu_hud.overlay_handle())
                self.assertIsNone(gpu_hud.overlay_tab())
                self.assertIsNone(gpu_hud._hint_workspace)
                workspace.status_text_set.assert_called_once_with(None)

    def test_active_draw_only_renders(self):
        from dotanim.platform import gpu_hud

        self.assertEqual(bpy.ops.dotanim.toggle_hud('EXEC_DEFAULT'), {'RUNNING_MODAL'})
        with (patch.object(gpu_hud, '_build_hud', return_value=()) as build,
              patch.object(gpu_hud, '_draw_hud') as draw,
              patch.object(bpy.types.WorkSpace, 'status_text_set') as status,
              patch.object(bpy.types.SpaceView3D, 'draw_handler_remove') as remove):
            gpu_hud._draw_callback()
            build.assert_called_once()
            draw.assert_called_once_with(())
            status.assert_not_called()
            remove.assert_not_called()

    def test_failed_depth_state_restores_blending(self):
        from dotanim.platform import gpu_hud
        from unittest.mock import Mock

        state = Mock()
        state.blend_get.return_value = 'NONE'
        state.depth_test_get.return_value = 'LESS'
        state.depth_test_set.side_effect = (RuntimeError('injected GPU failure'), None)
        with patch.object(gpu_hud.gpu, 'state', state):
            with self.assertRaisesRegex(RuntimeError, 'injected GPU failure'):
                gpu_hud._draw_hud((None, None, (), ()))
        self.assertEqual([call.args[0] for call in state.blend_set.call_args_list], ['ALPHA', 'NONE'])


class HeadlessPipeline(unittest.TestCase):
    def setUp(self):
        self.assertFalse(hasattr(bpy.types.Object, 'dotanim_settings'))
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.source = Path(directory.name) / 'input.anim'
        self.target = Path(directory.name) / 'output.anim'
        data = bpy.data.armatures.new('Headless Armature')
        self.addCleanup(bpy.data.armatures.remove, data)
        self.armature = bpy.data.objects.new('Headless Rig', data)
        self.addCleanup(bpy.data.objects.remove, self.armature, do_unlink=True)
        context.scene.collection.objects.link(self.armature)

    def write_source_with_unsupported_section(self, clip):
        write_anim_file(clip, self.source)
        text = self.source.read_text(encoding='utf-8')
        self.source.write_text(text.replace('m_PPtrCurves: []', 'm_PPtrCurves: [unsupported]'), encoding='utf-8')

    def test_event_only_import_uses_clip_frame_range(self):
        clip = AnimClipIR('Events', sample_rate=24, settings=ClipSettings(stop_time=3),
                          events=[AnimEvent(time=1, function_name='Footstep')])
        write_anim_file(clip, self.source)
        result = import_anim_file(self.source, self.armature, scene_fps=24,
                                  options=ImportOptions(frame_start=100, set_frame_range=True))
        self.assertEqual(result.frame_range, (100, 172))
        self.assertEqual(result.clip.events, clip.events)

    def test_crop_antipodes_steps_and_total_budget(self):
        from dotanim.pipeline import service
        tracks = [FloatTrack('', f'RootQ.{axis}', cid, [Keyframe(0, v), Keyframe(1, -v)])
                  for cid in (0, 95) for axis, v in zip('xyzw', (1., 0., 0., 0.), strict=True)]
        step = FloatTrack('', 'custom', 114, [Keyframe(0, 0, out_slope=float('inf')), Keyframe(1, 1)])
        clip = AnimClipIR('Samples', sample_rate=2, float_tracks=[*tracks, step])
        service._sample_crop_clip_range(clip, .25, 1.25, zero_origin=False)
        for group in (tracks[:4], tracks[4:]):
            for index in range(len(group[0].keyframes)):
                self.assertEqual(tuple(t.keyframes[index].value for t in group), (1., 0., 0., 0.))
        self.assertEqual(evaluate_curve(step.keyframes, .75), 0)
        self.assertEqual(evaluate_curve(step.keyframes, .99), 0)
        self.assertEqual(evaluate_curve(step.keyframes, 1.), 1)
        with patch.object(service, '_MAX_CROP_KEYS', 12), self.assertRaisesRegex(ValueError, 'output keys'):
            service._sample_crop_clip_range(clip, 0, 1, zero_origin=True)

    def test_import_stamp_uses_only_parsed_bytes_and_serialize_failure_keeps_backup(self):
        from hashlib import sha256
        from dotanim.pipeline import service, clip_metadata
        from dotanim.platform.backup_store import list_backups
        write_anim_file(AnimClipIR('Bytes', events=[AnimEvent()]), self.source)
        original = self.source.read_bytes()
        replacement = original.replace(b'AnimationClip:', b'AnimationABC:')
        parser = service.parse_anim_bytes
        def edit_before_parse(raw):
            self.source.write_bytes(replacement)
            return parser(raw)
        with patch.object(service, 'parse_anim_bytes', side_effect=edit_before_parse):
            imported = service.import_anim_file(self.source, self.armature, scene_fps=24, options=ImportOptions())
        self.addCleanup(bpy.data.actions.remove, imported.action)
        self.assertEqual(clip_metadata.get_sync_stamp(imported.action).sha256, sha256(original).hexdigest())
        with patch.object(service, 'write_anim_stream', side_effect=ValueError('invalid curve')), self.assertRaises(ValueError):
            service.export_anim_file(imported.action, self.armature, self.source, options=ExportOptions())
        self.assertEqual(self.source.read_bytes(), replacement)
        self.assertEqual(list_backups(self.source), ())

    def test_fractional_range_quaternions_infinity_and_events(self):
        from dotanim.pipeline.service import _sample_crop_clip_range

        def roll(v):
            return [Keyframe(0., v, out_slope=float('inf')), Keyframe(.5, -v)]

        rotations = tuple(roll(v) for v in (0., .6, 0., .8))
        scalar = [Keyframe(0., 1., out_slope=.6, weighted_mode=2, out_weight=.7), Keyframe(.4, 3.)]
        transform = TransformTrack('Bone', rotation=rotations, position=(scalar, scalar, scalar),
                                   section_meta={'position': (3, 4, 1), 'rotation': (2, 2, 3)})
        tracks = [FloatTrack('', f'{name}.{axis}', 95, roll(value * 3))
                  for name in ('RootQ', 'MotionQ', 'LeftFootQ', 'RightFootQ', 'LeftHandQ', 'RightHandQ')
                  for axis, value in zip('xyzw', (0., .6, 0., .8), strict=True)]
        other = [FloatTrack('Bone', 'LeftFootQ.y', 95, scalar, 3, 4), FloatTrack('', 'RootQ.y', 114, scalar, 3, 4)]
        clip = AnimClipIR('Fractional', sample_rate=2., transform_tracks=[transform], float_tracks=tracks + other,
                          events=[AnimEvent(t) for t in (-.01, -.5e-6, .7500005, .76)])
        _sample_crop_clip_range(clip, 0., .75, zero_origin=False)
        self.assertEqual([e.time for e in clip.events], [0., .75])
        self.assertEqual(transform.section_meta, {'position': (2, 2, 1), 'rotation': (2, 2, 3)})
        for index, value in enumerate((0., .6, 0., .8)):
            channels = [transform.rotation[index]] + [track.keyframes for track in tracks[index::4]]
            for keys in channels:
                self.assertEqual([k.time for k in keys], [0., .5, .75])
                for key in keys:
                    self.assertAlmostEqual(key.value, value)
        for keys in [*transform.position, *(track.keyframes for track in other)]:
            for key in keys:
                self.assertEqual((key.weighted_mode, key.in_weight, key.out_weight), (0, 1/3, 1/3))
                self.assertAlmostEqual(key.value, evaluate_curve(scalar, key.time, 3, 4))
            self.assertEqual((keys[0].in_slope, keys[-1].out_slope), (0., 0.))
            for a, b in zip(keys, keys[1:]):
                self.assertEqual(a.out_slope, b.in_slope)
                self.assertAlmostEqual(a.out_slope, (b.value - a.value) / (b.time - a.time))
        self.assertTrue(all(t.pre_infinity == t.post_infinity == 2 for t in clip.float_tracks))

    def test_explicit_export_range_validation_and_sample_limit(self):
        action = bpy.data.actions.new('Bounds')
        self.addCleanup(bpy.data.actions.remove, action)
        for bounds in ((float('nan'), 1.), (0., float('inf')), (2., 1.)):
            with self.subTest(bounds=bounds), self.assertRaisesRegex(ValueError, 'finite and in chronological order'):
                export_anim_file(action, self.armature, self.target, options=ExportOptions(frame_range=bounds))
        with self.assertRaisesRegex(ValueError, "Unknown frame range mode 'INVALID'"):
            export_anim_file(action, self.armature, self.target, options=ExportOptions(frame_range_mode='INVALID'))
        with self.assertRaisesRegex(ValueError, 'sampling limit .*100000'):
            export_anim_file(action, self.armature, self.target, options=ExportOptions(frame_range=(1., 100000.5)))
        result = export_anim_file(action, self.armature, self.target, options=ExportOptions(
            frame_range_mode='INVALID', frame_range=(2.5, 2.5), zero_origin=True))
        self.assertEqual((result.clip.settings.start_time, result.clip.settings.stop_time), (0., 0.))

    def test_invalid_sample_rate_fails_with_either_fps_source(self):
        self.source.write_text('AnimationClip:\n  m_SampleRate: -5\n', encoding='utf-8')
        for use_clip_fps in (False, True):
            with self.subTest(use_clip_fps=use_clip_fps):
                with self.assertRaisesRegex(ValueError, 'sample rate must be a positive finite number'):
                    import_anim_file(self.source, self.armature, scene_fps=24,
                                     options=ImportOptions(use_clip_fps=use_clip_fps))
        self.assertIsNone(self.armature.animation_data)

    def test_service_round_trip_without_operator_registration(self):
        position = tuple([Keyframe(0, 0), Keyframe(0.5, value)] for value in (1, 0, 0))
        clip = AnimClipIR(
            'Headless Motion', ClipType.LEGACY, 30, [TransformTrack('', position=position)],
            settings=ClipSettings(start_time=-0.25, stop_time=1),
        )
        self.write_source_with_unsupported_section(clip)
        result = import_anim_file(
            self.source, self.armature, scene_fps=24,
            options=ImportOptions(use_clip_fps=True, frame_start=10, set_frame_range=True, keep_actions=True),
        )
        self.addCleanup(bpy.data.actions.remove, result.action)
        self.assertEqual(result.action, self.armature.animation_data.action)
        self.assertTrue(result.action.use_fake_user)
        self.assertEqual(tuple(result.action.frame_range), (10, 25))
        self.assertEqual(result.frame_range, (2, 40))
        self.assertEqual(result.clip.clip_type, ClipType.LEGACY)
        warning, = result.warnings
        self.assertIs(type(warning), str)
        self.assertEqual(warning, 'input.anim: Unsupported sections skipped: m_PPtrCurves')
        self.assertEqual(result.info, ())

        from dotanim.pipeline.service import quick_reexport_action
        original = self.source.read_bytes()
        with self.assertRaisesRegex(ValueError, 'skipped sections'):
            quick_reexport_action(result.action, self.armature, options=ExportOptions())
        self.assertEqual(self.source.read_bytes(), original)

        exported = export_anim_file(
            result.action, self.armature, self.target,
            options=ExportOptions(include_armature_prefix=False, evaluation_mode='FCURVE', yaml_version=6),
        )
        self.assertEqual(exported.path, self.target)
        self.assertEqual(exported.warnings, ('The copy omits skipped sections (m_PPtrCurves).',))
        written = parse_anim_file(self.target)
        self.assertEqual(written.clip_type, ClipType.LEGACY)
        self.assertEqual(written.yaml_version, 6)
        track, = written.transform_tracks
        self.assertEqual(track.path, '')
        self.assertAlmostEqual(track.position[0][-1].time, 0.5)
        self.assertAlmostEqual(track.position[0][-1].value, 1)

    def test_headless_inspector_caches_until_explicit_refresh(self):
        from dotanim.pipeline.clip_inspector import inspect_rig_clip
        from dotanim.platform.action_io import channelbag_fcurves, ensure_slot_channelbag

        action = bpy.data.actions.new('Root Curve')
        self.addCleanup(bpy.data.actions.remove, action)
        _, bag = ensure_slot_channelbag(action, 'OBJECT', self.armature.name)
        curve = channelbag_fcurves(bag).new('location', index=0)
        curve.keyframe_points.insert(1., 2.)
        original = inspect_rig_clip(self.armature, action)
        self.assertEqual(original.frame_range, (1., 1.))
        self.assertIs(inspect_rig_clip(self.armature, action), original)
        curve.keyframe_points.insert(13., 3.)
        self.assertIs(inspect_rig_clip(self.armature, action), original)
        self.assertEqual(inspect_rig_clip(self.armature, action, force=True).frame_range, (1., 13.))

    def test_bulk_writer_preserves_sampled_fcurve(self):
        from dotanim.core.math_utils import BezierPoint
        from dotanim.platform.action_io import (
            channelbag_fcurves, ensure_slot_channelbag, write_fcurve_bezier_bulk,
        )

        action = bpy.data.actions.new('Sampled Curve')
        self.addCleanup(bpy.data.actions.remove, action)
        _, bag = ensure_slot_channelbag(action, 'OBJECT', self.armature.name)
        self.assertIsNone(channelbag_fcurves(bag).find('location', index=0))
        curve = channelbag_fcurves(bag).new('location', index=0)
        curve.keyframe_points.insert(1, 2).interpolation = 'LINEAR'
        curve.keyframe_points.insert(5, 6)
        self.assertFalse(bool(curve.sampled_points))
        curve.convert_to_samples(1, 5)
        samples = [tuple(point.co) for point in curve.sampled_points]
        self.assertTrue(samples)
        self.assertTrue(bool(curve.sampled_points))

        replacement = BezierPoint(1., 20., (0., 20.), (2., 20.))
        for points in ([], [replacement]):
            with self.subTest(point_count=len(points)):
                with self.assertRaisesRegex(ValueError, r'Cannot write keyframes to sampled F-Curve location\[0\]'):
                    write_fcurve_bezier_bulk(bag, 'location', 0, points)
                self.assertFalse(curve.keyframe_points)
                self.assertEqual([tuple(point.co) for point in curve.sampled_points], samples)
                self.assertTrue(bool(curve.sampled_points))

    def test_quick_reexport_path_and_loop_modes(self):
        from dotanim.pipeline.clip_metadata import get_source_path, set_source_path
        from dotanim.pipeline.service import quick_reexport_action

        write_anim_file(AnimClipIR('Loop', settings=ClipSettings(loop_time=True),
                                   events=[AnimEvent(time=.5, function_name='Step')]), self.source)
        result = import_anim_file(self.source, self.armature, scene_fps=24, options=ImportOptions())
        action = result.action
        self.addCleanup(bpy.data.actions.remove, action)
        self.assertEqual(result.event_count, 1)
        self.assertEqual(get_source_path(action), self.source.resolve())
        result = export_anim_file(action, self.armature, self.target, options=ExportOptions())
        self.assertEqual(get_source_path(action), self.target.resolve())
        self.assertTrue(result.clip.settings.loop_time)
        for mode, loop in (('OFF', False), ('ON', True), ('AUTO', True)):
            with self.subTest(mode=mode):
                options = ExportOptions(loop_mode=mode)
                result = quick_reexport_action(action, self.armature, options=options)
                self.assertEqual(result.path, self.target.resolve())
                self.assertEqual(parse_anim_file(self.target).settings.loop_time, loop)
        native = bpy.data.actions.new('No Source')
        self.addCleanup(bpy.data.actions.remove, native)
        for item in (native, action):
            if item == action:
                set_source_path(item, self.target.parent / 'missing' / 'clip.anim')
            with self.assertRaisesRegex(FileNotFoundError, 'No previous .anim path') as raised:
                quick_reexport_action(item, self.armature, options=ExportOptions())
            self.assertIs(type(raised.exception.args[0]), str)

    def test_batch_export_sanitizes_collisions_and_continues_after_failure(self):
        from dotanim.pipeline import service
        from dotanim.platform import backup_store
        from dotanim.platform.action_io import ensure_slot_channelbag

        target_dir = self.target.parent
        actions = []
        for name in ('Walk:1', 'Blocked', 'walk?1', 'Walk*1', 'CON'):
            action = bpy.data.actions.new(name)
            self.addCleanup(bpy.data.actions.remove, action)
            ensure_slot_channelbag(action, 'OBJECT', self.armature.name)
            actions.append(action)
        race_target = target_dir / 'walk_1_2.anim'
        raced_contents = b'created between the existence check and publication'
        real_link, real_open = backup_store.os.link, backup_store.os.open

        def inspect_publication(temporary, destination):
            self.assertEqual(temporary.suffix, '.tmp')
            self.assertTrue(temporary.read_bytes().startswith(b'%YAML'))
            self.assertFalse(destination.exists())
            self.assertTrue(all(path.stat().st_size for path in target_dir.glob('*.anim')))

        def link(temporary, destination):
            inspect_publication(temporary, destination)
            if destination == race_target:
                destination.write_bytes(raced_contents)
            if destination.stem in {'Blocked', '_CON'}:
                raise PermissionError('Hard links unavailable')
            real_link(temporary, destination)

        def open_exclusive(destination, flags, mode=0o777):
            if Path(destination).stem == 'Blocked':
                raise PermissionError('Injected write failure')
            return real_open(destination, flags, mode)

        with (patch.object(backup_store.os, 'link', side_effect=link),
              patch.object(backup_store.os, 'open', side_effect=open_exclusive)):
            progress = []
            result = service.batch_export_actions(
                iter(actions), self.armature, target_dir, options=ExportOptions(), progress=progress.append,
            )
        self.assertEqual(progress, [1, 2, 3, 4, 5])
        self.assertEqual(tuple(path.name for path in result.exported), ('Walk_1.anim', 'walk_1_3.anim',
                                                                       'Walk_1_4.anim', '_CON.anim'))
        self.assertTrue(all(path.is_file() for path in result.exported))
        (name, error), = result.failed
        self.assertEqual(name, 'Blocked')
        self.assertIn('Injected write failure', error)
        self.assertFalse((target_dir / 'Blocked.anim').exists())
        self.assertEqual(race_target.read_bytes(), raced_contents)
        self.assertFalse(tuple(target_dir.glob('.dotanim_*.tmp')))
        self.assertTrue(all(path.stat().st_size for path in target_dir.glob('*.anim')))
        self.assertEqual(len(result.warnings), 5)
        self.assertTrue(all(type(warning) is str for warning in result.warnings))

    def test_service_rejects_unsupported_only_clip(self):
        self.write_source_with_unsupported_section(AnimClipIR('Unsupported'))
        with self.assertRaisesRegex(ValueError, 'No usable animation after skipping unsupported sections') as raised:
            import_anim_file(self.source, self.armature, scene_fps=24, options=ImportOptions())
        self.assertIs(type(raised.exception.args[0]), str)
        self.assertIsNone(self.armature.animation_data)

    def test_service_surfaces_import_fallback_warnings(self):
        euler = tuple([Keyframe(0, 0), Keyframe(0.5, value)] for value in (45, 0, 0))
        clip = AnimClipIR('Future Motion', transform_tracks=[TransformTrack('', euler=euler, rotation_order=99)])
        write_anim_file(clip, self.source)
        text = self.source.read_text(encoding='utf-8')
        self.source.write_text(text.replace('  serializedVersion: 7\n', '  serializedVersion: 99\n', 1),
                               encoding='utf-8')
        result = import_anim_file(self.source, self.armature, scene_fps=24, options=ImportOptions())
        self.addCleanup(bpy.data.actions.remove, result.action)
        self.assertEqual(result.clip.yaml_version, 7)
        version, skipped, rotation = result.warnings
        self.assertIn('serializedVersion', skipped)
        self.assertEqual(result.clip.unsupported_sections, ('serializedVersion',))
        self.assertIs(type(version), str)
        self.assertEqual(version, 'Unknown Unity AnimationClip serializedVersion 99. Defaulting to 7.')
        self.assertIs(type(rotation), str)
        self.assertIn('falling back to ZXY (4)', rotation)
        self.assertIn('m_RotationOrder=99', rotation)

    def test_parse_cache_replays_warnings_and_isolates_mutable_data(self):
        from dotanim.pipeline import service

        clip = AnimClipIR('Cached', float_tracks=[FloatTrack('', 'custom', 114, [Keyframe(0, 3)])],
                          events=[AnimEvent(time=.5, function_name='Step')])
        write_anim_file(clip, self.source)
        text = self.source.read_text(encoding='utf-8').replace('  serializedVersion: 7\n',
                                                               '  serializedVersion: 99\n', 1)
        self.source.write_text(text, encoding='utf-8')

        def run():
            result = import_anim_file(self.source, self.armature, scene_fps=24, options=ImportOptions())
            self.addCleanup(bpy.data.actions.remove, result.action)
            return result

        with patch.object(service, 'parse_anim_bytes', wraps=service.parse_anim_bytes) as parser:
            first = run()
            first.clip.events.clear()
            first.clip.float_tracks[0].keyframes[0].value = 12
            second = run()
            self.assertEqual(second.clip.events, clip.events)
            self.assertEqual(second.clip.float_tracks[0].keyframes[0].value, 3.)
            self.assertEqual(second.warnings, first.warnings)
            parser.assert_called_once()
            self.source.write_text(text.replace('Cached', 'Changed name'), encoding='utf-8')
            self.assertEqual(run().clip.name, 'Changed name')
            self.assertEqual(parser.call_count, 2)
            with self.assertRaises(ValueError):
                import_anim_file(self.source, self.armature, scene_fps=24, options=ImportOptions(max_bytes=1))

    def test_parse_cache_entry_and_byte_limits(self):
        from dotanim.pipeline import service

        paths = [self.source.with_name(f'{i}.anim') for i in range(5)]
        for path in paths:
            write_anim_file(AnimClipIR(path.stem, events=[AnimEvent()]), path)

        def run(path):
            result = import_anim_file(path, self.armature, scene_fps=24, options=ImportOptions())
            self.addCleanup(bpy.data.actions.remove, result.action)

        service.clear_parsed_clip_cache()
        with patch.object(service, 'parse_anim_bytes', wraps=service.parse_anim_bytes) as parser:
            for i in (0, 1, 2, 3, 0, 4, 0, 1):
                run(paths[i])
            self.assertEqual([c.args[0] for c in parser.call_args_list], [p.read_bytes() for p in (*paths, paths[1])])
            service.clear_parsed_clip_cache()
            parser.reset_mock()
            with patch.object(service, '_MAX_PARSED_CACHE_BYTES', paths[0].stat().st_size):
                for i in (0, 0, 1, 1, 0):
                    run(paths[i])
            self.assertEqual([c.args[0] for c in parser.call_args_list], [p.read_bytes() for p in (paths[0], paths[1], paths[0])])

    def test_service_preserves_existing_file_on_empty_export(self):
        from dotanim.platform.action_io import ensure_slot_channelbag

        action = bpy.data.actions.new('Empty Action')
        self.addCleanup(bpy.data.actions.remove, action)
        ensure_slot_channelbag(action, 'OBJECT', self.armature.name)
        options = ExportOptions(evaluation_mode='FCURVE')
        exported = export_anim_file(action, self.armature, self.target, options=options)
        warning, = exported.warnings
        self.assertIs(type(warning), str)
        self.assertEqual(warning, 'Exported clip contains no animation tracks or events.')
        before = self.target.read_bytes()
        with self.assertRaisesRegex(ValueError, r'The existing \.anim was kept\.'):
            export_anim_file(action, self.armature, self.target, options=options)
        self.assertEqual(self.target.read_bytes(), before)

        with self.assertRaises(FileNotFoundError) as raised:
            export_anim_file(action, self.armature, self.target.parent / 'missing' / 'output.anim', options=options)
        self.assertEqual(raised.exception.warnings, (warning,))


class ClipFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dotanim.register()
        cls.addClassCleanup(dotanim.unregister)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.scene = context.scene
        self.scene.render.fps = 24
        self.scene.frame_set(1)
        data = bpy.data.armatures.new('Armature')
        self.addCleanup(bpy.data.armatures.remove, data)
        self.arm = self.object('Rig', data)
        bpy.context.view_layer.objects.active = self.arm
        self.arm.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        hips = data.edit_bones.new('Hips')
        hips.head, hips.tail = (0, 0, 0), (0, 0, 1)
        spine = data.edit_bones.new('Spine')
        spine.parent = hips
        spine.head, spine.tail = hips.tail, (0, 0.2, 2)
        spine.roll = 0.35
        bpy.ops.object.mode_set(mode='OBJECT')
        self.spine = self.arm.pose.bones['Spine']

    def object(self, name, data=None):
        obj = bpy.data.objects.new(name, data)
        self.scene.collection.objects.link(obj)
        self.addCleanup(bpy.data.objects.remove, obj, do_unlink=True)
        return obj

    def export(self, mode, filename='output.anim'):
        # Repeated exports must see the file that established the Action's sync stamp.
        path = self.directory / filename
        self.assertEqual(bpy.ops.dotanim.export_clip(filepath=str(path), evaluation_mode=mode,
                         include_armature_prefix=False, include_ik_goals=False), {'FINISHED'})
        return parse_anim_file(path)

    def import_clip(self, clip):
        path = self.directory / 'input.anim'
        write_anim_file(clip, path)
        self.assertEqual(bpy.ops.dotanim.import_clip(filepath=str(path), use_clip_fps=True), {'FINISHED'})

    def key_location(self, owner, start=0., end=2.):
        for frame, value in [(1, start), (5, end)]:
            owner.location.x = value
            owner.keyframe_insert(data_path='location', index=0, frame=frame)
        self.scene.frame_set(1)

    def assert_fields(self, track, *expected):
        fields = {field for field in ('position', 'rotation', 'scale', 'euler') if getattr(track, field) is not None}
        self.assertEqual(fields, set(expected), track.path)

    def make_face(self):
        mesh = bpy.data.meshes.new('FaceMesh')
        self.addCleanup(bpy.data.meshes.remove, mesh)
        mesh.from_pydata([(0, 0, 0)], [], [])
        face = self.object('Face', mesh)
        face.parent = self.arm
        face.shape_key_add(name='Basis')
        return face, face.shape_key_add(name='Smile')


class ClipOperators(ClipFixture):
    def test_exact_source_long_clip_integer_frame(self):
        from dotanim.core.codec.yaml_bindings import make_activation_float_track
        from dotanim.pipeline.activation_tracks import ACTIVATION_DATA_PATH
        from dotanim.pipeline.generic_pipeline import export_generic_clip, import_generic_clip
        from dotanim.platform.action_io import active_action_slot, iter_slot_fcurves

        bpy.ops.object.mode_set(mode='EDIT')
        neck = self.arm.data.edit_bones.new('Bip001 Neck')
        neck.head, neck.tail = (0, 0, 0), (0, 1, 0)
        bpy.ops.object.mode_set(mode='OBJECT')
        bone = self.arm.pose.bones['Bip001 Neck']
        times = (16.950005, 17.300003, 17.916668)
        angles = tuple(radians(angle) / 2 for angle in (9, 10, 11))

        def keys(values):
            return [Keyframe(t, v) for t, v in zip(times, values, strict=True)]

        rotation = (keys(map(sin, angles)), keys((0,) * 3), keys((0,) * 3), keys(map(cos, angles)))
        scale = (keys((1., 1.25, .9)), keys((1.,) * 3), keys((1.,) * 3))
        track = TransformTrack(bone.name, rotation=rotation, scale=scale)
        active = make_activation_float_track('', list(zip(times, (0, 1, 0), strict=True)))
        clip = AnimClipIR('Long Clip', ClipType.GENERIC, 60, [track], [active])
        action = import_generic_clip(clip, self.arm, exact_source=True, rotation_mode='QUATERNION',
                                     include_activation_tracks=True)
        self.addCleanup(bpy.data.actions.remove, action)
        curves = {(c.data_path, c.array_index): c for c in iter_slot_fcurves(action, active_action_slot(self.arm))}
        self.scene.frame_set(1039)
        rotation_path = bone.path_from_id('rotation_quaternion')
        evaluated = tuple(curves[rotation_path, i].evaluate(1039) for i in range(4))
        for w, x, y, z in (evaluated, bone.rotation_quaternion):
            self.assertGreater(abs(w), .9)
            # Tangent and normal components relative to the expected X rotation.
            c, s = cos(angles[1]), sin(angles[1])
            error = 2 * atan2(hypot(x * c - w * s, y, z), abs(w * c + x * s))
            self.assertLess(degrees(error), .01)
        scalar = curves[bone.path_from_id('scale'), 0]
        self.assertLess(abs(scalar.evaluate(1039) - 1.25), 1e-4)
        self.assertEqual(curves[ACTIVATION_DATA_PATH, 0].evaluate(1039), 1.)
        for curve in curves.values():
            self.assertTrue({1018., 1039., 1076.} <= {p.co.x for p in curve.keyframe_points}, curve.data_path)

        exported = export_generic_clip(action, self.arm, evaluation_mode='FCURVE', include_armature_prefix=False,
                                       include_activation_tracks=True)
        path = self.directory / 'long.anim'
        write_anim_file(exported, path)
        result, = parse_anim_file(path).transform_tracks
        self.assertEqual(result.path, track.path)
        for source, output in zip((*rotation, *scale), (*result.rotation, *result.scale), strict=True):
            for key in source:
                self.assertLess(abs(evaluate_curve(output, key.time) - key.value), 1e-4)

    def test_exact_source_keeps_jump_limits_and_distinct_neighbor(self):
        from dotanim.pipeline.curve_import import _import_frame_knots

        low = 17.300003
        high = low + 1e-9  # Same Blender coordinate, opposite sides of a jump.
        neighbor = (1038 + 2 ** -12) / 60
        knots = _import_frame_knots({low, high, neighbor}, {high}, 60, 1, None, False)
        self.assertEqual(knots, [(1039., low, high, True), (1039 + 2 ** -12, neighbor, neighbor, False)])

    def test_face_slot_cannot_publish_through_another_rigs_object_slot(self):
        from dotanim.pipeline import clip_metadata as meta, service
        from dotanim.platform import action_io
        from dotanim.platform.backup_store import capture_sync_stamp
        from dotanim.platform.clip_properties import clip_metadata_digest

        if not action_io.supports_slotted_actions():
            self.skipTest('Requires native Action slots')
        self.key_location(self.spine)
        action = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        object_slot = action_io.active_action_slot(self.arm)
        target = self.directory / 'rig_a.anim'
        options = ExportOptions(evaluation_mode='FCURVE')
        export_anim_file(action, self.arm, target, options=options)
        original = target.read_bytes()
        stamp = capture_sync_stamp(target)
        self.assertEqual(meta.get_sync_stamp(action, object_slot), stamp)

        other = self.object('Rig B', self.arm.data)
        face, smile = self.make_face()
        face.parent = other
        keys = face.data.shape_keys
        slot, _ = action_io.ensure_slot_channelbag(action, 'KEY', keys.name)
        action_io.assign_action_slot(keys, action, slot)
        smile.value = 0.75
        smile.keyframe_insert('value', frame=12)
        self.assertEqual(action_io.object_slot_count(action), 1)
        self.assertIsNone(action_io.find_action_slot(action, other, 'OBJECT'))
        metadata = clip_metadata_digest(action, object_slot)
        for export, args in ((service.quick_reexport_action, ()), (export_anim_file, (target,))):
            with self.subTest(export=export.__name__):
                with self.assertRaisesRegex(ValueError, 'no compatible OBJECT slot'):
                    export(action, other, *args, options=options)
                self.assertEqual(target.read_bytes(), original)
                self.assertEqual(meta.get_source_path(action, object_slot), target.resolve())
                self.assertEqual(meta.get_sync_stamp(action, object_slot), stamp)
                self.assertEqual(clip_metadata_digest(action, object_slot), metadata)

        facial = bpy.data.actions.new('Rig B Face')
        self.addCleanup(bpy.data.actions.remove, facial)
        slot, _ = action_io.ensure_slot_channelbag(facial, 'KEY', keys.name)
        action_io.assign_action_slot(keys, facial, slot)
        smile.keyframe_insert('value', frame=12)
        self.assertEqual(action_io.object_slot_count(facial), 0)
        face_target = self.directory / 'rig_b_face.anim'
        export_anim_file(facial, other, face_target, options=options)
        service.quick_reexport_action(facial, other, options=options)
        exported = parse_anim_file(face_target)
        self.assertEqual([track.attribute for track in exported.float_tracks], ['blendShape.Smile'])

    def test_key_only_export_rejects_face_moved_to_another_scene(self):
        from dotanim.pipeline import clip_inspector, service

        face, smile = self.make_face()
        for frame, value in ((1, 0.4), (25, 0.8)):
            smile.value = value
            smile.keyframe_insert('value', frame=frame)
        action = face.data.shape_keys.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        target = self.directory / 'Face.anim'
        options = ExportOptions()
        export_anim_file(action, self.arm, target, options=options)
        clip_inspector.refresh_clip_list_cache(self.arm, scene=self.scene)
        self.assertTrue(bpy.ops.dotanim.quick_reexport.poll())
        self.assertEqual(len(parse_anim_file(target).float_tracks), 1)
        original = target.read_bytes()

        other_scene = bpy.data.scenes.new('Other Scene')
        self.addCleanup(bpy.data.scenes.remove, other_scene)
        other_scene.collection.objects.link(face)
        self.scene.collection.objects.unlink(face)
        self.assertEqual(face.parent, self.arm)
        self.assertTrue(clip_inspector.cached_rig_keys(self.arm, self.scene))
        self.assertFalse(bpy.ops.dotanim.quick_reexport.poll())
        with self.assertRaisesRegex(ValueError, 'no compatible slot for this armature'):
            service.quick_reexport_action(action, self.arm, options=options, scene=self.scene)
        self.assertEqual(target.read_bytes(), original)

    def test_shared_key_only_action_quick_reexport_isolates_links(self):
        from dotanim.pipeline import clip_metadata as meta, service
        from dotanim.platform import action_io
        from dotanim.ui.panels import DOTANIM_PT_main

        if not action_io.supports_slotted_actions():
            self.skipTest('Requires native Action slots')
        action = bpy.data.actions.new('Shared Face')
        self.addCleanup(bpy.data.actions.remove, action)
        other = self.object('Rig B', self.arm.data)
        slots, targets = [], []
        for rig, name, value in ((self.arm, 'A', 0.4), (other, 'B', 0.9)):
            face, smile = self.make_face()
            face.name = f'Face{name}'
            if rig == self.arm:
                face.parent = None
                face.modifiers.new('Rig A binding', 'ARMATURE').object = rig
            else:
                face.parent = rig
            keys = face.data.shape_keys
            slot, _ = action_io.ensure_slot_channelbag(action, 'KEY', face.name)
            action_io.assign_action_slot(keys, action, slot)
            smile.value = value
            smile.keyframe_insert('value', frame=1)
            slots.append(slot)
            targets.append(self.directory / f'Rig{name}.anim')
        self.assertEqual(action_io.object_slot_count(action), 0)
        for rig, slot, target, version in zip((self.arm, other), slots, targets, (6, 7), strict=True):
            self.assertEqual(service.resolve_export_slot(action, rig, scene=self.scene), slot)
            export_anim_file(action, rig, target, options=ExportOptions(yaml_version=version))
            self.assertEqual(meta.get_source_path(action, slot), target.resolve())
        self.assertNotIn(meta.SOURCE_PATH_KEY, action)
        self.assertIsNone(meta.get_source_path(action))
        original_b = targets[1].read_bytes(), targets[1].stat().st_mtime_ns
        session_state.mark_action_dirty(action, slots[0])
        self.assertEqual(session_state.refresh_action_sync_status(action, slots[1]), 'SYNCED')
        for rig, target, label in zip((self.arm, other), targets, ('Unsynced edits', 'Linked'), strict=True):
            context.view_layer.objects.active = rig
            layout = RecordingLayout()
            with (
                patch.object(service, 'resolve_export_slot', side_effect=AssertionError('resolved during redraw')),
                patch.object(Path, 'stat', side_effect=AssertionError('disk access during redraw')),
            ):
                self.assertTrue(bpy.ops.dotanim.quick_reexport.poll())
                DOTANIM_PT_main.draw(SimpleNamespace(layout=layout), context)
            self.assertTrue(any(label in text and target.name in text for text in layout.labels))
        context.view_layer.objects.active = self.arm
        with patch.object(service, 'quick_reexport_action', wraps=service.quick_reexport_action) as quick:
            self.assertEqual(bpy.ops.dotanim.quick_reexport('INVOKE_DEFAULT'), {'FINISHED'})
            self.assertEqual(quick.call_args.kwargs['reviewed_path'], targets[0].resolve())
        self.assertEqual((targets[1].read_bytes(), targets[1].stat().st_mtime_ns), original_b)
        for name, target, weight, version in zip('AB', targets, (40, 90), (6, 7), strict=True):
            clip = parse_anim_file(target)
            self.assertEqual(clip.yaml_version, version)
            track, = clip.float_tracks
            self.assertEqual((track.path, track.attribute), (f'Face{name}', 'blendShape.Smile'))
            self.assertAlmostEqual(track.keyframes[0].value, weight, places=4)
        self.assertTrue(bpy.ops.dotanim.restore_previous_export.poll())
        self.assertEqual(bpy.ops.dotanim.restore_previous_export(), {'FINISHED'})
        self.assertEqual((targets[1].read_bytes(), targets[1].stat().st_mtime_ns), original_b)
        third, _ = self.make_face()
        keys = third.data.shape_keys
        slot, _ = action_io.ensure_slot_channelbag(action, 'KEY', keys.name)
        action_io.assign_action_slot(keys, action, slot)
        with self.assertRaisesRegex(ValueError, 'no unambiguous slot'):
            service.quick_reexport_action(action, self.arm, options=ExportOptions())

    def test_reparented_single_key_slot_is_no_longer_live_on_the_old_rig(self):
        from dotanim.pipeline import clip_inspector, clip_metadata as meta, service
        from dotanim.platform import action_io
        from dotanim.ui.common import active_clip_binding

        if not action_io.supports_slotted_actions():
            self.skipTest('Requires native Action slots')
        face, smile = self.make_face()
        source = (self.directory / 'Face.anim').resolve()
        action = bpy.data.actions.new('Face')
        self.addCleanup(bpy.data.actions.remove, action)
        keys = face.data.shape_keys
        slot, _ = action_io.ensure_slot_channelbag(action, 'KEY', keys.name)
        action_io.assign_action_slot(keys, action, slot)
        for frame, value in ((1, 0.3), (25, 0.8)):
            smile.value = value
            smile.keyframe_insert('value', frame=frame)
        meta.store_clip_metadata(action, AnimClipIR('Face', events=[AnimEvent(function_name='Notify')]))
        export_anim_file(action, self.arm, source, options=ExportOptions())
        self.assertEqual([slot.target_id_type for slot in action.slots], ['KEY'])
        self.assertIsNone(service.resolve_export_slot(action, self.arm, scene=self.scene))
        self.assertEqual(active_clip_binding(context, self.arm), (action, None))
        self.assertTrue(bpy.ops.dotanim.reveal_clip_folder.poll())
        curve, = action_io.iter_slot_fcurves(action, slot)
        for mute in (True, False):
            self.assertEqual(bpy.ops.dotanim.toggle_shapekey_mute(mesh_name=face.name, key_name='Smile', mute=mute),
                             {'FINISHED'})
            self.assertEqual(curve.mute, mute)
        other = self.object('Rig B', self.arm.data)
        face.parent = other
        with patch.object(clip_inspector, 'inspect_armature', side_effect=AssertionError('walked scene')):
            self.assertEqual(active_clip_binding(context, self.arm), (None, None))
            self.assertFalse(bpy.ops.dotanim.quick_reexport.poll())
        original = source.read_bytes(), source.stat().st_mtime_ns
        with self.assertRaisesRegex(ValueError, 'no compatible slot'):
            service.quick_reexport_action(action, self.arm, options=ExportOptions())
        self.assertEqual((source.read_bytes(), source.stat().st_mtime_ns), original)
        self.assertIsNone(service.resolve_export_slot(action, other, scene=self.scene))
        self.assertTrue(session_state.is_export_path_approved(action, None, source.resolve(), rig=self.arm))
        self.assertFalse(session_state.is_export_path_approved(action, None, source.resolve(), rig=other))

    def test_shared_native_key_slot_blocks_quick_export_and_restore_for_both_rigs(self):
        from dotanim.pipeline import service
        from dotanim.platform import action_io
        from dotanim.ui.ops_export import DOTANIM_OT_quick_reexport as quick
        from dotanim.ui.ops_export import DOTANIM_OT_restore_previous_export as restore

        if not action_io.supports_slotted_actions():
            self.skipTest('Requires native Action slots')
        other = self.object('Rig B', self.arm.data)
        for slot_count in (1, 2):
            with self.subTest(slot_count=slot_count):
                action = bpy.data.actions.new(f'{slot_count} KEY slots')
                self.addCleanup(bpy.data.actions.remove, action)
                face_a, _ = self.make_face()
                face_b, smile_b = self.make_face()
                face_b.parent = other
                keys_a, keys_b = face_a.data.shape_keys, face_b.data.shape_keys
                slot_b, _ = action_io.ensure_slot_channelbag(action, 'KEY', keys_b.name)
                action_io.assign_action_slot(keys_b, action, slot_b)
                smile_b.value = 0.8
                for frame in (1, 5):
                    smile_b.keyframe_insert('value', frame=frame)
                if slot_count == 2:
                    slot_a, _ = action_io.ensure_slot_channelbag(action, 'KEY', keys_a.name)
                    action_io.assign_action_slot(keys_a, action, slot_a)
                    keys_a.key_blocks['Smile'].keyframe_insert('value', frame=1)
                    target_a = self.directory / 'RigA.anim'
                    export_anim_file(action, self.arm, target_a, options=ExportOptions())
                    original_a = target_a.read_bytes()
                target = (self.directory / f'RigB-{slot_count}.anim').resolve()
                for version in (6, 7):
                    export_anim_file(action, other, target, options=ExportOptions(yaml_version=version))
                original = target.read_bytes(), target.stat().st_mtime_ns
                for rig in (self.arm, other):
                    action_io.assign_action_without_slot(rig, action)
                for via_nla in (False, True):
                    with self.subTest(via_nla=via_nla):
                        if via_nla:
                            action_io.clear_action_binding(keys_a)
                            track = keys_a.animation_data.nla_tracks.new()
                            strip = track.strips.new(action.name, 1, action)
                            strip.action_slot = slot_b
                        else:
                            action_io.assign_action_slot(keys_a, action, slot_b, record_owner=False)
                        for rig in (self.arm, other):
                            current = SimpleNamespace(active_object=rig, scene=self.scene)
                            with self.assertRaisesRegex(ValueError, 'ShapeKey slot is shared'):
                                service.quick_reexport_action(action, rig, options=ExportOptions())
                            op = SimpleNamespace(report=Mock())
                            self.assertEqual(restore.execute(op, current), {'CANCELLED'})
                            self.assertIn('ShapeKey slot is shared', op.report.call_args.args[1])
                            self.assertEqual((target.read_bytes(), target.stat().st_mtime_ns), original)
                keys_a.animation_data.nla_tracks.remove(track)
                action_io.clear_action_binding(keys_b)
                action_io.assign_action_slot(keys_a, action, slot_b, record_owner=False)
                resolved_slot = None if slot_count == 1 else slot_b
                self.assertEqual(service.resolve_export_slot(action, self.arm, scene=self.scene), resolved_slot)
                self.assertTrue(session_state.is_export_path_approved(action, resolved_slot, target, rig=other))
                op = SimpleNamespace(report=Mock(), allow_overwrite_conflict=False)
                current = SimpleNamespace(active_object=self.arm, scene=self.scene)
                self.assertEqual(quick.execute(op, current), {'CANCELLED'})
                self.assertIn('Confirm the linked export destination', op.report.call_args.args[1])
                self.assertEqual((target.read_bytes(), target.stat().st_mtime_ns), original)
                if slot_count == 2:
                    self.assertEqual(target_a.read_bytes(), original_a)
                action_io.clear_action_binding(keys_a)

    def test_regular_export_refuses_a_lossy_key_slot_source(self):
        from dotanim.pipeline import clip_metadata as meta
        from dotanim.platform import action_io

        if not action_io.supports_slotted_actions():
            self.skipTest('Requires native Action slots')
        action = bpy.data.actions.new('Two facial sources')
        self.addCleanup(bpy.data.actions.remove, action)
        other = self.object('Rig B', self.arm.data)
        for rig in (self.arm, other):
            face, smile = self.make_face()
            face.parent = rig
            keys = face.data.shape_keys
            slot, _ = action_io.ensure_slot_channelbag(action, 'KEY', keys.name)
            action_io.assign_action_slot(keys, action, slot)
            smile.keyframe_insert('value', frame=1)
        source = self.directory / 'LossyFace.anim'
        original = b'AnimationClip:\n  m_Name: Face\n  m_IntCurves: [{path: Face}]\n  m_Events:\n  - time: 0\n'
        source.write_bytes(original)
        self.assertEqual(parse_anim_file(source).unsupported_sections, ('m_IntCurves',))
        meta.set_source_path(action, source.resolve(), slot)
        meta.set_skipped_sections(action, ('m_IntCurves',), slot)
        self.assertNotIn(meta.SKIPPED_SECTIONS_KEY, action)
        for rig in (self.arm, other):
            with self.subTest(rig=rig.name), self.assertRaisesRegex(ValueError, 'm_IntCurves'):
                export_anim_file(action, rig, source, options=ExportOptions())
            self.assertEqual(source.read_bytes(), original)

        object_slot, _ = action_io.ensure_slot_channelbag(action, 'OBJECT', other.name)
        action_io.assign_action_slot(other, action, object_slot)
        self.key_location(other)
        with self.assertRaisesRegex(ValueError, 'm_IntCurves'):
            export_anim_file(action, other, source, options=ExportOptions())
        self.assertEqual(source.read_bytes(), original)

    def test_same_size_slot_replacement_invalidates_object_slot_count(self):
        from dotanim.platform import action_io

        if not action_io.supports_slotted_actions():
            self.skipTest('Requires native Action slots')
        action = bpy.data.actions.new('Slot Replacement')
        self.addCleanup(bpy.data.actions.remove, action)
        action.slots.new('OBJECT', 'Body A')
        face = action.slots.new('KEY', 'Face')
        session_state.index_legacy_snapshot_slots(action)
        self.assertFalse(session_state.has_multiple_object_slots(action, cached_only=True))
        action.slots.remove(face)
        action.slots.new('OBJECT', 'Body B')
        self.assertEqual(len(action.slots), 2)
        self.assertTrue(session_state.has_multiple_object_slots(action, cached_only=True))
        self.assertTrue(session_state.has_multiple_object_slots(action))

    def test_one_rig_with_multiple_key_slots_keeps_the_action_wide_link(self):
        from dotanim.pipeline import clip_metadata as meta, service
        from dotanim.platform import action_io

        if not action_io.supports_slotted_actions():
            self.skipTest('Requires native Action slots')
        action = bpy.data.actions.new('One Rig Two Faces')
        self.addCleanup(bpy.data.actions.remove, action)
        for _ in range(2):
            face, smile = self.make_face()
            keys = face.data.shape_keys
            slot, _ = action_io.ensure_slot_channelbag(action, 'KEY', keys.name)
            action_io.assign_action_slot(keys, action, slot)
            smile.keyframe_insert('value', frame=1)
        action_io.clear_action_binding(keys)
        self.assertIsNone(service.resolve_export_slot(action, self.arm, scene=self.scene))
        target = self.directory / 'BothFaces.anim'
        export_anim_file(action, self.arm, target, options=ExportOptions())
        self.assertEqual(meta.get_source_path(action), target.resolve())
        self.assertTrue(bpy.ops.dotanim.quick_reexport.poll())
        self.assertEqual(len(parse_anim_file(target).float_tracks), 2)

    def test_combined_facial_export_keeps_its_link_alongside_scoped_links(self):
        from dotanim.pipeline import clip_inspector, clip_metadata as meta, service
        from dotanim.platform import action_io
        from dotanim.ui.ops_export import DOTANIM_OT_quick_reexport as quick
        from dotanim.ui.panels import DOTANIM_PT_main

        if not action_io.supports_slotted_actions():
            self.skipTest('Requires native Action slots')
        action = bpy.data.actions.new('Combined Face')
        self.addCleanup(bpy.data.actions.remove, action)
        other = self.object('Rig B', self.arm.data)
        faces = {}
        for rig in (self.arm, other):
            face, smile = self.make_face()
            face.parent = rig
            keys = face.data.shape_keys
            slot, _ = action_io.ensure_slot_channelbag(action, 'KEY', keys.name)
            action_io.assign_action_slot(keys, action, slot)
            smile.keyframe_insert('value', frame=1)
            faces[rig] = face, slot, (self.directory / f'{rig.name}.anim').resolve()
        for rig, (_, _, source) in faces.items():
            export_anim_file(action, rig, source, options=ExportOptions())
        face_b, _, _ = faces[other]
        face_b.parent = self.arm
        target = (self.directory / 'BothFaces.anim').resolve()
        export_anim_file(action, self.arm, target, options=ExportOptions(yaml_version=7))
        self.assertEqual(meta.get_source_path(action), target)
        self.assertEqual(meta.read_clip_yaml_version(action), 7)
        self.assertTrue(bpy.ops.dotanim.quick_reexport.poll())
        originals = [(source, source.read_bytes()) for _, _, source in faces.values()]

        face_b.parent = other
        clip_inspector.refresh_clip_list_cache(self.arm, scene=self.scene)
        face_b.parent = self.arm
        panel = RecordingLayout()
        DOTANIM_PT_main.draw(SimpleNamespace(layout=panel), context)
        self.assertTrue(any(faces[self.arm][2].name in label for label in panel.labels))
        self.assertIsNone(service.resolve_export_slot(action, self.arm, scene=self.scene))
        self.assertTrue(session_state.is_export_path_approved(action, None, target, rig=self.arm))
        wm = Mock()
        wm.invoke_props_dialog.return_value = {'RUNNING_MODAL'}
        ctx = SimpleNamespace(active_object=self.arm, scene=self.scene, window_manager=wm)
        op = SimpleNamespace(
            execute=Mock(return_value={'FINISHED'}), report=Mock(), layout=RecordingLayout(),
        )
        self.assertEqual(quick.invoke(op, ctx, None), {'RUNNING_MODAL'})
        op.execute.assert_not_called()
        wm.invoke_props_dialog.assert_called_once()
        quick.draw(op, ctx)
        self.assertEqual(''.join(op.layout.labels[1:]), str(target))

        self.assertEqual(bpy.ops.dotanim.quick_reexport(), {'FINISHED'})
        self.assertEqual({track.path for track in parse_anim_file(target).float_tracks},
                         {face.name for face, _, _ in faces.values()})
        for _, slot, source in faces.values():
            self.assertEqual(meta.get_source_path(action, slot), source)
        for source, original in originals:
            self.assertEqual(source.read_bytes(), original)
        self.assertIsNone(service.resolve_export_slot(action, self.arm, scene=self.scene))

    def test_key_only_rig_range_ignores_foreign_object_and_key_slots(self):
        from dotanim.pipeline.clip_inspector import inspect_rig_clip
        from dotanim.pipeline.clip_switcher import switch_rig_action
        from dotanim.platform import action_io

        if not action_io.supports_slotted_actions():
            self.skipTest('Requires native Action slots')
        self.addCleanup(setattr, self.scene, 'frame_end', self.scene.frame_end)
        self.addCleanup(setattr, self.scene, 'frame_start', self.scene.frame_start)
        other = self.object('Body Owner', self.arm.data)
        self.key_location(other)
        action = other.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        for rig, frames in ((self.arm, (12, 18)), (other, (36, 48))):
            face, smile = self.make_face()
            face.parent = rig
            keys = face.data.shape_keys
            slot, _ = action_io.ensure_slot_channelbag(action, 'KEY', keys.name)
            action_io.assign_action_slot(keys, action, slot)
            for frame in frames:
                smile.keyframe_insert('value', frame=frame)
            action_io.clear_action_binding(keys)
        self.assertEqual(action_io.action_frame_range(action), (1, 48))
        self.assertEqual(inspect_rig_clip(self.arm, action, force=True).frame_range, (12, 18))
        self.assertEqual(switch_rig_action(self.arm, action, scene=self.scene, sync_scene_range=True), (12, 18))
        self.scene.frame_start, self.scene.frame_end = 1, 100
        self.assertEqual(bpy.ops.dotanim.sync_scene_range(), {'FINISHED'})
        self.assertEqual((self.scene.frame_start, self.scene.frame_end), (12, 18))

    def test_refresh_clip_summary_does_not_allocate_rig_settings(self):
        self.assertFalse(self.arm.is_property_set('dotanim_settings'))
        self.assertEqual(bpy.ops.dotanim.refresh_clip_summary(), {'FINISHED'})
        self.assertFalse(self.arm.is_property_set('dotanim_settings'))

    def test_humanoid_auto_export_preserves_equal_endpoint_bezier_turn(self):
        from dotanim.pipeline.humanoid_pipeline import export_humanoid_clip, import_humanoid_clip
        from dotanim.platform.action_io import active_action_slot, iter_slot_fcurves

        hips = self.arm.pose.bones['Hips']
        hips.rotation_mode = 'XYZ'
        for frame in (1, 25):
            hips.keyframe_insert('rotation_euler', index=0, frame=frame)
        action = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        curve, = iter_slot_fcurves(action, active_action_slot(self.arm))
        first, last = curve.keyframe_points
        first.interpolation = 'BEZIER'
        first.handle_right_type = last.handle_left_type = 'FREE'
        first.handle_right, last.handle_left = (9, 4 * pi / 3), (17, 4 * pi / 3)
        curve.update()
        self.assertAlmostEqual(curve.evaluate(13), pi, places=5)
        frames = (1, 7, 13, 19, 25)
        expected = []
        for frame in frames:
            self.scene.frame_set(frame)
            expected.append(hips.matrix_basis.to_quaternion())
        clip = export_humanoid_clip(action, self.arm, auto_tpose=False, evaluation_mode='AUTO')
        root_x = next(track for track in clip.float_tracks if track.attribute == 'RootQ.x')
        self.assertGreater(len(root_x.keyframes), 2)
        imported = import_humanoid_clip(clip, self.arm, auto_tpose=False)
        self.addCleanup(bpy.data.actions.remove, imported)
        for frame, rotation in zip(frames, expected, strict=True):
            self.scene.frame_set(frame)
            self.assertGreater(abs(hips.matrix_basis.to_quaternion().dot(rotation)), 0.9999)

    def test_hybrid_humanoid_to_prefixed_generic_merges_hips_tracks(self):
        self.arm.name = 'Hero'
        self.arm.dotanim_settings.auto_tpose = False
        scale = tuple([Keyframe(0, 1), Keyframe(1, 2)] for _ in 'xyz')
        root = FloatTrack('', 'RootT.x', 95, [Keyframe(0, 0), Keyframe(1, 0.25)])
        muscle = FloatTrack('', 'Spine Front-Back', 95, [Keyframe(0, 0), Keyframe(1, 0)])
        tracks = [TransformTrack('Hips', scale=scale)]
        self.import_clip(AnimClipIR('Hybrid', ClipType.HUMANOID, 24, tracks, [root, muscle]))
        action = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        path = self.directory / 'Generic.anim'
        options = ExportOptions(clip_type=ClipType.GENERIC, include_armature_prefix=True, evaluation_mode='FCURVE')
        export_anim_file(action, self.arm, path, options=options)
        exported = parse_anim_file(path).transform_tracks
        self.assertCountEqual([track.path for track in exported], ['Hero/Hips', 'Hero/Hips/Spine'])
        track, = (track for track in exported if track.path == 'Hero/Hips')
        self.assertEqual(track.path, 'Hero/Hips')
        self.assertIsNotNone(track.position)
        self.assertEqual(track.scale, scale)

    def test_hybrid_humanoid_to_prefixed_generic_preserves_distinct_hips_tracks(self):
        self.arm.name = 'Hero'
        self.arm.dotanim_settings.auto_tpose = False
        constant = [Keyframe(0, 1), Keyframe(1, 1)]
        tracks = [
            TransformTrack(path, scale=([Keyframe(0, 1), Keyframe(1, end)], constant, constant))
            for path, end in (('Hips', 2), ('Hero/Hips', 9))
        ]
        root = FloatTrack('', 'RootT.x', 95, [Keyframe(0, 0), Keyframe(1, 0.25)])
        muscle = FloatTrack('', 'Spine Front-Back', 95, [Keyframe(0, 0), Keyframe(1, 0)])
        self.import_clip(AnimClipIR('Hybrid', ClipType.HUMANOID, 24, tracks, [root, muscle]))
        action = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        path = self.directory / 'Generic.anim'
        options = ExportOptions(clip_type=ClipType.GENERIC, include_armature_prefix=True, evaluation_mode='FCURVE')
        export_anim_file(action, self.arm, path, options=options)
        exported = parse_anim_file(path).transform_tracks
        self.assertCountEqual([track.path for track in exported], ['Hips', 'Hero/Hips', 'Hero/Hips/Spine'])
        exported = [track for track in exported if track.path != 'Hero/Hips/Spine']
        self.assertEqual({track.path: track.scale[0][-1].value for track in exported}, {'Hips': 2, 'Hero/Hips': 9})

    def test_quick_reexport_keeps_distinct_generic_paths_with_the_same_bone_alias(self):
        from dotanim.pipeline.service import quick_reexport_action

        self.arm.name = 'Hero'
        tracks = [
            TransformTrack(path, position=([Keyframe(0, start), Keyframe(1, end)],
                                           [Keyframe(0, 0), Keyframe(1, 0)],
                                           [Keyframe(0, 0), Keyframe(1, 0)]))
            for path, start, end in (('Hips', 1, 2), ('Hero/Hips', 7, 9))
        ]
        source = self.directory / 'Distinct.anim'
        write_anim_file(AnimClipIR('Distinct', ClipType.GENERIC, 24, tracks), source)
        action = import_anim_file(source, self.arm, scene_fps=24, options=ImportOptions()).action
        self.addCleanup(bpy.data.actions.remove, action)
        quick_reexport_action(action, self.arm, options=ExportOptions(evaluation_mode='FCURVE'))
        exported = parse_anim_file(source).transform_tracks
        self.assertEqual(len(exported), 2)
        by_path = {track.path: track.position for track in exported}
        self.assertEqual(by_path.keys(), {'Hips', 'Hero/Hips'})
        for track in tracks:
            for actual, expected in zip(by_path[track.path], track.position, strict=True):
                for step in range(25):
                    time = step / 24
                    self.assertAlmostEqual(evaluate_curve(actual, time), evaluate_curve(expected, time), places=5)

    def test_inactive_action_exports_ignore_the_active_actions_pose(self):
        from dotanim.pipeline.generic_pipeline import export_generic_clip
        from dotanim.pipeline.humanoid_pipeline import export_humanoid_clip
        from dotanim.platform import action_io

        hips = self.arm.pose.bones['Hips']
        for frame, value in ((1, 0), (25, 6)):
            hips.location.y = value
            hips.keyframe_insert('location', index=1, frame=frame)
        active = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, active)
        active_slot = action_io.active_action_slot(self.arm)
        inactive = bpy.data.actions.new('Inactive Hips X')
        self.addCleanup(bpy.data.actions.remove, inactive)
        slot, _ = action_io.ensure_slot_channelbag(inactive, 'OBJECT', self.arm.name)
        action_io.assign_action_slot(self.arm, inactive, slot)
        hips.location.x = 1
        for frame in (1, 25):
            hips.keyframe_insert('location', index=0, frame=frame)
        action_io.assign_action_slot(self.arm, active, active_slot)
        for mode in ('FCURVE', 'DEPSGRAPH'):
            roots = []
            for frame, live_y in ((1, 0), (25, 6)):
                with self.subTest(mode=mode, frame=frame):
                    self.scene.frame_set(frame)
                    self.assertEqual(hips.location.y, live_y)
                    generic = export_generic_clip(inactive, self.arm, evaluation_mode=mode)
                    track, = generic.transform_tracks
                    self.assertEqual(tuple(channel[-1].value for channel in track.position), (-1, 0, 0))
                    human = export_humanoid_clip(inactive, self.arm, auto_tpose=False, evaluation_mode=mode)
                    roots.append([track for track in human.float_tracks if track.attribute.startswith('RootT.')])
                    self.assertEqual(self.arm.animation_data.action, active)
            self.assertEqual(len(roots), 2)
            self.assertEqual(len(roots[0]), 3)
            self.assertEqual(*roots)

    def test_inactive_visual_export_resets_outgoing_object_motion_only(self):
        from dotanim.pipeline.generic_pipeline import export_generic_clip
        from dotanim.platform import action_io

        for frame, value in ((1, 0), (25, 8)):
            self.arm.location.x = value
            self.arm.keyframe_insert('location', index=0, frame=frame)
        active = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, active)
        active_slot = action_io.active_action_slot(self.arm)
        inactive = bpy.data.actions.new('Object Y')
        self.addCleanup(bpy.data.actions.remove, inactive)
        slot, _ = action_io.ensure_slot_channelbag(inactive, 'OBJECT', self.arm.name)
        action_io.assign_action_slot(self.arm, inactive, slot)
        for frame, value in ((1, 0), (25, 2)):
            self.arm.location.y = value
            self.arm.keyframe_insert('location', index=1, frame=frame)
        action_io.assign_action_slot(self.arm, active, active_slot)
        self.arm.location.z = 3
        for frame, live_x in ((1, 0), (25, 8)):
            with self.subTest(frame=frame):
                self.scene.frame_set(frame)
                self.assertEqual(self.arm.location.x, live_x)
                clip = export_generic_clip(inactive, self.arm, evaluation_mode='DEPSGRAPH')
                root, = clip.transform_tracks
                self.assertTrue(all(key.value == 0 for key in root.position[0]))
                self.assertTrue(all(key.value == 3 for key in root.position[1]))
                self.assertEqual(self.arm.location.x, live_x)
        action_io.clear_action_binding(self.arm)
        self.arm.location.x = 4
        root, = export_generic_clip(inactive, self.arm, evaluation_mode='DEPSGRAPH').transform_tracks
        self.assertTrue(all(key.value == -4 for key in root.position[0]))

        track = self.arm.animation_data.nla_tracks.new()
        strip = track.strips.new(active.name, 1, active)
        if action_io.supports_slotted_actions():
            strip.action_slot = active_slot
        self.scene.frame_set(25)
        self.assertEqual(self.arm.location.x, 8)
        root, = export_generic_clip(inactive, self.arm, evaluation_mode='DEPSGRAPH').transform_tracks
        self.assertTrue(all(key.value == 0 for key in root.position[0]))
        self.assertEqual(self.arm.location.x, 8)
        self.assertTrue(self.arm.animation_data.use_nla)
        strip.mute = True
        self.arm.location.x = 4
        root, = export_generic_clip(inactive, self.arm, evaluation_mode='DEPSGRAPH').transform_tracks
        self.assertTrue(all(key.value == -4 for key in root.position[0]))

    def test_visual_export_preserves_live_pose_edits_on_success_and_failure(self):
        from dotanim.pipeline import generic_pipeline, visual_math

        hips = self.arm.pose.bones['Hips']
        self.key_location(hips)
        self.key_location(self.arm)
        action = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        face, smile = self.make_face()
        smile.value = 0.70
        smile.keyframe_insert('value', frame=1)
        self.addCleanup(bpy.data.actions.remove, face.data.shape_keys.animation_data.action)
        self.scene.frame_set(2, subframe=0.25)
        hips.location.x, self.arm.location.x = 8, 9
        hips.rotation_euler.z, hips.scale.y = 0.3, 1.5
        smile.value = 0.93

        def pose():
            return tuple(tuple(value) for value in (hips.location, self.arm.location, hips.rotation_euler, hips.scale))

        def fail_during_sample(*_args, **_kwargs):
            self.assertNotEqual(hips.location.x, 8)
            self.assertNotEqual(self.arm.location.x, 9)
            self.assertAlmostEqual(smile.value, 0.70, places=5)
            raise RuntimeError('sampling failed')

        expected = pose()

        def assert_restored():
            self.assertEqual(pose(), expected)
            self.assertAlmostEqual(smile.value, 0.93, places=5)
            self.assertEqual((self.scene.frame_current, self.scene.frame_subframe), (2, 0.25))

        export = generic_pipeline.export_generic_clip
        export(action, self.arm, evaluation_mode='DEPSGRAPH')
        assert_restored()
        with (
            patch.object(visual_math.VisualTransforms, 'append', side_effect=fail_during_sample),
            self.assertRaisesRegex(RuntimeError, 'sampling failed'),
        ):
            export(action, self.arm, evaluation_mode='DEPSGRAPH')
        assert_restored()

    def test_batch_facial_driver_keeps_skeletal_exact_source(self):
        from dotanim.pipeline.service import batch_export_actions

        self.arm.dotanim_settings.auto_tpose = False
        root = FloatTrack('', 'RootT.x', 95, [Keyframe(0, 0, out_slope=0.3), Keyframe(1, 0.25, in_slope=0.7)])
        self.import_clip(AnimClipIR('Exact Body', ClipType.HUMANOID, 24, float_tracks=[root]))
        action = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        _, smile = self.make_face()
        smile.driver_add('value').driver.expression = '0.5'
        self.scene.frame_set(1)
        options = ExportOptions(evaluation_mode='AUTO', include_blendshapes=True)
        result = batch_export_actions([action], self.arm, self.directory, options=options)
        self.assertFalse(result.failed)
        target, = result.exported
        source = parse_anim_file(self.directory / 'input.anim')
        self.assertEqual(parse_anim_file(target).float_tracks, source.float_tracks)

    def test_visual_humanoid_emits_ik_goals_shifted_by_body_center(self):
        from dotanim.pipeline.humanoid_pipeline import export_humanoid_clip

        bpy.ops.object.mode_set(mode='EDIT')
        bones = self.arm.data.edit_bones
        bones['Hips'].head, bones['Hips'].tail = (0, 0, 1), (0, 0, 1.15)
        bones['Spine'].head, bones['Spine'].tail = (0, 0, 1.15), (0, 0, 1.45)

        def add(name, parent, head, tail):
            bone = bones.new(name)
            bone.parent, bone.head, bone.tail = bones[parent], head, tail

        add('Chest', 'Spine', (0, 0, 1.45), (0, 0, 1.65))
        add('Head', 'Chest', (0, 0, 1.65), (0, 0, 1.9))
        for side, x in (('Left', 1), ('Right', -1)):
            add(side + 'UpperArm', 'Chest', (x * 0.15, 0, 1.6), (x * 0.5, 0, 1.6))
            add(side + 'LowerArm', side + 'UpperArm', (x * 0.5, 0, 1.6), (x * 0.75, 0, 1.6))
            add(side + 'Hand', side + 'LowerArm', (x * 0.75, 0, 1.6), (x * 0.85, 0, 1.6))
            add(side + 'UpperLeg', 'Hips', (x * 0.12, 0, 1), (x * 0.12, 0, 0.55))
            add(side + 'LowerLeg', side + 'UpperLeg', (x * 0.12, 0, 0.55), (x * 0.12, 0, 0.12))
            add(side + 'Foot', side + 'LowerLeg', (x * 0.12, 0, 0.12), (x * 0.12, -0.2, 0.07))
        bpy.ops.object.mode_set(mode='OBJECT')
        arm = self.arm.pose.bones['RightUpperArm']
        arm.rotation_mode = 'XYZ'
        for frame, angle in ((1, 0), (25, pi / 2)):
            arm.rotation_euler.x = angle
            arm.keyframe_insert('rotation_euler', index=0, frame=frame)
        action = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        bone_map = {bone.name: bone.name for bone in self.arm.data.bones}
        clip = export_humanoid_clip(action, self.arm, bone_map=bone_map, auto_tpose=False, evaluation_mode='DEPSGRAPH')
        for goal in ('LeftHand', 'LeftFoot', 'RightFoot', 'RightHand'):
            attributes = {f'{goal}T.{axis}' for axis in 'xyz'} | {f'{goal}Q.{axis}' for axis in 'xyzw'}
            tracks = [track for track in clip.float_tracks if track.attribute in attributes]
            self.assertEqual(len(tracks), 7, goal)
            values = [[key.value for key in track.keyframes] for track in tracks]
            self.assertTrue(any(max(channel) - min(channel) > 1e-6 for channel in values), goal)

    def test_blender_42_subsequent_face_only_switch(self):
        from dotanim.pipeline.clip_inspector import clear_clip_list_cache, inspect_rig_clip, refresh_clip_list_cache
        from dotanim.pipeline.clip_switcher import switch_rig_action
        from dotanim.pipeline.generic_pipeline import export_generic_clip
        from dotanim.platform import action_io
        from dotanim.ui.common import active_clip_binding

        if action_io.supports_slotted_actions():
            self.skipTest('Requires flat Actions')
        self.key_location(self.arm.pose.bones['Hips'])
        action = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        self.assertIsNotNone(action_io.find_action_slot(action, self.arm, 'OBJECT'))
        self.assertEqual(inspect_rig_clip(self.arm, action, force=True).frame_range, (1, 5))
        other = self.object('Face Rig', self.arm.data)
        self.key_location(other, end=3)
        self.addCleanup(bpy.data.actions.remove, other.animation_data.action)
        face, smile = self.make_face()
        face.parent = other
        keys = face.data.shape_keys
        slot, _ = action_io.ensure_slot_channelbag(action, 'KEY', keys.name)
        self.addCleanup(bpy.data.actions.remove, slot.target)
        action_io.assign_action_slot(keys, action, slot)
        for frame, value in ((12, 0), (18, 0.3)):
            smile.value = value
            smile.keyframe_insert('value', frame=frame)
        action_io.clear_action_binding(keys)
        self.addCleanup(setattr, self.scene, 'frame_end', self.scene.frame_end)
        self.addCleanup(setattr, self.scene, 'frame_start', self.scene.frame_start)
        self.assertEqual(switch_rig_action(other, action, scene=self.scene, sync_scene_range=True), (12, 18))
        self.scene.frame_set(18)
        self.assertIsNone(other.animation_data.action)
        self.assertEqual(tuple(other.pose.bones['Hips'].location), (0, 0, 0))
        self.assertEqual(keys.animation_data.action, slot.target)
        self.assertAlmostEqual(smile.value, 0.3)
        for mode in ('FCURVE', 'DEPSGRAPH'):
            clip = export_generic_clip(action, other, evaluation_mode=mode)
            self.assertEqual(clip.transform_tracks, [])
            shape, = clip.float_tracks
            self.assertEqual(shape.attribute, 'blendShape.Smile')
            self.assertAlmostEqual(shape.keyframes[-1].value, 30, places=5)

        action_io.clear_action_binding(self.arm)
        self.key_location(self.arm.pose.bones['Hips'])
        second = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, second)
        second_slot, bag = action_io.ensure_slot_channelbag(second, 'KEY', keys.name)
        self.addCleanup(bpy.data.actions.remove, second_slot.target)
        curve = action_io.channelbag_fcurves(bag).new(smile.path_from_id('value'))
        curve.keyframe_points.insert(30, 0.1)
        curve.keyframe_points.insert(42, 0.8)
        source = self.directory / 'RigA.anim'
        for _ in range(2):
            export_anim_file(second, self.arm, source, options=ExportOptions())
        original = source.read_bytes()
        self.assertTrue(bpy.ops.dotanim.quick_reexport.poll())
        self.assertTrue(bpy.ops.dotanim.restore_previous_export.poll())
        self.assertEqual(switch_rig_action(other, second, scene=self.scene, sync_scene_range=True), (30, 42))
        self.scene.frame_set(42)
        self.assertIsNone(other.animation_data.action)
        self.assertEqual(keys.animation_data.action, second_slot.target)
        self.assertAlmostEqual(smile.value, 0.8)
        context.view_layer.objects.active = other
        self.assertEqual(active_clip_binding(context, other), (None, None))
        self.assertFalse(bpy.ops.dotanim.quick_reexport.poll())
        self.assertFalse(bpy.ops.dotanim.restore_previous_export.poll())
        self.scene.frame_start, self.scene.frame_end = 1, 100
        self.assertEqual(bpy.ops.dotanim.sync_scene_range(), {'FINISHED'})
        self.assertEqual((self.scene.frame_start, self.scene.frame_end), (30, 42))
        self.assertFalse(bpy.ops.dotanim.reveal_clip_folder.poll())
        self.assertEqual(bpy.ops.dotanim.toggle_shapekey_mute(mesh_name=face.name, key_name='Smile', mute=True),
                         {'FINISHED'})
        self.assertTrue(curve.mute)
        self.assertEqual(source.read_bytes(), original)
        clear_clip_list_cache()
        context.view_layer.objects.active = face
        self.assertEqual(active_clip_binding(context, other), (None, None))
        del second_slot.target['_dotanim_companion_only']
        self.assertTrue(action_io.is_companion_action(second_slot.target))
        refresh_clip_list_cache(other, scene=self.scene)
        self.assertEqual(active_clip_binding(context, other), (None, None))

    def test_sync_scene_range_for_directly_bound_mixed_facial_action(self):
        from dotanim.pipeline.clip_inspector import clear_clip_list_cache, refresh_clip_list_cache
        from dotanim.platform import action_io
        from dotanim.ui.common import active_clip_binding

        slotted = action_io.supports_slotted_actions()
        other = self.object('Rig B', self.arm.data)
        action_io.ensure_armature_pose(other)
        self.key_location(other.pose.bones['Hips'])
        action = other.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        face, smile = self.make_face()
        keys = face.data.shape_keys
        slot, _ = action_io.ensure_slot_channelbag(action, 'KEY', keys.name)
        action_io.assign_action_slot(keys, action, slot)
        if not slotted:
            self.addCleanup(bpy.data.actions.remove, slot.target)
        for frame in (12, 18):
            smile.keyframe_insert('value', frame=frame)
        self.assertIsNone(self.arm.animation_data)
        self.addCleanup(setattr, self.scene, 'frame_end', self.scene.frame_end)
        self.addCleanup(setattr, self.scene, 'frame_start', self.scene.frame_start)
        for cached in (False, True):
            with self.subTest(cached=cached):
                clear_clip_list_cache()
                if cached:
                    refresh_clip_list_cache(self.arm, scene=self.scene)
                self.assertEqual(active_clip_binding(context, self.arm), (None, None))
                self.scene.frame_start, self.scene.frame_end = 1, 100
                self.assertEqual(bpy.ops.dotanim.sync_scene_range(), {'FINISHED'})
                self.assertEqual((self.scene.frame_start, self.scene.frame_end), (12, 18))

    def test_humanoid_auto_export_preserves_a_full_euler_turn(self):
        from dotanim.platform.action_io import active_action_slot, iter_slot_fcurves

        hips = self.arm.pose.bones['Hips']
        hips.rotation_mode = 'XYZ'
        for frame, value in ((1, 0), (25, 2 * pi)):
            hips.rotation_euler.x = value
            hips.keyframe_insert('rotation_euler', index=0, frame=frame)
        action = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        curve, = iter_slot_fcurves(action, active_action_slot(self.arm))
        for key in curve.keyframe_points:
            key.interpolation = 'LINEAR'
        self.arm.dotanim_settings.auto_tpose = False
        for mode in ('AUTO', 'DEPSGRAPH'):
            with self.subTest(mode=mode):
                target = self.directory / f'{mode}.anim'
                options = ExportOptions(clip_type=ClipType.HUMANOID, evaluation_mode=mode, include_ik_goals=False)
                clip = export_anim_file(action, self.arm, target, options=options).clip
                tracks = {track.attribute: track.keyframes for track in clip.float_tracks
                          if track.attribute.startswith('RootQ.')}
                half_turn = [evaluate_curve(tracks[f'RootQ.{axis}'], 12 / 24) for axis in 'xyzw']
                for value, expected in zip(half_turn, (1, 0, 0, 0), strict=True):
                    self.assertAlmostEqual(abs(value), expected, places=4)

        frames = (1, 7, 13, 19, 25)
        original = []
        for frame in frames:
            self.scene.frame_set(frame)
            original.append(hips.matrix_basis.to_quaternion())
        curve.keyframe_points[-1].co.y = 1e10
        curve.update()
        options = ExportOptions(clip_type=ClipType.HUMANOID, evaluation_mode='AUTO', include_ik_goals=False)
        with self.assertRaisesRegex(ValueError, 'exceeds the sampling limit'):
            export_anim_file(action, self.arm, self.directory / 'oversized.anim', options=options)
        imported = import_anim_file(self.directory / 'AUTO.anim', self.arm, scene_fps=24, options=ImportOptions())
        self.addCleanup(bpy.data.actions.remove, imported.action)
        for frame, expected in zip(frames, original, strict=True):
            self.scene.frame_set(frame)
            self.assertAlmostEqual(abs(expected.dot(hips.matrix_basis.to_quaternion())), 1., places=5)

    def test_humanoid_roundtrip_preserves_a_separate_hips_transform(self):
        from dotanim.pipeline.clip_metadata import restore_clip_metadata
        from dotanim.platform.action_io import active_action_slot

        self.arm.dotanim_settings.auto_tpose = False
        rotation = tuple([Keyframe(0, start), Keyframe(1, end)] for start, end in
                         ((0, .6), (0, 0), (0, 0), (1, .8)))
        scale = tuple([Keyframe(0, 1), Keyframe(1, 2)] for _ in range(3))
        hips = TransformTrack('Hips', rotation=rotation, scale=scale, section_meta={'rotation': (2, 2, 3)})
        root = FloatTrack('', 'RootT.x', 95, [Keyframe(0, 0), Keyframe(1, .25)])
        muscle = FloatTrack('', 'Spine Front-Back', 95, [Keyframe(0, 0), Keyframe(1, 0)])
        self.import_clip(AnimClipIR('Hybrid Hips', ClipType.HUMANOID, 24, [hips], [root, muscle]))
        action = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        clip = self.export('AUTO')
        self.assertFalse(clip.unsupported_sections)
        self.assertTrue(any(track.attribute == 'RootT.x' for track in clip.float_tracks))
        restored, = clip.transform_tracks
        self.assertTrue(any(restored.rotation))
        self.assertEqual(restored, hips)

        position = tuple([Keyframe(0, 1)] for _ in range(3))
        existing = TransformTrack('Hips', position=position)
        merged = AnimClipIR('Merged Hips', ClipType.HUMANOID, 24, [existing])
        restore_clip_metadata(action, merged, slot=active_action_slot(self.arm))
        self.assertEqual(merged.transform_tracks, [TransformTrack('Hips', position=position, rotation=rotation,
                                                                  scale=scale, section_meta=hips.section_meta)])

    def test_exact_source_motion_quaternion_is_reused_and_rebuilt_as_a_group(self):
        from dotanim.pipeline.source_fidelity import load_humanoid_source_fidelity, motion_curve_digest
        from dotanim.pipeline.visual_binding import slot_fcurves
        from dotanim.platform.action_io import active_action_slot

        self.arm.dotanim_settings.auto_tpose = False
        tracks = [FloatTrack('', f'MotionQ.{axis}', 95, [Keyframe(0, value), Keyframe(1, -value)])
                  for axis, value in zip('wxyz', (.7, .5, .1, .5), strict=True)]
        self.import_clip(AnimClipIR('Antipodal MotionQ', ClipType.HUMANOID, 24, float_tracks=tracks))
        original = {track.attribute: track for track in parse_anim_file(self.directory / 'input.anim').float_tracks}
        action = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)

        def motion_tracks():
            return {track.attribute: track for track in self.export('AUTO').float_tracks
                    if track.attribute.startswith('MotionQ.')}

        self.assertEqual(motion_tracks(), original)
        slot = active_action_slot(self.arm)
        fcurves = slot_fcurves(action, slot)
        curves = [fcurves['["unity_anim_MotionQ"]', index] for index in range(4)]
        legacy = load_humanoid_source_fidelity(action, slot)
        group = legacy['groups'].pop('motion_q')
        for track in group['tracks']:
            attribute = track.attribute
            digest = motion_curve_digest(attribute, fcurves)
            legacy['groups'][attribute] = dict(group, tracks=[track], fc_digest=digest)

        curves[1].keyframe_points[-1].co.y = .65
        curves[1].update()
        edited = motion_tracks()
        self.assertEqual(edited.keys(), original.keys())
        for index, axis in enumerate('wxyz'):
            attribute = f'MotionQ.{axis}'
            self.assertAlmostEqual(edited[attribute].keyframes[-1].value, curves[index].evaluate(25), places=6)
            self.assertGreater(edited[attribute].keyframes[-1].value, 0)
        with patch('dotanim.pipeline.humanoid_pipeline.load_humanoid_source_fidelity', return_value=legacy):
            self.assertEqual(motion_tracks(), edited)

    def test_explicit_publish_version_is_used_by_quick_reexport(self):
        from dotanim.pipeline.clip_metadata import read_clip_yaml_version
        from dotanim.pipeline.service import quick_reexport_action
        from dotanim.platform.action_io import active_action_slot

        source = self.directory / 'v6.anim'
        write_anim_file(AnimClipIR('Version Override', yaml_version=6, events=[AnimEvent()]), source)
        action = import_anim_file(source, self.arm, scene_fps=24, options=ImportOptions()).action
        self.addCleanup(bpy.data.actions.remove, action)
        slot = active_action_slot(self.arm)
        self.assertEqual(read_clip_yaml_version(action, slot), 6)

        result = export_anim_file(action, self.arm, source, options=ExportOptions(yaml_version=8))
        self.assertEqual(result.clip.yaml_version, 8)
        self.assertIn(b'\n  serializedVersion: 8\n', source.read_bytes())
        self.assertEqual(read_clip_yaml_version(action, slot), 8)

        result = quick_reexport_action(action, self.arm, options=ExportOptions())
        self.assertEqual(result.clip.yaml_version, 8)
        self.assertEqual(parse_anim_file(source).yaml_version, 8)

    def test_inspector_frame_range_ignores_another_rigs_shape_keys(self):
        from dotanim.pipeline.clip_inspector import inspect_rig_clip
        from dotanim.platform import action_io

        self.spine.keyframe_insert('location', index=0, frame=1)
        self.spine.keyframe_insert('location', index=0, frame=25)
        action = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        other = self.object('Rig B', self.arm.data)
        for parent, frame in ((self.arm, 30), (other, 4321)):
            face, smile = self.make_face()
            face.parent = parent
            keys = face.data.shape_keys
            slot, _ = action_io.ensure_slot_channelbag(action, 'KEY', keys.name)
            key_action = action if action_io.supports_slotted_actions() else slot.target
            if key_action != action:
                self.addCleanup(bpy.data.actions.remove, key_action)
            action_io.assign_action_slot(keys, key_action, slot)
            smile.keyframe_insert('value', frame=frame)
            if parent == self.arm:
                self.assertEqual(inspect_rig_clip(self.arm, action, force=True).frame_range, (1., 30.))
                smile.keyframe_delete('value', frame=frame)
        self.assertEqual(action_io.action_frame_range(action), (1., 4321.))
        self.assertEqual(inspect_rig_clip(self.arm, action, force=True).frame_range, (1., 25.))

    def test_internal_buttons_still_registered(self):
        for name in (
            'switch_clip', 'focus_animated_bone', 'focus_shapekey', 'toggle_shapekey_mute',
            'toggle_clip_fake_user', 'jump_to_event_frame', 'clear_slot', 'focus_mapped_bone',
            'pick_active_bone_for_slot', 'copy_text', 'dismiss_notice', 'silhouette_tab',
            'import_drop_dispatch', 'inspect_export_plan',
        ):
            with self.subTest(operator=name):
                identifier = getattr(bpy.ops.dotanim, name).get_rna_type().identifier
                self.assertIn('INTERNAL', getattr(bpy.types, identifier).bl_options)

    def test_native_humanoid_hint_and_rig_foldouts(self):
        from dotanim.ui.panels import DOTANIM_PT_main, DOTANIM_PT_rig_setup
        from dotanim.state.session_notice import clear_notice, set_notice

        clear_notice()
        self.addCleanup(clear_notice)
        self.key_location(self.spine)
        self.assertEqual(bpy.ops.dotanim.auto_map_bones(), {'FINISHED'})
        settings = self.arm.dotanim_settings
        settings.export_evaluation_mode = 'FCURVE'
        for mode, hips, expected in [('AUTO', 'Hips', True), ('GENERIC', 'Hips', False), ('AUTO', '', False)]:
            settings.export_clip_type = mode
            settings.bone_mappings['Hips'].rig_bone = hips
            layout = RecordingLayout()
            DOTANIM_PT_main.draw(SimpleNamespace(layout=layout), context)
            self.assertEqual('Blender Action exports as Generic in Auto mode' in ' '.join(layout.labels), expected)
            self.assertIn('Direct Keyframes', layout.labels)
            self.assertNotIn('export_evaluation_mode', dict(layout.properties))
        layout = RecordingLayout()
        DOTANIM_PT_rig_setup.draw(SimpleNamespace(layout=layout), context)
        self.assertIn('Scale: 0 · Names: 0', layout.labels)
        self.assertNotIn('dotanim.capture_bind_scale', layout.operators)
        self.assertNotIn('dotanim.save_human_template', layout.operators)
        settings.show_templates = True
        set_notice('WARNING', 'Bind scale', actions=('CAPTURE_BIND_SCALE',))
        DOTANIM_PT_rig_setup.draw(SimpleNamespace(layout=layout), context)
        self.assertIn('dotanim.capture_bind_scale', layout.operators)
        self.assertIn('dotanim.save_human_template', layout.operators)

    def test_browser_activation_visible_once_without_opt_in(self):
        from dotanim.ui.ops_import import DOTANIM_OT_import_anim
        from dotanim.ui.ops_export import DOTANIM_OT_export_anim

        self.key_location(self.spine)
        path = self.directory / 'activation.anim'
        track = FloatTrack('Child', 'm_IsActive', 1, [Keyframe(0, 1)])
        write_anim_file(AnimClipIR('Activation', float_tracks=[track]), path)
        for cls, op in ((DOTANIM_OT_import_anim, bpy.ops.dotanim.import_clip),
                        (DOTANIM_OT_export_anim, bpy.ops.dotanim.export_clip)):
            layout = RecordingLayout()

            def draw(owner, current):
                if cls is DOTANIM_OT_import_anim:
                    owner._in_file_browser = True
                    owner.check(current)
                    self.assertTrue(owner._preview_data.has_activation_tracks)
                else:
                    owner._show_activation = True
                for expanded in (False, True):
                    layout.properties.clear()
                    owner.show_advanced_options = expanded
                    owner.draw(current)
                    self.assertEqual([key for key, _ in layout.properties].count('include_activation_tracks'), 1)
                    self.assertFalse(owner.include_activation_tracks)
                return {'FINISHED'}

            with draw_with_layout(cls, layout), patch.object(cls, 'execute', draw):
                self.assertEqual(op(filepath=str(path), include_activation_tracks=False), {'FINISHED'})

    def test_file_browser_draw_uses_operator_properties_rna(self):
        from dotanim.ui.ops_export import DOTANIM_OT_export_anim
        from dotanim.ui.ops_import import DOTANIM_OT_import_anim
        from dotanim.ui.ops_mapping import DOTANIM_OT_delete_mapping_preset

        self.key_location(self.spine)
        self.arm.dotanim_settings.export_clip_type = 'HUMANOID'
        draw_context = SimpleNamespace(
            active_object=self.arm, preferences=context.preferences, region=SimpleNamespace(width=300),
        )
        cases = (
            (DOTANIM_OT_import_anim, bpy.ops.dotanim.import_clip, {'metadata_preview': 'Clip preview'},
             ('frame_start', 'use_clip_fps', 'set_frame_range', 'save_as_rig_default', 'show_advanced_options',
              'keep_action', 'auto_map_unmapped', 'repair_decompiler_slopes', 'include_activation_tracks'), 'Clip preview'),
            (DOTANIM_OT_export_anim, bpy.ops.dotanim.export_clip, {'clip_type': 'HUMANOID'},
             ('clip_type', 'frame_range_mode', 'loop_mode', 'show_advanced_options', 'evaluation_mode', 'yaml_version',
              'include_armature_prefix', 'include_extra_transforms', 'include_blendshapes', 'include_ik_goals',
              'has_translation_dof', 'rebalance_parallel_twist', 'include_activation_tracks'), None),
            (DOTANIM_OT_export_anim, bpy.ops.dotanim.export_clip, {'clip_type': 'GENERIC', 'frame_range_mode': 'SCENE'},
             ('clip_type', 'frame_range_mode', 'zero_origin', 'loop_mode', 'show_advanced_options', 'evaluation_mode',
              'yaml_version', 'include_armature_prefix', 'include_extra_transforms', 'include_blendshapes',
              'include_activation_tracks'), None),
            (DOTANIM_OT_delete_mapping_preset, bpy.ops.dotanim.delete_mapping_preset,
             {'filepath': str(self.directory / 'example.json')}, (), 'example.json'),
        )
        for operator_type, operator, args, names, label in cases:
            with self.subTest(operator=operator_type.bl_idname):
                layout = RecordingLayout()

                def execute(owner, _context):
                    self.assertIsInstance(owner, operator_type)
                    self.assertIsInstance(owner.properties, bpy.types.OperatorProperties)
                    expected = []
                    for name in names:
                        self.assertNotIn(name, owner.bl_rna.properties)
                        rna_label = owner.properties.bl_rna.properties[name].name
                        text = ('Include Extra Transforms' if name == 'include_extra_transforms'
                                and args.get('clip_type') == 'HUMANOID' else rna_label)
                        options = {'text': text, 'text_ctxt': 'DotAnim'} if name == 'include_extra_transforms' else {}
                        if name == 'show_advanced_options':
                            options = dict(text='Advanced', text_ctxt='DotAnim', icon='TRIA_DOWN', emboss=False)
                        expected.append((name, options))
                    if operator_type is DOTANIM_OT_import_anim:
                        owner._in_file_browser = True
                    if 'show_advanced_options' in names:
                        self.assertFalse(owner.show_advanced_options)
                        self.assertTrue(owner.properties.bl_rna.properties['show_advanced_options'].is_skip_save)
                        owner.draw(draw_context)
                        visible = names[:names.index('show_advanced_options') + 1]
                        self.assertEqual(tuple(name for name, _ in layout.properties), visible)
                        layout.properties.clear()
                        owner.show_advanced_options = True
                    owner.draw(draw_context)
                    self.assertEqual(layout.properties, expected)
                    return {'FINISHED'}

                with patch.object(operator_type, 'execute', execute), draw_with_layout(operator_type, layout):
                    self.assertEqual(operator(**args), {'FINISHED'})
                if label:
                    self.assertIn(label, ' '.join(layout.labels))

    def test_file_browser_recovers_preview_after_invalid_selection(self):
        from dotanim.ui.ops_import import DOTANIM_OT_import_anim

        valid = self.directory / 'valid.anim'
        invalid = self.directory / 'invalid.anim'
        write_anim_file(AnimClipIR('Preview Clip'), valid)
        invalid.write_text('GameObject:\n  m_Name: Wrong type\n', encoding='utf-8')

        def execute(owner, _context):
            self.assertTrue(owner.check(context))
            preview = owner.metadata_preview
            self.assertIn('Preview Clip', preview)
            self.assertFalse(owner.check(context))
            owner.filepath = str(invalid)
            self.assertTrue(owner.check(context))
            self.assertEqual(owner.metadata_preview, 'AnimationClip preview unavailable')
            owner.filepath = str(valid)
            self.assertTrue(owner.check(context))
            self.assertEqual(owner.metadata_preview, preview)
            self.assertFalse(owner.check(context))
            return {'FINISHED'}

        with patch.object(DOTANIM_OT_import_anim, 'execute', execute):
            self.assertEqual(bpy.ops.dotanim.import_clip(filepath=str(valid)), {'FINISHED'})

    def test_file_browser_refreshes_when_size_changes_at_same_mtime(self):
        from dotanim.ui.ops_import import DOTANIM_OT_import_anim

        path = self.directory / 'preview.anim'
        write_anim_file(AnimClipIR('Short', sample_rate=24), path)
        old = path.stat()

        def execute(owner, _context):
            self.assertTrue(owner.check(context))
            self.assertIn('24 FPS', owner.metadata_preview)
            write_anim_file(AnimClipIR('Longer Clip Name', sample_rate=60), path)
            utime(path, ns=(old.st_atime_ns, old.st_mtime_ns))
            self.assertEqual(path.stat().st_mtime_ns, old.st_mtime_ns)
            self.assertNotEqual(path.stat().st_size, old.st_size)
            self.assertTrue(owner.check(context))
            self.assertIn('60 FPS', owner.metadata_preview)
            self.assertFalse(owner.check(context))
            return {'FINISHED'}

        with patch.object(DOTANIM_OT_import_anim, 'execute', execute):
            self.assertEqual(bpy.ops.dotanim.import_clip(filepath=str(path)), {'FINISHED'})

    def test_panel_draw_leaves_saved_rig_profile_pending(self):
        from dotanim.ui.panels import DOTANIM_PT_clip_inspector, DOTANIM_PT_main, DOTANIM_PT_rig_setup

        self.arm['dotanim_rig_profile'] = json.dumps({'bone_map': {'Hips': 'Hips'}})
        before = tuple(self.arm.keys())
        for panel in (DOTANIM_PT_main, DOTANIM_PT_clip_inspector, DOTANIM_PT_rig_setup):
            layout = RecordingLayout()
            panel.draw(SimpleNamespace(layout=layout), context)
            self.assertIn('dotanim.initialize_rig', layout.operators)
            self.assertEqual(tuple(self.arm.keys()), before)
            self.assertFalse(self.arm.is_property_set('dotanim_settings'))
        self.assertEqual(bpy.ops.dotanim.initialize_rig(), {'FINISHED'})
        self.assertEqual(self.arm.dotanim_settings.bone_mappings['Hips'].rig_bone, 'Hips')

    def test_panels_list_and_preferences_draw(self):
        from dotanim.ui.panels import DOTANIM_PT_main, DOTANIM_PT_rig_setup, DOTANIM_UL_humanoid_bones
        from dotanim.platform.namespace import EXTENSION_MODULE

        from dotanim.state.session_notice import clear_notice, set_notice

        clear_notice()
        self.addCleanup(clear_notice)
        settings = self.arm.dotanim_settings
        layout = RecordingLayout()
        panel = SimpleNamespace(layout=layout)
        with context.temp_override(active_object=None):
            DOTANIM_PT_main.draw(panel, context)
        self.assertEqual(layout.labels, ['Select an armature'])
        with context.temp_override(active_object=None):
            self.assertFalse(bpy.ops.dotanim.import_clip.poll())
        settings.export_yaml_version = 'V8'
        settings.export_include_armature_prefix = False
        set_notice('WARNING', 'Humanoid sync requires Hips mapped to an existing rig bone')
        panel.layout = layout = RecordingLayout()
        DOTANIM_PT_main.draw(panel, context)
        self.assertIn('v8 · No Prefix', layout.labels)
        self.assertNotIn('export_yaml_version', dict(layout.properties))
        self.assertIn('Last Notice', layout.labels)
        self.assertIn('Humanoid sync requires Hips mapped', ' '.join(layout.labels))
        self.assertIn('dotanim.dismiss_notice', layout.operators)
        self.assertIn('dotanim.auto_map_bones', layout.operators)
        self.assertEqual(bpy.ops.dotanim.dismiss_notice(), {'FINISHED'})
        settings.show_export_advanced = True
        self.assertIsInstance(settings, bpy.types.PropertyGroup)
        for kind, label in (('GENERIC', 'Include Transform Animation'), ('HUMANOID', 'Include Extra Transforms')):
            with self.subTest(clip_type=kind):
                panel.layout = layout = RecordingLayout()
                settings.export_clip_type = kind
                self.assertEqual(DOTANIM_PT_main.bl_label, 'Import & Export')
                DOTANIM_PT_main.draw(panel, context)
                self.assertEqual(layout.operators, ['dotanim.import_clip', 'dotanim.export_clip', 'dotanim.quick_reexport'])
                props = dict(layout.properties)
                self.assertEqual(props['export_include_extra_transforms'], {'text': label, 'text_ctxt': 'DotAnim'})
                self.assertNotIn('use_clip_fps', props)
                self.assertNotIn('set_frame_range_on_import', props)
                self.assertEqual([name for name, _ in layout.properties].count('include_activation_tracks'), 1)
                sync = dict(layout.operator_options)['dotanim.quick_reexport']
                self.assertEqual((sync['text'], sync['icon']), ('Sync', 'FILE_TICK'))
                self.assertEqual('include_ik_goals' in props, kind == 'HUMANOID')

        panel.layout = layout = RecordingLayout()
        DOTANIM_PT_rig_setup.draw(panel, context)
        self.assertFalse(layout.lists)
        self.assertEqual(bpy.ops.dotanim.auto_map_bones(), {'FINISHED'})
        settings.calibration_source = 'MANUAL_SNAPSHOT'
        settings.bone_mappings['Spine'].rig_bone = 'MissingSpine'
        settings.bone_mapping_index = settings.bone_mappings.find('Spine')
        settings.bone_region_filter = 'REQUIRED'
        self.assertEqual(DOTANIM_PT_rig_setup.bl_label, 'Humanoid Mapping')
        DOTANIM_PT_rig_setup.draw(panel, context)
        self.assertEqual(layout.lists, [DOTANIM_UL_humanoid_bones.__name__])
        self.assertIn('dotanim.freeze_tpose_snapshot', layout.operators)
        self.assertIn('dotanim.preview_tpose_snapshot', layout.operators)
        self.assertIn('Invalid 1', layout.labels)
        self.assertIn('Rig bone MissingSpine does not exist', ' '.join(layout.labels))
        self.assertIn('Mapped 1/55 · Required 1/15', layout.labels)

        uilist = SimpleNamespace(bl_rna=DOTANIM_UL_humanoid_bones.bl_rna, filter_name='', bitflag_filter_item=1 << 30)
        DOTANIM_UL_humanoid_bones.draw_filter(uilist, context, layout)
        self.assertIn('bone_mapping_filter', dict(layout.properties))
        self.assertIn('bone_region_filter', dict(layout.properties))
        flags, _ = DOTANIM_UL_humanoid_bones.filter_items(uilist, context, settings, 'bone_mappings')
        self.assertEqual(sum(bool(flag & uilist.bitflag_filter_item) for flag in flags), 15)
        try:
            for mode, search in (('OBJECT', 'bones'), ('EDIT', 'edit_bones')):
                bpy.ops.object.mode_set(mode=mode)
                layout.searches.clear()
                for index, (item, flag) in enumerate(zip(settings.bone_mappings, flags, strict=True)):
                    DOTANIM_UL_humanoid_bones.draw_item(
                        uilist, context, layout, settings, item, 0, settings, 'bone_mapping_index', index, flag,
                    )
                self.assertEqual(layout.searches, [('rig_bone', search)] * len(flags))
        finally:
            bpy.ops.object.mode_set(mode='OBJECT')

        addons = context.preferences.addons
        addon = addons.new()
        self.addCleanup(addons.remove, addon)
        addon.module = EXTENSION_MODULE
        self.assertIsInstance(addon.preferences, preferences.DOTANIM_AP_preferences)
        self.assertEqual(ImportOptions().max_bytes, 1024 << 20)
        addon.preferences.max_anim_file_mb = 4096
        self.assertEqual(ImportOptions().max_bytes, 4096 << 20)
        self.assertIsNone(ImportOptions(max_bytes=None).max_bytes)
        layout = RecordingLayout()
        with draw_with_layout(preferences.DOTANIM_AP_preferences, layout):
            addon.preferences.draw(context)
        self.assertIn('New Rig Defaults', layout.labels)
        self.assertEqual(set(dict(layout.properties)), {
            'default_yaml_version', 'default_use_clip_fps', 'default_set_frame_range',
            'default_include_armature_prefix', 'max_anim_file_mb',
        })
        self.assertEqual(layout.operators, ['dotanim.copy_diagnostic_info', 'wm.url_open', 'wm.url_open'])

    def test_import_info_card_live_range_uses_cached_header(self):
        from dotanim.ui import file_browser
        from dotanim.ui.ops_import import DOTANIM_OT_import_anim

        path = self.directory / 'preview.anim'
        clip = AnimClipIR('Live Preview', ClipType.HUMANOID, sample_rate=60,
                          settings=ClipSettings(start_time=.25, stop_time=1.25, loop_time=True),
                          float_tracks=[FloatTrack('', 'Spine Front-Back', 95, [Keyframe(.25, 0), Keyframe(1.25, 1)])],
                          events=[AnimEvent(time=.5, function_name='Step')])
        write_anim_file(clip, path)
        layout = RecordingLayout()
        draw_context = SimpleNamespace(scene=self.scene, active_object=self.arm, preferences=context.preferences,
                                       region=SimpleNamespace(width=400))

        def execute(owner, _context):
            owner._in_file_browser = True
            with patch.object(file_browser, 'inspect_anim_preview', wraps=file_browser.inspect_anim_preview) as parse:
                self.assertTrue(owner.check(context))
                owner.draw(draw_context)
                self.assertTrue({'Live Preview', 'Humanoid · Loop', 'Bones · Events (1)', '7–31f',
                                 'Auto-map will bind 2 Humanoid bones on import'}.issubset(layout.labels), layout.labels)
                layout.labels.clear()
                owner.use_clip_fps = True
                owner.frame_start = 10.5
                self.assertFalse(owner.check(context))
                owner.draw(draw_context)
                self.assertIn('25–86f', layout.labels)
                parse.assert_called_once()
            return {'FINISHED'}

        with patch.object(DOTANIM_OT_import_anim, 'execute', execute), draw_with_layout(DOTANIM_OT_import_anim, layout):
            self.assertEqual(bpy.ops.dotanim.import_clip(filepath=str(path), frame_start=1, use_clip_fps=False), {'FINISHED'})

    def test_import_info_card_defaults_to_clip_rate_and_omits_inverted_timing(self):
        from dotanim.ui.ops_import import DOTANIM_OT_import_anim

        path = self.directory / 'preview.anim'
        self.scene.render.fps_base = 1.0
        owner_type = DOTANIM_OT_import_anim
        layout = RecordingLayout()

        def execute(owner, _context):
            owner._in_file_browser = True
            for start, stop in ((0, 1), (12, 1)):
                layout.labels.clear()
                path.write_text(f'AnimationClip:\n  m_Name: Preview\n  m_AnimationClipSettings:\n'
                                f'    m_StartTime: {start}\n    m_StopTime: {stop}\n'
                                '  m_Events:\n  - time: 0\n    functionName: Start\n', encoding='utf-8')
                self.assertTrue(owner.check(context))
                owner.draw(context)
                if start <= stop:
                    self.assertIn('1\N{EN DASH}61f', layout.labels)
                    self.assertIn('Duration', layout.labels)
                else:
                    self.assertNotIn('Duration', layout.labels)
                    self.assertNotIn('Frames', layout.labels)
            return {'FINISHED'}

        with patch.object(owner_type, 'execute', execute), draw_with_layout(owner_type, layout):
            self.assertEqual(bpy.ops.dotanim.import_clip(filepath=str(path), frame_start=1, use_clip_fps=True),
                             {'FINISHED'})
        result = import_anim_file(path, self.arm, scene_fps=24,
                                  options=ImportOptions(use_clip_fps=True, set_frame_range=True))
        self.addCleanup(bpy.data.actions.remove, result.action)
        self.assertEqual(result.clip.sample_rate, 60.)
        self.assertIsNone(result.frame_range)

    def test_exact_humanoid_file_roundtrip_and_local_edit(self):
        from dotanim.core.humanoid import HUMAN_BONE_PARENTS
        from dotanim.pipeline.source_fidelity import SOURCE_FIDELITY_KEY, load_humanoid_source_fidelity
        from dotanim.platform.action_io import active_action_slot, slot_metadata_owner
        from dotanim.state.rig_profile import set_stored_bone_map

        bpy.ops.object.mode_set(mode='EDIT')
        bones = self.arm.data.edit_bones
        for name, parent in HUMAN_BONE_PARENTS.items():
            if name in bones:
                continue
            bone = bones.new(name)
            bone.parent = bones[parent]
            x, y, z = bone.head = bone.parent.tail
            side = int(name.startswith('Left')) - int(name.startswith('Right'))
            if name.endswith(('Leg', 'Foot', 'Toes')):
                bone.tail = (x + .05 * side, y - .02, z - .3)
            else:
                bone.tail = (x + .15 * side, y - .01, z + (.01 if side else .2))
        bpy.ops.object.mode_set(mode='OBJECT')
        set_stored_bone_map(self.arm, {name: name for name in HUMAN_BONE_PARENTS})
        arm = self.arm.pose.bones['LeftUpperArm']
        arm.rotation_mode = 'ZXY'
        self.arm.dotanim_settings.auto_tpose = False
        finger = 'LeftHand.Index.1 Stretched'
        muscle = 'Left Arm Twist In-Out'
        grids = {muscle: (0, 3, 9, 24), 'Left Forearm Stretch': (1, 6, 24), finger: (0, 17),
                 'RootT.y': (0, 7, 24), 'MotionT.z': (2, 12), 'Spine Front-Back': (0, 11, 24)}
        tracks = [FloatTrack('', name, 95, [Keyframe(f / 24, .2 + .01 * i, -.013, .027, 17, 3, .25, .65)
                                           for i, f in enumerate(frames)], 3, 4) for name, frames in grids.items()]
        self.import_clip(AnimClipIR('Weighted', ClipType.HUMANOID, 24, float_tracks=tracks))
        source = {t.attribute: t for t in parse_anim_file(self.directory / 'input.anim').float_tracks}
        self.assertEqual(arm.rotation_mode, 'ZXY')
        action, slot = self.arm.animation_data.action, active_action_slot(self.arm)
        owner, _ = slot_metadata_owner(action, slot)
        self.assertIn(SOURCE_FIDELITY_KEY, owner)
        self.assertIsNotNone(load_humanoid_source_fidelity(action, slot))

        def exported():
            target = self.directory / 'roundtrip.anim'
            export_anim_file(action, self.arm, target, options=ExportOptions())
            tracks = parse_anim_file(target).float_tracks
            result = {track.attribute: track for track in tracks}
            self.assertEqual(len(result), len(tracks))
            return result

        self.assertEqual(exported(), source)
        arm.rotation_euler.y += .42
        arm.keyframe_insert('rotation_euler', index=1, frame=12.5)
        edited = exported()
        self.assertNotEqual(edited[muscle], source[muscle])
        self.assertEqual(edited[finger], source[finger])
        self.assertEqual(edited['Spine Front-Back'], source['Spine Front-Back'])
        self.assertEqual(edited['MotionT.z'], source['MotionT.z'])

    def test_humanoid_passthrough_reports_only_validated_snapshot_tracks(self):
        from dotanim.pipeline.humanoid_pipeline import export_humanoid_clip
        from dotanim.state.rig_profile import set_stored_bone_map

        set_stored_bone_map(self.arm, {'Hips': 'Hips', 'Spine': 'Spine'})
        self.arm.dotanim_settings.auto_tpose = False
        keys = [Keyframe(0, .1), Keyframe(.25, .3)]
        muscle, translation, rotation = 'Spine Front-Back', 'MotionT.z', 'MotionQ.w'
        self.import_clip(AnimClipIR('Passthrough', ClipType.HUMANOID, 24, float_tracks=[
            FloatTrack('', name, 95, keys) for name in (muscle, translation, rotation)
        ] + [FloatTrack('Other', 'enabled', 114, keys), FloatTrack('Face', 'blendShape.Smile', 137, keys)]))
        source = {t.attribute: t for t in parse_anim_file(self.directory / 'input.anim').float_tracks}
        action = self.arm.animation_data.action
        options = dict(auto_tpose=False, evaluation_mode='FCURVE')

        clip = export_humanoid_clip(action, self.arm, **options)
        self.assertEqual({t.attribute: t for t in clip.float_tracks}, source)
        self.assertEqual(export_humanoid_clip(action, self.arm, **options), clip)

        self.spine.rotation_quaternion.x += .1
        self.spine.keyframe_insert('rotation_quaternion', index=1, frame=3)
        self.arm['unity_anim_MotionT'][2] = .75
        self.arm.keyframe_insert('["unity_anim_MotionT"]', index=2, frame=3)
        clip = export_humanoid_clip(action, self.arm, **options)
        edited = {t.attribute: t for t in clip.float_tracks}
        self.assertNotEqual(edited[muscle], source[muscle])
        self.assertNotEqual(edited[translation], source[translation])
        self.assertEqual(edited[rotation], source[rotation])

    def test_two_native_rigs_quick_write_only_their_bound_file(self):
        from dotanim.pipeline import clip_metadata as meta, service
        from dotanim.platform import action_io, backup_store
        if not action_io.supports_slotted_actions():
            self.skipTest('Requires native Action slots')
        action = bpy.data.actions.new('Shared')
        self.addCleanup(bpy.data.actions.remove, action)
        other = self.object('Second', self.arm.data)
        slots = []
        for rig, value in ((self.arm, 1), (other, 2)):
            slot, _ = action_io.ensure_slot_channelbag(action, 'OBJECT', rig.name)
            action_io.assign_action_slot(rig, action, slot)
            self.key_location(rig.pose.bones['Spine'], end=value)
            slots.append(slot)
        one, two = (self.directory / name for name in ('One.anim', 'Two.anim'))
        options = ExportOptions(evaluation_mode='FCURVE')
        action[meta.SOURCE_PATH_KEY] = str(two)
        action[meta.SYNC_STAMP_KEY] = {'source_path': str(two), 'mtime_ns': '0', 'size': '0', 'sha256': '0' * 64}
        self.assertIsNone(meta.get_source_path(action, slots[0]))
        self.assertIsNone(meta.get_sync_stamp(action, slots[0]))
        with self.assertRaises(FileNotFoundError):
            service.quick_reexport_action(action, self.arm, options=options)
        for rig, path in ((self.arm, one), (other, two)):
            service.export_anim_file(action, rig, path, options=options)
        for slot, path in zip(slots, (one, two), strict=True):
            self.assertEqual(meta.get_source_path(action, slot), path)
            self.assertEqual(meta.get_sync_stamp(action, slot), backup_store.capture_sync_stamp(path))
        for index, slot in enumerate(slots):
            clip = AnimClipIR('Schema', wrap_mode=index + 1, events=[AnimEvent()])
            meta.store_clip_metadata(action, clip, slot=slot)
        for index, slot in enumerate(slots):
            restored = AnimClipIR('Read metadata')
            meta.restore_clip_metadata(action, restored, slot=slot)
            self.assertEqual(restored.wrap_mode, index + 1)
            self.assertEqual(meta.read_clip_metadata_schema_version(action, slot), 1)
        face, smile = self.make_face()
        key_slot, _ = action_io.ensure_slot_channelbag(action, 'KEY', face.data.shape_keys.name)
        action_io.assign_action_slot(face.data.shape_keys, action, key_slot)
        for slot in slots:
            session_state.mark_action_synced(action, slot)
        session_state.mark_action_dirty(action, slots[0])
        self.assertEqual(session_state.action_sync_status(action, slots[0]), 'DIRTY')
        self.assertEqual(session_state.action_sync_status(action, slots[1]), 'SYNCED')
        saved = two.read_bytes()
        self.assertNotEqual(one.read_bytes(), saved)
        session_state.mark_action_dirty(action)
        service.quick_reexport_action(action, self.arm, options=options)
        self.assertEqual(two.read_bytes(), saved)
        self.assertEqual(session_state.action_sync_status(action, slots[0]), 'SYNCED')
        self.assertEqual(session_state.action_sync_status(action, slots[1]), 'DIRTY')

    def test_limited_export_preserves_skipped_sections_on_both_slots(self):
        from dotanim.pipeline import clip_metadata as meta, service
        from dotanim.platform import action_io

        if not action_io.supports_slotted_actions():
            self.skipTest('Requires native Action slots')
        action = bpy.data.actions.new('Shared skipped sections')
        self.addCleanup(bpy.data.actions.remove, action)
        other = self.object('Second', self.arm.data)
        slot_a, _ = action_io.ensure_slot_channelbag(action, 'OBJECT', self.arm.name)
        slot_b, _ = action_io.ensure_slot_channelbag(action, 'OBJECT', other.name)
        for rig, slot in ((self.arm, slot_a), (other, slot_b)):
            action_io.assign_action_slot(rig, action, slot)
            self.key_location(rig.pose.bones['Spine'])

        source_a = self.directory / 'Original.anim'
        original_text = (
            'AnimationClip:\n  m_EditorCurves:\n  - curve: {m_Curve: [{time: 0, value: 1}]}\n'
            '    path: Spine\n    attribute: m_LocalPosition.x\n    classID: 4\n'
        )
        source_a.write_text(original_text, encoding='utf-8')
        skipped = ('m_EditorCurves',)
        meta.store_clip_metadata(action, parse_anim_file(source_a), slot=slot_a)
        meta.set_source_path(action, source_a, slot_a)
        meta.set_skipped_sections(action, ('m_PPtrCurves',), slot_b)
        options = ExportOptions(evaluation_mode='FCURVE')
        with self.assertRaisesRegex(ValueError, 'skipped sections'):
            service.quick_reexport_action(action, self.arm, options=options)

        target = self.directory / 'Clean.anim'
        service.export_anim_file(action, other, target, options=options)
        self.assertTrue(target.is_file())
        self.assertEqual(meta.get_skipped_sections(action, slot_b), ('m_PPtrCurves',))
        self.assertEqual(meta.get_skipped_sections(action, slot_a), skipped)
        with self.assertRaisesRegex(ValueError, 'skipped sections'):
            service.quick_reexport_action(action, self.arm, options=options)
        self.assertEqual(source_a.read_text(encoding='utf-8'), original_text)

    def test_export_migrates_legacy_skipped_sections_to_the_other_object_slot(self):
        from dotanim.pipeline import clip_metadata as meta, service
        from dotanim.platform import action_io

        if not action_io.supports_slotted_actions():
            self.skipTest('Requires native Action slots')
        action = bpy.data.actions.new('Legacy skipped sections')
        self.addCleanup(bpy.data.actions.remove, action)
        slot_a, _ = action_io.ensure_slot_channelbag(action, 'OBJECT', self.arm.name)
        action_io.assign_action_slot(self.arm, action, slot_a)
        self.key_location(self.spine)
        options = ExportOptions(evaluation_mode='FCURVE')
        source = self.directory / 'Original.anim'
        service.export_anim_file(action, self.arm, source, options=options)
        original = source.read_text(encoding='utf-8').replace(
            'm_PPtrCurves: []', 'm_PPtrCurves: [{attribute: m_Sprite}]',
        )
        source.write_text(original, encoding='utf-8')
        action['dotanim_skipped_sections'] = ['m_PPtrCurves']
        with self.assertRaisesRegex(ValueError, 'skipped sections.*m_PPtrCurves'):
            service.quick_reexport_action(action, self.arm, options=options)

        other = self.object('Second', self.arm.data)
        slot_b, _ = action_io.ensure_slot_channelbag(action, 'OBJECT', other.name)
        action_io.assign_action_slot(other, action, slot_b)
        self.key_location(other.pose.bones['Spine'])
        target = self.directory / 'Clean.anim'
        service.export_anim_file(action, other, target, options=options)
        self.assertEqual(parse_anim_file(target).unsupported_sections, ())
        self.assertNotIn(meta.SKIPPED_SECTIONS_KEY, action)
        self.assertEqual(meta.get_skipped_sections(action, slot_b), ())
        self.assertEqual(meta.get_skipped_sections(action, slot_a), ('m_PPtrCurves',))
        with self.assertRaisesRegex(ValueError, 'skipped sections.*m_PPtrCurves'):
            service.quick_reexport_action(action, self.arm, options=options)
        self.assertEqual(source.read_text(encoding='utf-8'), original)

    def test_unknown_status_companion_edit_and_confirmation_guards(self):
        from dotanim.pipeline import clip_metadata as meta, service
        from dotanim.platform import action_io, backup_store
        face, smile = self.make_face()
        self.import_clip(AnimClipIR('Face', float_tracks=[FloatTrack(face.name, 'blendShape.' + smile.name, 137,
                                                                   [Keyframe(0, 0), Keyframe(1, 100)])]))
        action = self.arm.animation_data.action
        slot = action_io.active_action_slot(self.arm)
        load, = [f for f in bpy.app.handlers.load_post if f.__module__ == dotanim.__name__]
        load('')
        self.assertEqual(session_state.action_sync_status(action, slot), 'UNKNOWN')
        from dotanim.ui.panels import DOTANIM_PT_main
        layout = RecordingLayout()
        DOTANIM_PT_main.draw(SimpleNamespace(layout=layout), context)
        self.assertIn('Linked \u00b7 input.anim', layout.labels)
        session_state.mark_action_synced(action, slot)
        keys = face.data.shape_keys
        key_action = keys.animation_data.action
        curve, = action_io.iter_slot_fcurves(key_action, action_io.active_action_slot(keys))
        curve.keyframe_points[-1].co.y *= 0.75
        curve.update()
        self.assertEqual(session_state.action_sync_status(action, slot), 'DIRTY')
        target = meta.get_source_path(action, slot)
        before = target.read_bytes()
        options = ExportOptions()
        for key in ('dotanim_studio_is_backup', 'dotanim_studio_is_preview', 'dotanim_is_preview', 'dotanim_is_backup',
                    'unity_anim_root_preview_source', 'dotanim_backup_source'):
            action[key] = True
            self.assertFalse(bpy.ops.dotanim.quick_reexport.poll())
            with self.assertRaisesRegex(ValueError, 'original Action'):
                service.quick_reexport_action(action, self.arm, options=options, allow_overwrite_conflict=True)
            del action[key]
        action['unity_anim_clip_metadata']['schema_version'] = 2
        with self.assertRaisesRegex(backup_store.ExternalConflictError, 'newer'):
            service.quick_reexport_action(action, self.arm, options=options)
        self.assertEqual(target.read_bytes(), before)
        action['unity_anim_clip_metadata']['schema_version'] = 1
        meta.set_sync_stamp(action, None, slot)
        with self.assertRaisesRegex(RuntimeError, 'Confirm the linked export destination'):
            bpy.ops.dotanim.quick_reexport('EXEC_DEFAULT')
        target.write_bytes(b'external edit')
        session_state.approve_export_path(action, slot, target.resolve(), rig=self.arm)
        with self.assertRaisesRegex(RuntimeError, 'No AnimationClip'):
            bpy.ops.dotanim.quick_reexport('EXEC_DEFAULT', allow_overwrite_conflict=True)
        self.assertEqual(target.read_bytes(), b'external edit')
        # Scripted conflict approval still permits a real external clip and backs it up.
        external = before.replace(b'm_Name: Face', b'm_Name: Edited')
        self.assertNotEqual(external, before)
        target.write_bytes(external)
        self.assertEqual(bpy.ops.dotanim.quick_reexport('EXEC_DEFAULT', allow_overwrite_conflict=True), {'FINISHED'})
        self.assertEqual(backup_store.latest_backup(target).path.read_bytes(), external)

    def test_confirmation_dialogs_and_disk_free_polls(self):
        from dotanim.ui import ops_export
        from dotanim.platform import backup_store
        from unittest.mock import Mock
        self.import_clip(AnimClipIR('Dialog', events=[AnimEvent()]))
        target = self.directory / 'input.anim'
        self.assertEqual(bpy.ops.dotanim.quick_reexport(), {'FINISHED'})
        entry = backup_store.latest_backup(target)
        target.write_bytes(b'external')
        quick = ops_export.DOTANIM_OT_quick_reexport
        restore = ops_export.DOTANIM_OT_restore_previous_export
        wm = Mock()
        wm.invoke_props_dialog.return_value = {'RUNNING_MODAL'}
        ctx = SimpleNamespace(active_object=self.arm, scene=self.scene, window_manager=wm)
        with (patch.object(Path, 'stat', side_effect=AssertionError('poll read disk')),
              patch.object(Path, 'resolve', side_effect=AssertionError('poll resolved path'))):
            self.assertTrue(quick.poll(ctx))
            self.assertTrue(restore.poll(ctx))
        for operator in (quick, restore):
            op = SimpleNamespace(layout=RecordingLayout(), report=Mock())
            self.assertEqual(operator.invoke(op, ctx, None), {'RUNNING_MODAL'})
            self.assertTrue(wm.invoke_props_dialog.call_args.kwargs['cancel_default'])
            operator.draw(op, ctx)
            self.assertIn('input.anim', ' '.join(op.layout.labels))
            if operator is quick:
                self.assertEqual(wm.invoke_props_dialog.call_args.kwargs['confirm_text'], 'Overwrite')
            else:
                self.assertEqual(op._selected, entry)
                self.assertIn('The Blender Action keeps its current curves', op.layout.labels)
                self.assertIn('The linked file has changed or has no verified baseline', op.layout.labels)
            self.assertEqual(target.read_bytes(), b'external')

        target.write_bytes(b'new edit')
        self.assertEqual(restore.execute(op, ctx), {'CANCELLED'})
        self.assertEqual(target.read_bytes(), b'new edit')
        self.assertEqual(backup_store.latest_backup(target), entry)
        self.assertEqual(restore.invoke(op, ctx, None), {'RUNNING_MODAL'})
        self.assertEqual(restore.execute(op, ctx), {'FINISHED'})
        self.assertEqual(target.read_bytes(), entry.path.read_bytes())
        self.assertEqual(backup_store.latest_backup(target).path.read_bytes(), b'new edit')

    def test_quick_reexport_blocks_skipped_sections_before_conflict_dialog(self):
        from unittest.mock import Mock
        from dotanim.pipeline.clip_metadata import set_skipped_sections
        from dotanim.ui.ops_export import DOTANIM_OT_quick_reexport

        self.import_clip(AnimClipIR('Skipped', events=[AnimEvent()]))
        set_skipped_sections(self.arm.animation_data.action, ('m_EditorCurves',))
        target = self.directory / 'input.anim'
        target.write_bytes(b'external')
        wm = Mock()
        ctx = SimpleNamespace(active_object=self.arm, window_manager=wm)
        op = SimpleNamespace(report=Mock())
        self.assertEqual(DOTANIM_OT_quick_reexport.invoke(op, ctx, None), {'CANCELLED'})
        wm.invoke_props_dialog.assert_not_called()
        op.report.assert_called_once_with(
            {'ERROR'},
            'Cannot Quick Re-Export: original clip had skipped sections (m_EditorCurves); use Export to save a new file',
        )
        self.assertEqual(target.read_bytes(), b'external')

    def test_limited_copy_keeps_source_until_clean_export(self):
        from dotanim.pipeline.clip_metadata import get_source_path, get_skipped_sections, set_skipped_sections
        from dotanim.pipeline.service import quick_reexport_action

        self.import_clip(AnimClipIR('Skipped source', events=[AnimEvent(function_name='Notify')]))
        action = self.arm.animation_data.action
        set_skipped_sections(action, ('m_EditorCurves',))
        original = self.directory / 'input.anim'
        original_bytes = original.read_bytes()
        target = self.directory / 'Clean.anim'
        options = ExportOptions()
        self.assertEqual(export_anim_file(action, self.arm, target, options=options).path, target)
        self.assertEqual(get_source_path(action), original)
        self.assertEqual(get_skipped_sections(action), ('m_EditorCurves',))
        with self.assertRaisesRegex(ValueError, 'skipped sections'):
            quick_reexport_action(action, self.arm, options=options)
        set_skipped_sections(action, ())
        export_anim_file(action, self.arm, target, options=options)
        self.assertEqual(quick_reexport_action(action, self.arm, options=options).path, target)
        self.assertEqual(parse_anim_file(target).events[0].function_name, 'Notify')
        self.assertEqual(original.read_bytes(), original_bytes)

    def test_restore_reinstates_quick_reexport_protection_for_unbacked_editor_curves(self):
        from dotanim.core.codec import write_anim_text
        from dotanim.pipeline import clip_metadata as meta, service
        from dotanim.platform import backup_store
        from dotanim.platform.action_io import active_action_slot

        clip = AnimClipIR('Editor data', events=[AnimEvent(function_name='Notify')])
        editor = ('m_EditorCurves:\n  - curve: {m_Curve: [{time: 0, value: 1}]}\n'
                  '    path: Missing\n    attribute: m_LocalPosition.x\n    classID: 4')
        target = self.directory / 'Editor.anim'
        original = write_anim_text(clip).replace('m_EditorCurves: []', editor).encode('utf-8')
        target.write_bytes(original)
        action = import_anim_file(target, self.arm, scene_fps=24, options=ImportOptions()).action
        self.addCleanup(bpy.data.actions.remove, action)
        slot = active_action_slot(self.arm)
        options = ExportOptions()
        with self.assertRaisesRegex(ValueError, 'skipped sections.*m_EditorCurves'):
            service.quick_reexport_action(action, self.arm, options=options)

        with self.assertRaisesRegex(ValueError, 'Export to a different path'):
            service.export_anim_file(action, self.arm, target, options=options)
        self.assertEqual(target.read_bytes(), original)
        target = self.directory / 'Existing.anim'
        target.write_bytes(original)
        with self.assertRaisesRegex(ValueError, 'skipped sections.*m_EditorCurves'):
            service.export_anim_file(action, self.arm, target, options=options)
        self.assertEqual(target.read_bytes(), original)
        self.assertIsNone(backup_store.latest_backup(target))

        # Recreate an older export's history using the real backup store on a clean copy.
        target = self.directory / 'Restorable.anim'
        result = service.export_anim_file(action, self.arm, target, options=options)
        self.assertIn('m_EditorCurves', ' '.join(result.warnings))
        clean = target.read_bytes()
        target.write_bytes(original)
        seeded = backup_store.commit_file_with_backup(target, clean)
        self.assertEqual(seeded.backup.path.read_bytes(), original)
        self.assertEqual(meta.get_skipped_sections(action, slot), ('m_EditorCurves',))
        meta.set_source_path(action, target, slot)
        meta.set_skipped_sections(action, (), slot)
        meta.set_sync_stamp(action, seeded.stamp, slot)
        self.assertEqual(meta.get_skipped_sections(action, slot), ())
        self.assertEqual(parse_anim_file(target).unsupported_sections, ())
        self.assertEqual(bpy.ops.dotanim.restore_previous_export(), {'FINISHED'})
        self.assertEqual(target.read_bytes(), original)
        self.assertEqual(meta.get_skipped_sections(action, slot), ('m_EditorCurves',))
        with self.assertRaisesRegex(ValueError, 'skipped sections.*m_EditorCurves'):
            service.quick_reexport_action(action, self.arm, options=options)
        self.assertEqual(target.read_bytes(), original)

    def test_editor_curve_mirrors_and_unbacked_sections(self):
        from dotanim.core.codec import write_anim_text
        from dotanim.pipeline.service import quick_reexport_action

        position = tuple([Keyframe(0, 0), Keyframe(.125, value)] for value in (1, 0, 0))
        runtime = write_anim_text(AnimClipIR('Editor data', sample_rate=24, events=[AnimEvent(function_name='Notify')],
                                              transform_tracks=[TransformTrack('Hips', position=position)]))
        for section, bone in (('m_EditorCurves', 'Hips'), ('m_EditorCurves', 'Missing'),
                              ('m_EulerEditorCurves', 'Missing')):
            with self.subTest(section=section, bone=bone):
                target = self.directory / f'{section}-{bone}.anim'
                editor = ('\n  - curve:\n      m_Curve:\n      - time: 0\n        value: 0\n'
                          '      - time: 0.125\n        value: 1\n'
                          f'    attribute: m_LocalPosition.x\n    path: {bone}\n    classID: 4')
                target.write_text(runtime.replace(f'{section}: []', f'{section}:' + editor), encoding='utf-8')
                result = import_anim_file(target, self.arm, scene_fps=24, options=ImportOptions())
                self.addCleanup(bpy.data.actions.remove, result.action)
                if bone == 'Hips':
                    self.assertEqual(result.clip.unsupported_sections, ())
                    self.assertFalse(result.warnings)
                    quick_reexport_action(result.action, self.arm, options=ExportOptions())
                    self.assertEqual(parse_anim_file(target).events[0].function_name, 'Notify')
                else:
                    self.assertEqual(result.clip.unsupported_sections, (section,))
                    self.assertTrue(any(section in str(warning) for warning in result.warnings))
                    original = target.read_bytes()
                    with self.assertRaisesRegex(ValueError, section):
                        quick_reexport_action(result.action, self.arm, options=ExportOptions())
                    self.assertEqual(target.read_bytes(), original)

    def test_event_only_import_preserves_shapekey_slider_limits(self):
        face, smile = self.make_face()
        smile.slider_min, smile.slider_max, smile.value = .2, 1.5, .8
        smile.keyframe_insert(data_path='value', frame=1)
        self.addCleanup(bpy.data.actions.remove, face.data.shape_keys.animation_data.action)
        self.import_clip(AnimClipIR('Event only', events=[AnimEvent(function_name='Notify')]))
        self.assertAlmostEqual(smile.slider_min, .2)
        self.assertAlmostEqual(smile.slider_max, 1.5)
        self.assertAlmostEqual(smile.value, .8)

    def test_cross_scene_operations_preserve_independent_facial_animation(self):
        from dotanim.pipeline.clip_switcher import switch_rig_action
        from dotanim.platform.rig_inspector import inspect_armature

        other = bpy.data.scenes.new('Scene B')
        self.addCleanup(bpy.data.scenes.remove, other)
        other.collection.objects.link(self.arm)
        face, smile = self.make_face()
        keys = face.data.shape_keys
        smile.value = .65
        smile.keyframe_insert(data_path='value', frame=1)
        independent = keys.animation_data.action
        independent.name = 'IndependentFace'
        self.addCleanup(bpy.data.actions.remove, independent)
        other.collection.objects.link(face)
        self.scene.collection.objects.unlink(face)
        self.assertIn(face.name, inspect_armature(self.arm, scene=other).meshes)
        self.assertNotIn(face.name, inspect_armature(self.arm, scene=self.scene).meshes)
        first = self.arm.animation_data_create()
        self.key_location(self.spine)
        outgoing = first.action
        self.addCleanup(bpy.data.actions.remove, outgoing)
        for operation in (
            lambda: self.import_clip(AnimClipIR('Event only', events=[AnimEvent(function_name='Notify')])),
            lambda: switch_rig_action(self.arm, outgoing, scene=self.scene),
            lambda: bpy.ops.dotanim.reset_neutral_pose(),
        ):
            operation()
            self.assertEqual(keys.animation_data.action, independent)
            self.assertAlmostEqual(smile.value, .65)

    def test_reset_neutral_preserves_local_independent_face(self):
        face, smile = self.make_face()
        self.key_location(self.arm)
        self.addCleanup(bpy.data.actions.remove, self.arm.animation_data.action)
        smile.value = .625
        smile.keyframe_insert('value', frame=1)
        keys = face.data.shape_keys
        independent = keys.animation_data.action
        independent.name = 'IndependentFace'
        self.addCleanup(bpy.data.actions.remove, independent)
        self.spine.location.x = 2.
        self.assertEqual(bpy.ops.dotanim.reset_neutral_pose(), {'FINISHED'})
        self.assertEqual(self.spine.location.x, 0.)
        self.assertEqual(keys.animation_data.action, independent)
        self.assertEqual(smile.value, .625)

    def test_shared_mesh_keeps_outgoing_clip_key_binding_across_scenes(self):
        from dotanim.pipeline.clip_switcher import switch_rig_action
        from dotanim.platform.action_io import action_owns_key_binding

        face, smile = self.make_face()
        self.key_location(self.arm)
        plain = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, plain)
        self.import_clip(AnimClipIR('Shared shape', float_tracks=[
            FloatTrack(face.name, 'blendShape.Smile', 137, [Keyframe(0, 62.5), Keyframe(1, 62.5)]),
        ]))
        outgoing = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, outgoing)
        keys = face.data.shape_keys
        key_action = keys.animation_data.action
        if key_action != outgoing:
            self.addCleanup(bpy.data.actions.remove, key_action)
        self.assertTrue(action_owns_key_binding(outgoing, keys))
        other = bpy.data.scenes.new('Other scene for shared Key')
        self.addCleanup(bpy.data.scenes.remove, other)
        other_face = bpy.data.objects.new('Scene B face', face.data)
        self.addCleanup(bpy.data.objects.remove, other_face, do_unlink=True)
        other.collection.objects.link(other_face)
        self.assertEqual(other_face.data.shape_keys, keys)
        self.assertNotIn(face.name, other.objects)
        self.assertNotIn(other_face.name, self.scene.objects)
        smile.value = .625
        self.import_clip(AnimClipIR('Shared event only', events=[AnimEvent(function_name='Notify')]))
        self.addCleanup(bpy.data.actions.remove, self.arm.animation_data.action)
        self.assertEqual(keys.animation_data.action, key_action)
        self.assertEqual(smile.value, .625)
        switch_rig_action(self.arm, outgoing, scene=self.scene)
        switch_rig_action(self.arm, plain, scene=self.scene)
        self.assertEqual(keys.animation_data.action, key_action)
        self.assertEqual(smile.value, .625)

    def test_saved_export_path_prompts_and_reuses_only_current_approval(self):
        from unittest.mock import Mock
        from dotanim.pipeline import service
        from dotanim.pipeline.clip_metadata import set_source_path
        from dotanim.platform.action_io import active_action_slot
        from dotanim.ui.ops_export import DOTANIM_OT_quick_reexport as quick

        self.import_clip(AnimClipIR('Saved link', events=[AnimEvent(function_name='Notify')]))
        target = (self.directory / 'input.anim').resolve()
        action, slot = self.arm.animation_data.action, active_action_slot(self.arm)
        dotanim._on_load_post('')  # Simulate reopening a blend with persisted clip metadata.
        wm = Mock()
        wm.invoke_props_dialog.return_value = {'RUNNING_MODAL'}
        ctx = SimpleNamespace(active_object=self.arm, scene=self.scene, window_manager=wm)
        op = SimpleNamespace(report=Mock(), layout=RecordingLayout(), allow_overwrite_conflict=False)
        op.execute = lambda ctx: quick.execute(op, ctx)
        before = target.read_bytes()
        self.assertEqual(quick.invoke(op, ctx, None), {'RUNNING_MODAL'})
        quick.draw(op, ctx)
        self.assertIn(str(target), ''.join(op.layout.labels))
        self.assertEqual(target.read_bytes(), before)
        self.assertEqual(quick.execute(op, ctx), {'FINISHED'})
        self.assertTrue(session_state.is_export_path_approved(action, slot, target, rig=self.arm))
        self.assertEqual(quick.invoke(op, ctx, None), {'FINISHED'})
        wm.invoke_props_dialog.assert_called_once()
        target.unlink()
        self.assertEqual(quick.invoke(op, ctx, None), {'RUNNING_MODAL'})
        self.assertEqual(wm.invoke_props_dialog.call_count, 2)
        set_source_path(action, target, slot)
        with patch.object(Path, 'resolve', return_value=target.with_suffix('.txt')):
            with self.assertRaisesRegex(ValueError, 'must resolve to an .anim file'):
                service.resolve_linked_export_path(action, slot)

    def test_read_only_action_is_rejected_before_clip_publication(self):
        from dotanim.pipeline import service

        target = self.directory / 'existing.anim'
        target.write_bytes(b'original')
        read_only = SimpleNamespace(library=object(), is_editable=False)
        with patch.object(service, 'commit_file_from_path_with_backup', side_effect=AssertionError('unexpected file commit')):
            with self.assertRaisesRegex(ValueError, 'Action is read-only'):
                export_anim_file(read_only, self.arm, target, options=ExportOptions())
        self.assertEqual(target.read_bytes(), b'original')

    def test_warm_action_visibility_reuses_bindings_and_checks_replacement_uids(self):
        from dotanim.pipeline import clip_inspector

        self.arm.dotanim_settings.clip_list_filter = 'ALL'
        action = bpy.data.actions.new('Untyped Empty')
        self.addCleanup(bpy.data.actions.remove, action)
        replacement = bpy.data.actions.new('Replacement Empty')
        self.addCleanup(bpy.data.actions.remove, replacement)
        clip_inspector.clear_clip_list_cache()
        with patch.object(clip_inspector, 'index_slot_bindings', wraps=clip_inspector.index_slot_bindings) as index:
            self.assertEqual(clip_inspector.cached_rig_action_mask(self.arm, [action]), [True])
            for query in ('', 'empty', 'missing', 'empty'):
                self.assertEqual(clip_inspector.cached_rig_action_mask(self.arm, [action], query=query),
                                 [query != 'missing'])
            index.assert_called_once()
            self.assertEqual(clip_inspector.cached_rig_action_mask(self.arm, [replacement], query='replacement'), [False])
            index.assert_called_once()
            self.assertEqual(clip_inspector.cached_rig_action_mask(self.arm, [replacement]), [True])
            self.assertEqual(index.call_count, 2)

    def test_mesh_bind_scale_and_notice(self):
        from dotanim.state.session_notice import clear_notice, get_notice, set_notice
        from dotanim.ui.file_browser import picker_binding

        face, _ = self.make_face()
        context.view_layer.objects.active = face
        self.addCleanup(clear_notice)
        source = self.directory / 'bind.json'
        source.write_text(json.dumps({'Hips': [2, 3, 4]}), encoding='utf8')
        self.key_location(self.arm)
        self.addCleanup(bpy.data.actions.remove, self.arm.animation_data.action)
        for binding in (None, picker_binding(context), ('other',)):
            set_notice('WARNING', 'Capture', actions=('CAPTURE_BIND_SCALE',), binding=binding)
            self.assertTrue(bpy.ops.dotanim.capture_bind_scale.poll())
            self.assertEqual(bpy.ops.dotanim.capture_bind_scale(filepath=str(source)), {'FINISHED'})
            self.assertEqual(get_notice() is None, binding != ('other',))
            self.assertIn('unity_bind_scale', self.arm.data.bones['Hips'])
            self.assertEqual(bpy.ops.dotanim.clear_bind_scale(), {'FINISHED'})
            self.assertNotIn('unity_bind_scale', self.arm.data.bones['Hips'])

    def test_imported_filter_on_cold_rig(self):
        from dotanim.pipeline import clip_inspector

        self.import_clip(AnimClipIR('Cold', events=[AnimEvent(function_name='Start')]))
        action = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        self.arm.dotanim_settings.clip_list_filter = 'IMPORTED'
        clip_inspector.clear_clip_list_cache()
        with (patch.object(clip_inspector, '_scan_visibility', side_effect=AssertionError),
              patch.object(clip_inspector, 'iter_action_slots', side_effect=AssertionError)):
            flags = clip_inspector.cached_rig_action_mask(self.arm, bpy.data.actions, query='cold')
            self.assertEqual(sum(flags), 1)
            self.assertTrue(flags[bpy.data.actions.find(action.name)])

    def test_facial_snapshot_and_cold_clip_list(self):
        from dotanim.pipeline import clip_inspector, source_fidelity
        from dotanim.platform.action_io import active_action_slot
        from dotanim.ui.panels import DOTANIM_UL_rig_clips

        face, smile = self.make_face()
        smile.keyframe_insert('value', frame=1)
        keys = face.data.shape_keys
        action = keys.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        slot = active_action_slot(keys)
        snapshot = source_fidelity.SOURCE_FIDELITY_KEY
        action[snapshot] = {str(slot.handle): 'payload'} if hasattr(action, 'slots') else 'payload'
        self.arm.dotanim_settings.clip_list_filter = 'ALL'
        clip_inspector.refresh_clip_list_cache(self.arm, scene=self.scene)
        session_state.bump_cache_revision()
        ui = SimpleNamespace(filter_name=action.name, bitflag_filter_item=1)
        with patch.object(clip_inspector, '_scan_visibility', side_effect=AssertionError):
            flags, _ = DOTANIM_UL_rig_clips.filter_items(ui, context, bpy.data, 'actions')
            self.assertEqual(flags[bpy.data.actions.find(action.name)], 1)
        self.assertTrue(bpy.ops.dotanim.clear_source_snapshot.poll())
        self.assertEqual(bpy.ops.dotanim.clear_source_snapshot(), {'FINISHED'})
        self.assertNotIn(snapshot, action)

    def test_fbx_menu_axes_and_advanced(self):
        from dotanim.pipeline import bind_scale_io
        from dotanim.ui import ops_import, panels

        layout = RecordingLayout()
        panel = SimpleNamespace(layout=layout)
        ops_import.draw_import_menu(panel, context)
        self.assertIn('dotanim.import_unity_fbx', layout.operators)
        layout.operators.clear()
        context.view_layer.objects.active = self.object('Standalone')
        panels.DOTANIM_PT_main.draw(panel, context)
        self.assertIn('dotanim.import_unity_fbx', layout.operators)
        settings = self.arm.dotanim_settings
        settings.show_export_advanced = True
        self.assertNotIn('Unity Names', layout.labels)
        self.assertNotIn('dotanim.capture_fbx_names', layout.operators)
        panels.draw_export_advanced(layout, settings, ClipType.GENERIC, is_rig=True)
        self.assertIn('include_activation_tracks', [name for name, _ in layout.properties])
        owner = Mock()
        owner.properties.is_property_set.return_value = False
        picker = Mock()
        with patch.object(ops_import, 'preferred_io_directory', return_value=self.directory):
            self.assertEqual(ops_import.DOTANIM_OT_import_unity_fbx.invoke(owner, picker, None), {'RUNNING_MODAL'})
            self.assertEqual(Path(owner.filepath), self.directory)
            picker.window_manager.fileselect_add.assert_called_once_with(owner)
        for axes in ([], ['primary_bone_axis', 'secondary_bone_axis']):
            owner.layout.reset_mock()
            with patch.object(bind_scale_io, '_fbx_importer') as importer:
                importer.return_value.get_rna_type.return_value.properties = axes
                ops_import.DOTANIM_OT_import_unity_fbx.draw(owner, context)
            self.assertEqual([call.args[1] for call in owner.layout.prop.call_args_list], [*axes, 'use_anim'])

    def test_batch_progress_cleanup(self):
        from dotanim.ui import common

        window = Mock()
        with patch.object(common, 'bpy') as api:
            api.app.background = False
            with self.assertRaises(RuntimeError), common.batch_progress(window, 2) as update:
                update(1)
                raise RuntimeError('cancel')
            window.window_manager.progress_begin.assert_called_once_with(0, 2)
            window.window_manager.progress_update.assert_called_once_with(1)
            window.window_manager.progress_end.assert_called_once_with()
            with common.batch_progress(window, 1) as update:
                self.assertIsNone(update)

    def test_multi_import_progress(self):
        from dotanim.ui import common, ops_import

        window = SimpleNamespace(scene=self.scene, window_manager=Mock())
        paths = [self.directory / name for name in ('one.anim', 'two.anim')]
        for path in paths:
            write_anim_file(AnimClipIR(path.stem, events=[AnimEvent(function_name='Start')]), path)
        with patch.object(common, 'bpy', wraps=bpy, app=SimpleNamespace(background=False, translations=bpy.app.translations)):
            result = ops_import.import_paths(Mock(), window, self.arm, paths, use_clip_fps=False)
        self.assertEqual(result, {'FINISHED'})
        for name, _ in ops_import._last_import_summary.actions:
            self.addCleanup(bpy.data.actions.remove, bpy.data.actions[name])
        window.window_manager.progress_begin.assert_called_once_with(0, 2)
        updates = window.window_manager.progress_update.call_args_list
        self.assertEqual([call.args[0] for call in updates], [1, 2])
        window.window_manager.progress_end.assert_called_once_with()

    def test_library_override_rig_settings(self):
        path = self.directory / 'rig.blend'
        self.arm.dotanim_settings.include_activation_tracks = False
        bpy.data.libraries.write(str(path), {self.arm})
        with bpy.data.libraries.load(str(path), link=True) as (source, target):
            target.objects = source.objects
        linked, = target.objects
        self.addCleanup(bpy.data.libraries.remove, linked.library)
        self.scene.collection.objects.link(linked)
        context.view_layer.update()
        override = linked.override_hierarchy_create(self.scene, context.view_layer, do_fully_editable=True)
        self.assertIsNotNone(override)
        self.addCleanup(bpy.data.objects.remove, override, do_unlink=True)
        self.assertEqual(override.override_library.reference, linked)
        self.assertTrue(override.is_property_overridable_library('dotanim_settings'))
        settings = override.dotanim_settings
        self.assertTrue(settings.is_property_overridable_library('include_activation_tracks'))
        settings.include_activation_tracks = True
        self.assertTrue(settings.include_activation_tracks)
        self.assertFalse(linked.dotanim_settings.include_activation_tracks)

    def test_clip_filter_observes_active_action_rename(self):
        from dotanim.pipeline.clip_inspector import cached_rig_action_mask

        self.key_location(self.arm)
        action = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        action.name = 'Before rename'
        self.arm.dotanim_settings.clip_list_filter = 'ALL'
        self.assertEqual(cached_rig_action_mask(self.arm, [action], query='before'), [True])
        action.name = 'After rename'
        self.assertEqual(cached_rig_action_mask(self.arm, [action], query='before'), [False])
        self.assertEqual(cached_rig_action_mask(self.arm, [action], query='after'), [True])

    def test_mapping_status_observes_reparented_active_bone(self):
        from dotanim.ui.common import mapping_status

        self.arm.data.bones.active = self.arm.data.bones['Spine']
        rows = [SimpleNamespace(human_bone=name, rig_bone=name) for name in ('Hips', 'Spine')]
        self.assertEqual(mapping_status(self.arm, rows)[0]['Spine'], 'MAPPED')
        bpy.ops.object.mode_set(mode='EDIT')
        self.arm.data.edit_bones['Spine'].parent = None
        bpy.ops.object.mode_set(mode='OBJECT')
        self.assertEqual(mapping_status(self.arm, rows)[0]['Spine'], 'INVALID')

    def test_mapping_status_observes_renamed_inactive_bone(self):
        from dotanim.ui.common import mapping_status

        bones = self.arm.data.bones
        bones.active = bones['Hips']
        rows = [SimpleNamespace(human_bone=name, rig_bone=name) for name in ('Hips', 'Spine')]
        self.assertEqual(mapping_status(self.arm, rows)[0]['Spine'], 'MAPPED')
        bones['Spine'].name = 'Renamed Spine'
        self.assertEqual(bones.active.name, 'Hips')
        self.assertEqual(mapping_status(self.arm, rows)[0]['Spine'], 'INVALID')

    def test_mapping_status_checks_only_mapped_bones_and_caches_edit_validation(self):
        from dotanim.ui import common

        self.assertEqual(common.mapping_status(object(), []), ({}, {}))
        rows = [SimpleNamespace(human_bone='Spine', rig_bone='Spine')]
        lookup = Mock(side_effect=self.arm.data.bones.get)
        rig = SimpleNamespace(mode='OBJECT', data=SimpleNamespace(bones=SimpleNamespace(get=lookup)))
        self.assertEqual(common.mapping_status(rig, rows, use_cache=False), ({'Spine': 'MAPPED'}, {}))
        lookup.assert_called_once_with('Spine')

        bpy.ops.object.mode_set(mode='EDIT')
        self.addCleanup(bpy.ops.object.mode_set, mode='OBJECT')
        with patch.object(common, 'validate_bone_map', wraps=common.validate_bone_map) as validate:
            self.assertEqual(common.mapping_status(self.arm, rows)[0]['Spine'], 'MAPPED')
            self.assertEqual(common.mapping_status(self.arm, rows)[0]['Spine'], 'MAPPED')
            validate.assert_called_once()
            self.arm.data.edit_bones['Spine'].name = 'Renamed in Edit Mode'
            self.assertEqual(common.mapping_status(self.arm, rows)[0]['Spine'], 'INVALID')
            self.assertEqual(validate.call_count, 2)

    def test_mapping_status_translates_each_duplicate_once(self):
        from dotanim.ui.common import mapping_status

        slots = ('LeftUpperArm', 'RightUpperArm')
        rows = [SimpleNamespace(human_bone=human, rig_bone='Hips') for human in slots]
        states, reasons = mapping_status(self.arm, rows)
        self.assertEqual(states, dict.fromkeys(slots, 'INVALID'))
        self.assertEqual(reasons, dict.fromkeys(slots, ('Rig bone Hips is bound to multiple slots',)))

    def test_initialize_mapping_preserves_saved_bindings_then_clears(self):
        from dotanim.state.rig_profile import PROFILE_KEY, peek_stored_bone_map
        from dotanim.ui.panels import DOTANIM_PT_rig_setup

        self.arm.data.bones['Hips'].name = 'Bone'
        self.arm[PROFILE_KEY] = json.dumps({'bone_map': {'Hips': 'Bone'}})
        settings = self.arm.dotanim_settings
        settings.use_clip_fps = False
        self.assertFalse(settings.bone_mappings)

        for label, mapping in (('Initialize', {'Hips': 'Bone'}), ('Clear', {})):
            with self.subTest(label=label):
                layout = RecordingLayout()
                DOTANIM_PT_rig_setup.draw(SimpleNamespace(layout=layout), context)
                self.assertIn(label, [opts['text'] for op, opts in layout.operator_options
                                      if op == 'dotanim.clear_mapping'])
                self.assertEqual(bpy.ops.dotanim.clear_mapping(), {'FINISHED'})
                self.assertEqual(len(settings.bone_mappings), 55)
                self.assertEqual(peek_stored_bone_map(self.arm), mapping)
                self.assertEqual(json.loads(self.arm[PROFILE_KEY])['bone_map'], mapping)

    def test_preset_menu_skips_invalid_paths(self):
        from dotanim.ui import ops_mapping

        layout = RecordingLayout()
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            valid = directory / 'Valid.json'
            valid.touch()
            (directory / 'Invalid.json').touch()

            def validate(path, *, root, managed_only):
                self.assertEqual(root, directory.parent)
                self.assertTrue(managed_only)
                if path != valid:
                    raise ValueError('Unmanaged preset')
                return path

            with patch.object(ops_mapping, 'preset_directory', return_value=directory), \
                    patch.object(ops_mapping, 'preset_file', side_effect=validate):
                ops_mapping.DOTANIM_MT_mapping_presets.draw(SimpleNamespace(layout=layout), context)
        self.assertEqual(layout.operator_options, [('dotanim.load_mapping_preset', {'text': 'Valid', 'translate': False})])
        self.assertEqual(layout.labels, [])

    def test_preset_menu_reports_invalid_directory(self):
        from dotanim.ui import ops_mapping

        layout = RecordingLayout()
        with patch.object(ops_mapping, 'preset_directory', side_effect=ValueError) as directory:
            ops_mapping.DOTANIM_MT_mapping_presets.draw(SimpleNamespace(layout=layout), context)
        directory.assert_called_once_with(create=False)
        self.assertEqual(layout.labels, ['Could not access the user presets folder.'])
        self.assertEqual(layout.label_options[0]['icon'], 'ERROR')

    def test_preferences_without_armature(self):
        props = preferences.DOTANIM_AP_preferences.bl_rna.properties
        self.assertEqual(props['default_yaml_version'].default, 'V7')
        self.assertIs(props['default_set_frame_range'].default, True)
        self.assertIs(preferences.DOTANIM_PG_rig_settings.bl_rna.properties['set_frame_range_on_import'].default, True)
        self.assertIs(bpy.ops.dotanim.import_clip.get_rna_type().properties['set_frame_range'].default, True)
        empty = bpy.data.objects.new('Defaults Empty', None)
        self.addCleanup(bpy.data.objects.remove, empty)
        rig_props = preferences.DOTANIM_PG_rig_settings.bl_rna.properties
        with patch.object(preferences.rig_profile, 'pending_calibration_profile') as pending:
            for target in (None, empty):
                defaults = preferences.export_defaults(target, ['has_translation_dof'])
                self.assertEqual(defaults['has_translation_dof'], rig_props['has_translation_dof'].default)
                self.assertEqual(preferences.import_frame_defaults(target), {
                    'use_clip_fps': rig_props['use_clip_fps'].default,
                    'set_frame_range': rig_props['set_frame_range_on_import'].default,
                })
            pending.assert_not_called()

    def test_prepare_rig_skips_read_only_target(self):
        target = SimpleNamespace(is_editable=False, type='ARMATURE')
        with patch.object(preferences.rig_profile, 'hydrate_rig_profile') as hydrate, \
                patch.object(preferences, 'rig_options') as options:
            self.assertIs(preferences.prepare_rig(target, defaults={'use_clip_fps': True}), target)
            hydrate.assert_not_called()
            options.assert_not_called()

    def test_preset_menu_scans_past_unrelated_files(self):
        from dotanim.platform.presets import preset_directory
        from dotanim.ui import ops_mapping

        directory = preset_directory()
        names = [f'non-preset-{index:03}.txt' for index in range(100)] + ['Last.JSON']
        preset = directory / names[-1]
        preset.write_text('{}', encoding='utf-8')
        self.addCleanup(preset.unlink)
        entries = [SimpleNamespace(name=name) for name in names]
        scan = Mock()
        scan.__enter__ = Mock(return_value=iter(entries))
        scan.__exit__ = Mock(return_value=False)
        layout = RecordingLayout()
        with patch.object(ops_mapping, 'scandir', return_value=scan):
            ops_mapping.DOTANIM_MT_mapping_presets.draw(SimpleNamespace(layout=layout), context)
        expected = [('dotanim.load_mapping_preset', {'text': 'Last', 'translate': False})]
        self.assertEqual(layout.operator_options, expected)

    def test_preset_menu_reports_an_overflow_of_unrelated_files(self):
        from dotanim.ui import ops_mapping

        for count, message in (
            (4096, 'No mapping presets saved'),
            (4097, 'More presets may be available in the file browser'),
        ):
            with self.subTest(count=count):
                entries = (SimpleNamespace(name=f'non-preset-{index}.txt') for index in range(count))
                scan = Mock()
                scan.__enter__ = Mock(return_value=entries)
                scan.__exit__ = Mock(return_value=False)
                layout = RecordingLayout()
                with patch.object(ops_mapping, 'scandir', return_value=scan):
                    ops_mapping.DOTANIM_MT_mapping_presets.draw(SimpleNamespace(layout=layout), context)
                self.assertEqual(layout.labels, [message])
                self.assertEqual(layout.operators, [])

    def test_clear_invalid_bindings_reads_non_active_edit_bone_parents(self):
        from dotanim.state.rig_profile import get_stored_bone_map, set_stored_bone_map
        from dotanim.ui.common import mapping_status

        set_stored_bone_map(self.arm, {'Hips': 'Hips', 'Spine': 'Spine', 'Head': 'Missing'})
        bpy.ops.object.mode_set(mode='EDIT')
        self.addCleanup(bpy.ops.object.mode_set, mode='OBJECT')
        bones = self.arm.data.edit_bones
        bones.active = bones['Hips']
        bones['Spine'].parent = None
        rows = self.arm.dotanim_settings.bone_mappings
        self.assertEqual(mapping_status(self.arm, rows)[0]['Spine'], 'INVALID')
        bones['Spine'].parent = bones['Hips']
        self.assertEqual(mapping_status(self.arm, rows)[0]['Spine'], 'MAPPED')
        self.assertEqual(bpy.ops.dotanim.clear_invalid_mappings(), {'FINISHED'})
        self.assertEqual(get_stored_bone_map(self.arm), {'Hips': 'Hips', 'Spine': 'Spine'})

    def test_copied_action_requires_review_before_quick_reexport(self):
        from unittest.mock import Mock
        from dotanim.pipeline.clip_metadata import get_linked_action_name, set_linked_action_name
        from dotanim.pipeline.service import quick_reexport_action
        from dotanim.platform.action_io import active_action_slot, assign_action_slot, iter_action_slots
        from dotanim.ui.ops_export import DOTANIM_OT_quick_reexport as quick

        self.import_clip(AnimClipIR('Copied source', events=[AnimEvent(function_name='Notify')]))
        original = self.arm.animation_data.action
        copied = original.copy()
        self.addCleanup(bpy.data.actions.remove, copied)
        slot = next(slot for slot in iter_action_slots(copied) if slot.target_id_type == 'OBJECT')
        assign_action_slot(self.arm, copied, slot)
        slot = active_action_slot(self.arm)
        target = self.directory / 'input.anim'
        original_bytes = target.read_bytes()
        self.assertEqual(get_linked_action_name(copied, slot), original.name)
        with self.assertRaisesRegex(ValueError, 'copy or was renamed'):
            quick_reexport_action(copied, self.arm, options=ExportOptions())
        set_linked_action_name(copied, None, slot)
        with self.assertRaisesRegex(ValueError, 'copy or was renamed'):
            quick_reexport_action(copied, self.arm, options=ExportOptions())
        wm = Mock()
        wm.invoke_props_dialog.return_value = {'RUNNING_MODAL'}
        ctx = SimpleNamespace(active_object=self.arm, scene=self.scene, window_manager=wm)
        op = SimpleNamespace(report=Mock(), allow_overwrite_conflict=False)
        self.assertEqual(quick.invoke(op, ctx, None), {'RUNNING_MODAL'})
        self.assertIn('copy or was renamed', op._warning)
        wm.invoke_props_dialog.assert_called_once_with(op, title='Quick Re-Export', confirm_text='Overwrite',
                                                     cancel_default=True, text_ctxt='DotAnim', width=560)
        self.assertEqual(target.read_bytes(), original_bytes)
        self.assertEqual(quick.execute(op, ctx), {'FINISHED'})
        self.assertEqual(get_linked_action_name(copied, slot), copied.name)
        bpy.data.actions.remove(original)
        quick_reexport_action(copied, self.arm, options=ExportOptions())

    def test_inspector_cache_follows_active_object_slot(self):
        from dotanim.pipeline.clip_inspector import cached_clip_summary, inspect_rig_clip
        from dotanim.platform.action_io import assign_action_slot, ensure_slot_channelbag, supports_slotted_actions
        from dotanim.ui.panels import DOTANIM_PT_clip_inspector

        if not supports_slotted_actions():
            self.skipTest('Requires native Action slots')
        self.assertEqual(bpy.ops.dotanim.initialize_rig(), {'FINISHED'})
        action = bpy.data.actions.new('Inspector slots')
        self.addCleanup(bpy.data.actions.remove, action)
        first, first_bag = ensure_slot_channelbag(action, 'OBJECT', 'First')
        second, second_bag = ensure_slot_channelbag(action, 'OBJECT', 'Second')
        for bag, end in ((first_bag, 4), (second_bag, 12)):
            curve = bag.fcurves.new('location', index=0)
            curve.keyframe_points.insert(1, 0)
            curve.keyframe_points.insert(end, 1)
        assign_action_slot(self.arm, action, first)
        self.assertEqual(inspect_rig_clip(self.arm, action, scene_fps=24).frame_range, (1, 4))
        assign_action_slot(self.arm, action, second)
        self.assertIsNone(cached_clip_summary(self.arm, action, scene_fps=24))
        layout = RecordingLayout()
        with patch('dotanim.pipeline.clip_inspector.inspect_armature', side_effect=AssertionError('rig scan')):
            DOTANIM_PT_clip_inspector.draw(SimpleNamespace(layout=layout), context)
        self.assertIn(('dotanim.refresh_clip_summary', {'text': 'Inspect Clip', 'text_ctxt': 'DotAnim',
                                                       'icon': 'FILE_REFRESH'}), layout.operator_options)
        self.assertEqual(inspect_rig_clip(self.arm, action, scene_fps=24).frame_range, (1, 12))
        assign_action_slot(self.arm, action, first)
        self.assertEqual(cached_clip_summary(self.arm, action, scene_fps=24).frame_range, (1, 4))

    def test_refresh_caches_action_with_no_active_slot(self):
        from dotanim.pipeline.clip_inspector import cached_clip_summary
        from dotanim.platform.action_io import assign_action_slot, ensure_slot_channelbag, supports_slotted_actions
        from dotanim.ui.common import scene_fps

        if not supports_slotted_actions():
            self.skipTest('Requires native Action slots')
        action = bpy.data.actions.new('Inspector without an active slot')
        self.addCleanup(bpy.data.actions.remove, action)
        slot, bag = ensure_slot_channelbag(action, 'OBJECT', self.arm.name)
        curve = bag.fcurves.new('location', index=0)
        curve.keyframe_points.insert(1, 0)
        assign_action_slot(self.arm, action, slot)
        self.arm.animation_data.action_slot = None
        self.assertEqual(self.arm.animation_data.action, action)
        self.assertIsNone(self.arm.animation_data.action_slot)
        self.assertEqual(bpy.ops.dotanim.refresh_clip_summary(), {'FINISHED'})
        summary = cached_clip_summary(self.arm, action, scene_fps=scene_fps(self.scene))
        self.assertIsNotNone(summary)
        self.assertFalse(summary.rig.has_root_transform)

    def test_refresh_detects_native_curve_edits(self):
        from dotanim.pipeline.clip_inspector import cached_clip_summary
        from dotanim.platform.action_io import active_action_slot, iter_slot_fcurves
        from dotanim.ui.panels import DOTANIM_PT_main

        position = tuple([Keyframe(0, 0), Keyframe(.125, value)] for value in (1, 0, 0))
        self.import_clip(AnimClipIR('Native edit', sample_rate=24, transform_tracks=[TransformTrack('', position=position)]))
        action, slot = self.arm.animation_data.action, active_action_slot(self.arm)
        self.assertEqual(session_state.action_sync_status(action, slot), 'SYNCED')
        self.assertEqual(cached_clip_summary(self.arm, action, scene_fps=24).frame_range, (1, 4))
        curve = next(iter_slot_fcurves(action, slot))
        curve.keyframe_points[-1].co.x = 12
        curve.update()
        self.assertEqual(bpy.ops.dotanim.refresh_clip_summary(), {'FINISHED'})
        self.assertEqual(cached_clip_summary(self.arm, action, scene_fps=24).frame_range, (1, 12))
        self.assertEqual(session_state.action_sync_status(action, slot), 'DIRTY')
        layout = RecordingLayout()
        DOTANIM_PT_main.draw(SimpleNamespace(layout=layout), context)
        self.assertIn('Unsynced edits · input.anim', layout.labels)

    def test_refresh_marks_reverted_native_curve_as_synced(self):
        from dotanim.platform.action_io import active_action_slot, iter_slot_fcurves

        self.key_location(self.spine)
        action, slot = self.arm.animation_data.action, active_action_slot(self.arm)
        self.addCleanup(bpy.data.actions.remove, action)
        curve = next(iter_slot_fcurves(action, slot))
        key = curve.keyframe_points[-1]
        original = key.co.y
        session_state.mark_action_synced(action, slot)
        key.co.y += 3
        self.assertEqual(session_state.refresh_action_sync_status(action, slot), 'DIRTY')
        key.co.y = original
        self.assertEqual(session_state.refresh_action_sync_status(action, slot), 'SYNCED')

    def test_refresh_detects_fcurve_modifier_changes(self):
        from dotanim.pipeline.clip_inspector import inspect_rig_clip
        from dotanim.platform.action_io import active_action_slot, iter_slot_fcurves

        self.key_location(self.spine)
        action, slot = self.arm.animation_data.action, active_action_slot(self.arm)
        self.addCleanup(bpy.data.actions.remove, action)
        self.assertEqual(inspect_rig_clip(self.arm, action).frame_range, (1, 5))
        curve = next(iter_slot_fcurves(action, slot))
        session_state.mark_action_synced(action, slot)
        self.assertEqual(session_state.action_sync_status(action, slot), 'SYNCED')
        noise = curve.modifiers.new('NOISE')
        self.assertEqual(session_state.refresh_action_sync_status(action, slot), 'DIRTY')
        for name, value in (('strength', 2.0), ('mute', True)):
            with self.subTest(property=name):
                session_state.mark_action_synced(action, slot)
                setattr(noise, name, value)
                self.assertEqual(session_state.refresh_action_sync_status(action, slot), 'DIRTY')

    def test_confirmed_quick_reexport_only_overwrites_reviewed_bytes(self):
        from unittest.mock import Mock
        from dotanim.core.codec import write_anim_text
        from dotanim.pipeline import service
        from dotanim.pipeline.clip_metadata import get_sync_stamp
        from dotanim.platform.action_io import active_action_slot
        from dotanim.platform.backup_store import latest_backup
        from dotanim.ui.ops_export import DOTANIM_OT_quick_reexport as quick

        self.import_clip(AnimClipIR('Reviewed overwrite', events=[AnimEvent()]))
        action, slot = self.arm.animation_data.action, active_action_slot(self.arm)
        saved = get_sync_stamp(action, slot)
        target = self.directory / 'input.anim'
        # Each reviewed edit must be a valid destination to reach the commit-time race check.
        edit_b, edit_c, edit_d = (write_anim_text(AnimClipIR(name, events=[AnimEvent()])).encode()
                                  for name in ('edit B', 'edit C', 'edit D'))
        target.write_bytes(edit_b)
        stat = target.stat()
        wm = Mock()
        wm.invoke_props_dialog.return_value = {'RUNNING_MODAL'}
        ctx = SimpleNamespace(active_object=self.arm, scene=self.scene, window_manager=wm)
        op = SimpleNamespace(report=Mock(), allow_overwrite_conflict=False)
        self.assertEqual(quick.invoke(op, ctx, None), {'RUNNING_MODAL'})
        target.write_bytes(edit_c)
        utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        self.assertEqual(quick.execute(op, ctx), {'CANCELLED'})
        self.assertIn('linked file has changed', op.report.call_args.args[1])
        self.assertEqual(target.read_bytes(), edit_c)
        self.assertEqual(get_sync_stamp(action, slot), saved)
        self.assertIsNone(latest_backup(target))

        def edit_during_export(*args, **kwargs):
            target.write_bytes(edit_d)
            return write_anim_stream(*args, **kwargs)

        self.assertEqual(quick.invoke(op, ctx, None), {'RUNNING_MODAL'})
        with patch.object(service, 'write_anim_stream', side_effect=edit_during_export):
            self.assertEqual(quick.execute(op, ctx), {'CANCELLED'})
        self.assertEqual(target.read_bytes(), edit_d)
        self.assertEqual(get_sync_stamp(action, slot), saved)
        self.assertIsNone(latest_backup(target))

        self.assertEqual(quick.invoke(op, ctx, None), {'RUNNING_MODAL'})
        self.assertEqual(quick.execute(op, ctx), {'FINISHED'})
        self.assertEqual(latest_backup(target).path.read_bytes(), edit_d)

    def test_redraw_reuses_filter_and_hierarchy(self):
        from dotanim.ui import common, panels
        from dotanim.pipeline import clip_inspector
        self.assertEqual(bpy.ops.dotanim.initialize_rig(), {'FINISHED'})
        ui = SimpleNamespace(filter_name='', bitflag_filter_item=1)
        with (patch.object(clip_inspector, 'index_slot_bindings', side_effect=AssertionError('binding scan')),
              patch.object(clip_inspector, 'inspect_armature', side_effect=AssertionError('rig scan'))):
            for query in ('audit-filter', 'root'):
                ui.filter_name = query
                panels.DOTANIM_UL_rig_clips.filter_items(ui, context, bpy.data, 'actions')
        rows = [SimpleNamespace(human_bone='Spine', rig_bone='Spine')]
        with patch.object(common, 'validate_bone_map', wraps=common.validate_bone_map) as validate:
            common.mapping_status(self.arm, rows)
            common.mapping_status(self.arm, rows)
            validate.assert_called_once()
            rows[0].rig_bone = 'absent'
            self.assertEqual(common.mapping_status(self.arm, rows)[0]['Spine'], 'INVALID')

    def test_clear_snapshot_slot_and_copy_cache(self):
        from dotanim.pipeline import source_fidelity as fidelity
        from dotanim.platform import action_io
        if not action_io.supports_slotted_actions():
            self.skipTest('Requires native Action slots')
        action = bpy.data.actions.new('Snapshot slots')
        self.addCleanup(bpy.data.actions.remove, action)
        first, second, deleted = [action.slots.new(id_type='OBJECT', name=s) for s in ('One', 'Two', 'Old')]
        h1, h2, old = (str(s.handle) for s in (first, second, deleted))
        action[fidelity.SOURCE_FIDELITY_KEY] = {h1: 'first', h2: 'second', old: 'orphan'}
        action.slots.remove(deleted)
        self.assertFalse(fidelity.clear_source_fidelity(action, None))
        self.assertEqual(set(action[fidelity.SOURCE_FIDELITY_KEY].keys()), {h1, h2, old})
        copied = action.copy()
        self.addCleanup(bpy.data.actions.remove, copied)
        self.assertEqual(fidelity.inspect_source_fidelity(copied, copied.slots[0]).size_bytes, 5)
        self.assertTrue(fidelity.clear_source_fidelity(action, first))
        self.assertEqual(set(action[fidelity.SOURCE_FIDELITY_KEY].keys()), {h2})
        del copied[fidelity.SOURCE_FIDELITY_KEY]
        self.assertEqual(fidelity.inspect_source_fidelity(copied, copied.slots[0]).state, 'NONE')

    def test_sync_snapshot_dirty_events_and_restore(self):
        from dotanim.pipeline.clip_metadata import get_sync_stamp, read_clip_metadata_schema_version, restore_clip_metadata
        from dotanim.pipeline.source_fidelity import inspect_source_fidelity
        from dotanim.platform.action_io import active_action_slot
        from dotanim.platform.backup_store import backup_root, capture_sync_stamp, latest_backup
        from dotanim.state.rig_profile import set_stored_bone_map
        from dotanim.ui.panels import DOTANIM_PT_main, DOTANIM_PT_clip_inspector

        set_stored_bone_map(self.arm, {'Hips': 'Hips', 'Spine': 'Spine'})
        folder = self.directory / 'Assets'
        folder.mkdir()
        path = folder / 'Walk.anim'
        clip = AnimClipIR('Walk', ClipType.HUMANOID, 24, float_tracks=[
            FloatTrack('', 'Spine Front-Back', 95, [Keyframe(0, .1), Keyframe(.25, .25)])])
        write_anim_file(clip, path)
        original = path.read_bytes()
        self.assertEqual(bpy.ops.dotanim.import_clip(filepath=str(path), use_clip_fps=True), {'FINISHED'})
        action = self.arm.animation_data.action
        slot = active_action_slot(self.arm)
        self.assertEqual(read_clip_metadata_schema_version(action), 1)
        self.assertEqual(get_sync_stamp(action), capture_sync_stamp(path))
        library = self.directory / 'sync-stamp.blend'
        bpy.data.libraries.write(str(library), {action})
        with bpy.data.libraries.load(str(library)) as (_available, requested):
            requested.actions = [action.name]
        saved, = requested.actions
        try:
            self.assertEqual(get_sync_stamp(saved), get_sync_stamp(action))
            self.assertEqual(read_clip_metadata_schema_version(saved), 1)
        finally:
            bpy.data.actions.remove(saved)
        linked = RecordingLayout()
        DOTANIM_PT_main.draw(SimpleNamespace(layout=linked), context)
        self.assertIn('Linked · Walk.anim', linked.labels)
        self.assertNotEqual(session_state.action_sync_status(action, slot), 'DIRTY')
        self.scene.frame_set(3)
        context.view_layer.update()
        self.assertNotEqual(session_state.action_sync_status(action, slot), 'DIRTY')
        status = inspect_source_fidelity(action, slot)
        self.assertEqual(status.state, 'ACTIVE')
        self.assertGreater(status.size_bytes, 0)

        self.spine.rotation_quaternion.x += .1
        self.spine.keyframe_insert('rotation_quaternion', index=1, frame=3)
        context.view_layer.update()
        self.assertEqual(session_state.action_sync_status(action, slot), 'DIRTY')
        self.assertEqual(bpy.ops.dotanim.refresh_clip_summary(), {'FINISHED'})
        self.assertEqual(inspect_source_fidelity(action, slot, is_dirty=True).state, 'PARTIAL')
        layout = RecordingLayout()
        DOTANIM_PT_main.draw(SimpleNamespace(layout=RecordingLayout()), context)
        DOTANIM_PT_clip_inspector.draw(SimpleNamespace(layout=RecordingLayout()), context)
        with (patch('dotanim.pipeline.clip_inspector.collect_action_channel_summary', side_effect=AssertionError('curve scan')),
              patch('dotanim.platform.backup_store.sha256', side_effect=AssertionError('bucket hash')),
              patch('dotanim.platform.backup_store.file_sha256', side_effect=AssertionError('file hash')),
              patch('dotanim.pipeline.source_fidelity.zlib.decompressobj', side_effect=AssertionError('decode'))):
            DOTANIM_PT_main.draw(SimpleNamespace(layout=layout), context)
            DOTANIM_PT_clip_inspector.draw(SimpleNamespace(layout=layout), context)
        self.assertIn('Unsynced edits · Walk.anim', layout.labels)
        self.assertIn('dotanim.clear_source_snapshot', layout.operators)
        self.assertEqual(bpy.ops.dotanim.quick_reexport(), {'FINISHED'})
        self.assertNotEqual(session_state.action_sync_status(action, slot), 'DIRTY')
        self.assertNotEqual(path.read_bytes(), original)
        backup = latest_backup(path)
        self.assertTrue(backup.path.is_relative_to(backup_root()))
        self.assertFalse(backup.path.is_relative_to(folder))
        self.assertTrue(bpy.ops.dotanim.restore_previous_export.poll())
        self.assertEqual(bpy.ops.dotanim.restore_previous_export(), {'FINISHED'})
        self.assertEqual(session_state.action_sync_status(action, slot), 'DIRTY')
        self.assertEqual(session_state.refresh_action_sync_status(action, slot), 'DIRTY')
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(get_sync_stamp(action), capture_sync_stamp(path))
        self.assertEqual(list(folder.iterdir()), [path])

        del action['unity_anim_clip_metadata']['schema_version']
        self.assertEqual(read_clip_metadata_schema_version(action), 0)
        legacy = AnimClipIR('Legacy')
        restore_clip_metadata(action, legacy)
        self.assertEqual(legacy.wrap_mode, clip.wrap_mode)

    def test_preview_auto_map_is_read_only_and_commit_is_atomic(self):
        from dotanim.pipeline import service
        from dotanim.state import rig_profile
        from dotanim.ui import file_browser, ops_import

        path = self.directory / 'auto.anim'
        track = FloatTrack('', 'Spine Front-Back', 95, [Keyframe(0, .3)])
        write_anim_file(AnimClipIR('Automatic', ClipType.HUMANOID, float_tracks=[track]), path)
        draw_context = SimpleNamespace(active_object=self.arm, region=SimpleNamespace(width=800),
                                       scene=self.scene, preferences=context.preferences)
        cls = ops_import.DOTANIM_OT_import_anim
        layout = RecordingLayout()
        before = tuple(self.arm.keys()), self.arm.is_property_set('dotanim_settings')

        def preview(op, _context):
            op._in_file_browser = True
            self.assertTrue(op.check(context))
            for enabled, text in [(True, 'Auto-map will bind 2 Humanoid bones on import'),
                                  (False, 'Auto-map is off; map Hips before importing')]:
                op.auto_map_unmapped = enabled
                layout.labels.clear()
                op.draw(draw_context)
                self.assertIn(text, layout.labels)
            return {'FINISHED'}

        with draw_with_layout(cls, layout), patch.object(cls, 'execute', preview):
            bpy.ops.dotanim.import_clip(filepath=str(path))
        self.assertEqual((tuple(self.arm.keys()), self.arm.is_property_set('dotanim_settings')), before)
        with self.assertRaisesRegex(ValueError, 'requires Hips'):
            import_anim_file(path, self.arm, scene_fps=24, options=ImportOptions(auto_map_unmapped=False))
        previous = set(bpy.data.actions.keys())
        with patch.object(service, 'authored_key_count', side_effect=OSError('after mapping')):
            with self.assertRaisesRegex(OSError, 'after mapping'):
                import_anim_file(path, self.arm, scene_fps=24, options=ImportOptions())
        self.assertFalse(rig_profile.peek_stored_bone_map(self.arm))
        self.assertNotIn(rig_profile.PROFILE_KEY, self.arm)
        self.assertEqual(previous, set(bpy.data.actions.keys()))
        bpy.ops.dotanim.import_clip(filepath=str(path))
        self.assertEqual(rig_profile.peek_stored_bone_map(self.arm), {'Hips': 'Hips', 'Spine': 'Spine'})
        self.assertIn(rig_profile.PROFILE_KEY, self.arm)
        rig_profile.set_stored_bone_map(self.arm, {'Hips': 'Spine'})
        with patch.object(file_browser, '_probe_auto_map_count', side_effect=AssertionError('already mapped')):
            picker = SimpleNamespace(filepath=str(path), directory='', files=(), metadata_preview='')
            file_browser.ImportFilePicker.check(picker, context)
            self.assertIsNone(picker._auto_map_probe)
        bpy.ops.dotanim.import_clip(filepath=str(path))
        self.assertEqual(rig_profile.peek_stored_bone_map(self.arm), {'Hips': 'Spine'})

    def test_conflicting_leaf_transform_bindings_survive_file_export(self):
        self.spine.name = 'Tip'

        def scale(x):
            return tuple([Keyframe(0, v)] for v in (x, 1., 1.))

        path = self.directory / 'leaves.anim'
        write_anim_file(AnimClipIR('Leaves', transform_tracks=[TransformTrack('A/Tip', scale=scale(2)),
                                                               TransformTrack('B/Tip', scale=scale(7))],
                                   float_tracks=[FloatTrack('C/Tip', 'm_LocalScale.x', 4, [Keyframe(0, 5)])]), path)
        result = import_anim_file(path, self.arm, scene_fps=24, options=ImportOptions())
        for name in ('B/Tip', 'C/Tip'):
            self.assertTrue(any(name in w and 'already bound to' in w and 'A/Tip' in w for w in result.warnings))
        clip = self.export('FCURVE')
        self.assertEqual({t.path: t.scale[0][0].value for t in clip.transform_tracks}, {'A/Tip': 2, 'B/Tip': 7})
        scalar, = clip.float_tracks
        self.assertEqual((scalar.path, scalar.attribute, scalar.keyframes[0].value), ('C/Tip', 'm_LocalScale.x', 5))

    def test_cancelled_import_picker_and_failed_import_leave_rig_uninitialized(self):
        from dotanim.pipeline import service
        from dotanim.ui.ops_import import DOTANIM_OT_import_anim

        kind = DOTANIM_OT_import_anim
        picker = Mock()
        current = SimpleNamespace(active_object=self.arm, scene=self.scene, window_manager=picker)
        op = SimpleNamespace(
            properties=Mock(is_property_set=Mock(return_value=False)), report=Mock(),
            files=[], filepath='', directory='',
            use_clip_fps=False, set_frame_range=False, frame_start=1., keep_action=False, auto_map_unmapped=False,
            include_activation_tracks=False, repair_decompiler_slopes='AUTO',
        )
        op._read_frame_preferences = lambda rig: kind._read_frame_preferences(op, rig)
        self.assertEqual(kind.invoke(op, current, None), {'RUNNING_MODAL'})
        picker.fileselect_add.assert_called_once_with(op)
        self.assertFalse(self.arm.is_property_set('dotanim_settings'))

        defaults = SimpleNamespace(default_use_clip_fps=True, default_set_frame_range=True,
                                   default_yaml_version='V8', default_include_armature_prefix=False)
        with patch.object(preferences, '_new_rig_preferences', return_value=defaults):
            op.filepath = str(self.directory / 'Missing.anim')
            self.assertEqual(kind.execute(op, current), {'CANCELLED'})
            self.assertTrue(op.use_clip_fps)
            self.assertTrue(op.set_frame_range)
        self.assertFalse(self.arm.is_property_set('dotanim_settings'))

        path = self.directory / 'Unmapped.anim'
        clip = AnimClipIR('Unmapped', ClipType.HUMANOID, 30, float_tracks=[
            FloatTrack('', 'Spine Front-Back', 95, [Keyframe(0, 0), Keyframe(1, 30)]),
        ])
        write_anim_file(clip, path)
        op.filepath = str(path)
        self.assertEqual(kind.execute(op, current), {'CANCELLED'})
        self.assertFalse(self.arm.is_property_set('dotanim_settings'))

        op.auto_map_unmapped = True
        with patch.object(service, 'set_sync_stamp', side_effect=ValueError('injected import failure')) as fail:
            self.assertEqual(kind.execute(op, current), {'CANCELLED'})
            fail.assert_called_once()
        self.assertFalse(self.arm.is_property_set('dotanim_settings'))
        self.assertNotIn('dotanim_rig_profile_v1', self.arm)

    def test_successful_auto_mapped_import_seeds_new_rig_preferences(self):
        from dotanim.state.rig_profile import peek_stored_bone_map

        defaults = SimpleNamespace(default_use_clip_fps=True, default_set_frame_range=False,
                                   default_yaml_version='V8', default_include_armature_prefix=False)
        path = self.directory / 'Auto Map.anim'
        clip = AnimClipIR('Auto Map', ClipType.HUMANOID, 30, float_tracks=[
            FloatTrack('', 'Spine Front-Back', 95, [Keyframe(0, 0), Keyframe(1, 30)]),
        ])
        write_anim_file(clip, path)
        self.assertFalse(self.arm.is_property_set('dotanim_settings'))
        with patch.object(preferences, '_new_rig_preferences', return_value=defaults):
            self.assertEqual(bpy.ops.dotanim.import_clip(filepath=str(path)), {'FINISHED'})
        self.assertEqual(peek_stored_bone_map(self.arm)['Hips'], 'Hips')
        self.assertTrue(self.arm.dotanim_settings.use_clip_fps)
        self.assertEqual(self.arm.dotanim_settings.export_yaml_version, 'V8')
        self.assertFalse(self.arm.dotanim_settings.export_include_armature_prefix)

    def test_cancelled_export_picker_and_failed_export_leave_rig_uninitialized(self):
        from dotanim.ui.ops_export import DOTANIM_OT_export_anim

        self.key_location(self.spine)
        kind = DOTANIM_OT_export_anim
        picker = Mock()
        current = SimpleNamespace(active_object=self.arm, scene=self.scene, window_manager=picker)
        op = SimpleNamespace(properties=Mock(is_property_set=Mock(return_value=False)), filepath='', report=Mock(),
                             allow_partial_copy=False)
        op._save_filepath = lambda path: path
        providers = SimpleNamespace(default_yaml_version='V8', default_include_armature_prefix=False)
        with patch.object(preferences, '_new_rig_preferences', return_value=providers):
            self.assertEqual(kind.invoke(op, current, None), {'RUNNING_MODAL'})
        picker.fileselect_add.assert_called_once_with(op)
        self.assertEqual(op.yaml_version, 'V8')
        self.assertFalse(op.include_armature_prefix)
        self.assertFalse(self.arm.is_property_set('dotanim_settings'))

        op.filepath = str(self.directory / 'directory.anim')
        Path(op.filepath).mkdir()
        self.assertEqual(kind.execute(op, current), {'CANCELLED'})
        self.assertFalse(self.arm.is_property_set('dotanim_settings'))

    def test_failed_quick_reexport_leaves_fresh_rig_uninitialized(self):
        from dotanim.platform.action_io import active_action_slot
        from dotanim.platform.clip_properties import CLIP_TYPE_KEY, set_clip_property
        from dotanim.ui.ops_export import DOTANIM_OT_quick_reexport as quick

        self.arm.data.bones['Hips'].name = 'BoneA'
        self.arm.data.bones['Spine'].name = 'BoneB'
        source = (self.directory / 'Face.anim').resolve()
        write_anim_file(AnimClipIR('Notify', events=[AnimEvent(function_name='Notify')]), source)
        action = import_anim_file(source, self.arm, scene_fps=24, options=ImportOptions()).action
        self.addCleanup(bpy.data.actions.remove, action)
        slot = active_action_slot(self.arm)
        set_clip_property(action, slot, CLIP_TYPE_KEY, ClipType.HUMANOID.value)
        self.assertTrue(session_state.is_export_path_approved(action, slot, source, rig=self.arm))
        self.assertFalse(self.arm.is_property_set('dotanim_settings'))
        original = source.read_bytes()
        defaults = SimpleNamespace(default_use_clip_fps=True, default_set_frame_range=False,
                                   default_yaml_version='V8', default_include_armature_prefix=False)
        op = SimpleNamespace(report=Mock(), allow_overwrite_conflict=False)
        with patch.object(preferences, '_new_rig_preferences', return_value=defaults):
            self.assertEqual(quick.execute(op, context), {'CANCELLED'})
        self.assertIn('Humanoid sync requires Hips', op.report.call_args.args[1])
        self.assertFalse(self.arm.is_property_set('dotanim_settings'))
        self.assertEqual(source.read_bytes(), original)

    def test_redo_summary_frame_defaults_and_multifile(self):
        from dotanim.pipeline import service
        from dotanim.platform.action_io import authored_key_count
        from dotanim.ui import ops_export, ops_import

        self.addCleanup(setattr, self.scene, 'frame_end', self.scene.frame_end)
        self.addCleanup(setattr, self.scene, 'frame_start', self.scene.frame_start)
        position = tuple([Keyframe(0, 0), Keyframe(1, v)] for v in (1, 0, 0))
        path = self.directory / 'redo.anim'
        write_anim_file(AnimClipIR('Redo', sample_rate=48, transform_tracks=[TransformTrack('Spine', position=position)]), path)
        settings = self.arm.dotanim_settings
        settings.use_clip_fps = settings.set_frame_range_on_import = False
        cls = ops_import.DOTANIM_OT_import_anim
        forbidden = {'curve_mode', 'rotation_mode', 'fit_tolerance_deg', 'push_to_nla'}
        self.assertFalse(forbidden.intersection(bpy.ops.dotanim.import_clip.get_rna_type().properties.keys()))
        self.assertNotIn('UNDO', ops_export.DOTANIM_OT_export_anim.bl_options)
        with patch.object(service, 'parse_anim_bytes', wraps=service.parse_anim_bytes) as parse:
            bpy.ops.dotanim.import_clip(filepath=str(path), frame_start=1, use_clip_fps=False)
            bpy.ops.dotanim.import_clip(filepath=str(path), frame_start=9, use_clip_fps=True, set_frame_range=True)
            parse.assert_called_once()
        action = self.arm.animation_data.action
        self.assertEqual(tuple(action.frame_range), (9., 57.))
        self.assertEqual((settings.use_clip_fps, settings.set_frame_range_on_import), (False, False))
        for operator, kind in ((bpy.ops.dotanim.import_clip, cls),
                               (bpy.ops.dotanim.import_drop_dispatch, ops_import.DOTANIM_OT_import_drop_dispatch)):
            layout = RecordingLayout()

            def draw(op, current):
                op.draw(current)
                return {'FINISHED'}

            with draw_with_layout(kind, layout), patch.object(kind, 'execute', draw):
                operator(filepath=str(path))
            self.assertIn(f"Imported '{action.name}' · {authored_key_count(action)} keys", layout.labels)
            self.assertNotIn('AnimationClip preview unavailable', layout.labels)
            self.assertEqual([name for name, _ in layout.properties],
                             ['frame_start', 'use_clip_fps', 'set_frame_range', 'keep_action', 'auto_map_unmapped',
                              'repair_decompiler_slopes', 'include_activation_tracks'])
        bpy.ops.dotanim.import_clip(filepath=str(path), save_as_rig_default=True, use_clip_fps=True, set_frame_range=True)
        self.assertEqual((settings.use_clip_fps, settings.set_frame_range_on_import), (True, True))
        other = path.with_name('second.anim')
        other.write_bytes(path.read_bytes())
        args = dict(directory=str(self.directory), files=[{'name': p.name} for p in (path, other)], keep_action=False)
        layout = RecordingLayout()

        def preview(op, current):
            op._in_file_browser = True
            op.draw(current)
            return {'FINISHED'}

        with draw_with_layout(cls, layout), patch.object(cls, 'execute', preview):
            bpy.ops.dotanim.import_clip(**args)
        self.assertIn('Multiple files selected: Fake User is enabled automatically', layout.labels)
        before = set(bpy.data.actions)
        bpy.ops.dotanim.import_clip(**args)
        added = set(bpy.data.actions) - before
        self.assertEqual(len(added), 2)
        self.assertTrue(all(a.use_fake_user for a in added))
        for name in ('load_post',):
            bpy.ops.dotanim.import_clip(filepath=str(path))
            self.assertTrue(service._PARSED_CLIP_CACHE)
            self.assertIsNotNone(ops_import._last_import_summary)
            handler, = [f for f in getattr(bpy.app.handlers, name) if f.__module__ == dotanim.__name__]
            handler('')
            self.assertFalse(service._PARSED_CLIP_CACHE)
            self.assertIsNone(ops_import._last_import_summary)

    def test_import_and_export_browser_directories_follow_clip_and_session(self):
        from dotanim.pipeline import service
        from dotanim.pipeline.clip_metadata import get_source_path
        from dotanim.platform.action_io import active_action_slot
        from dotanim.ui import ops_batch_io, ops_export, ops_import

        self.addCleanup(session_state.clear_io_directory)
        folder_a, folder_b = (self.directory.resolve() / name for name in ('folder_a', 'folder_b'))
        folder_a.mkdir()
        folder_b.mkdir()
        source = folder_a / 'clip.anim'
        position = tuple([Keyframe(0, 0), Keyframe(1, value)] for value in (1, 0, 0))
        write_anim_file(AnimClipIR('Browser Clip', transform_tracks=[TransformTrack('Spine', position=position)]), source)
        self.assertEqual(bpy.ops.dotanim.import_clip(filepath=str(source)), {'FINISHED'})
        action = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        self.assertEqual(session_state.last_io_directory(), folder_a)

        def browser_defaults(operator, operator_type, *fields):
            opened = []
            invoke = operator_type.invoke

            def execute(owner, current):
                def fileselect_add(picker):
                    opened.append(tuple(getattr(picker, field) for field in fields))

                manager = SimpleNamespace(fileselect_add=fileselect_add)
                invoke_context = SimpleNamespace(active_object=current.active_object, window_manager=manager,
                                                 scene=current.scene, area=current.area)
                self.assertEqual(invoke(owner, invoke_context, None), {'RUNNING_MODAL'})
                return {'FINISHED'}

            with patch.object(operator_type, 'execute', execute):
                self.assertEqual(operator(), {'FINISHED'})
            defaults, = opened
            return defaults

        filename = f'{service.action_filename_stem(action.name)}.anim'
        self.assertEqual(browser_defaults(bpy.ops.dotanim.export_clip, ops_export.DOTANIM_OT_export_anim, 'filepath'),
                         (str(folder_a / filename),))
        self.assertEqual(browser_defaults(bpy.ops.dotanim.batch_export_clips, ops_batch_io.DOTANIM_OT_batch_export_clips,
                                          'directory'), (str(folder_a) + sep,))
        self.assertEqual(browser_defaults(bpy.ops.dotanim.import_clip, ops_import.DOTANIM_OT_import_anim,
                                          'directory', 'filepath'), (str(folder_a) + sep,) * 2)

        target = folder_b / 'out.anim'
        self.assertEqual(bpy.ops.dotanim.export_clip(filepath=str(target)), {'FINISHED'})
        self.assertTrue(target.is_file())
        self.assertEqual(session_state.last_io_directory(), folder_b)
        self.arm.animation_data.action = None
        self.key_location(self.spine)
        fresh = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, fresh)
        self.assertIsNone(get_source_path(fresh, active_action_slot(self.arm)))
        filename = f'{service.action_filename_stem(fresh.name)}.anim'
        self.assertEqual(browser_defaults(bpy.ops.dotanim.export_clip, ops_export.DOTANIM_OT_export_anim, 'filepath'),
                         (str(folder_b / filename),))

    def test_export_filename_and_per_file_options(self):
        from dotanim.ui.ops_export import DOTANIM_OT_export_anim

        self.key_location(self.spine)
        self.arm.animation_data.action.name = 'Walk:Run?'
        original_invoke = DOTANIM_OT_export_anim.invoke
        opened = []

        def execute(owner, _context):
            manager = SimpleNamespace(fileselect_add=lambda picker: opened.append(picker.filepath))
            invoke_context = SimpleNamespace(active_object=self.arm, window_manager=manager)
            self.assertEqual(original_invoke(owner, invoke_context, None), {'RUNNING_MODAL'})
            return {'FINISHED'}

        with patch.object(DOTANIM_OT_export_anim, 'execute', execute):
            self.assertEqual(bpy.ops.dotanim.export_clip(), {'FINISHED'})
        self.assertEqual(opened, ['Walk_Run_.anim'])
        target = self.directory / 'explicit.anim'
        self.assertEqual(bpy.ops.dotanim.export_clip(filepath=str(target), clip_type='LEGACY', loop_mode='ON'), {'FINISHED'})
        result = parse_anim_file(target)
        self.assertEqual(result.clip_type, ClipType.LEGACY)
        self.assertTrue(result.settings.loop_time)
        self.assertEqual(self.arm.dotanim_settings.export_clip_type, 'AUTO')

    def test_unmapped_humanoid_import_notices_clear_on_file_load(self):
        from dotanim.platform.i18n_catalog import CONTEXT
        from dotanim.state.rig_profile import set_stored_bone_map
        from dotanim.state.session_notice import clear_notice, get_notice
        from dotanim.ui.panels import _draw_notice

        self.addCleanup(clear_notice)
        set_stored_bone_map(self.arm, {'Spine': 'Spine'})
        path = self.directory / 'unmapped.anim'
        track = FloatTrack('', 'Spine Front-Back', 95, [Keyframe(0, 0), Keyframe(1, 1)])
        write_anim_file(AnimClipIR('Unmapped', ClipType.HUMANOID, float_tracks=[track]), path)
        with self.assertRaisesRegex(RuntimeError, 'Humanoid sync requires Hips mapped'):
            bpy.ops.dotanim.import_clip(filepath=str(path))
        notice = get_notice()
        message = 'Humanoid sync requires Hips mapped to an existing rig bone'
        self.assertEqual((notice.level, notice.text, notice.details), ('ERROR', 'Import failed\n{details}', message))
        view = context.preferences.view
        self.addCleanup(setattr, view, 'language', view.language)
        self.addCleanup(setattr, view, 'use_translate_interface', view.use_translate_interface)
        view.use_translate_interface = True
        for locale in ('ja_JP', 'zh_HANS', 'zh_HANT'):
            view.language = locale
            layout = RecordingLayout()
            _draw_notice(layout, context)
            translated = bpy.app.translations.pgettext_iface(message, CONTEXT)
            self.assertNotEqual(translated, message)
            self.assertIn(translated, ' '.join(layout.labels))
            self.assertIn('dotanim.auto_map_bones', layout.operators)
        load_post, = [handler for handler in bpy.app.handlers.load_post if handler.__module__ == dotanim.__name__]
        load_post('')
        self.assertIsNone(get_notice())

    def test_drag_drop_preferences_and_single_import_overrides(self):
        from dotanim.platform.action_io import action_frame_range
        from dotanim.platform.namespace import EXTENSION_MODULE

        addons = context.preferences.addons
        addon = addons.new()
        self.addCleanup(addons.remove, addon)
        addon.module = EXTENSION_MODULE
        prefs = addon.preferences
        prefs.default_use_clip_fps = prefs.default_set_frame_range = True
        prefs.default_yaml_version = 'V8'
        prefs.default_include_armature_prefix = False
        self.addCleanup(setattr, self.scene, 'frame_start', self.scene.frame_start)
        self.addCleanup(setattr, self.scene, 'frame_end', self.scene.frame_end)
        path = self.directory / 'dropped.anim'
        position = tuple([Keyframe(0, 0), Keyframe(1, value)] for value in (1, 0, 0))
        write_anim_file(AnimClipIR('Dropped', sample_rate=60, settings=ClipSettings(stop_time=1),
                                   transform_tracks=[TransformTrack('Hips/Spine', position=position)]), path)
        self.assertEqual(bpy.ops.dotanim.import_drop_dispatch(filepath=str(path)), {'FINISHED'})
        self.assertEqual((self.scene.frame_start, self.scene.frame_end), (1, 61))
        self.assertEqual(self.arm.dotanim_settings.export_yaml_version, 'V8')
        self.assertFalse(self.arm.dotanim_settings.export_include_armature_prefix)
        self.assertEqual(bpy.ops.dotanim.import_clip(filepath=str(path), set_frame_range=False,
                                                    use_clip_fps=False, keep_action=True), {'FINISHED'})
        self.assertEqual(action_frame_range(self.arm.animation_data.action), (1., 25.))
        self.assertEqual((self.scene.frame_start, self.scene.frame_end), (1, 61))
        self.assertTrue(self.arm.animation_data.action.use_fake_user)

    def test_clip_panel_and_interaction_operators(self):
        from dotanim.pipeline.clip_inspector import inspect_rig_clip
        from dotanim.ui.panels import DOTANIM_PT_clip_inspector, DOTANIM_UL_rig_clips

        face, _ = self.make_face()
        position = tuple([Keyframe(0, 0), Keyframe(1, value)] for value in (1, 0, 0))
        self.import_clip(AnimClipIR('Inspector UI', sample_rate=24,
                                   transform_tracks=[TransformTrack('Hips/Spine', position=position)],
                                   float_tracks=[FloatTrack(face.name, f'blendShape.{name}', 137,
                                                            [Keyframe(0, 25), Keyframe(1, 75)])
                                                 for name in ('Smile', 'Missing Key')],
                                   events=[AnimEvent(time=.5, function_name='Step')]))
        first = self.arm.animation_data.action
        self.import_clip(AnimClipIR('Second UI', transform_tracks=[TransformTrack('Hips/Spine', position=position)]))
        self.addCleanup(setattr, self.scene, 'frame_start', self.scene.frame_start)
        self.addCleanup(setattr, self.scene, 'frame_end', self.scene.frame_end)
        self.assertEqual(bpy.ops.dotanim.switch_clip(action_name=first.name, sync_scene_range=True), {'FINISHED'})
        self.assertEqual(self.arm.animation_data.action, first)
        self.assertEqual((self.scene.frame_start, self.scene.frame_end), (1, 25))
        settings = self.arm.dotanim_settings
        settings.show_armature_detail = settings.show_events_detail = True
        settings.clip_list_filter = 'IMPORTED'
        layout = RecordingLayout()
        DOTANIM_PT_clip_inspector.draw(SimpleNamespace(layout=layout), context)
        self.assertEqual(layout.lists, [DOTANIM_UL_rig_clips.__name__])
        self.assertTrue({'Unmatched BlendShapes', '25% → 75%'}.issubset(layout.labels))
        self.assertTrue({'dotanim.focus_shapekey', 'dotanim.focus_animated_bone', 'dotanim.copy_text',
                         'dotanim.jump_to_event_frame', 'dotanim.batch_export_clips',
                         'dotanim.refresh_clip_summary'}.issubset(layout.operators))
        uilist = SimpleNamespace(bitflag_filter_item=1 << 30, filter_name=first.name,
                                 bl_rna=DOTANIM_UL_rig_clips.bl_rna)
        DOTANIM_UL_rig_clips.draw_filter(uilist, context, layout)
        flags, _ = DOTANIM_UL_rig_clips.filter_items(uilist, context, bpy.data, 'actions')
        self.assertEqual([action for action, flag in zip(bpy.data.actions, flags, strict=True) if flag], [first])
        DOTANIM_UL_rig_clips.draw_item(uilist, context, layout, bpy.data, first, 0, settings, 'clip_list_index', 0, 0)
        self.assertTrue({'dotanim.switch_clip', 'dotanim.toggle_clip_fake_user'}.issubset(layout.operators))
        fake = first.use_fake_user
        self.assertEqual(bpy.ops.dotanim.toggle_clip_fake_user(action_name=first.name), {'FINISHED'})
        self.assertNotEqual(first.use_fake_user, fake)
        self.assertEqual(bpy.ops.dotanim.toggle_shapekey_mute(mesh_name=face.name, key_name='Smile', mute=True),
                         {'FINISHED'})
        self.assertTrue(inspect_rig_clip(self.arm, first).blendshapes[0].muted)
        self.assertEqual(bpy.ops.dotanim.toggle_shapekey_mute(mesh_name=face.name, mute=False), {'FINISHED'})
        self.assertFalse(inspect_rig_clip(self.arm, first).blendshapes[0].muted)
        self.assertEqual(bpy.ops.dotanim.focus_animated_bone(bone_name='Spine'), {'FINISHED'})
        self.assertEqual(self.arm.mode, 'POSE')
        self.assertEqual(self.arm.data.bones.active.name, 'Spine')
        self.assertEqual(bpy.ops.dotanim.focus_shapekey(mesh_name=face.name, key_name='Smile'), {'FINISHED'})
        self.assertEqual(context.active_object, face)
        self.assertEqual(self.arm.mode, 'OBJECT')
        self.assertEqual(face.active_shape_key.name, 'Smile')
        self.assertEqual(bpy.ops.dotanim.jump_to_event_frame(frame=13.1), {'FINISHED'})
        self.assertEqual(self.scene.frame_current, 13)
        self.assertEqual(bpy.ops.dotanim.sync_scene_range(), {'FINISHED'})
        self.assertEqual(bpy.ops.dotanim.delete_clip(action_name=first.name), {'FINISHED'})
        self.assertIsNone(self.arm.animation_data.action)
        self.assertIsNone(bpy.data.actions.get('Inspector UI'))

    def test_scene_range_sync_uses_selected_object_slot(self):
        from dotanim.pipeline.clip_switcher import switch_rig_action
        from dotanim.platform.action_io import assign_action_slot, ensure_slot_channelbag, supports_slotted_actions

        if not supports_slotted_actions():
            self.skipTest('Requires native Action slots')
        action = bpy.data.actions.new('Scene range slots')
        self.addCleanup(bpy.data.actions.remove, action)
        self.addCleanup(setattr, self.scene, 'frame_end', self.scene.frame_end)
        self.addCleanup(setattr, self.scene, 'frame_start', self.scene.frame_start)
        _, first = ensure_slot_channelbag(action, 'OBJECT', 'Other rig')
        slot, second = ensure_slot_channelbag(action, 'OBJECT', self.arm.name)
        for bag, frames in ((first, (1, 5)), (second, (100, 120))):
            curve = bag.fcurves.new('location', index=0)
            for frame in frames:
                curve.keyframe_points.insert(frame, 0)
        assign_action_slot(self.arm, action, slot)
        self.assertEqual(bpy.ops.dotanim.sync_scene_range(), {'FINISHED'})
        self.assertEqual((self.scene.frame_start, self.scene.frame_end), (100, 120))
        self.arm.animation_data.action = None
        self.scene.frame_start, self.scene.frame_end = 1, 5
        self.assertEqual(switch_rig_action(self.arm, action, scene=self.scene, sync_scene_range=True), (100, 120))
        self.assertEqual((self.scene.frame_start, self.scene.frame_end), (100, 120))

    def test_reexport_and_filtered_batch_operators(self):
        from dotanim.pipeline.clip_metadata import get_source_path, get_sync_stamp
        from dotanim.ui.panels import DOTANIM_UL_rig_clips
        from dotanim.platform.action_io import create_slotted_action
        from dotanim.ui import ops_batch_io

        position = tuple([Keyframe(0, 0), Keyframe(1, value)] for value in (1, 0, 0))
        self.import_clip(AnimClipIR('Batch Operator Clip', transform_tracks=[TransformTrack('', position=position)]))
        action = self.arm.animation_data.action
        path = get_source_path(action)
        self.arm.dotanim_settings.export_loop_mode = 'ON'
        target = self.directory.resolve() / 'batch'
        target.mkdir()
        session_state.remember_io_directory(target)
        self.assertTrue(bpy.ops.dotanim.quick_reexport.poll())
        self.assertEqual(bpy.ops.dotanim.quick_reexport(), {'FINISHED'})
        self.assertEqual(session_state.last_io_directory(), path.parent)
        self.assertTrue(parse_anim_file(path).settings.loop_time)
        before = path.read_bytes()
        stamp = get_sync_stamp(action)
        second_path = self.directory / 'Second.anim'
        write_anim_file(AnimClipIR('Different imported clip', events=[AnimEvent(function_name='Other')]), second_path)
        second = import_anim_file(second_path, self.arm, scene_fps=24, options=ImportOptions()).action
        self.addCleanup(bpy.data.actions.remove, second)
        unrelated = create_slotted_action('Batch Unimported')
        self.addCleanup(bpy.data.actions.remove, unrelated)
        self.assertEqual(bpy.ops.dotanim.refresh_clip_summary(), {'FINISHED'})
        self.arm.dotanim_settings.clip_list_filter = 'IMPORTED'
        with patch.object(ops_batch_io, 'bpy', wraps=bpy, data=SimpleNamespace(actions=[action, second, unrelated])):
            ui = SimpleNamespace(filter_name='bAtCh OpErAtOr', bitflag_filter_item=1)
            flags, _ = DOTANIM_UL_rig_clips.filter_items(ui, context, bpy.data, 'actions')
            self.assertEqual(flags[bpy.data.actions.find(action.name)], 1)
            self.assertEqual(flags[bpy.data.actions.find(second.name)], 0)
            self.assertEqual(bpy.ops.dotanim.batch_export_clips(directory=str(target)), {'FINISHED'})
        self.assertEqual(session_state.last_io_directory(), target)
        self.assertEqual([file.name for file in target.iterdir()], ['Batch Operator Clip.anim'])
        self.assertTrue(parse_anim_file(target / 'Batch Operator Clip.anim').settings.loop_time)
        self.assertEqual(get_source_path(action), path)
        self.assertEqual(get_sync_stamp(action), stamp)
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(get_source_path(second), second_path)

    def test_inactive_action_rename_updates_clip_list_and_export_all(self):
        from dotanim.pipeline.clip_metadata import get_source_path
        from dotanim.ui.panels import DOTANIM_UL_rig_clips

        self.import_clip(AnimClipIR('ZZ Active', events=[AnimEvent(function_name='Active')]))
        active = self.arm.animation_data.action
        active_path = get_source_path(active)
        source = self.directory / 'inactive.anim'
        write_anim_file(AnimClipIR('AA Inactive', events=[AnimEvent(function_name='Inactive')]), source)
        inactive = import_anim_file(source, self.arm, scene_fps=24, options=ImportOptions()).action
        self.addCleanup(bpy.data.actions.remove, inactive)
        self.assertEqual(bpy.ops.dotanim.switch_clip(action_name=active.name), {'FINISHED'})
        self.arm.dotanim_settings.clip_list_filter = 'IMPORTED'
        ui = SimpleNamespace(filter_name='renamed inactive', bitflag_filter_item=1)
        flags, _ = DOTANIM_UL_rig_clips.filter_items(ui, context, bpy.data, 'actions')
        self.assertFalse(any(flags))
        self.assertLess(bpy.data.actions.find(inactive.name), bpy.data.actions.find(active.name))
        inactive.name = 'ZZZ Renamed Inactive'
        self.assertGreater(bpy.data.actions.find(inactive.name), bpy.data.actions.find(active.name))
        flags, _ = DOTANIM_UL_rig_clips.filter_items(ui, context, bpy.data, 'actions')
        shown = [action for action, flag in zip(bpy.data.actions, flags, strict=True) if flag]
        self.assertEqual(shown, [inactive])
        target = self.directory / 'batch-renamed'
        target.mkdir()
        self.assertEqual(bpy.ops.dotanim.batch_export_clips(directory=str(target)), {'FINISHED'})
        self.assertEqual([path.name for path in target.iterdir()], [f'{inactive.name}.anim'])
        self.assertEqual(get_source_path(active), active_path)

    def test_batch_export_captures_invoking_view_query_and_skips_removed_action(self):
        from dotanim.pipeline.clip_inspector import cached_rig_action_mask, clip_list_query
        from dotanim.ui.ops_batch_io import DOTANIM_OT_batch_export_clips
        from dotanim.ui.panels import DOTANIM_UL_rig_clips

        imported = []
        for name in ('Walk', 'Idle', 'Walk Removed'):
            self.import_clip(AnimClipIR(name, events=[AnimEvent(function_name=name)]))
            imported.append(self.arm.animation_data.action)
        walk, idle, removed = imported

        def remove_captured_action():
            if (action := bpy.data.actions.get('Walk Removed')) is not None:
                bpy.data.actions.remove(action)

        self.addCleanup(bpy.data.actions.remove, walk)
        self.addCleanup(bpy.data.actions.remove, idle)
        self.addCleanup(remove_captured_action)
        self.arm.dotanim_settings.clip_list_filter = 'IMPORTED'
        area_a = next(area for area in context.screen.areas if area.type == 'VIEW_3D')
        area_b = next(area for area in context.screen.areas if area.type == 'PROPERTIES')
        self.addCleanup(setattr, area_b, 'type', area_b.type)
        area_b.type = 'VIEW_3D'
        target = self.directory / 'batch-captured'
        target.mkdir()
        execute = DOTANIM_OT_batch_export_clips.execute
        cached_rig_action_mask(self.arm, imported, query='Default', scene=self.scene)

        def filter_actions(query):
            ui = SimpleNamespace(filter_name=query, bitflag_filter_item=1)
            flags, _ = DOTANIM_UL_rig_clips.filter_items(ui, context, bpy.data, 'actions')
            return {action for action, flag in zip(bpy.data.actions, flags, strict=True) if flag}

        def run_picker(owner, current):
            picker = SimpleNamespace(active_object=self.arm, scene=current.scene, area=current.area,
                                     window_manager=SimpleNamespace(fileselect_add=Mock()))
            self.assertEqual(filter_actions('Walk'), {walk, removed})
            self.assertEqual(owner.invoke(picker, None), {'RUNNING_MODAL'})
            picker.window_manager.fileselect_add.assert_called_once_with(owner)
            self.assertCountEqual(owner._captured_action_uids, (walk.session_uid, removed.session_uid))
            with context.temp_override(area=area_b):
                self.assertEqual(filter_actions('Idle'), {idle})
                self.assertEqual(clip_list_query(self.arm, self.scene, area=area_a), 'walk')
                self.assertEqual(clip_list_query(self.arm, self.scene, area=area_b), 'idle')
                remove_captured_action()
                owner.directory = str(target)
                self.assertEqual(execute(owner, context), {'FINISHED'})
                self.assertIsNone(owner._captured_action_uids)
                self.assertEqual(clip_list_query(self.arm, self.scene, area=area_a), 'walk')
                self.assertEqual(clip_list_query(self.arm, self.scene, area=area_b), 'idle')
                self.assertEqual(clip_list_query(self.arm, self.scene), 'default')
            return {'FINISHED'}

        with context.temp_override(area=area_a), patch.object(DOTANIM_OT_batch_export_clips, 'execute', run_picker):
            self.assertEqual(bpy.ops.dotanim.batch_export_clips(), {'FINISHED'})
        self.assertEqual([path.name for path in target.iterdir()], ['Walk.anim'])

    def test_quick_reexport_preserves_v7_object_hide_flags(self):
        from dotanim.pipeline.clip_metadata import get_source_path, store_clip_metadata
        from dotanim.platform.action_io import active_action_slot, ensure_slot_channelbag, supports_slotted_actions
        from dotanim.platform.clip_properties import clip_metadata_digest, clip_metadata_record

        source = self.directory / 'Flags.anim'
        clip = AnimClipIR('Flags', events=[AnimEvent(function_name='Marker')], object_hide_flags=3)
        write_anim_file(clip, source, yaml_version=7)
        self.assertEqual(bpy.ops.dotanim.import_clip(filepath=str(source)), {'FINISHED'})
        action, slot = self.arm.animation_data.action, active_action_slot(self.arm)
        self.assertEqual(get_source_path(action, slot), source.resolve())
        self.assertEqual(clip_metadata_record(action, slot)['object_hide_flags'], 3)
        self.assertEqual(bpy.ops.dotanim.quick_reexport(), {'FINISHED'})
        self.assertIn(b'  m_ObjectHideFlags: 3\n', source.read_bytes())
        parsed = parse_anim_file(source)
        self.assertEqual((parsed.yaml_version, parsed.object_hide_flags), (7, 3))
        if supports_slotted_actions():
            second, _ = ensure_slot_channelbag(action, 'OBJECT', 'Other rig')
            clip.object_hide_flags = 9
            store_clip_metadata(action, clip, slot=second)
            self.assertEqual(clip_metadata_record(action, second)['object_hide_flags'], 9)
            self.assertEqual(clip_metadata_record(action, slot)['object_hide_flags'], 3)
        before = clip_metadata_digest(action, slot)
        clip.object_hide_flags = 0
        store_clip_metadata(action, clip, slot=slot)
        self.assertNotIn('object_hide_flags', clip_metadata_record(action, slot))
        self.assertNotEqual(clip_metadata_digest(action, slot), before)
        clip.object_hide_flags = 0xFFFFFFFF
        store_clip_metadata(action, clip, slot=slot)
        self.assertEqual(bpy.ops.dotanim.quick_reexport(), {'FINISHED'})
        self.assertIn(b'  m_ObjectHideFlags: 4294967295\n', source.read_bytes())
        self.assertEqual(parse_anim_file(source).object_hide_flags, 0xFFFFFFFF)

    def test_quick_reexport_dialog_wraps_full_path_at_enlarged_scale(self):
        from dotanim.ui.ops_export import DOTANIM_OT_quick_reexport

        target = self.directory / ('W' * 36 + '  Unity ??') / 'Walk cycle.anim'
        layout = RecordingLayout()
        op = SimpleNamespace(layout=layout, _warning='Review destination', _confirmed_binding=(None, target))
        DOTANIM_OT_quick_reexport.draw(op, SimpleNamespace(preferences=SimpleNamespace(system=SimpleNamespace(
            ui_scale=1.5,
        ))))
        lines = layout.labels[1:]
        self.assertGreater(len(lines), 1)
        self.assertLessEqual(max(map(len, lines)), 34)
        self.assertEqual(''.join(lines), str(target))

    def test_restore_dialog_handles_datetime_conversion_errors(self):
        from dotanim.ui import ops_export

        target = self.directory / 'Extremes.anim'
        for created_ns, error in ((0, OSError), (10**100, OverflowError), (-1, ValueError)):
            with self.subTest(created_ns=created_ns):
                entry = SimpleNamespace(created_ns=created_ns, source_path=target, backup_id='fallback-id')
                layout = RecordingLayout()
                op = SimpleNamespace(layout=layout, _selected=entry, _reviewed_binding=(None, target))
                with patch.object(ops_export, 'datetime') as date:
                    date.fromtimestamp.side_effect = error
                    ops_export.DOTANIM_OT_restore_previous_export.draw(op, context)
                self.assertIn('fallback-id', layout.labels[0])

    def test_mirror_clear_and_preview_mapping_operators(self):
        from dotanim.core.humanoid import REQUIRED_HUMAN_BONES
        from dotanim.state.rig_profile import set_stored_bone_map

        bpy.ops.object.mode_set(mode='EDIT')
        for side in ('L', 'R'):
            bone = self.arm.data.edit_bones.new(f'Arm.{side}')
            bone.head, bone.tail = (0, 0, 1), (0, 1, 1)
            bone.parent = self.arm.data.edit_bones['Spine']
        bpy.ops.object.mode_set(mode='OBJECT')
        set_stored_bone_map(self.arm, {'Hips': 'Hips', 'Spine': 'Spine', 'LeftUpperArm': 'Arm.L',
                                     'RightFoot': 'Missing Foot'})
        rows = self.arm.dotanim_settings.bone_mappings
        self.assertEqual(bpy.ops.dotanim.mirror_mapping(direction='L_TO_R'), {'FINISHED'})
        self.assertEqual(rows['RightUpperArm'].rig_bone, 'Arm.R')
        self.assertEqual(bpy.ops.dotanim.clear_invalid_mappings(), {'FINISHED'})
        self.assertFalse(rows['RightFoot'].rig_bone)
        self.assertEqual(bpy.ops.dotanim.focus_mapped_bone(human_bone='RightUpperArm'), {'FINISHED'})
        self.assertEqual(self.arm.data.bones.active.name, 'Arm.R')
        self.assertEqual(bpy.ops.dotanim.clear_slot(human_bone='RightUpperArm'), {'FINISHED'})
        self.assertFalse(rows['RightUpperArm'].rig_bone)
        settings = self.arm.dotanim_settings
        settings.bone_region_filter = 'REQUIRED'
        self.assertEqual(bpy.ops.dotanim.pick_active_bone_for_slot(human_bone='RightUpperArm'), {'FINISHED'})
        selected = rows[settings.bone_mapping_index]
        self.assertIn(selected.human_bone, REQUIRED_HUMAN_BONES)
        self.assertFalse(selected.rig_bone)
        self.spine.location.x = 2
        self.assertEqual(bpy.ops.dotanim.freeze_tpose_snapshot(), {'FINISHED'})
        self.spine.location.x = 0
        self.assertEqual(bpy.ops.dotanim.preview_tpose_snapshot(), {'FINISHED'})
        self.assertAlmostEqual(self.spine.location.x, 2.)
        bpy.ops.object.mode_set(mode='OBJECT')

    def test_generic_legacy_and_shape_key_round_trip(self):
        face, smile = self.make_face()
        mesh = face.data
        pos = ([Keyframe(0, 1), Keyframe(0.5, 2)], [Keyframe(0, 1), Keyframe(0.5, 1)],
               [Keyframe(0, 0), Keyframe(0.5, -1)])
        for kind in (ClipType.GENERIC, ClipType.LEGACY):
            with self.subTest(kind=kind):
                clip = AnimClipIR('Smile', kind, 24, [TransformTrack('Hips/Spine', position=pos)],
                                  [FloatTrack('Face', 'blendShape.Smile', 137, [Keyframe(0, 0), Keyframe(0.5, 75)])])
                self.import_clip(clip)
                action = self.arm.animation_data.action
                shape_ad = mesh.shape_keys.animation_data
                if bpy.app.version < (4, 4, 0):
                    self.assertNotEqual(action, shape_ad.action)
                    self.assertEqual(shape_ad.action.id_root, 'KEY')
                else:
                    self.assertEqual(action, shape_ad.action)
                    self.assertEqual(shape_ad.action_slot.target_id_type, 'KEY')
                    self.assertEqual(self.arm.animation_data.action_slot.target_id_type, 'OBJECT')
                self.scene.frame_set(13)
                self.assertAlmostEqual(smile.value, 0.75)
                result = self.export('AUTO')
                self.assertEqual(result.clip_type, kind)
                track, = result.transform_tracks
                self.assertEqual(track.path, 'Hips/Spine')
                self.assert_fields(track, 'position')
                for actual, expected in zip(track.position, pos, strict=True):
                    for index in (0, -1):
                        self.assertAlmostEqual(actual[index].time, expected[index].time)
                        self.assertAlmostEqual(actual[index].value, expected[index].value, places=5)
                shape, = result.float_tracks
                self.assertEqual((shape.path, shape.attribute, shape.class_id), ('Face', 'blendShape.Smile', 137))
                self.assertAlmostEqual(shape.keyframes[-1].value, 75.)

    def test_legacy_companion_shape_key_upgrade(self):
        from dotanim.platform.clip_properties import BLENDSHAPE_PATHS
        from dotanim.pipeline.curve_import import write_shape
        from dotanim.platform.action_io import (
            LEGACY_SLOT_NAME, _LEGACY_KEY_ACTIONS, action_frame_range, assign_action_slot, ensure_slot_channelbag,
            supports_slotted_actions,
        )

        face, smile = self.make_face()
        keys = face.data.shape_keys
        path = smile.path_from_id('value')
        unity_path = 'Character/Geometry/Face'
        shape = FloatTrack(unity_path, 'blendShape.Smile', 137, [Keyframe(0, 0), Keyframe(0.5, 75)])
        self.key_location(self.arm.pose.bones['Hips'])
        action = self.arm.animation_data.action
        if supports_slotted_actions():
            companion = bpy.data.actions.new('Upgraded ShapeKeys')
            self.addCleanup(bpy.data.actions.remove, companion, do_unlink=True)
            slot, bag = ensure_slot_channelbag(companion, 'KEY', 'Legacy Slot')
            action[_LEGACY_KEY_ACTIONS] = {keys.name: companion}
            companion[LEGACY_SLOT_NAME] = keys.name
        else:
            slot, bag = ensure_slot_channelbag(action, 'KEY', keys.name)
            companion = slot.target
            self.addCleanup(bpy.data.actions.remove, companion, do_unlink=True)
        write_shape(bag, path, shape, 24, 1)
        self.assertEqual(action_frame_range(action), (1., 13.))
        companion[BLENDSHAPE_PATHS] = json.dumps({'': {path: unity_path}})
        for active in (True, False):
            if active:
                assign_action_slot(keys, companion, slot)
            else:
                keys.animation_data.action = None
            for mode in ('AUTO', 'FCURVE', 'DEPSGRAPH'):
                with self.subTest(active=active, mode=mode):
                    result = self.export(mode)
                    self.assertTrue(any(track.path == 'Hips' and track.position for track in result.transform_tracks))
                    exported, = result.float_tracks
                    self.assertEqual((exported.path, exported.attribute), (unity_path, shape.attribute))
                    self.assertAlmostEqual(exported.keyframes[-1].value, 75.)
        independent = bpy.data.actions.new('Independent ShapeKeys')
        self.addCleanup(bpy.data.actions.remove, independent, do_unlink=True)
        independent_slot, independent_bag = ensure_slot_channelbag(independent, 'KEY', keys.name)
        write_shape(independent_bag, path, FloatTrack(face.name, shape.attribute, 137, [
            Keyframe(0, 0), Keyframe(0.5, 25),
        ]), 24, 1)
        assign_action_slot(keys, independent, independent_slot)
        for mode in ('AUTO', 'DEPSGRAPH'):
            with self.subTest(independent=True, mode=mode):
                exported, = self.export(mode).float_tracks
                self.assertEqual(exported.path, face.name)
                self.assertAlmostEqual(exported.keyframes[-1].value, 25.)

    def test_inspector_summarizes_channels_metadata_and_muting_without_diagnostic_paths(self):
        from dotanim.pipeline import clip_inspector
        from dotanim.pipeline.clip_inspector import inspect_rig_clip, visible_rig_action_mask
        from dotanim.pipeline.clip_metadata import SOURCE_PATH_KEY
        from dotanim.platform.action_io import (
            active_action_slot, iter_slot_fcurves, set_shapekey_curves_mute, supports_slotted_actions,
        )
        from dotanim.ui.support import diagnostic_markdown

        face, _ = self.make_face()
        position = tuple([Keyframe(0, 0), Keyframe(1, value)] for value in (1, 0, 0))
        clip = AnimClipIR('Inspector', sample_rate=24, settings=ClipSettings(loop_time=True),
                          transform_tracks=[TransformTrack(path, position=position)
                                            for path in ('', 'Hips/Spine', 'Missing Bone')],
                          float_tracks=[FloatTrack(face.name, f'blendShape.{name}', 137,
                                                  [Keyframe(0, 25), Keyframe(1, 75)])
                                        for name in ('Smile', 'Missing Key')],
                          events=[AnimEvent(time=.5, function_name='Step', data='stone')])
        source = self.directory / 'private-source.anim'
        write_anim_file(clip, source)
        result = import_anim_file(source, self.arm, scene_fps=60,
                                  options=ImportOptions(use_clip_fps=True, frame_start=5))
        self.assertEqual((result.bone_count, result.blendshape_count, result.event_count), (1, 1, 1))
        action, keys = result.action, face.data.shape_keys
        self.assertTrue(visible_rig_action_mask(self.arm, [action], filter_mode='IMPORTED')[0])
        if not supports_slotted_actions():
            companion = keys.animation_data.action
            self.assertIn('_dotanim_companion_only', companion)
            self.assertFalse(visible_rig_action_mask(self.arm, [companion])[0])
            del companion['_dotanim_companion_only']
            self.assertFalse(visible_rig_action_mask(self.arm, [companion])[0])
        summary = inspect_rig_clip(self.arm, action)
        with patch.object(clip_inspector, 'collect_action_channel_summary') as collect:
            self.assertIs(inspect_rig_clip(self.arm, action), summary)
            collect.assert_not_called()
        self.assertEqual((summary.clip_type, summary.fps, summary.loop_time), ('Generic', 24., True))
        self.assertEqual((summary.frame_range, summary.source_path), ((5., 29.), str(source.resolve())))
        self.assertTrue(summary.rig.has_root_transform)
        bone, = summary.rig.bones
        bone_keys = sum(len(curve.keyframe_points) for curve in iter_slot_fcurves(action, active_action_slot(self.arm))
                        if curve.data_path == self.spine.path_from_id('location'))
        self.assertEqual((bone.name, bone.channels), ('Spine', ('Loc',)))
        self.assertGreater(bone_keys, 0)
        self.assertEqual(summary.rig.keyframe_count, bone_keys)
        self.assertEqual(summary.rig.unmatched_transforms, ('Missing Bone',))
        self.assertEqual(summary.unmatched_blendshapes, ('Missing Key',))
        event, = summary.events
        self.assertEqual((event.time, event.frame, event.function_name, event.summary), (.5, 17., 'Step', 'stone'))
        shape, = summary.blendshapes
        self.assertEqual((shape.mesh_name, shape.key_name, shape.keyframe_count), (face.name, 'Smile', 2))
        self.assertEqual((shape.min_value, shape.max_value, shape.muted), (.25, .75, False))
        self.assertEqual(set_shapekey_curves_mute(action, keys, key_name='Missing Key', mute=True), 0)
        self.assertEqual(set_shapekey_curves_mute(action, keys, key_name='Smile', mute=True), 1)
        session_state.bump_cache_revision()
        self.assertTrue(inspect_rig_clip(self.arm, action).blendshapes[0].muted)
        self.assertEqual(set_shapekey_curves_mute(action, keys, mute=False), 1)
        session_state.bump_cache_revision()
        self.assertFalse(inspect_rig_clip(self.arm, action).blendshapes[0].muted)
        diagnostic = diagnostic_markdown(context)
        for private_value in (SOURCE_PATH_KEY, source.name, str(source.resolve())):
            self.assertNotIn(private_value, diagnostic)

        from dotanim.platform.clip_properties import set_clip_property

        set_clip_property(action, None, 'unity_anim_clip_events',
                          '[null, {"time": "invalid"}, {"time": 1, "function_name": "Valid"}]')
        set_clip_property(action, None, 'unity_anim_clip_passthrough_floats', '[bad json')
        set_clip_property(action, None, 'unity_anim_clip_passthrough_transforms', 123)
        set_clip_property(action, None, 'unity_anim_clip_fps', None)
        session_state.bump_cache_revision()
        summary = inspect_rig_clip(self.arm, action, scene_fps=30.)
        self.assertEqual((summary.unmatched_blendshapes, summary.rig.unmatched_transforms), ((), ()))
        self.assertEqual([event.frame for event in summary.events], [35.])
        self.assertEqual([event.frame for event in inspect_rig_clip(self.arm, action, scene_fps=48.).events], [53.])

    def test_active_and_nla_bindings_isolate_compatible_rigs(self):
        from dotanim.platform.action_io import (
            active_action_slot, find_action_slot, index_slot_bindings, supports_slotted_actions,
        )

        other = self.object('Compatible Rig', self.arm.data)
        self.key_location(self.spine)
        anim = self.arm.animation_data
        action, slot = anim.action, active_action_slot(self.arm)
        action.use_fake_user = True
        self.addCleanup(bpy.data.actions.remove, action)
        other.path_resolve(self.spine.path_from_id('location'))

        def check(available):
            for bindings in (None, index_slot_bindings()):
                self.assertIsNotNone(find_action_slot(action, self.arm, 'OBJECT', bindings=bindings))
                self.assertEqual(find_action_slot(action, other, 'OBJECT', bindings=bindings) is not None, available)

        check(False)
        track = anim.nla_tracks.new()
        strip = track.strips.new('Stashed clip', 1, action)
        if supports_slotted_actions():
            strip.action_slot = slot
        anim.action = None
        check(False)
        anim.nla_tracks.remove(track)
        check(True)

    def test_switch_resets_unkeyed_components_and_inactive_rotations(self):
        from dotanim.pipeline.clip_switcher import switch_rig_action
        from dotanim.platform.action_io import (
            action_slot_animated_bone_components,
            channelbag_fcurves, ensure_slot_channelbag,
        )

        self.key_location(self.spine)
        target = bpy.data.actions.new('Partial pose')
        self.addCleanup(bpy.data.actions.remove, target)
        slot, bag = ensure_slot_channelbag(target, 'OBJECT', self.arm.name)
        curves = channelbag_fcurves(bag)
        location = self.spine.path_from_id('location')
        curves.new(location, index=0).keyframe_points.insert(1, 1.)
        muted = curves.new(location, index=1)
        muted.keyframe_points.insert(1, 2.)
        muted.mute = True
        curves.new(location, index=2)  # An empty curve drives no component.
        curves.new(self.spine.path_from_id('rotation_euler'), index=1).keyframe_points.insert(1, .5)
        self.assertEqual(action_slot_animated_bone_components(target, slot),
                         {'Spine': {'location': {0}, 'rotation_euler': {1}}})

        self.spine.rotation_mode = 'XYZ'
        self.spine.location = (1., 2., 3.)
        self.spine.rotation_quaternion = (.5, .5, .5, .5)
        self.spine.rotation_axis_angle = (1., 0., 0., 1.)
        self.spine.rotation_euler = (.25, .5, .75)
        switch_rig_action(self.arm, target)
        self.assertEqual(tuple(self.spine.location), (1., 0., 0.))
        self.assertEqual(tuple(self.spine.rotation_euler), (0., .5, 0.))
        self.assertEqual(tuple(self.spine.rotation_quaternion), (1., 0., 0., 0.))
        self.assertEqual(tuple(self.spine.rotation_axis_angle), (0., 0., 1., 0.))

    def test_lightweight_signature_skips_shapekey_value_reads(self):
        from dotanim.platform import action_io

        face, smile = self.make_face()
        smile.keyframe_insert(data_path='value', frame=1)
        keys = face.data.shape_keys
        action = keys.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        curve, = action_io.iter_slot_fcurves(action, action_io.active_action_slot(keys))
        full = action_io.action_channel_signature(action)
        with patch.object(action_io, '_shape_curve_range', side_effect=AssertionError('Unexpected range scan')):
            light = action_io.action_channel_signature(action, include_key_values=False)
            curve.keyframe_points[0].co.y = .75
            curve.update()
            self.assertEqual(action_io.action_channel_signature(action, include_key_values=False), light)
        self.assertNotEqual(action_io.action_channel_signature(action), full)

    def test_action_metadata_round_trips_document_file_id(self):
        from dotanim.pipeline.clip_metadata import restore_clip_metadata, store_clip_metadata

        action = bpy.data.actions.new('Clip metadata')
        self.addCleanup(bpy.data.actions.remove, action)
        clip = AnimClipIR('Unity clip', events=[AnimEvent()], document_file_id='7412345')
        store_clip_metadata(action, clip)
        restored = AnimClipIR('Export')
        restore_clip_metadata(action, restored)
        self.assertEqual(restored.document_file_id, '7412345')
        clip.document_file_id = 'bad anchor'
        store_clip_metadata(action, clip)
        self.assertNotIn('document_file_id', action['unity_anim_clip_metadata'])
        for stored in ({}, {'document_file_id': 123}, {'document_file_id': 'bad anchor'}):
            with self.subTest(stored=stored):
                action['unity_anim_clip_metadata'] = stored
                restored = AnimClipIR('Export')
                restore_clip_metadata(action, restored)
                self.assertEqual(restored.document_file_id, '7400000')

    def test_switch_protects_independent_face_action_and_resets_unkeyed_pose(self):
        from dotanim.pipeline import clip_switcher
        from dotanim.platform.action_io import channelbag_fcurves, ensure_slot_channelbag

        face, smile = self.make_face()
        keys = face.data.shape_keys
        smile.value = .75
        smile.keyframe_insert(data_path='value', frame=1)
        independent = keys.animation_data.action
        self.addCleanup(bpy.data.actions.remove, independent)
        independent.use_fake_user = False
        self.assertEqual(independent.users, 1)

        self.arm.location.y = 7.
        self.key_location(self.spine, 4., 4.)
        previous = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, previous)
        target = bpy.data.actions.new('Unkeyed Spine')
        self.addCleanup(bpy.data.actions.remove, target)
        _, bag = ensure_slot_channelbag(target, 'OBJECT', self.arm.name)
        curve = channelbag_fcurves(bag).new(self.arm.pose.bones['Hips'].path_from_id('location'), index=0)
        curve.keyframe_points.insert(5., 1.)
        self.spine.rotation_mode = 'XYZ'
        self.spine.rotation_euler = (.1, .2, .3)
        self.spine.scale = (1.2, 1.4, 1.6)
        pose_values = (tuple(self.spine.location), tuple(self.spine.rotation_euler), tuple(self.spine.scale))

        with patch.object(clip_switcher, '_set_scene_range', side_effect=RuntimeError('Injected range failure')):
            with self.assertRaisesRegex(RuntimeError, 'Injected range failure'):
                clip_switcher.switch_rig_action(self.arm, target, scene=self.scene, sync_scene_range=True)
        self.assertEqual((tuple(self.spine.location), tuple(self.spine.rotation_euler), tuple(self.spine.scale)),
                         pose_values)
        self.assertEqual(self.arm.animation_data.action, previous)
        self.assertEqual(keys.animation_data.action, independent)
        self.assertFalse(independent.use_fake_user)

        self.assertEqual(self.spine.location.x, 4.)
        clip_switcher.switch_rig_action(self.arm, target)
        self.scene.frame_set(5)
        self.assertEqual(keys.animation_data.action, independent)
        self.assertFalse(independent.use_fake_user)
        self.assertAlmostEqual(smile.value, .75)
        self.assertGreaterEqual(independent.users, 1)
        self.assertEqual(tuple(self.spine.location), (0., 0., 0.))
        self.assertEqual(tuple(self.spine.rotation_euler), (0., 0., 0.))
        self.assertEqual(tuple(self.spine.scale), (1., 1., 1.))
        self.assertEqual(self.arm.location.y, 7.)

    def test_batch_exports_only_bundled_shapes_and_preserves_existing_walk(self):
        from dotanim.pipeline.curve_import import write_shape
        from dotanim.pipeline.service import batch_export_actions
        from dotanim.platform.action_io import ensure_slot_channelbag, find_key_action_slot

        face, smile = self.make_face()
        keys = face.data.shape_keys
        blink = face.shape_key_add(name='Blink')
        actions = []
        for name in ('Walk', 'Run', 'Stand'):
            self.arm.animation_data_create().action = None
            self.key_location(self.spine)
            action = self.arm.animation_data.action
            action.name = name
            actions.append(action)
            self.addCleanup(bpy.data.actions.remove, action)
        _, bag = ensure_slot_channelbag(actions[0], 'KEY', keys.name)
        write_shape(bag, blink.path_from_id('value'), FloatTrack(face.name, 'blendShape.Blink', 137,
                    [Keyframe(0., 25.), Keyframe(1., 75.)]), 24., 1.)
        for frame, value in ((1, .25), (25, .75)):
            smile.value = value
            smile.keyframe_insert(data_path='value', frame=frame)
        independent = keys.animation_data.action
        self.addCleanup(bpy.data.actions.remove, independent)
        bundled, _ = find_key_action_slot(actions[0], keys)
        if bundled != actions[0]:
            self.addCleanup(bpy.data.actions.remove, bundled)

        for mode in ('FCURVE', 'DEPSGRAPH'):
            with self.subTest(mode=mode):
                options = ExportOptions(evaluation_mode=mode)
                self.assertEqual([track.attribute for track in self.export(mode).float_tracks], ['blendShape.Smile'])
                single = export_anim_file(actions[1], self.arm, self.directory / 'inactive.anim', options=options)
                self.assertFalse(single.clip.float_tracks)
                folder = self.directory / mode
                folder.mkdir()
                existing = folder / 'Walk.anim'
                existing.write_bytes(b'existing asset')
                result = batch_export_actions(actions, self.arm, folder, options=options)
                self.assertEqual(result.failed, ())
                self.assertEqual([path.name for path in result.exported], ['Walk_2.anim', 'Run.anim', 'Stand.anim'])
                self.assertEqual(existing.read_bytes(), b'existing asset')
                self.assertEqual([[track.attribute for track in parse_anim_file(path).float_tracks]
                                  for path in result.exported], [['blendShape.Blink'], [], []])
                self.assertEqual(keys.animation_data.action, independent)

    def test_key_slot_owner_survives_rename_and_clears_on_key_deletion(self):
        from dotanim.pipeline.clip_switcher import switch_rig_action
        from dotanim.pipeline.curve_import import write_shape
        from dotanim.platform.action_io import ensure_slot_channelbag, find_key_action_slot, set_action_slot

        face, smile = self.make_face()
        other, other_smile = self.make_face()
        keys = face.data.shape_keys
        keys.name = 'FaceKeys'
        clip = bpy.data.actions.new('Manual Facial Clip')
        spare = bpy.data.actions.new('Clip Without Facial Binding')
        self.addCleanup(bpy.data.actions.remove, clip)
        self.addCleanup(bpy.data.actions.remove, spare)
        self.arm.animation_data_create().action = clip
        slot, bag = ensure_slot_channelbag(clip, 'KEY', keys.name)
        target, _ = find_key_action_slot(clip, keys)
        if target != clip:
            self.addCleanup(bpy.data.actions.remove, target)
        write_shape(bag, smile.path_from_id('value'), FloatTrack(face.name, 'blendShape.Smile', 137,
                    [Keyframe(0., 50.)]), 24., 1.)
        keys.animation_data_create().action = target
        set_action_slot(keys, slot)
        switch_rig_action(self.arm, spare)
        if target != clip:
            self.assertFalse(target.use_fake_user)
        keys.name = 'FaceKeys_Renamed'
        other_keys = other.data.shape_keys
        other_keys.name = 'FaceKeys'
        other_smile.value = .65
        switch_rig_action(self.arm, clip)
        self.scene.frame_set(1)
        self.assertEqual(keys.animation_data.action, target)
        self.assertIsNone(getattr(other_keys.animation_data, 'action', None))
        self.assertAlmostEqual(smile.value, .5)
        self.assertAlmostEqual(other_smile.value, .65)

        switch_rig_action(self.arm, spare)
        bpy.data.batch_remove(ids=(keys,))
        self.assertIsNone(face.data.shape_keys)
        self.assertNotIn('FaceKeys_Renamed', bpy.data.shape_keys)
        self.assertEqual(find_key_action_slot(clip, other_keys)[0], target)
        self.assertIsNotNone(find_key_action_slot(clip, other_keys)[1])

    def test_quick_reexport_rejects_saved_text_path_and_anim_directory(self):
        from dotanim.pipeline.clip_metadata import set_source_path
        from dotanim.pipeline.service import quick_reexport_action

        self.key_location(self.spine)
        action = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        text = self.directory / 'old-target.txt'
        text.write_bytes(b'keep this text')
        folder = self.directory / 'folder.anim'
        folder.mkdir()
        for path in (text, folder):
            with self.subTest(path=path.name):
                set_source_path(action, path)
                self.assertEqual(bpy.ops.dotanim.quick_reexport.poll(), path.suffix == '.anim')
                with self.assertRaisesRegex((FileNotFoundError, ValueError), 'No previous .anim path|must resolve'):
                    quick_reexport_action(action, self.arm, options=ExportOptions())
        self.assertEqual(text.read_bytes(), b'keep this text')

    def test_delete_shared_clip_warns_and_unlinks_locally_by_default(self):
        from dotanim.pipeline.clip_switcher import delete_rig_action
        from dotanim.platform.action_io import active_action_slot, assign_action_slot, other_action_users
        from dotanim.ui.ops_clip import DOTANIM_OT_delete_clip

        self.key_location(self.spine)
        action = self.arm.animation_data.action
        name = action.name

        def cleanup():
            if remaining := bpy.data.actions.get(name):
                bpy.data.actions.remove(remaining)

        self.addCleanup(cleanup)
        other = self.object('Other Rig', self.arm.data)
        context.view_layer.update()
        assign_action_slot(other, action, active_action_slot(self.arm))
        nla_owner = self.object('NLA Rig', self.arm.data)
        context.view_layer.update()
        local = self.arm.animation_data.nla_tracks.new()
        for start in (1, 8):
            local.strips.new('Shared local strip', start, action).select = True
        area = context.screen.areas[0]
        area_type = area.type
        try:
            area.type = 'NLA_EDITOR'
            region = next(region for region in area.regions if region.type == 'WINDOW')
            with context.temp_override(area=area, region=region):
                self.assertEqual(bpy.ops.nla.meta_add(), {'FINISHED'})
        finally:
            area.type = area_type
        meta, = local.strips
        self.assertEqual(meta.type, 'META')
        local.strips.new('Shared local top-level strip', 20, action)
        external = nla_owner.animation_data_create().nla_tracks.new()
        external.strips.new('Shared external strip', 1, action)
        self.assertEqual(other_action_users(action, self.arm), (nla_owner.name, other.name))

        from unittest.mock import Mock

        layout = RecordingLayout()
        wm = Mock()
        wm.invoke_props_dialog.return_value = {'RUNNING_MODAL'}
        ctx = SimpleNamespace(active_object=self.arm, window_manager=wm)
        op = SimpleNamespace(action_name=name, layout=layout, delete_for_all_users=False,
                             bl_rna=bpy.ops.dotanim.delete_clip.get_rna_type())
        op.row_action = lambda rig: DOTANIM_OT_delete_clip.row_action(op, rig)
        self.assertEqual(DOTANIM_OT_delete_clip.invoke(op, ctx, None), {'RUNNING_MODAL'})
        with patch('dotanim.ui.ops_clip.inspect_armature', side_effect=AssertionError('redraw scanned rig')):
            DOTANIM_OT_delete_clip.draw(op, ctx)
            DOTANIM_OT_delete_clip.draw(op, ctx)
        self.assertTrue(layout.alert)
        self.assertIn(f'Action also used by {nla_owner.name}, {other.name}', layout.labels)
        self.assertIn('delete_for_all_users', dict(layout.properties))

        self.assertFalse(delete_rig_action(self.arm, action))
        self.assertIsNone(self.arm.animation_data.action)
        self.assertEqual(list(local.strips), [meta])
        self.assertTrue(all(strip.action is None for strip in meta.strips))
        self.assertEqual(other.animation_data.action, action)
        self.assertEqual(external.strips[0].action, action)
        self.assertTrue(delete_rig_action(self.arm, action, force_remove_shared=True))
        self.assertNotIn(name, bpy.data.actions)
        self.assertIsNone(other.animation_data.action)

    def test_delete_clip_preserves_cross_scene_shared_key_binding_by_default(self):
        from dotanim.pipeline.clip_switcher import delete_rig_action, other_clip_users
        from dotanim.platform.action_io import active_action_slot

        face, smile = self.make_face()
        self.import_clip(AnimClipIR('Cross-scene clip', float_tracks=[
            FloatTrack(face.name, 'blendShape.Smile', 137, [Keyframe(0, 62.5), Keyframe(1, 62.5)]),
        ]))
        action = self.arm.animation_data.action
        keys = face.data.shape_keys
        key_action, key_slot = keys.animation_data.action, active_action_slot(keys)
        name, key_action_name = action.name, key_action.name

        def cleanup_actions():
            for action_name in dict.fromkeys((name, key_action_name)):
                if remaining := bpy.data.actions.get(action_name):
                    bpy.data.actions.remove(remaining)

        self.addCleanup(cleanup_actions)
        other = bpy.data.scenes.new('Scene B')
        self.addCleanup(bpy.data.scenes.remove, other)
        other_face = bpy.data.objects.new('Scene B face', face.data)
        self.addCleanup(bpy.data.objects.remove, other_face, do_unlink=True)
        other.collection.objects.link(other_face)
        smile.value = .625

        self.assertEqual(other_clip_users(action, self.arm, (face,), scene=self.scene), (keys.name,))
        self.assertFalse(delete_rig_action(self.arm, action, scene=self.scene))
        self.assertIsNone(self.arm.animation_data.action)
        self.assertEqual(bpy.data.actions.get(name), action)
        self.assertEqual(other_face.data.shape_keys.animation_data.action, key_action)
        self.assertEqual(active_action_slot(keys), key_slot)
        self.assertEqual(smile.value, .625)

        self.assertTrue(delete_rig_action(self.arm, action, scene=self.scene, force_remove_shared=True))
        self.assertNotIn(name, bpy.data.actions)
        self.assertIsNone(keys.animation_data.action)

    def test_clip_operations_preserve_same_scene_shared_keys(self):
        from dotanim.pipeline.clip_switcher import delete_rig_action, other_clip_users, switch_rig_action
        from dotanim.platform.action_io import active_action_slot

        face, smile = self.make_face()
        self.import_clip(AnimClipIR('Shared face', float_tracks=[
            FloatTrack(face.name, 'blendShape.Smile', 137, [Keyframe(0, 100), Keyframe(1, 100)]),
        ]))
        action = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        keys = face.data.shape_keys
        key_action, key_slot = keys.animation_data.action, active_action_slot(keys)
        if key_action != action:
            self.addCleanup(bpy.data.actions.remove, key_action)
        other_arm = self.object('Rig B', self.arm.data)
        other_face = self.object('Face B', face.data)
        modifier = other_face.modifiers.new('Rig B Armature', 'ARMATURE')
        modifier.object = other_arm
        self.scene.frame_set(1)
        self.assertEqual(smile.value, 1.)

        self.import_clip(AnimClipIR('Replacement', float_tracks=[
            FloatTrack(face.name, 'blendShape.Smile', 137, [Keyframe(0, 150), Keyframe(1, 150)]),
        ]))
        replacement = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, replacement)
        self.assertEqual(smile.slider_max, 1.)
        self.assertEqual(keys.animation_data.action, key_action)
        switch_rig_action(self.arm, action, scene=self.scene)
        switch_rig_action(self.arm, replacement, scene=self.scene)
        self.assertEqual(keys.animation_data.action, key_action)
        switch_rig_action(self.arm, action, scene=self.scene)
        self.assertEqual(bpy.ops.dotanim.reset_neutral_pose(), {'FINISHED'})
        self.assertEqual(smile.value, 1.)
        self.assertEqual(other_clip_users(action, self.arm, (face,), scene=self.scene), (keys.name,))
        self.assertFalse(delete_rig_action(self.arm, action, scene=self.scene))
        self.assertIsNone(self.arm.animation_data.action)
        self.assertEqual(other_face.data.shape_keys.animation_data.action, key_action)
        self.assertEqual(active_action_slot(keys), key_slot)
        self.scene.frame_set(2)
        self.assertEqual(smile.value, 1.)

    def test_delete_clip_preserves_registered_action_pointer_on_local_rig(self):
        from dotanim.pipeline.clip_switcher import delete_rig_action
        from dotanim.platform.action_io import other_action_users

        self.key_location(self.spine)
        animation = self.arm.animation_data
        action = animation.action
        name = action.name
        track = animation.nla_tracks.new()
        track.strips.new('Local strip', 10, action)
        self.assertEqual(self.arm.user_of_id(action), 2)
        self.assertEqual(other_action_users(action, self.arm), ())

        prop = 'dotanim_test_action_pointer'
        setattr(bpy.types.Object, prop, bpy.props.PointerProperty(type=bpy.types.Action))
        self.addCleanup(delattr, bpy.types.Object, prop)
        setattr(self.arm, prop, action)
        self.assertEqual(self.arm.user_of_id(action), 3)
        self.assertEqual(other_action_users(action, self.arm), (self.arm.name,))
        self.assertFalse(delete_rig_action(self.arm, action))
        self.assertIsNone(animation.action)
        self.assertFalse(track.strips)
        self.assertEqual(getattr(self.arm, prop), action)
        self.assertEqual(bpy.data.actions.get(name), action)
        self.arm.property_unset(prop)
        self.assertTrue(delete_rig_action(self.arm, action))

    def test_delete_clip_preserves_constraint_and_preview_action_references(self):
        from dotanim.pipeline.clip_switcher import delete_rig_action
        from dotanim.platform.action_io import other_action_users

        self.key_location(self.spine)
        action = self.arm.animation_data.action
        name = action.name

        def cleanup():
            if remaining := bpy.data.actions.get(name):
                bpy.data.actions.remove(remaining)

        self.addCleanup(cleanup)
        other = self.object('External Constraint Owner')
        constraint = other.constraints.new('ACTION')
        constraint.action = action
        preview = bpy.data.actions.new('Clip Preview')
        self.addCleanup(bpy.data.actions.remove, preview)
        preview['preview_source'] = action
        self.assertEqual(other_action_users(action, self.arm), (preview.name, other.name))

        for owner in (self.arm, self.spine):
            with self.subTest(owner=owner.name):
                local = owner.constraints.new('ACTION')
                local.action = action
                self.assertEqual(other_action_users(action, self.arm), (preview.name, other.name, self.arm.name))
                owner.constraints.remove(local)

        self.arm['clip_reference'] = {'source': action}
        self.assertEqual(other_action_users(action, self.arm), (preview.name, other.name, self.arm.name))
        del self.arm['clip_reference']

        self.assertFalse(delete_rig_action(self.arm, action, force_remove_shared=False))
        self.assertIsNone(self.arm.animation_data.action)
        self.assertEqual(bpy.data.actions.get(name), action)
        self.assertEqual(constraint.action, action)
        self.assertEqual(preview['preview_source'], action)

        other.constraints.remove(constraint)
        self.assertFalse(delete_rig_action(self.arm, action, force_remove_shared=False))
        self.assertEqual(preview['preview_source'], action)
        del preview['preview_source']
        self.assertTrue(delete_rig_action(self.arm, action, force_remove_shared=False))
        self.assertNotIn(name, bpy.data.actions)

    def test_inspector_detects_inactive_key_value_and_mute_edits_and_mesh_rename(self):
        from dotanim.pipeline.clip_inspector import inspect_rig_clip
        from dotanim.pipeline.clip_switcher import switch_rig_action
        from dotanim.platform.action_io import find_key_action_slot, iter_slot_fcurves

        face, _ = self.make_face()
        self.import_clip(AnimClipIR('Inactive Inspector Clip', float_tracks=[
            FloatTrack(face.name, 'blendShape.Smile', 137, [Keyframe(0, 10.), Keyframe(1, 40.)]),
        ]))
        action = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        keys = face.data.shape_keys
        target, slot = find_key_action_slot(action, keys)
        if target != action:
            self.addCleanup(bpy.data.actions.remove, target)
        curve, = iter_slot_fcurves(target, slot)
        other = bpy.data.actions.new('Inspector Foreground Clip')
        self.addCleanup(bpy.data.actions.remove, other)
        switch_rig_action(self.arm, other)

        original = inspect_rig_clip(self.arm, action)
        self.assertAlmostEqual(original.blendshapes[0].max_value, .4)
        curve.keyframe_points[-1].co.y = .9
        session_state.bump_cache_revision()
        edited = inspect_rig_clip(self.arm, action)
        self.assertAlmostEqual(edited.blendshapes[0].max_value, .9)
        self.assertFalse(edited.blendshapes[0].muted)
        curve.mute = True
        session_state.bump_cache_revision()
        self.assertTrue(inspect_rig_clip(self.arm, action).blendshapes[0].muted)

        switch_rig_action(self.arm, action)
        self.assertEqual(inspect_rig_clip(self.arm, action).blendshapes[0].mesh_name, face.name)
        face.name = 'Renamed Inspector Face'
        session_state.bump_cache_revision()
        summary = inspect_rig_clip(self.arm, action)
        self.assertEqual(summary.blendshapes[0].mesh_name, face.name)
        began = perf_counter()
        for _ in range(100):
            self.assertIs(inspect_rig_clip(self.arm, action), summary)
        print(f'WO-170E warm inspector: {(perf_counter() - began) * 10:.3f} ms per lookup')

    def test_group_muted_shape_unmutes_only_the_requested_curve(self):
        from dotanim.pipeline.clip_inspector import visible_rig_action_mask
        from dotanim.platform.action_io import (
            active_action_slot, is_curve_muted, iter_slot_fcurves, set_shapekey_curves_mute, supports_slotted_actions,
        )

        face, smile = self.make_face()
        blink = face.shape_key_add(name='Blink')
        for shape in (smile, blink):
            shape.keyframe_insert(data_path='value', frame=1, group='Facial Controls')
        keys = face.data.shape_keys
        action = keys.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        if not supports_slotted_actions():
            self.assertEqual(action.id_root, 'KEY')
            self.assertFalse(visible_rig_action_mask(self.arm, [action])[0])
            self.assertEqual(visible_rig_action_mask(self.arm, [action]), [False])
        curves = {curve.data_path: curve for curve in iter_slot_fcurves(action, active_action_slot(keys))}
        wanted, sibling = (curves[shape.path_from_id('value')] for shape in (smile, blink))
        group = wanted.group
        self.assertEqual(sibling.group, group)
        group.mute = True
        self.assertFalse(wanted.mute)
        self.assertTrue(is_curve_muted(wanted))
        self.assertGreater(set_shapekey_curves_mute(action, keys, key_name='Smile', mute=False), 0)
        self.assertFalse(group.mute)
        self.assertFalse(is_curve_muted(wanted))
        self.assertTrue(is_curve_muted(sibling))

    def test_snapshot_preview_accounts_for_additive_constraint_and_evaluated_parent(self):
        hips = self.arm.pose.bones['Hips']
        target = self.object('Additive Offset')
        target.location.x = 1.
        constraint = hips.constraints.new('COPY_LOCATION')
        constraint.target = target
        constraint.owner_space = constraint.target_space = 'LOCAL'
        constraint.use_offset = True
        for offset in (0., .65):
            with self.subTest(authored_offset=offset):
                hips.location.x = offset
                self.spine.location.x = .25
                self.assertEqual(bpy.ops.dotanim.freeze_tpose_snapshot(), {'FINISHED'})
                expected_child = self.spine.matrix.translation.copy()
                hips.location.x = -3.
                self.spine.location.x = -.5
                self.assertEqual(bpy.ops.dotanim.preview_tpose_snapshot(), {'FINISHED'})
                context.view_layer.update()
                self.assertAlmostEqual(hips.matrix.translation.x, 1. + offset, places=5)
                self.assertLess((self.spine.matrix.translation - expected_child).length, 1e-5)
                self.assertFalse(constraint.mute)
                self.assertTrue(constraint.use_offset)
                self.assertEqual(constraint.influence, 1.)

    def test_clip_list_filters_one_thousand_actions_in_under_50_ms(self):
        from dotanim.pipeline import clip_inspector
        from dotanim.ui.panels import DOTANIM_UL_rig_clips

        actions = [bpy.data.actions.new(f'WO170E Empty {index:04}') for index in range(1000)]
        for action in actions:
            self.addCleanup(bpy.data.actions.remove, action)
        self.arm.dotanim_settings.clip_list_filter = 'ALL'
        clip_inspector.cached_rig_action_mask(self.arm, actions)
        data = SimpleNamespace(actions=actions)
        list_ui = SimpleNamespace(filter_name='', bitflag_filter_item=1)
        filter_items = DOTANIM_UL_rig_clips.filter_items
        durations = []
        for _ in range(5):
            began = perf_counter()
            flags, _ = filter_items(list_ui, context, data, 'actions')
            durations.append(perf_counter() - began)
            self.assertEqual(flags, [1] * len(actions))
        fastest = min(durations)
        print(f'WO-170E clip list, 1000 Actions: {fastest * 1000:.3f} ms')
        self.assertLess(fastest, .05)
        with (patch.object(clip_inspector, 'inspect_armature', wraps=clip_inspector.inspect_armature) as inspect,
              patch.object(clip_inspector, 'index_slot_bindings', wraps=clip_inspector.index_slot_bindings) as index):
            flags = clip_inspector.visible_rig_action_mask(self.arm, actions, query='empty 0999')
            self.assertEqual(flags, [False] * 999 + [True])
            inspect.assert_called_once_with(self.arm, scene=None)
            index.assert_called_once_with()

    def test_pick_active_bone_obeys_mapping_filter_and_hands_include_wrists(self):
        from dotanim.state.rig_profile import set_stored_bone_map
        from dotanim.ui.common import bone_in_region

        for bone in ('LeftHand', 'RightHand'):
            self.assertTrue(bone_in_region(bone, 'HANDS'))
            self.assertTrue(bone_in_region(bone, 'BODY'))
        set_stored_bone_map(self.arm, {'Hips': 'Hips', 'RightFoot': 'Missing Foot', 'Jaw': 'Missing Jaw'})
        settings = self.arm.dotanim_settings
        self.arm.data.bones.active = self.arm.data.bones['Spine']
        self.addCleanup(bpy.ops.object.mode_set, mode='OBJECT')
        bpy.ops.object.mode_set(mode='POSE')
        for mode, expected in (('MAPPED', 'Spine'), ('INVALID', 'RightFoot')):
            with self.subTest(mode=mode):
                settings.bone_mapping_filter = mode
                self.assertEqual(bpy.ops.dotanim.pick_active_bone_for_slot(human_bone='Spine'), {'FINISHED'})
                self.assertEqual(settings.bone_mappings[settings.bone_mapping_index].human_bone, expected)

    def test_jump_to_event_keeps_fractional_frame(self):
        self.assertEqual(bpy.ops.dotanim.jump_to_event_frame(frame=3.25), {'FINISHED'})
        self.assertEqual(self.scene.frame_current, 3)
        self.assertAlmostEqual(self.scene.frame_subframe, .25)
        self.assertEqual(bpy.ops.dotanim.jump_to_event_frame(frame=-2.75), {'FINISHED'})
        self.assertAlmostEqual(self.scene.frame_current_final, -2.75)

    def test_switch_facial_clips_rolls_back_on_failure_and_deletes_unused_companion(self):
        from dotanim.pipeline import clip_switcher
        from dotanim.pipeline.clip_inspector import visible_rig_action_mask
        from dotanim.platform.action_io import ensure_slot_channelbag, find_key_action_slot

        face, smile = self.make_face()
        blink = face.shape_key_add(name='Blink')
        keys = face.data.shape_keys
        actions = []
        for name in ('Smile', 'Blink'):
            shape = FloatTrack(face.name, f'blendShape.{name}', 137, [Keyframe(0, 25), Keyframe(1, 100)])
            self.import_clip(AnimClipIR(name, sample_rate=24, float_tracks=[shape]))
            actions.append(self.arm.animation_data.action)
        smile_action, blink_action = actions
        smile_binding, _ = find_key_action_slot(smile_action, keys)
        self.assertTrue(visible_rig_action_mask(self.arm, [blink_action])[0])
        self.scene.frame_set(25)
        self.assertAlmostEqual(blink.value, 1.)
        blink.slider_min = .25
        old_binding = keys.animation_data.action
        # Start outside the imported range so the injected range change exercises rollback.
        self.addCleanup(setattr, self.scene, 'frame_end', self.scene.frame_end)
        self.scene.frame_end = 250
        old_range = self.scene.frame_start, self.scene.frame_end
        self.addCleanup(setattr, self.scene, 'frame_start', old_range[0])
        self.addCleanup(setattr, self.scene, 'frame_end', old_range[1])
        blink_action.use_fake_user = False
        switch = clip_switcher.switch_rig_action
        real_range = clip_switcher._set_scene_range

        def fail_after_scene_range(scene, start, end):
            real_range(scene, start, end)
            if (start, end) != old_range:
                raise RuntimeError('Injected switch failure')

        with patch.object(clip_switcher, '_set_scene_range', side_effect=fail_after_scene_range):
            with self.assertRaisesRegex(RuntimeError, 'Injected switch failure'):
                switch(self.arm, smile_action, scene=self.scene, sync_scene_range=True)
        self.assertEqual(self.arm.animation_data.action, blink_action)
        self.assertEqual(keys.animation_data.action, old_binding)
        self.assertEqual((blink.value, blink.slider_min), (1., .25))
        self.assertEqual((self.scene.frame_start, self.scene.frame_end), old_range)
        self.assertFalse(blink_action.use_fake_user)

        revision = session_state.cache_revision()
        self.assertEqual(switch(self.arm, smile_action, scene=self.scene, sync_scene_range=True), (1, 25))
        self.assertGreater(session_state.cache_revision(), revision)
        self.assertEqual(self.arm.animation_data.action, smile_action)
        self.assertEqual(keys.animation_data.action, smile_binding)
        self.assertEqual((blink.value, blink.slider_min), (.25, .25))
        self.assertTrue(blink_action.use_fake_user)
        self.scene.frame_set(25)
        self.assertAlmostEqual(smile.value, 1.)
        bone_only = bpy.data.actions.new('No ShapeKey Slot')
        self.addCleanup(bpy.data.actions.remove, bone_only)
        ensure_slot_channelbag(bone_only, 'OBJECT', self.arm.name)
        smile_action.use_fake_user = False
        self.assertIsNone(switch(self.arm, bone_only, protect_previous=False))
        self.assertIsNone(keys.animation_data.action)
        self.assertEqual(smile.value, 0.)
        self.assertFalse(smile_action.use_fake_user)
        switch(self.arm, smile_action)
        self.scene.frame_set(25)
        self.assertAlmostEqual(smile.value, 1.)
        # Earlier imports may have protected the old companion with a fake user.
        smile_binding.use_fake_user = False
        action_name, binding_name = smile_action.name, smile_binding.name
        clip_switcher.delete_rig_action(self.arm, smile_action)
        self.assertIsNone(self.arm.animation_data.action)
        self.assertIsNone(keys.animation_data.action)
        self.assertEqual(smile.value, 0.)
        self.assertNotIn(action_name, bpy.data.actions)
        self.assertNotIn(binding_name, bpy.data.actions)

    def test_switch_to_native_shape_slot_with_foreign_object_slot(self):
        from dotanim.pipeline.clip_inspector import visible_rig_action_mask
        from dotanim.pipeline.clip_switcher import switch_rig_action
        from dotanim.pipeline.curve_import import write_shape
        from dotanim.platform.action_io import (
            action_slot_keys_animated, active_action_slot, assign_action_slot, channelbag_fcurves,
            ensure_slot_channelbag, supports_slotted_actions,
        )

        face, smile = self.make_face()
        keys = face.data.shape_keys
        action = bpy.data.actions.new('Foreign Object Clip')
        self.addCleanup(bpy.data.actions.remove, action)
        object_slot, bag = ensure_slot_channelbag(action, 'OBJECT', face.name)
        curve = channelbag_fcurves(bag).new('data.vertices[0].co', index=0)
        curve.keyframe_points.insert(5, 1.)
        if supports_slotted_actions():
            assign_action_slot(face, action, object_slot)
        self.assertFalse(visible_rig_action_mask(self.arm, [action])[0])
        shape_only = action if supports_slotted_actions() else bpy.data.actions.new('Shape Only')
        if shape_only != action:
            self.addCleanup(bpy.data.actions.remove, shape_only)
            ensure_slot_channelbag(shape_only, 'OBJECT', self.arm.name)
        slot, bag = ensure_slot_channelbag(shape_only, 'KEY', keys.name)
        track = FloatTrack(face.name, 'blendShape.Smile', 137, [Keyframe(0, 0), Keyframe(1, 100)])
        write_shape(bag, smile.path_from_id('value'), track, 24, 1)
        self.assertEqual(action_slot_keys_animated(shape_only, keys, slot), {'Smile'})
        self.assertTrue(visible_rig_action_mask(self.arm, [shape_only])[0])
        self.assertFalse(visible_rig_action_mask(self.arm, [shape_only], filter_mode='IMPORTED')[0])
        switch_rig_action(self.arm, shape_only)
        self.assertEqual(self.arm.animation_data.action, shape_only)
        if supports_slotted_actions():
            self.assertIsNone(active_action_slot(self.arm))
            self.assertEqual(active_action_slot(keys), slot)
        else:
            self.assertEqual([shape.attribute for shape in self.export('FCURVE').float_tracks], ['blendShape.Smile'])

    def test_snapshot_preview_and_neutral_reset(self):
        from mathutils import Matrix

        from dotanim.pipeline.clip_switcher import preview_tpose_snapshot, reset_rig_neutral

        with self.assertRaisesRegex(ValueError, 'No T-pose snapshot') as raised:
            preview_tpose_snapshot(self.arm)
        self.assertIs(type(raised.exception.args[0]), str)
        hips = self.arm.pose.bones['Hips']
        hips.location = (1, 2, 3)
        self.spine.rotation_mode = 'XYZ'
        self.spine.rotation_euler = (.2, .3, .4)
        context.view_layer.update()
        expected = {bone.name: bone.matrix.copy() for bone in (hips, self.spine)}
        for name in ('Spine', 'Missing Bone', 'Hips'):
            row = self.arm.dotanim_settings.tpose_snapshot.add()
            row.name = name
            row.matrix = tuple(value for vector in expected.get(name, Matrix.Identity(4)) for value in vector)
        face, smile = self.make_face()
        smile.slider_min = .25
        smile.value = .75
        locked = face.shape_key_add(name='Locked')
        locked.value = .5
        if hasattr(locked, 'lock_shape'):
            locked.lock_shape = True
        reset_rig_neutral(self.arm)
        self.assertEqual(tuple(hips.location), (0., 0., 0.))
        self.assertEqual(tuple(self.spine.rotation_euler), (0., 0., 0.))
        self.assertEqual(tuple(self.spine.rotation_axis_angle), (0., 0., 1., 0.))
        self.assertEqual((smile.value, smile.slider_min), (.25, .25))
        if hasattr(locked, 'lock_shape'):
            self.assertEqual(locked.value, .5)
        self.assertEqual(preview_tpose_snapshot(self.arm), 2)
        context.view_layer.update()
        for bone in (hips, self.spine):
            for actual, wanted in zip(bone.matrix, expected[bone.name], strict=True):
                for value, target in zip(actual, wanted, strict=True):
                    self.assertAlmostEqual(value, target, places=5)

    def test_generic_auto_exports_keyframed_object_delta(self):
        self.key_location(self.arm.pose.bones['Hips'])
        for frame, value in ((1, 0.), (5, 2.)):
            self.arm.delta_location.x = value
            self.arm.keyframe_insert(data_path='delta_location', index=0, frame=frame)
        for mode in ('AUTO', 'DEPSGRAPH'):
            with self.subTest(mode=mode):
                tracks = {track.path: track for track in self.export(mode).transform_tracks}
                self.assertIn('Hips', tracks)
                self.assert_fields(tracks[''], 'position')
                x = tracks[''].position[0]
                self.assertAlmostEqual(x[-1].value - x[0].value, -2.)

    def test_humanoid_visual_scope_follows_mapped_and_authored_chains(self):
        from dotanim.pipeline import humanoid_pipeline as human
        from dotanim.pipeline.generic_pipeline import use_visual_export
        from dotanim.pipeline.track_codec import has_visual_animation
        from dotanim.platform.action_io import ensure_slot_channelbag, supports_slotted_actions, channelbag_fcurves
        from dotanim.platform.rig_inspector import inspect_armature

        bpy.ops.object.mode_set(mode='EDIT')
        bones = self.arm.data.edit_bones
        control = 'CTRL["roll"]'
        for name, parent in (('LowerArm', 'Spine'), ('Serial', 'LowerArm'), ('Hand', 'Serial'),
                             ('Leaf', 'LowerArm'), (control, 'Hips'), ('Tail', control), ('IK tip', 'Hand')):
            bone = bones.new(name)
            bone.parent = bones[parent]
            bone.head, bone.tail = bone.parent.tail, bone.parent.tail + bone.parent.y_axis
        bpy.ops.object.mode_set(mode='OBJECT')
        mapping = {'Hips': 'Hips', 'LeftLowerArm': 'LowerArm', 'LeftHand': 'Hand'}
        self.key_location(self.spine)
        action = self.arm.animation_data.action
        rig = inspect_armature(self.arm)
        poses = self.arm.pose.bones
        target = self.object('Twist control')

        def constrain(name, kind='COPY_ROTATION'):
            c = poses[name].constraints.new(kind)
            c.target = target
            c.influence = 0.5
            self.scene.frame_set(1)
            return c

        def check(expected, scope):
            with (
                patch.object(human, 'use_visual_export', wraps=use_visual_export) as choose,
                patch.object(human, '_sample_visual_humanoid', wraps=human._sample_visual_humanoid) as sample,
            ):
                human.export_humanoid_clip(action, self.arm, bone_map=mapping, include_ik_goals=False)
            self.assertEqual(sample.called, expected)
            self.assertEqual(choose.call_args.kwargs['relevant_bones'], scope)
            self.assertEqual(has_visual_animation(self.arm, rig, action, relevant_bones=scope), expected)
            self.assertEqual(use_visual_export('AUTO', self.arm, rig, action, relevant_bones=scope), expected)

        mapped_chain = {'Hips', 'Spine', 'LowerArm', 'Serial', 'Hand'}
        constrain('Leaf')
        if supports_slotted_actions():
            # Keys in a different OBJECT slot must not make the follower relevant.
            _, other = ensure_slot_channelbag(action, 'OBJECT', 'Other rig')
            curve = channelbag_fcurves(other).new(poses['Leaf'].path_from_id('location'), index=0)
            curve.keyframe_points.insert(1, 0)
        self.assertTrue(has_visual_animation(self.arm, rig, action))
        check(False, mapped_chain)
        warnings = []
        human.export_humanoid_clip(action, self.arm, bone_map=mapping, evaluation_mode='FCURVE', warn=warnings.append)
        self.assertFalse(warnings)
        for name in ('LowerArm', 'Serial', 'Hand'):
            with self.subTest(name=name):
                c = constrain(name)
                check(True, mapped_chain)
                poses[name].constraints.remove(c)
        ik = constrain('IK tip', 'IK')
        ik.chain_count = 2
        self.scene.frame_set(1)
        check(True, mapped_chain)
        poses['IK tip'].constraints.remove(ik)
        poses['Leaf'].bone.inherit_scale = 'NONE'
        poses['Leaf'].driver_add('scale', 0).driver.expression = '1'
        self.scene.frame_set(1)
        check(False, mapped_chain)
        poses['LowerArm'].driver_add('rotation_quaternion', 0).driver.expression = '1'
        self.scene.frame_set(1)
        check(True, mapped_chain)
        poses['LowerArm'].driver_remove('rotation_quaternion', 0)

        # A custom property can key a controller without any transform curves.
        poses[control]['roll'] = 0.0
        poses[control].keyframe_insert(data_path='["roll"]', frame=1)
        c = constrain(control)
        check(True, mapped_chain | {control})
        poses[control].constraints.remove(c)
        self.key_location(poses['Tail'])
        constrain('Tail')
        check(True, mapped_chain | {control, 'Tail'})
        human.export_humanoid_clip(action, self.arm, bone_map=mapping, evaluation_mode='FCURVE', warn=warnings.append)
        self.assertTrue(any('bone constraints' in str(message) for message in warnings))

    def test_step_guard_times_survive_unity_binary32(self):
        from struct import pack, unpack
        from dotanim.pipeline.curve_export import ExportGrid

        for start, end in ((65535., 65536.), (-65537., -65536.), (65536. - 1 / 256, 65536.)):
            with self.subTest(end=end, span=end - start):
                grid = ExportGrid.from_knots([start, end], {end}, cubic=True, rate=24., start=1.)
                values = [3 * (unpack('<f', pack('<f', f))[0] - start) / (end - start) for f in grid.probes]
                jumped = values.copy()
                jumped[3] += 5
                stepped, smooth = grid.keys_group((jumped, values), 24., 1.)
                times = [unpack('<f', pack('<f', key.time))[0] for key in stepped]
                self.assertEqual(times, sorted(set(times)))
                self.assertEqual([key.time for key in stepped], [key.time for key in smooth])
                self.assertEqual(len(times), 3 if end - start == 1 else 2)
                self.assertEqual(stepped[-2].out_slope, float('inf'))
                secant = (smooth[-1].value - smooth[-2].value) / (smooth[-1].time - smooth[-2].time)
                self.assertAlmostEqual(smooth[-1].in_slope, secant, places=4)
                if start == 65535.:
                    self.assertEqual(times[-2:], [2730.624755859375, 2730.625])

    def test_mixed_location_guard_samples_the_serialized_time(self):
        from struct import pack, unpack
        from dotanim.platform.clip_properties import CLIP_FRAME_START_KEY
        from dotanim.platform.action_io import active_action_slot, iter_slot_fcurves

        hips = self.arm.pose.bones['Hips']  # Rest rotation sends pose Y to bone-local Unity Z.
        for frame, value in ((65535, 0.), (65536, 1.)):
            hips.location = (value, value, 0.)
            hips.keyframe_insert(data_path='location', frame=frame)
        action = self.arm.animation_data.action
        action[CLIP_FRAME_START_KEY] = 0.
        curves = {fc.array_index: fc for fc in iter_slot_fcurves(action, active_action_slot(self.arm))}
        for axis, curve in curves.items():
            curve.keyframe_points[0].interpolation = 'CONSTANT' if axis == 0 else 'LINEAR'
        for mode in ('FCURVE', 'DEPSGRAPH'):
            with self.subTest(mode=mode):
                clip = self.export(mode)
                track = next(t for t in clip.transform_tracks if t.path == 'Hips')
                stepped, _, smooth = track.position
                guard, jump = smooth[-2:]
                guard_frame = unpack('<f', pack('<f', guard.time))[0] * clip.sample_rate
                self.assertEqual(guard_frame, 65535.99609375)
                self.assertAlmostEqual(guard.value, curves[1].evaluate(guard_frame), delta=1e-4)
                for slope in (smooth[-3].out_slope, guard.in_slope, guard.out_slope, jump.in_slope):
                    self.assertAlmostEqual(slope, 24., delta=1e-4)
                self.assertEqual((stepped[-2].value, stepped[-2].out_slope), (0., float('inf')))
                self.assertEqual((stepped[-1].value, stepped[-1].in_slope), (-1., float('inf')))

        smooth_curve = curves[1]
        left, right = smooth_curve.keyframe_points
        left.interpolation = 'BEZIER'
        left.handle_right_type = right.handle_left_type = 'FREE'
        left.handle_right = (65535.25, 0.)
        right.handle_left = (65535.75, 1.)
        smooth_curve.update()
        for mode in ('FCURVE', 'DEPSGRAPH'):
            with self.subTest(bezier=mode):
                clip = self.export(mode)
                track = next(t for t in clip.transform_tracks if t.path == 'Hips')
                smooth = track.position[2]
                guard, jump = smooth[-2:]
                frame = guard.time * clip.sample_rate
                self.assertEqual(frame, 65535.99609375)
                self.assertAlmostEqual(guard.value, smooth_curve.evaluate(frame), delta=1e-4)
                self.assertAlmostEqual(evaluate_curve(smooth, 65535.75 / 24), smooth_curve.evaluate(65535.75), delta=1e-4)
                # The incoming handle at the last key is horizontal. The derivative at the guard
                # can be checked independently with a centered difference across adjacent Blender frames.
                step = 65536 - frame
                slope = 24 * (smooth_curve.evaluate(frame + step) - smooth_curve.evaluate(frame - step)) / (2 * step)
                for tangent in (guard.in_slope, guard.out_slope):
                    self.assertAlmostEqual(tangent, slope, delta=0.1)
                self.assertAlmostEqual(jump.in_slope, 0., delta=0.1)

    def test_empty_bone_scope_keeps_object_and_exported_shape_drivers(self):
        from dotanim.pipeline.track_codec import has_visual_animation
        from dotanim.platform.rig_inspector import inspect_armature

        self.key_location(self.spine)
        _, shape = self.make_face()
        rig = inspect_armature(self.arm)

        def visual(shapes=True):
            return has_visual_animation(self.arm, rig, relevant_bones=set(), include_blendshapes=shapes)

        self.assertFalse(visual())
        shape.driver_add('value').driver.expression = '0.5'
        self.scene.frame_set(1)
        self.assertTrue(visual())
        self.assertFalse(visual(False))
        self.arm.delta_scale.x = 2
        self.assertTrue(visual(False))
        self.arm.delta_scale.x = 1
        self.arm.driver_add('location', 0).driver.expression = '1'
        self.scene.frame_set(1)
        self.assertTrue(visual(False))
        self.arm.driver_remove('location', 0)
        parent = self.object('Moving parent')
        self.arm.parent = parent
        self.assertFalse(visual(False))
        self.key_location(parent)
        self.assertTrue(visual(False))

    def test_generic_auto_exports_static_object_deltas(self):
        from dotanim.pipeline.track_codec import has_visual_animation
        from dotanim.platform.rig_inspector import inspect_armature

        self.key_location(self.arm, end=1.)
        self.arm.keyframe_insert(data_path='scale', frame=1)
        self.arm.keyframe_insert(data_path='rotation_quaternion', frame=1)
        self.arm.keyframe_insert(data_path='rotation_euler', frame=1)
        defaults = {'delta_location': (0, 0, 0), 'delta_scale': (1, 1, 1),
                    'delta_rotation_quaternion': (1, 0, 0, 0), 'delta_rotation_euler': (0, 0, 0)}
        for mode, prop, value, field, axis, expected in (
            ('QUATERNION', 'delta_location', (2, 0, 0), 'position', 0, -2.),
            ('QUATERNION', 'delta_scale', (2, 1, 1), 'scale', 0, 2.),
            ('QUATERNION', 'delta_rotation_quaternion', (cos(.25), sin(.25), 0, 0), 'rotation', 3, cos(.25)),
            ('XYZ', 'delta_rotation_euler', (.5, 0, 0), 'rotation', 3, cos(.25)),
        ):
            with self.subTest(mode=mode, prop=prop):
                for name, default in defaults.items():
                    setattr(self.arm, name, default)
                self.arm.rotation_mode = mode
                setattr(self.arm, prop, value)
                track = next(track for track in self.export('AUTO').transform_tracks if not track.path)
                self.assertAlmostEqual(getattr(track, field)[axis][0].value, expected, places=5)

        self.arm.rotation_mode = 'QUATERNION'
        self.arm.delta_rotation_quaternion = (-1, 0, 0, 0)
        rig = inspect_armature(self.arm)
        self.assertFalse(has_visual_animation(self.arm, rig))  # Euler delta is inactive.
        self.arm.rotation_mode = 'AXIS_ANGLE'
        self.arm.delta_rotation_quaternion = (cos(.25), sin(.25), 0, 0)
        self.assertFalse(has_visual_animation(self.arm, rig))

    def test_export_ignores_keyed_rotation_from_inactive_bone_mode(self):
        self.spine.rotation_mode = 'QUATERNION'
        for frame, angle in ((1, 0.), (5, 1.57)):
            self.spine.rotation_quaternion = (cos(angle / 2), sin(angle / 2), 0, 0)
            self.spine.keyframe_insert(data_path='rotation_quaternion', frame=frame)
        self.key_location(self.spine)
        for mode, delta in (('AUTO', 0.), ('FCURVE', 0.), ('AUTO', 2.), ('DEPSGRAPH', 2.)):
            with self.subTest(evaluation=mode, delta=delta):
                self.arm.delta_location.x = delta
                self.spine.rotation_mode = 'QUATERNION'
                active, = self.export(mode).transform_tracks
                self.assert_fields(active, 'position', 'rotation')
                self.spine.rotation_mode = 'XYZ'
                self.spine.rotation_euler = (0, 0, 0)
                inactive, = self.export(mode).transform_tracks
                self.assert_fields(inactive, 'position')

    def test_inactive_rotations_do_not_extend_visual_grid_or_emit_root_rotation(self):
        self.key_location(self.arm)
        self.key_location(self.spine)
        for owner in (self.arm, self.spine):
            owner.rotation_mode = 'XYZ'
            owner.keyframe_insert(data_path='rotation_quaternion', frame=241)
        self.arm.keyframe_insert(data_path='delta_rotation_quaternion', frame=241)
        clip = self.export('DEPSGRAPH')
        self.assertEqual({track.path for track in clip.transform_tracks}, {'', 'Hips/Spine'})
        for track in clip.transform_tracks:
            self.assert_fields(track, 'position')
            self.assertAlmostEqual(track.position[0][-1].time, 4 / 24)
        self.assertAlmostEqual(clip.settings.stop_time, 4 / 24)

    def test_visual_root_round_trip_strips_static_delta_location(self):
        from dotanim.platform.action_io import active_action_slot, iter_slot_fcurves

        self.arm.delta_location.x = 2.
        self.key_location(self.arm, end=1.)
        clip = self.export('AUTO')
        root, = clip.transform_tracks
        self.assert_fields(root, 'position')
        self.assertAlmostEqual(root.position[0][0].value, -2.)
        self.assertAlmostEqual(root.position[0][-1].value, -3.)

        self.import_clip(clip)
        action = self.arm.animation_data.action
        slot = active_action_slot(self.arm)
        self.assertEqual({curve.data_path for curve in iter_slot_fcurves(action, slot)}, {'location'})
        for frame, expected in ((1, 2.), (5, 3.)):
            self.scene.frame_set(frame)
            self.assertAlmostEqual(self.arm.matrix_local.translation.x, expected)
        self.assertEqual(self.arm.delta_location.x, 2.)

    def test_visual_root_round_trip_strips_parent_inverse_and_deltas(self):
        from mathutils import Euler, Matrix, Quaternion

        parent = self.object('Parent')
        parent.rotation_euler = (.3, .5, -.2)
        self.arm.parent = parent
        self.arm.matrix_parent_inverse = Matrix.LocRotScale((1, -2, 3), Euler((.2, -.5, .4)), (2, 2, 2))
        self.arm.delta_location = (2, -1, 3)
        self.arm.delta_rotation_euler = (.3, -.2, .5)
        self.arm.delta_rotation_quaternion = Euler((.4, .5, -.6)).to_quaternion()
        self.arm.delta_scale = (2, .75, .5)
        for mode, channel in (('QUATERNION', 'rotation_quaternion'), ('ZYX', 'rotation_euler'),
                              ('AXIS_ANGLE', 'rotation_axis_angle')):
            with self.subTest(mode=mode):
                self.arm.animation_data_clear()
                self.arm.rotation_mode = mode
                before = []
                for frame, angle in ((1, .2), (5, .8)):
                    self.arm.location = (angle, 1, -2)
                    self.arm.scale = (1.1, angle + .5, 1.3)
                    self.arm.rotation_quaternion = Quaternion((0, 1, 0), angle)
                    self.arm.rotation_euler = (angle, .6, -.35)
                    self.arm.rotation_axis_angle = (angle, 0, 1, 0)
                    for path in ('location', channel, 'scale'):
                        self.arm.keyframe_insert(data_path=path, frame=frame)
                for frame in (1, 3, 5):
                    self.scene.frame_set(frame)
                    before.append(self.arm.matrix_local.copy())

                self.import_clip(self.export('DEPSGRAPH'))

                self.assertEqual(self.arm.rotation_mode, mode)
                for frame, expected in zip((1, 3, 5), before, strict=True):
                    self.scene.frame_set(frame)
                    for row, expected_row in zip(self.arm.matrix_local, expected, strict=True):
                        for value, expected_value in zip(row, expected_row, strict=True):
                            self.assertAlmostEqual(value, expected_value, places=5)

    def test_auto_exports_child_inheritance_compensation(self):
        hips = self.arm.pose.bones['Hips']
        hips.rotation_mode = 'QUATERNION'
        for frame, half_angle, scale in ((1, 0., 1.), (5, pi / 4, 2.)):
            hips.rotation_quaternion = (cos(half_angle), 0, 0, sin(half_angle))
            hips.scale = (scale,) * 3
            hips.keyframe_insert(data_path='rotation_quaternion', frame=frame)
            hips.keyframe_insert(data_path='scale', frame=frame)
        self.assertEqual({track.path for track in self.export('AUTO').transform_tracks}, {'Hips'})

        self.spine.bone.use_inherit_rotation = False
        child = next(track for track in self.export('AUTO').transform_tracks if track.path == 'Hips/Spine')
        rotation_dot = sum(axis[0].value * axis[-1].value for axis in child.rotation)
        self.assertAlmostEqual(abs(rotation_dot), cos(pi / 4), places=5)

        self.spine.bone.use_inherit_rotation = True
        self.spine.bone.inherit_scale = 'NONE'
        child = next(track for track in self.export('AUTO').transform_tracks if track.path == 'Hips/Spine')
        for axis in child.scale:
            self.assertAlmostEqual(axis[0].value, 1., places=5)
            self.assertAlmostEqual(axis[-1].value, .5, places=5)

    def test_auto_samples_child_with_local_location_disabled(self):
        from dotanim.pipeline.generic_pipeline import use_visual_export
        from dotanim.platform.rig_inspector import inspect_armature

        self.key_location(self.spine)
        rig = inspect_armature(self.arm)
        action = self.arm.animation_data.action
        self.assertFalse(use_visual_export('AUTO', self.arm, rig, action))
        self.spine.bone.use_local_location = False
        self.assertTrue(use_visual_export('AUTO', self.arm, rig, action))
        auto, = self.export('AUTO').transform_tracks
        visual, = self.export('DEPSGRAPH').transform_tracks
        self.assertEqual(auto.position, visual.position)

    def test_facial_import_resets_unkeyed_shapes_and_rolls_back_on_failure(self):
        from dotanim.pipeline.generic_pipeline import import_generic_clip
        from dotanim.pipeline import clip_switcher

        face, smile = self.make_face()
        blink = face.shape_key_add(name='Blink')
        keys = face.data.shape_keys
        clips = [AnimClipIR(name, sample_rate=24, float_tracks=[
            FloatTrack(face.name, f'blendShape.{name}', 137, [Keyframe(0, 0), Keyframe(1, 100)]),
        ]) for name in ('Smile', 'Blink')]
        previous = import_generic_clip(clips[0], self.arm)
        previous_key_action = keys.animation_data.action
        self.scene.frame_set(25)
        smile.slider_min = .25
        real_reset = clip_switcher.reset_shapekey_values

        def fail_after_shape_reset(*args, **kwargs):
            real_reset(*args, **kwargs)
            raise RuntimeError('Injected facial import failure')

        old_actions = tuple(bpy.data.actions.keys())
        with patch.object(clip_switcher, 'reset_shapekey_values', side_effect=fail_after_shape_reset):
            with self.assertRaisesRegex(RuntimeError, 'Injected facial import failure'):
                import_generic_clip(clips[1], self.arm)
        self.assertEqual(tuple(bpy.data.actions.keys()), old_actions)
        self.assertEqual(self.arm.animation_data.action, previous)
        self.assertEqual(keys.animation_data.action, previous_key_action)
        self.assertEqual((smile.value, smile.slider_min), (1., .25))

        import_generic_clip(clips[1], self.arm)
        self.assertEqual((smile.value, smile.slider_min), (.25, .25))
        self.scene.frame_set(25)
        self.assertAlmostEqual(blink.value, 1.)
        self.assertEqual(smile.value, .25)

    def test_bone_only_clips_detach_previous_shape_key_action(self):
        from dotanim.platform.action_io import active_action_slot

        face, smile = self.make_face()
        keys = face.data.shape_keys
        _, manual_smile = self.make_face()
        manual_smile.value = .5
        shape = FloatTrack(face.name, 'blendShape.Smile', 137, [Keyframe(0, 0), Keyframe(1, 100)])
        position = tuple([Keyframe(0, 0), Keyframe(1, value)] for value in (1, 0, 0))
        clips = (
            AnimClipIR('Bone Only', transform_tracks=[TransformTrack('Hips', position=position)]),
            AnimClipIR('Human Only', ClipType.HUMANOID,
                       float_tracks=[FloatTrack('', 'RootT.x', 95, position[0])]),
        )
        for clip in clips:
            with self.subTest(clip=clip.name):
                self.import_clip(AnimClipIR('Face', sample_rate=24, float_tracks=[shape]))
                previous = keys.animation_data.action
                self.assertIsNotNone(previous)
                self.scene.frame_set(25)
                self.assertAlmostEqual(smile.value, 1.)
                self.import_clip(clip)
                self.assertIsNone(keys.animation_data.action)
                self.assertIsNone(active_action_slot(keys))
                self.assertIn(previous.name, bpy.data.actions)
                self.assertEqual(smile.value, 0.)
                self.assertEqual(manual_smile.value, .5)
                self.scene.frame_set(1)
                evaluated = face.evaluated_get(context.evaluated_depsgraph_get())
                self.assertEqual(evaluated.data.shape_keys.key_blocks['Smile'].value, 0.)

    def test_import_blendshapes_widens_slider_bounds_for_evaluated_weights(self):
        face, block = self.make_face()
        for lo, hi, expected in ((-50, 150, (-.5, 1.5)), (-2000, 2000, (-10., 10.))):
            with self.subTest(weights=(lo, hi)):
                track = FloatTrack(face.name, 'blendShape.Smile', 137, [Keyframe(0, lo), Keyframe(1, hi)])
                self.import_clip(AnimClipIR('Wide Weights', sample_rate=24, float_tracks=[track]))
                self.assertEqual((block.slider_min, block.slider_max), expected)
                for frame, value in zip((1, 25), expected, strict=True):
                    self.scene.frame_set(frame)
                    evaluated = face.evaluated_get(context.evaluated_depsgraph_get())
                    self.assertAlmostEqual(evaluated.data.shape_keys.key_blocks['Smile'].value, value)

    def test_import_blendshapes_accounts_for_tangent_overshoot(self):
        face, block = self.make_face()
        for slope, weighted, expected in ((800, False, 2.), (-800, False, -2.), (800, True, 3.)):
            with self.subTest(slope=slope, weighted=weighted):
                block.slider_min, block.slider_max = 0., 1.
                keys = [Keyframe(0, 0, out_slope=slope, weighted_mode=2 if weighted else 0, out_weight=.5),
                        Keyframe(1, 0, in_slope=-slope, weighted_mode=1 if weighted else 0, in_weight=.5)]
                track = FloatTrack(face.name, 'blendShape.Smile', 137, keys)
                self.import_clip(AnimClipIR('Overshoot', sample_rate=24, float_tracks=[track]))
                self.assertAlmostEqual(block.slider_max if slope > 0 else block.slider_min, expected)
                self.scene.frame_set(13)
                evaluated = face.evaluated_get(context.evaluated_depsgraph_get())
                self.assertAlmostEqual(evaluated.data.shape_keys.key_blocks['Smile'].value, expected, places=5)

    def test_shape_only_import_uses_shape_action_frame_range(self):
        from dotanim.platform.action_io import action_frame_range

        face, _ = self.make_face()
        track = FloatTrack(face.name, 'blendShape.Smile', 137, [Keyframe(0, 0), Keyframe(1, 100)])
        source = self.directory / 'shape_only.anim'
        write_anim_file(AnimClipIR('Shape Only', sample_rate=24, float_tracks=[track]), source)

        result = import_anim_file(source, self.arm, scene_fps=24,
                                  options=ImportOptions(frame_start=100, set_frame_range=True))

        self.assertEqual(action_frame_range(result.action), (100., 124.))
        self.assertEqual(result.frame_range, (100, 124))

    def test_pick_bone_mirror_uses_current_event_or_explicit_property(self):
        from dotanim.ui.ops_mapping import DOTANIM_OT_pick_active_bone_for_slot

        operator = DOTANIM_OT_pick_active_bone_for_slot
        self.assertTrue(bpy.ops.dotanim.pick_active_bone_for_slot.get_rna_type().properties['mirror'].is_skip_save)
        for explicit, previous, shift, expected in (
            (False, True, False, False), (False, False, True, True),
            (True, True, False, True), (True, False, True, False),
        ):
            with self.subTest(explicit=explicit, previous=previous, shift=shift):
                fake = SimpleNamespace(
                    mirror=previous,
                    properties=SimpleNamespace(is_property_set=lambda name: explicit and name == 'mirror'),
                    execute=lambda context: {'FINISHED'},
                )
                self.assertEqual(operator.invoke(fake, context, SimpleNamespace(shift=shift)), {'FINISHED'})
                self.assertIs(fake.mirror, expected)

    def test_muted_action_group_exports_no_motion(self):
        from dotanim.platform.action_io import active_action_slot, iter_slot_fcurves

        hips = self.arm.pose.bones['Hips']
        for frame, value in ((1, 0.), (5, 2.)):
            hips.location.x = value
            hips.keyframe_insert(data_path='location', index=0, frame=frame, group='Hips')
        action = self.arm.animation_data.action
        curve, = iter_slot_fcurves(action, active_action_slot(self.arm))
        self.scene.frame_set(1)
        curve.group.mute = True
        self.assertFalse(curve.mute)
        for mode in ('AUTO', 'FCURVE', 'DEPSGRAPH'):
            with self.subTest(mode=mode):
                # Empty clips may only be published to new files. Each mode is independent.
                self.assertFalse(self.export(mode, f'Muted-{mode}.anim').transform_tracks)
                self.assertFalse(curve.mute)
                self.assertTrue(curve.group.mute)

    def test_transform_and_shape_infinity_round_trip(self):
        face, smile = self.make_face()
        position = ([Keyframe(0, 0, out_slope=4), Keyframe(1, 4, in_slope=4)],
                    *([Keyframe(0, 0), Keyframe(1, 0)] for _ in range(2)))
        scale = tuple([Keyframe(0, 1), Keyframe(2, 1)] for _ in range(3))
        weights = [Keyframe(0, 0, out_slope=80), Keyframe(1, 80, in_slope=80)]
        # Unity 6000.6.11f1 AnimationCurve.Evaluate at a quarter period past the last key.
        # The noncanonical 4 retains DotAnim's historical mirror behavior.
        for code, quarter in ((0, 0.75), (1, 0.25), (3, 0.25), (4, 0.75)):
            with self.subTest(code=code):
                tracks = [TransformTrack(path, position=position, scale=scale,
                                         section_meta={'position': (code, code, 4)}) for path in ('Hips', '')]
                self.import_clip(AnimClipIR('Infinity', ClipType.GENERIC, 24, tracks, [
                    FloatTrack(face.name, 'blendShape.Smile', 137, weights, code, code),
                ], settings=ClipSettings(stop_time=2.)))
                checks = ((-0.25, 1 - quarter), (1.25, quarter), (1.5, 0.5))
                for time, fraction in checks:
                    self.scene.frame_set(int(1 + 24 * time))
                    self.assertAlmostEqual(self.arm.pose.bones['Hips'].location.x, -4. * fraction, places=4)
                    self.assertAlmostEqual(self.arm.location.x, -4. * fraction, places=4)
                    self.assertAlmostEqual(smile.value, 0.8 * fraction, places=5)
                for mode in ('AUTO', 'FCURVE', 'DEPSGRAPH'):
                    with self.subTest(mode=mode):
                        result = self.export(mode)
                        self.assertAlmostEqual(result.settings.stop_time, 2.)
                        self.assertEqual({track.path for track in result.transform_tracks}, {'Hips', ''})
                        shape, = result.float_tracks
                        self.assertEqual((shape.pre_infinity, shape.post_infinity), (code, code))
                        self.assertEqual(len(shape.keyframes), 2)
                        self.assertAlmostEqual(shape.keyframes[-1].time, 1.)
                        for track in result.transform_tracks:
                            pre, post, _ = track.curve_meta('position')
                            self.assertEqual((pre, post), (code, code))
                            self.assertAlmostEqual(track.position[0][-1].time, 1.)
                            for time, fraction in checks:
                                self.assertAlmostEqual(evaluate_curve(track.position[0], time, pre, post), 4. * fraction, places=4)
                                self.assertAlmostEqual(evaluate_curve(shape.keyframes, time, code, code), 80. * fraction, places=4)

    def make_location_curve(self):
        from dotanim.platform.action_io import active_action_slot, iter_slot_fcurves

        self.key_location(self.arm)
        action = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        curve, = iter_slot_fcurves(action, active_action_slot(self.arm))
        return curve

    def test_mixed_cycle_directions_and_source_spelling(self):
        from dotanim.pipeline.curve_infinity import apply_curve_infinity, curve_infinity

        curve = self.make_location_curve()
        apply_curve_infinity(curve, (3, 4))
        modifier, = curve.modifiers
        self.assertEqual(modifier.name, 'DotAnim Cycles 3/4')
        self.assertEqual(curve_infinity(curve), (3, 4))
        curve.modifiers.remove(modifier)
        for codes, modes in (
            ((0, 1), ('MIRROR', 'REPEAT')), ((1, 0), ('REPEAT', 'MIRROR')),
            ((3, 0), ('REPEAT', 'MIRROR')), ((1, 4), ('REPEAT', 'MIRROR')),
            ((2, 1), ('NONE', 'REPEAT')), ((0, 2), ('MIRROR', 'NONE')),
        ):
            with self.subTest(codes=codes):
                apply_curve_infinity(curve, codes)
                modifier, = curve.modifiers
                self.assertEqual((modifier.mode_before, modifier.mode_after), modes)
                self.assertEqual(modifier.name, f'DotAnim Cycles v2 {codes[0]}/{codes[1]}')
                self.assertEqual(curve_infinity(curve), codes)
                modifier.mode_after = 'NONE'
                self.assertEqual(curve_infinity(curve), (codes[0], 2))
                curve.modifiers.remove(modifier)

    def test_source_cycle_edits_and_reimport(self):
        from dotanim.platform.action_io import active_action_slot, iter_slot_fcurves

        position = tuple([Keyframe(0, 0), Keyframe(1, 1)] for _ in range(3))
        source = TransformTrack('', position=position, section_meta={'position': (0, 1, 4)})
        self.import_clip(AnimClipIR('Mixed cycles', ClipType.GENERIC, 24, [source], settings=ClipSettings(stop_time=1)))
        track, = self.export('FCURVE').transform_tracks
        self.assertEqual(track.curve_meta('position')[:2], (0, 1))
        action = self.arm.animation_data.action
        for curve in iter_slot_fcurves(action, active_action_slot(self.arm)):
            if curve.data_path == 'location':
                modifier, = curve.modifiers
                self.assertEqual(modifier.name, 'DotAnim Cycles v2 0/1')
                self.assertEqual((modifier.mode_before, modifier.mode_after), ('MIRROR', 'REPEAT'))
                modifier.mode_after = 'MIRROR'
        track, = self.export('FCURVE').transform_tracks
        self.assertEqual(track.curve_meta('position')[:2], (0, 0))
        path = self.directory / 'input.anim'
        self.assertEqual(bpy.ops.dotanim.import_clip(filepath=str(path), use_clip_fps=True), {'FINISHED'})
        track, = self.export('FCURVE').transform_tracks
        self.assertEqual(track.curve_meta('position')[:2], (0, 1))

    def test_legacy_cycle_labels_preserve_historical_encoding_after_edits(self):
        from dotanim.pipeline.curve_infinity import curve_infinity

        curve = self.make_location_curve()
        modifier = curve.modifiers.new('CYCLES')
        for pre, post in ((3, 4), (0, 4), (3, 1)):
            with self.subTest(pre=pre, post=post):
                modifier.name = f'DotAnim Cycles {pre}/{post}'
                modifier.mode_before, modifier.mode_after = 'REPEAT', 'MIRROR'
                self.assertEqual(curve_infinity(curve), (pre, post))
                track, = self.export('FCURVE').transform_tracks
                self.assertEqual(track.curve_meta('position')[:2], (pre, post))
                modifier.mode_after = 'NONE'
                self.assertEqual(curve_infinity(curve), (pre, 2))
                modifier.mode_before, modifier.mode_after = 'NONE', 'MIRROR'
                self.assertEqual(curve_infinity(curve), (2, post))
                modifier.mode_before = 'MIRROR'
                self.assertEqual(curve_infinity(curve), (1, post))
                modifier.mode_after = 'REPEAT'
                self.assertEqual(curve_infinity(curve), (1, 0))
                track, = self.export('FCURVE').transform_tracks
                self.assertEqual(track.curve_meta('position')[:2], (1, 0))
                self.assertEqual(modifier.name, f'DotAnim Cycles {pre}/{post}')

    def test_unmarked_cycles_keep_historical_encoding(self):
        # Older imports and artist-authored Cycles look identical. Reimporting
        # the original source supplies the v2 label needed for canonical edits.
        curve = self.make_location_curve()
        modifier = curve.modifiers.new('CYCLES')
        name = modifier.name
        for modes, codes in (
            (('REPEAT', 'REPEAT'), (0, 0)), (('MIRROR', 'MIRROR'), (1, 1)),
            (('REPEAT', 'MIRROR'), (0, 1)), (('MIRROR', 'REPEAT'), (1, 0)),
        ):
            with self.subTest(modes=modes):
                modifier.mode_before, modifier.mode_after = modes
                track, = self.export('FCURVE').transform_tracks
                self.assertEqual(track.curve_meta('position')[:2], codes)
                self.assertEqual((modifier.mode_before, modifier.mode_after), modes)
                self.assertEqual(modifier.name, name)
        for name in ('Artist', 'DotAnim Cycles v2 0/1.001', 'DotAnim Cycles v2 0/9', 'DotAnim Cycles v3 0/1'):
            with self.subTest(name=name):
                modifier.name = name
                modifier.mode_before, modifier.mode_after = 'MIRROR', 'REPEAT'
                track, = self.export('FCURVE').transform_tracks
                self.assertEqual(track.curve_meta('position')[:2], (1, 0))
                self.assertEqual(modifier.name, name)

    def test_shape_crop_samples_blender_cycles_and_full_export_preserves_codes(self):
        from dotanim.platform.action_io import active_action_slot, iter_slot_fcurves

        face, smile = self.make_face()
        weights = [Keyframe(.125, 0, out_slope=100), Keyframe(1.125, 100, in_slope=100)]
        shape = FloatTrack(face.name, 'blendShape.Smile', 137, weights, 0, 1)
        self.import_clip(AnimClipIR('Shape cycles', ClipType.GENERIC, 60, float_tracks=[shape],
                                    settings=ClipSettings(stop_time=1.5)))
        action = self.arm.animation_data.action
        keys = face.data.shape_keys
        curve, = iter_slot_fcurves(keys.animation_data.action, active_action_slot(keys))
        modifier, = curve.modifiers
        self.assertEqual(modifier.name, 'DotAnim Cycles v2 0/1')

        def export(name, frame_range=None, mode='AUTO'):
            target = self.directory / name
            options = ExportOptions(frame_range=frame_range, evaluation_mode=mode, preserve_imported_paths=True)
            export_anim_file(action, self.arm, target, scene=self.scene, options=options, update_source_link=False)
            clip = parse_anim_file(target)
            self.assertEqual(clip.sample_rate, 60)
            track, = clip.float_tracks
            return track

        for label, before, after, codes in (
            ('DotAnim Cycles v2 0/1', 'MIRROR', 'REPEAT', (0, 1)),
            ('DotAnim Cycles v2 0/1', 'REPEAT', 'MIRROR', (1, 0)),
            ('Cycles', 'REPEAT', 'REPEAT', (0, 0)),
            ('Cycles', 'MIRROR', 'MIRROR', (1, 1)),
            ('DotAnim Cycles 3/1', 'REPEAT', 'MIRROR', (3, 1)),
            ('DotAnim Cycles 4/0', 'MIRROR', 'REPEAT', (4, 0)),
        ):
            with self.subTest(label=label, codes=codes):
                modifier.name = label
                modifier.mode_before, modifier.mode_after = before, after
                self.scene.frame_set(1)
                pre = smile.value
                self.scene.frame_set(83, subframe=.5)  # 1.375 s, a quarter period past the last key.
                post = smile.value
                self.assertAlmostEqual(pre, .875 if before == 'REPEAT' else .125, places=5)
                self.assertAlmostEqual(post, .25 if after == 'REPEAT' else .75, places=5)
                for mode in ('AUTO', 'DEPSGRAPH'):
                    cropped = export('crop.anim', (1, 91), mode)
                    self.assertEqual((cropped.pre_infinity, cropped.post_infinity), (2, 2))
                    self.assertEqual(len(cropped.keyframes), 93 + (before == 'REPEAT') + (after == 'REPEAT'))
                    for time, expected in ((.125, 0.), (1.125, 0. if after == 'REPEAT' else 100.)):
                        self.assertEqual(evaluate_curve(cropped.keyframes, time), expected)
                    if before == 'REPEAT':
                        self.assertGreater(evaluate_curve(cropped.keyframes, .125 - 1e-5), 99.9)
                    if after == 'REPEAT':
                        self.assertGreater(evaluate_curve(cropped.keyframes, 1.125 - 1e-5), 99.9)
                    self.assertAlmostEqual(evaluate_curve(cropped.keyframes, 0.), 100 * pre, places=3)
                    self.assertAlmostEqual(evaluate_curve(cropped.keyframes, 1.375), 100 * post, places=3)

                full = export('full.anim')
                self.assertEqual((full.pre_infinity, full.post_infinity), codes)
                self.assertEqual([(k.time, k.value) for k in full.keyframes], [(.125, 0.), (1.125, 100.)])
                self.assertEqual(modifier.name, label)

    def test_visual_range_preserves_subframe_cycle_turns_and_jumps(self):
        from math import inf
        from dotanim.platform.action_io import active_action_slot, iter_slot_fcurves

        position = tuple([Keyframe(.125, 0, out_slope=1), Keyframe(1.125, 1, in_slope=1)] for _ in range(3))
        track = TransformTrack('', position=position, pre_infinity=0, post_infinity=1)
        self.import_clip(AnimClipIR('Visual cycles', ClipType.GENERIC, 60, [track]))
        action = self.arm.animation_data.action
        target = self.directory / 'visual-crop.anim'
        for pre, post in ((0, 1), (1, 0)):
            with self.subTest(pre=pre, post=post):
                for curve in iter_slot_fcurves(action, active_action_slot(self.arm)):
                    if curve.data_path == 'location':
                        modifier, = curve.modifiers
                        modifier.mode_before = 'REPEAT' if pre else 'MIRROR'
                        modifier.mode_after = 'REPEAT' if post else 'MIRROR'
                options = ExportOptions(evaluation_mode='DEPSGRAPH', frame_range=(1, 91))
                export_anim_file(action, self.arm, target, options=options, update_source_link=False)
                result, = parse_anim_file(target).transform_tracks
                axis = result.position[0]
                for time, expected in ((0., .875 if pre else .125), (.125, 0.),
                                       (1.125, 0. if post else 1.), (1.375, .25 if post else .75)):
                    self.assertAlmostEqual(evaluate_curve(axis, time), expected, places=5)
                seam = 1.125 if post else .125
                self.assertGreater(evaluate_curve(axis, seam - 1e-5), .999)
                self.assertEqual(next(key.in_slope for key in axis if key.time == seam), inf)

    def test_elastic_blendshape_and_held_segment(self):
        from math import inf
        from dotanim.pipeline.curve_export import encode_scalar_fcurve
        from dotanim.platform.action_io import active_action_slot, iter_slot_fcurves

        face, smile = self.make_face()
        for frame, value in ((1, 0.), (11, 1.), (14, .25)):
            smile.value = value
            smile.keyframe_insert('value', frame=frame)
        shapes = face.data.shape_keys
        curve, = iter_slot_fcurves(shapes.animation_data.action, active_action_slot(shapes))
        curve.keyframe_points[0].interpolation = 'ELASTIC'
        curve.keyframe_points[0].easing = 'EASE_OUT'
        curve.keyframe_points[1].interpolation = 'CONSTANT'
        curve.update()
        keys = encode_scalar_fcurve(curve, 24, 1, scale=.01)
        for i in range(10):
            frame = 1.5 + i
            actual = evaluate_curve(keys, (frame - 1) / 24)
            self.assertAlmostEqual(actual, 100 * curve.evaluate(frame), delta=1.)
        self.assertEqual(keys[-2].out_slope, inf)
        self.assertEqual(keys[-1].in_slope, inf)
        for frame in (11., 11.5, 12.25, 13.5, 13.9999):
            self.assertAlmostEqual(evaluate_curve(keys, (frame - 1) / 24), 100.)
        self.assertEqual(keys[-1].value, 25.)

    def test_scalar_bezier_respects_explicit_range(self):
        from dotanim.pipeline.curve_export import encode_scalar_fcurve

        curve = self.make_location_curve()
        for key in curve.keyframe_points:
            key.interpolation = 'BEZIER'
        curve.update()
        original = encode_scalar_fcurve(curve, 24, 1)
        self.assertEqual(len(original), 2)
        self.assertEqual(encode_scalar_fcurve(curve, 24, 1, frame_range=(0, 6)), original)
        for motion in (False, True):
            keys = encode_scalar_fcurve(curve, 24, 1, frame_range=(1.5, 4.25),
                                        bake_modifiers=motion, humanoid_motion=motion)
            self.assertEqual((keys[0].time, keys[-1].time), (.5 / 24, 3.25 / 24))
            for frame in (1.5, 1.75, 2.4, 3.5, 4.25):
                self.assertAlmostEqual(evaluate_curve(keys, (frame - 1) / 24), curve.evaluate(frame), delta=1e-4)

    def test_scalar_fallback_keeps_authored_subframe_over_colliding_tick(self):
        from dotanim.core.math_utils import float32
        from dotanim.pipeline.curve_export import encode_scalar_fcurve

        curve = self.make_location_curve()
        curve.keyframe_points[0].co.x = 26.
        curve.keyframe_points[1].co.x = 28.
        curve.update()
        subframe = 27.000001907348633
        curve.keyframe_points.insert(subframe, 1.)
        for point in curve.keyframe_points:
            point.interpolation = 'LINEAR'
        curve.modifiers.new('GENERATOR').use_additive = True
        # Only the shifted origin makes the tick and the next Blender float coincide in Unity.
        for start, frames in ((1., [26., subframe, 28.]), (0., [26., 27., subframe, 28.])):
            for motion in (False, True):
                with self.subTest(start=start, motion=motion):
                    keys = encode_scalar_fcurve(curve, 24., start, bake_modifiers=motion, humanoid_motion=motion)
                    times = [key.time for key in keys]
                    self.assertEqual(times, [(frame - start) / 24 for frame in frames])
                    self.assertEqual(len(times), len(set(map(float32, times))))

    def test_scalar_fallback_preserves_step_with_animated_modifier(self):
        from math import inf, isfinite
        from dotanim.pipeline.curve_export import encode_scalar_fcurve

        curve = self.make_location_curve()
        curve.keyframe_points.insert(2.5, 1.).interpolation = 'LINEAR'
        curve.keyframe_points[0].interpolation = 'CONSTANT'
        generator = curve.modifiers.new('GENERATOR')
        generator.use_additive = True
        generator.coefficients = (1., .25)
        keys = encode_scalar_fcurve(curve, 24., 1., scale=.5)
        jump = next(i for i, key in enumerate(keys) if key.time == 1.5 / 24)
        self.assertEqual(keys[jump - 1].out_slope, inf)
        self.assertEqual(keys[jump].in_slope, inf)
        self.assertTrue(isfinite(keys[jump].out_slope))
        for frame in (1.5, 2.25, 2.49, 2.5, 2.75, 4.5):
            with self.subTest(frame=frame):
                self.assertAlmostEqual(evaluate_curve(keys, (frame - 1) / 24), curve.evaluate(frame) / .5, places=5)

    def test_scalar_fallback_bakes_cycle_seams_and_reflected_steps(self):
        from math import inf, isfinite
        from dotanim.core.math_utils import float32
        from dotanim.pipeline.curve_export import encode_scalar_fcurve

        curve = self.make_location_curve()
        curve.keyframe_points.insert(2.5, 1.).interpolation = 'LINEAR'
        curve.keyframe_points[0].interpolation = 'CONSTANT'
        cycles = curve.modifiers.new('CYCLES')
        cycles.mode_before, cycles.mode_after = 'MIRROR', 'REPEAT'
        source = encode_scalar_fcurve(curve, 60., 0., bake_modifiers=True)
        self.assertEqual(source[-1].value, 2.)
        self.assertTrue(isfinite(source[-1].in_slope))
        keys = encode_scalar_fcurve(curve, 60., 0., frame_range=(-3., 9.), bake_modifiers=True, humanoid_motion=True)
        times = [float32(key.time) for key in keys]
        self.assertEqual(times, sorted(set(times)))
        for frame, after in ((-.5, 0.), (2.5, 1.), (5., 0.), (6.5, 1.), (9., 0.)):
            with self.subTest(frame=frame):
                self.assertEqual(next(key.in_slope for key in keys if key.time == frame / 60), inf)
                self.assertAlmostEqual(evaluate_curve(keys, (frame - .01) / 60), curve.evaluate(frame - .01), places=5)
                self.assertAlmostEqual(evaluate_curve(keys, frame / 60), after, places=5)
        self.assertTrue(isfinite(next(key.in_slope for key in keys if key.time == 1 / 60)))
        single, = encode_scalar_fcurve(curve, 60., 0., frame_range=(9., 9.), bake_modifiers=True)
        self.assertEqual((single.time, single.value), (9 / 60, 0.))

    def test_scalar_fallback_detects_limited_cycles_in_modifier_stack(self):
        from math import inf, isfinite
        from dotanim.pipeline.curve_export import encode_scalar_fcurve

        curve = self.make_location_curve()
        curve.keyframe_points[0].interpolation = 'LINEAR'
        cycles = curve.modifiers.new('CYCLES')
        cycles.cycles_after = 1
        generator = curve.modifiers.new('GENERATOR')
        generator.use_additive = True
        generator.coefficients = (3., 0.)
        keys = encode_scalar_fcurve(curve, 24., 1., frame_range=(-4., 14.))
        for frame in (-3., 1., 5.):
            with self.subTest(frame=frame):
                time = (frame - 1) / 24
                self.assertEqual(next(key.in_slope for key in keys if key.time == time), inf)
                self.assertAlmostEqual(evaluate_curve(keys, time - .01 / 24), 4.995, places=5)
                self.assertAlmostEqual(evaluate_curve(keys, time), 3., places=5)
        for frame in (9., 13.):
            endpoint = next(key for key in keys if key.time == (frame - 1) / 24)
            self.assertTrue(isfinite(endpoint.in_slope))
            self.assertEqual(endpoint.value, 5.)

    def test_sampled_grid_projects_reflected_holds_and_loop_endpoints(self):
        from math import inf
        from dotanim.pipeline.curve_export import encode_scalar, sampled_range_grid

        curve = self.make_location_curve()
        curve.keyframe_points.insert(2.5, 2.)
        for point in curve.keyframe_points:
            point.interpolation = 'CONSTANT'
        modifier = curve.modifiers.new('CYCLES')
        modifier.mode_before = 'MIRROR'
        modifier.mode_after = 'REPEAT'
        grid = sampled_range_grid([curve], -4., 9., 60., 60., start=0.)
        keys = encode_scalar(grid, [curve.evaluate(frame) for frame in grid.probes], 60., 0.)
        for frame, before, after in ((-.5, 2., 0.), (2.5, 0., 2.), (5., 2., 0.), (6.5, 0., 2.), (9., 2., 0.)):
            with self.subTest(frame=frame):
                self.assertEqual(evaluate_curve(keys, (frame - .01) / 60), before)
                self.assertEqual(evaluate_curve(keys, frame / 60), after)
                self.assertEqual(next(key.in_slope for key in keys if key.time == frame / 60), inf)

    def test_crop_samples_mixed_axis_cycles_with_identical_export_codes(self):
        from dotanim.platform.action_io import active_action_slot, iter_slot_fcurves

        position = tuple([Keyframe(0, 0, out_slope=1), Keyframe(1, 1, in_slope=1)] for _ in range(3))
        source = TransformTrack('', position=position, pre_infinity=0, post_infinity=0)
        self.import_clip(AnimClipIR('Mixed axes', ClipType.GENERIC, 60, [source]))
        action = self.arm.animation_data.action
        for curve in iter_slot_fcurves(action, active_action_slot(self.arm)):
            if curve.data_path == 'location' and curve.array_index == 0:
                modifier, = curve.modifiers
                modifier.name = 'Cycles'
                modifier.mode_before = modifier.mode_after = 'REPEAT'
        options = ExportOptions(evaluation_mode='FCURVE', frame_range=(1, 91))
        result = export_anim_file(action, self.arm, self.directory / 'axes.anim', options=options,
                                  update_source_link=False)
        track, = result.clip.transform_tracks
        for axis, expected in zip(track.position, (.25, .75, .75), strict=True):
            self.assertAlmostEqual(evaluate_curve(axis, 1.25), expected, places=4)

    def test_staggered_transform_channels_sample_their_own_intervals(self):
        x = [Keyframe(0, 0, out_slope=4), Keyframe(1, 4, in_slope=4)]
        y = [Keyframe(0, 0, out_slope=2), Keyframe(2, 4, in_slope=2)]
        for code in (0, 1):
            with self.subTest(code=code):
                self.import_clip(AnimClipIR('Staggered', ClipType.GENERIC, 24, float_tracks=[
                    FloatTrack('Hips', 'm_LocalPosition.x', 4, x, post_infinity=code),
                    FloatTrack('Hips', 'm_LocalPosition.y', 4, y, post_infinity=code),
                ], settings=ClipSettings(stop_time=3.)))
                track, = self.export('AUTO').transform_tracks
                for time in (1.25, 1.5, 2.5):
                    self.scene.frame_set(int(1 + 24 * time))
                    expected = evaluate_curve(x, time, post_infinity=code)
                    self.assertAlmostEqual(self.arm.pose.bones['Hips'].location.x, -expected, places=4)
                    self.assertAlmostEqual(evaluate_curve(track.position[0], time), expected, places=4)

    def test_translated_parent_inverse_keeps_root_position_only(self):
        from mathutils import Matrix

        self.arm.parent = self.object('Parent')
        self.arm.matrix_parent_inverse = Matrix.Translation((3., 0., 0.))
        self.key_location(self.arm)
        for mode in ('AUTO', 'FCURVE', 'DEPSGRAPH'):
            with self.subTest(mode=mode):
                root, = self.export(mode).transform_tracks
                self.assertEqual(root.path, '')
                self.assert_fields(root, 'position')
                self.assertAlmostEqual(root.position[0][0].value, -3.)
                self.assertAlmostEqual(root.position[0][-1].value, -5.)

    def test_external_avatar_custom_limit(self):
        path = self.directory / 'external.fbx.meta'
        path.write_text('''ModelImporter:
  humanDescription:
    human:
    - boneName: Hips
      humanName: Hips
    - boneName: Spine
      humanName: Spine
      limit:
        min: {x: -15, y: -25, z: -35}
        max: {x: 20, y: 30, z: 40}
        value: {x: 1, y: 2, z: 3}
        length: 0.25
        modified: 1
    skeleton:
    - name: Spine
      parentName: Hips
      position: {x: 0, y: 1, z: 0}
      rotation: {w: 1, x: 0, y: 0, z: 0}
      scale: {x: 1, y: 1, z: 1}
''', encoding='utf-8')
        self.assertEqual(bpy.ops.dotanim.load_meta_mapping(filepath=str(path)), {'FINISHED'})
        self.assertEqual(self.arm.dotanim_settings.calibration_source, 'EXTERNAL_AVATAR')
        from dotanim.pipeline.humanoid_calibration import stored_avatar_description
        description = stored_avatar_description(self.arm)
        self.assertEqual(description.limits['Spine'].min, (-15., -25., -35.))
        self.assertIs(description.limits['Spine'].modified, True)
        self.assertEqual(description.skeleton['Spine'].rotation, (1., 0., 0., 0.))
        muscle = 'Spine Front-Back'
        self.import_clip(AnimClipIR('Bend', ClipType.HUMANOID, 24, float_tracks=[
            FloatTrack('', muscle, 95, [Keyframe(0, 0), Keyframe(0.5, 0.6)])]))
        for mode in ('FCURVE', 'DEPSGRAPH'):
            with self.subTest(mode=mode):
                result = self.export(mode)
                self.assertEqual(result.clip_type, ClipType.HUMANOID)
                keys = next(track.keyframes for track in result.float_tracks if track.attribute == muscle)
                self.assertAlmostEqual(keys[0].value, 0., places=5)
                self.assertAlmostEqual(keys[-1].value, 0.6, places=5)

    def test_failed_avatar_import_preserves_mapping_and_calibration(self):
        from dotanim.pipeline.humanoid_calibration import (
            ARM_STRETCH_KEY, AVATAR_DESCRIPTION_KEY, FOOT_LENGTHS_KEY, LEG_STRETCH_KEY,
        )
        from dotanim.state.rig_profile import PROFILE_KEY, get_stored_bone_map, set_stored_bone_map

        set_stored_bone_map(self.arm, {'Spine': 'Spine'})
        settings = self.arm.dotanim_settings
        settings.has_translation_dof = True
        settings.calibration_source = 'AUTO_REST'
        profile = self.arm[PROFILE_KEY]
        avatar = {'bone_map': {'Spine': 'Spine'}}
        feet = {'LeftFoot': 0.25}
        self.arm[AVATAR_DESCRIPTION_KEY] = avatar
        self.arm[FOOT_LENGTHS_KEY] = feet
        self.arm[LEG_STRETCH_KEY] = 0.25
        self.arm[ARM_STRETCH_KEY] = 0.5

        path = self.directory / 'invalid.fbx.meta'
        path.write_text(f'''ModelImporter:
  humanDescription:
    human:
    - boneName: Hips
      humanName: Hips
    skeleton:
    - name: {'a' * 64}
      position: {{x: 0, y: 1, z: 0}}
      rotation: {{w: 1, x: 0, y: 0, z: 0}}
      scale: {{x: 1, y: 1, z: 1}}
''', encoding='utf-8')
        with self.assertRaisesRegex(RuntimeError, 'IDProperty'):
            bpy.ops.dotanim.load_meta_mapping(filepath=str(path))

        self.assertEqual(self.arm[PROFILE_KEY], profile)
        self.assertEqual(get_stored_bone_map(self.arm), {'Spine': 'Spine'})
        self.assertTrue(settings.has_translation_dof)
        self.assertEqual(settings.calibration_source, 'AUTO_REST')
        self.assertEqual(self.arm[AVATAR_DESCRIPTION_KEY].to_dict(), avatar)
        self.assertEqual(self.arm[FOOT_LENGTHS_KEY].to_dict(), feet)
        self.assertEqual(self.arm[LEG_STRETCH_KEY], 0.25)
        self.assertEqual(self.arm[ARM_STRETCH_KEY], 0.5)

    def test_avatar_import_rolls_back_after_mapping_and_calibration_change(self):
        from dotanim.pipeline.humanoid_calibration import (
            ARM_STRETCH_KEY, AVATAR_DESCRIPTION_KEY, FOOT_LENGTHS_KEY, LEG_STRETCH_KEY,
        )
        from dotanim.state.rig_profile import PROFILE_KEY, get_stored_bone_map, set_stored_bone_map
        from dotanim.ui import ops_mapping

        settings = self.arm.dotanim_settings
        set_stored_bone_map(self.arm, {'Spine': 'Spine'})
        settings.bone_mapping_index = 2
        settings.calibration_source = 'AUTO_REST'
        settings.has_translation_dof = True
        self.arm[AVATAR_DESCRIPTION_KEY] = {'bone_map': {'Spine': 'Spine'}}
        self.arm[FOOT_LENGTHS_KEY] = {'LeftFoot': 0.25}
        self.arm[LEG_STRETCH_KEY] = 0.25
        profile = self.arm[PROFILE_KEY]
        path = self.directory / 'avatar.fbx.meta'
        path.write_text('humanDescription:\n  human:\n  - boneName: Hips\n    humanName: Hips\n'
                        '  armStretch: 0.75\n  legStretch: 0.9\n  hasTranslationDoF: 0\n', encoding='utf-8')

        def fail_after_updates(mapping):
            self.assertEqual(mapping, {'Hips': 'Hips'})
            self.assertEqual(get_stored_bone_map(self.arm), mapping)
            self.assertEqual(settings.calibration_source, 'EXTERNAL_AVATAR')
            self.assertFalse(settings.has_translation_dof)
            self.assertEqual(self.arm[ARM_STRETCH_KEY], 0.75)
            raise RuntimeError('Injected failure after avatar state changed')

        with patch.object(ops_mapping, 'find_suspicious_bindings', side_effect=fail_after_updates):
            with self.assertRaisesRegex(ValueError, 'after avatar state changed'):
                ops_mapping.load_avatar_mapping(SimpleNamespace(), self.arm, path, fill_missing=False)

        self.assertEqual(get_stored_bone_map(self.arm), {'Spine': 'Spine'})
        self.assertEqual(settings.bone_mapping_index, 2)
        self.assertEqual(settings.calibration_source, 'AUTO_REST')
        self.assertTrue(settings.has_translation_dof)
        self.assertEqual(self.arm[PROFILE_KEY], profile)
        self.assertEqual(self.arm[AVATAR_DESCRIPTION_KEY].to_dict(), {'bone_map': {'Spine': 'Spine'}})
        self.assertEqual(self.arm[FOOT_LENGTHS_KEY].to_dict(), {'LeftFoot': 0.25})
        self.assertEqual(self.arm[LEG_STRETCH_KEY], 0.25)
        self.assertNotIn(ARM_STRETCH_KEY, self.arm)

    def test_avatar_import_rejects_unknown_slots_and_invalid_utf8(self):
        from dotanim.pipeline.humanoid_calibration import AVATAR_DESCRIPTION_KEY
        from dotanim.state.rig_profile import PROFILE_KEY, get_stored_bone_map, set_stored_bone_map
        from dotanim.ui.ops_mapping import load_avatar_mapping

        set_stored_bone_map(self.arm, {'Spine': 'Spine'})
        profile = self.arm[PROFILE_KEY]
        path = self.directory / 'avatar.fbx.meta'
        for human, extra, error in (
            ('UndefinedHumanSlot', '', 'No Humanoid bindings'),
            ('Hips', '  skeleton:\n  - name: Spine\n    parentName: "\\uD800"\n'
                     '    position: {x: 0, y: 0, z: 0}\n    rotation: {w: 1, x: 0, y: 0, z: 0}\n'
                     '    scale: {x: 1, y: 1, z: 1}\n', 'valid UTF-8'),
        ):
            path.write_text('humanDescription:\n  human:\n  - boneName: Hips\n'
                            f'    humanName: {human}\n{extra}', encoding='utf-8')
            for fill_missing in (False, True):
                with self.subTest(human=human, fill_missing=fill_missing):
                    with self.assertRaisesRegex(ValueError, error):
                        load_avatar_mapping(SimpleNamespace(), self.arm, path, fill_missing=fill_missing)
                    self.assertEqual(get_stored_bone_map(self.arm), {'Spine': 'Spine'})
                    self.assertEqual(self.arm[PROFILE_KEY], profile)
                    self.assertNotIn(AVATAR_DESCRIPTION_KEY, self.arm)

    def test_failed_avatar_import_restores_unhydrated_profile(self):
        from dotanim.pipeline.humanoid_calibration import ARM_STRETCH_KEY, AVATAR_DESCRIPTION_KEY
        from dotanim.state.rig_profile import PROFILE_KEY
        from dotanim.ui import ops_mapping

        profile = json.dumps({'bone_map': {'Hips': '\ud800'}, 'calibration_source': 'MANUAL_SNAPSHOT'})
        self.arm[PROFILE_KEY] = profile
        path = self.directory / 'valid.fbx.meta'
        path.write_text('humanDescription:\n  human:\n  - boneName: Hips\n    humanName: Hips\n'
                        '  armStretch: 0.75\n', encoding='utf-8')

        with patch.object(ops_mapping, 'find_suspicious_bindings', side_effect=RuntimeError('Injected failure')):
            with self.assertRaisesRegex(ValueError, 'Injected failure'):
                ops_mapping.load_avatar_mapping(SimpleNamespace(), self.arm, path, fill_missing=False)
        self.assertEqual(self.arm[PROFILE_KEY], profile)
        self.assertFalse(self.arm.dotanim_settings.bone_mappings)
        self.assertEqual(self.arm.dotanim_settings.calibration_source, 'AUTO_VIRTUAL')
        self.assertNotIn(ARM_STRETCH_KEY, self.arm)
        self.assertNotIn(AVATAR_DESCRIPTION_KEY, self.arm)

    def test_invalid_utf8_preset_and_binding_preserve_live_rows(self):
        from dotanim.state.rig_profile import PROFILE_KEY, set_bone_binding, set_stored_bone_map

        set_stored_bone_map(self.arm, {'Spine': 'Spine'})
        settings = self.arm.dotanim_settings
        settings.bone_mapping_index = 2
        profile = self.arm[PROFILE_KEY]
        previous = [(row.human_bone, row.rig_bone) for row in settings.bone_mappings]
        path = self.directory / 'invalid.json'
        path.write_text(json.dumps({'bone_map': {'Hips': '\ud800'}}), encoding='utf-8')
        with self.assertRaisesRegex(RuntimeError, 'valid UTF-8'):
            bpy.ops.dotanim.load_mapping_preset(filepath=str(path))
        for human, name in (('Spine', '\ud800'), ('\ud800', 'Spine'), ('Spine', 123), (1, 'Spine')):
            with self.subTest(human=human, name=name):
                with self.assertRaisesRegex(ValueError, 'valid UTF-8'):
                    set_bone_binding(self.arm, human, name)
                with self.assertRaisesRegex(ValueError, 'valid UTF-8'):
                    set_stored_bone_map(self.arm, {human: name})
        self.assertEqual([(row.human_bone, row.rig_bone) for row in settings.bone_mappings], previous)
        self.assertEqual(settings.bone_mapping_index, 2)
        self.assertEqual(self.arm[PROFILE_KEY], profile)

    def test_large_snapshot_integer_does_not_interrupt_profile_restore(self):
        from dotanim.state.rig_profile import PROFILE_KEY, hydrate_rig_profile

        other_data = bpy.data.armatures.new('Second Armature')
        self.addCleanup(bpy.data.armatures.remove, other_data)
        other = self.object('Second Rig', other_data)
        identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
        self.arm[PROFILE_KEY] = json.dumps({
            'bone_map': {'Hips': 'Hips'},
            'tpose_snapshot': {'Invalid': [10**400, *identity[1:]], 'Hips': identity},
        })
        other[PROFILE_KEY] = json.dumps({
            'bone_map': {'Spine': 'Other Spine'},
            'calibration_source': 'MANUAL_SNAPSHOT',
            'has_translation_dof': True,
            'tpose_snapshot': {'Other Spine': identity},
        })

        hydrate_rig_profile(self.arm)
        hydrate_rig_profile(other)

        self.assertEqual(self.arm.dotanim_settings.bone_mappings['Hips'].rig_bone, 'Hips')
        self.assertEqual(list(self.arm.dotanim_settings.tpose_snapshot.keys()), ['Hips'])
        settings = other.dotanim_settings
        self.assertEqual(settings.bone_mappings['Spine'].rig_bone, 'Other Spine')
        self.assertEqual(settings.calibration_source, 'MANUAL_SNAPSHOT')
        self.assertTrue(settings.has_translation_dof)
        self.assertEqual(list(settings.tpose_snapshot['Other Spine'].matrix), identity)

    def test_profile_restore_skips_surrogate_snapshot_name_and_keeps_valid_rows(self):
        from dotanim.state.rig_profile import PROFILE_KEY, hydrate_rig_profile

        identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
        rows = self.arm.dotanim_settings.tpose_snapshot
        rows.add().name = 'Previous'
        self.arm[PROFILE_KEY] = json.dumps({'tpose_snapshot': {
            'Hips': identity, '\ud800': identity, 'Spine': identity,
        }})
        hydrate_rig_profile(self.arm)
        self.assertEqual(tuple(rows.keys()), ('Hips', 'Spine'))
        self.assertTrue(all(list(row.matrix) == identity for row in rows))

    def test_profile_restore_skips_invalid_utf8_bone_bindings(self):
        from dotanim.core.humanoid import HUMAN_BONES
        from dotanim.state.rig_profile import PROFILE_KEY, hydrate_rig_profile

        self.arm[PROFILE_KEY] = json.dumps({'bone_map': {
            'Hips': 'Hips', 'Spine': '\ud800', 'Head': 'Head', 'Neck': 42, '\udfff': 'Unknown',
        }})

        hydrate_rig_profile(self.arm)

        rows = self.arm.dotanim_settings.bone_mappings
        self.assertEqual(tuple(rows.keys()), tuple(HUMAN_BONES))
        self.assertEqual({row.human_bone: row.rig_bone for row in rows if row.rig_bone},
                         {'Hips': 'Hips', 'Head': 'Head'})

    def test_focus_mapped_bone_unhides_pose_bone(self):
        from dotanim.state.rig_profile import set_stored_bone_map

        set_stored_bone_map(self.arm, {'Spine': 'Spine'})
        bpy.ops.object.mode_set(mode='POSE')
        self.addCleanup(bpy.ops.object.mode_set, mode='OBJECT')
        spine = self.arm.pose.bones['Spine']
        spine.bone.hide = True
        if hasattr(spine, 'hide'):
            spine.hide = True

        self.assertEqual(bpy.ops.dotanim.focus_mapped_bone(human_bone='Spine'), {'FINISHED'})

        self.assertEqual(spine.bone.hide, hasattr(spine, 'hide'))
        if hasattr(spine, 'hide'):
            self.assertFalse(spine.hide)
        self.assertEqual(self.arm.data.bones.active, spine.bone)
        bpy.ops.object.mode_set(mode='EDIT')
        edit_spine = self.arm.data.edit_bones['Spine']
        self.assertEqual(edit_spine.hide, hasattr(spine, 'hide'))
        self.assertEqual(bpy.ops.dotanim.focus_mapped_bone(human_bone='Spine'), {'FINISHED'})
        self.assertFalse(edit_spine.hide)

    def test_edit_mode_export_uses_moved_rest_pose(self):
        hips = self.arm.pose.bones['Hips']
        self.key_location(hips, start=0., end=1.)
        before, = self.export('AUTO').transform_tracks
        self.assertAlmostEqual(before.position[0][0].value, 0.)
        bpy.ops.object.mode_set(mode='EDIT')
        self.addCleanup(bpy.ops.object.mode_set, mode='OBJECT')
        edit_hips = self.arm.data.edit_bones['Hips']
        edit_hips.head.x += 2.
        edit_hips.tail.x += 2.
        in_edit, = self.export('AUTO').transform_tracks
        self.assertEqual(self.arm.mode, 'EDIT')
        self.assertAlmostEqual(in_edit.position[0][0].value, -2.)
        bpy.ops.object.mode_set(mode='OBJECT')
        after, = self.export('AUTO').transform_tracks
        self.assertEqual(in_edit.position, after.position)

    def test_visual_export_evaluates_edit_mode_pose_animation(self):
        from dotanim.pipeline.generic_pipeline import export_generic_clip
        from dotanim.pipeline.humanoid_pipeline import export_humanoid_clip

        self.key_location(self.arm.pose.bones['Hips'], end=1.)
        self.arm.delta_location.x = 2.
        action = self.arm.animation_data.action
        stage = self.object('Active Stage')
        objects = context.view_layer.objects
        options = dict(include_armature_prefix=False, include_blendshapes=False)
        modes = ('AUTO', 'DEPSGRAPH')
        self.scene.frame_set(3, subframe=.25)

        def export(mode):
            generic = export_generic_clip(action, self.arm, evaluation_mode=mode, **options)
            humanoid = export_humanoid_clip(action, self.arm, evaluation_mode=mode,
                                           bone_map={'Hips': 'Hips'}, auto_tpose=False,
                                           include_ik_goals=False, **options)
            return generic.transform_tracks, humanoid.float_tracks

        bpy.ops.object.mode_set(mode='EDIT')
        try:
            edit_hips = self.arm.data.edit_bones['Hips']
            edit_hips.head.x += 2.
            edit_hips.tail.x += 2.
            objects.active = stage
            in_edit = {}
            for mode in modes:
                in_edit[mode] = export(mode)
                self.assertEqual(self.arm.mode, 'EDIT')
                self.assertEqual(objects.active, stage)
                self.assertEqual((self.scene.frame_current, self.scene.frame_subframe), (3, .25))
        finally:
            objects.active = self.arm
            bpy.ops.object.mode_set(mode='OBJECT')

        for mode in modes:
            with self.subTest(mode=mode):
                generic, humanoid = in_edit[mode]
                hips = next(track for track in generic if track.path == 'Hips')
                self.assertAlmostEqual(hips.position[0][0].value, -2.)
                self.assertAlmostEqual(hips.position[0][-1].value, -3.)
                root = next(track for track in humanoid if track.attribute == 'RootT.x')
                self.assertNotAlmostEqual(root.keyframes[0].value, root.keyframes[-1].value)
                self.assertEqual(in_edit[mode], export(mode))

    def test_freeze_snapshot_captures_new_edit_mode_bone(self):
        bpy.ops.object.mode_set(mode='EDIT')
        self.addCleanup(bpy.ops.object.mode_set, mode='OBJECT')
        neck = self.arm.data.edit_bones.new('Neck')
        neck.head, neck.tail = (2, 0, 3), (2, 0, 4)
        self.assertNotIn('Neck', self.arm.pose.bones)
        self.assertEqual(bpy.ops.dotanim.freeze_tpose_snapshot(), {'FINISHED'})
        self.assertEqual(self.arm.mode, 'EDIT')
        settings = self.arm.dotanim_settings
        self.assertTrue(settings.use_tpose_snapshot)
        snapshot = settings.tpose_snapshot['Neck']
        self.assertEqual((snapshot.matrix[3], snapshot.matrix[7], snapshot.matrix[11]), (2., 0., 3.))

    def test_mapping_and_import_see_new_edit_mode_bone(self):
        from dotanim.platform.action_io import active_action_slot, iter_slot_fcurves
        from dotanim.state.rig_profile import get_stored_bone_map

        bpy.ops.object.mode_set(mode='EDIT')
        self.addCleanup(bpy.ops.object.mode_set, mode='OBJECT')
        neck = self.arm.data.edit_bones.new('Neck')
        neck.parent = self.arm.data.edit_bones['Spine']
        neck.head, neck.tail = neck.parent.tail, (0, 0.2, 3)
        self.assertNotIn('Neck', self.arm.data.bones)

        self.assertEqual(bpy.ops.dotanim.auto_map_bones(), {'FINISHED'})
        self.assertEqual(get_stored_bone_map(self.arm)['Neck'], 'Neck')
        self.assertNotIn('Neck', self.arm.pose.bones)

        position = tuple([Keyframe(0, 0), Keyframe(0.5, value)] for value in (1, 0, 0))
        clip = AnimClipIR('Neck Motion', transform_tracks=[TransformTrack('Hips/Spine/Neck', position=position)])
        self.import_clip(clip)
        self.assertIn('Neck', self.arm.pose.bones)
        action = self.arm.animation_data.action
        paths = {curve.data_path for curve in iter_slot_fcurves(action, active_action_slot(self.arm))}
        self.assertIn('pose.bones["Neck"].location', paths)

    def test_sparse_spine_and_root(self):
        self.key_location(self.spine)
        for keyed_rotation in (False, True):
            if keyed_rotation:
                self.spine.keyframe_insert(data_path='rotation_quaternion', frame=1)
                self.key_location(self.arm, end=1.)
            for kind in (ClipType.GENERIC, ClipType.LEGACY):
                self.arm.dotanim_settings.export_clip_type = kind.name
                for mode in ('FCURVE', 'AUTO', 'DEPSGRAPH'):
                    with self.subTest(kind=kind, mode=mode, keyed_rotation=keyed_rotation):
                        clip = self.export(mode)
                        self.assertEqual(clip.clip_type, kind)
                        tracks = {track.path: track for track in clip.transform_tracks}
                        self.assertEqual(tracks.keys(), {'', 'Hips/Spine'} if keyed_rotation else {'Hips/Spine'})
                        if keyed_rotation:
                            self.assert_fields(tracks[''], 'position')
                            self.assertAlmostEqual(tracks[''].position[0][-1].value, -1., places=5)
                        expected = ('position', 'rotation') if keyed_rotation else ('position',)
                        self.assert_fields(tracks['Hips/Spine'], *expected)
                        positions = tracks['Hips/Spine'].position
                        delta = [axis[-1].value - axis[0].value for axis in positions]
                        self.assertAlmostEqual(sum(x * x for x in delta), 4., places=5)

    def test_constrained_rotation_and_constant_driver(self):
        self.key_location(self.spine)
        target = self.object('Rotation target')
        for frame, angle in [(1, 0.), (5, 0.7)]:
            target.rotation_euler.z = angle
            target.keyframe_insert(data_path='rotation_euler', frame=frame)
        constraint = self.spine.constraints.new('COPY_ROTATION')
        constraint.target = target
        constraint.owner_space = 'LOCAL'
        scale_driver = self.arm.driver_add('scale', 0)
        scale_driver.driver.expression = '1.0'
        self.scene.frame_set(1)
        for kind in (ClipType.GENERIC, ClipType.LEGACY):
            self.arm.dotanim_settings.export_clip_type = kind.name
            for mode in ('AUTO', 'DEPSGRAPH'):
                with self.subTest(kind=kind, mode=mode):
                    tracks = {t.path: t for t in self.export(mode).transform_tracks}
                    self.assert_fields(tracks[''], 'scale')
                    self.assert_fields(tracks['Hips/Spine'], 'position', 'rotation')
                    rotation = tracks['Hips/Spine'].rotation
                    dot = sum(axis[0].value * axis[-1].value for axis in rotation)
                    self.assertLess(abs(dot), 0.99)
        scale_driver.mute = True
        self.scene.frame_set(1)
        tracks = {track.path: track for track in self.export('DEPSGRAPH').transform_tracks}
        self.assertNotIn('', tracks)

    def test_visual_export_preserves_subframe_jump_with_driven_motion(self):
        from dotanim.platform.action_io import active_action_slot, iter_slot_fcurves

        jump_frame = 3.25
        for frame, position in ((1, (0., 0., 0.)), (jump_frame, (2., 3., 0.))):
            self.arm.location = position
            self.arm.keyframe_insert(data_path='location', frame=frame)
        action = self.arm.animation_data.action
        for curve in iter_slot_fcurves(action, active_action_slot(self.arm)):
            for key in curve.keyframe_points:
                key.interpolation = 'CONSTANT' if curve.array_index == 0 else 'LINEAR'
        action.use_frame_range = True
        action.frame_start, action.frame_end = 20, 30
        self.arm.driver_add('delta_location', 0).driver.expression = 'frame * 0.1'
        self.scene.frame_set(2, subframe=0.125)

        clip = self.export('DEPSGRAPH')
        root = next(track for track in clip.transform_tracks if not track.path)
        horizontal, _, depth = root.position
        jump_time = (jump_frame - 1) / clip.sample_rate
        self.assertAlmostEqual(horizontal[0].time, 0.)
        self.assertAlmostEqual(horizontal[-1].time, jump_time)
        self.assertAlmostEqual(horizontal[-1].value, -2.325, places=4)
        self.assertAlmostEqual(evaluate_curve(horizontal, jump_time - 0.0001), -0.325, places=2)
        self.assertAlmostEqual(evaluate_curve(depth, jump_time / 2), -1.5, places=4)
        self.assertEqual(self.scene.frame_current, 2)
        self.assertAlmostEqual(self.scene.frame_subframe, 0.125)

    def test_ik_moves_unkeyed_parent_rotation(self):
        target = self.object('IK goal')
        target.location = self.spine.tail
        self.key_location(target, start=target.location.x, end=0.7)
        self.key_location(self.arm, end=0.)
        ik = self.spine.constraints.new('IK')
        ik.target = target
        ik.chain_count = 2
        ik.use_stretch = False
        self.scene.frame_set(1)
        for mode in ('AUTO', 'DEPSGRAPH'):
            with self.subTest(mode=mode):
                tracks = {t.path: t for t in self.export(mode).transform_tracks}
                self.assert_fields(tracks['Hips'], 'rotation')
                rotation = tracks['Hips'].rotation
                dot = sum(axis[0].value * axis[-1].value for axis in rotation)
                self.assertLess(abs(dot), 0.9999)

    def test_visual_parallel_forearm_wrist_roundtrip(self):
        from mathutils import Quaternion
        from dotanim.pipeline.humanoid_pipeline import export_humanoid_clip, import_humanoid_clip

        bpy.ops.object.mode_set(mode='EDIT')
        bones = self.arm.data.edit_bones
        for name, parent, start, end in (
            ('arm.l', 'Spine', .15, .45), ('forearm.l', 'arm.l', .45, .75),
            ('forearm_twist.l', 'arm.l', .45, .75), ('hand.l', 'forearm.l', .75, .87),
        ):
            bone = bones.new(name)
            bone.parent = bones[parent]
            bone.head, bone.tail = (start, 0., 1.5), (end, 0., 1.5)
        bpy.ops.object.mode_set(mode='OBJECT')
        mapping = {'Hips': 'Hips', 'Spine': 'Spine', 'LeftUpperArm': 'arm.l',
                   'LeftLowerArm': 'forearm.l', 'LeftHand': 'hand.l'}
        hand = self.arm.pose.bones['hand.l']
        for frame, angle in ((1, 0), (9, 72)):
            for bone in (hand, self.arm.pose.bones['forearm_twist.l']):
                bone.rotation_quaternion = Quaternion((0, 1, 0), radians(angle))
                bone.keyframe_insert(data_path='rotation_quaternion', frame=frame)
        self.scene.frame_set(9)
        wrist = hand.matrix.to_quaternion()
        action = self.arm.animation_data.action
        options = dict(bone_map=mapping, auto_tpose=False, evaluation_mode='DEPSGRAPH',
                       include_extra_transforms=False, include_ik_goals=False)
        clips = [export_humanoid_clip(action, self.arm, **options, rebalance_parallel_twist=False),
                 export_humanoid_clip(action, self.arm, **options)]
        errors = []
        for clip in clips:
            import_humanoid_clip(clip, self.arm, bone_map=mapping, auto_tpose=False)
            self.scene.frame_set(9)
            diff = wrist.rotation_difference(hand.matrix.to_quaternion())
            errors.append(degrees(2 * atan2(hypot(diff.x, diff.y, diff.z), abs(diff.w))))
        self.assertGreater(errors[0], 20.)
        self.assertLess(errors[1], .05)

    def check_sampled_frame_ranges(self, kind):
        from dotanim.core.ir import iter_keyframe_channels
        from dotanim.pipeline.clip_metadata import store_clip_metadata
        from dotanim.pipeline.generic_pipeline import export_generic_clip, import_generic_clip
        from dotanim.pipeline.humanoid_pipeline import export_humanoid_clip, import_humanoid_clip
        from dotanim.platform.action_io import active_action_slot, iter_slot_fcurves

        scene = self.scene
        scene.render.fps = 30
        for prop in ('use_preview_range', 'frame_preview_end', 'frame_preview_start', 'frame_end', 'frame_start'):
            self.addCleanup(setattr, scene, prop, getattr(scene, prop))
        scene.frame_start, scene.frame_end = 10, 20
        hips = self.arm.pose.bones['Hips']
        for frame, value in ((1, -.4), (16, .8), (30, -.2)):
            hips.location.x = value
            hips.keyframe_insert(data_path='location', index=0, frame=frame)
        action = self.arm.animation_data.action
        for curve in iter_slot_fcurves(action, active_action_slot(self.arm)):
            for key in curve.keyframe_points:
                key.interpolation = 'LINEAR'
        events = [AnimEvent((f - 1) / 30, f'Event{f}') for f in (5, 15, 25)]
        source_keys = [Keyframe(t, v, -.25, .75, 17, 3, .2, .4) for t, v in ((0., 0.), (.47, .8), (29/30, 1.))]
        custom = FloatTrack('Accessory', 'weight', 114, source_keys, 3, 4)
        store_clip_metadata(action, AnimClipIR('Range', kind, 30, float_tracks=[custom], events=events))
        expected = {}
        for frame in range(10, 21):
            scene.frame_set(frame)
            expected[frame] = hips.matrix.translation.copy()

        def export(mode, *, zero=True, evaluation='FCURVE'):
            target = self.directory / 'range.anim'
            options = ExportOptions(
                frame_range_mode=mode, zero_origin=zero, evaluation_mode=evaluation, clip_type=kind.name,
                include_armature_prefix=False, include_ik_goals=False,
            )
            if mode != 'ACTION':
                original = target.read_bytes()
                with self.assertRaisesRegex(ValueError, 'Accessory/weight'):
                    export_anim_file(action, self.arm, target, scene=scene, options=options)
                self.assertEqual(target.read_bytes(), original)
                target = self.directory / f'{evaluation}-{mode}-{scene.use_preview_range}-{zero}.anim'
            result = export_anim_file(action, self.arm, target, scene=scene, options=options,
                                      update_source_link=mode == 'ACTION')
            return parse_anim_file(target), result.warnings

        human = kind == ClipType.HUMANOID
        baseline = (export_humanoid_clip(action, self.arm, evaluation_mode='FCURVE', include_armature_prefix=False,
                                         include_ik_goals=False) if human else
                    export_generic_clip(action, self.arm, evaluation_mode='FCURVE', include_armature_prefix=False))
        baseline_file = self.directory / 'full.anim'
        write_anim_file(baseline, baseline_file)
        baseline = parse_anim_file(baseline_file)
        for zero in (False, True):
            full, warnings = export('ACTION', zero=zero)
            self.assertFalse(warnings)
            self.assertEqual(full, baseline)
            self.assertEqual(next(t for t in full.float_tracks if t.path == 'Accessory'), custom)

        for evaluation, mode, preview, zero, first, last in (
            ('FCURVE', 'SCENE', False, True, 10, 20), ('FCURVE', 'SCENE', False, False, 10, 20),
            ('DEPSGRAPH', 'SCENE', False, True, 10, 20), ('DEPSGRAPH', 'PREVIEW', True, True, 12, 18),
            ('FCURVE', 'PREVIEW', False, True, 10, 20),
        ):
            with self.subTest(kind=kind, evaluation=evaluation, mode=mode, preview=preview, zero=zero):
                scene.use_preview_range = preview
                if preview:
                    scene.frame_preview_start, scene.frame_preview_end = first, last
                self.arm.animation_data.action = action
                clip, warnings = export(mode, zero=zero, evaluation=evaluation)
                fallback = 'Preview Range is disabled. Exporting the Scene Range.'
                self.assertIn('Accessory/weight', warnings[-1])
                self.assertEqual(tuple(map(str, warnings[:-1])), (fallback,) if mode == 'PREVIEW' and not preview else ())
                origin = first if zero else 1
                self.assertAlmostEqual(clip.settings.start_time, (first - origin) / 30)
                self.assertAlmostEqual(clip.settings.stop_time, (last - origin) / 30)
                event, = clip.events
                self.assertEqual(event.function_name, 'Event15')
                self.assertAlmostEqual(event.time, (15 - origin) / 30)
                channels = list(iter_keyframe_channels(clip))
                self.assertTrue(channels)
                for keys in channels:
                    self.assertEqual(len(keys), last - first + 1)
                    for frame, key in zip(range(first, last + 1), keys, strict=True):
                        self.assertAlmostEqual(key.time, (frame - origin) / 30)
                restore = import_humanoid_clip if human else import_generic_clip
                restore(clip, self.arm, frame_start=origin)
                for frame in range(first, last + 1):
                    scene.frame_set(frame)
                    self.assertLess((hips.matrix.translation - expected[frame]).length, 2e-5, frame)

    def test_generic_sampled_frame_ranges(self):
        self.check_sampled_frame_ranges(ClipType.GENERIC)

    def test_humanoid_sampled_frame_ranges(self):
        self.check_sampled_frame_ranges(ClipType.HUMANOID)

    def test_static_humanoid_placement(self):
        self.arm.dotanim_settings.export_clip_type = 'HUMANOID'
        self.spine.keyframe_insert(data_path='rotation_quaternion', frame=1)
        self.spine.rotation_quaternion = (0.8, 0.6, 0., 0.)
        self.spine.keyframe_insert(data_path='rotation_quaternion', frame=5)
        self.spine.constraints.new('LIMIT_ROTATION').owner_space = 'LOCAL'
        self.arm.location.x = 5.
        self.arm.rotation_euler = (0.2, -0.4, 0.75)
        self.scene.frame_set(3)
        for mode in ('FCURVE', 'DEPSGRAPH', 'AUTO'):
            with self.subTest(mode=mode):
                result = self.export(mode)
                self.assertTrue(any(t.attribute.startswith('Spine ') for t in result.float_tracks))
                for track in result.float_tracks:
                    if track.attribute.startswith(('RootT.', 'RootQ.')):
                        for key in track.keyframes:
                            expected = float(track.attribute == 'RootQ.w')
                            self.assertAlmostEqual(abs(key.value), expected, places=5)
                self.assertEqual(self.scene.frame_current, 3)

    def test_rigify_humanoid_round_trip(self):
        from dotanim.platform.action_io import active_action_slot, iter_slot_fcurves
        from dotanim.state.rig_profile import get_stored_bone_map
        from dotanim.core.humanoid import REQUIRED_HUMAN_BONES

        bpy.ops.object.mode_set(mode='EDIT')
        bones = self.arm.data.edit_bones
        for bone in list(bones):
            bones.remove(bone)
        expected = {}

        def add(name, parent, head, tail, *, human=None):
            bone = bones.new(name)
            bone.head, bone.tail = head, tail
            bone.parent = bones[parent] if parent else None
            bone.use_deform = name.startswith('DEF-')
            if human:
                expected[human] = name

        add('root', None, (0, 0, 0), (0, 0.3, 0))
        add('torso', 'root', (0, 0, 1), (0, 0, 1.35))
        parent = 'root'
        spine_heights = (1., 1.12, 1.24, 1.38, 1.52, 1.59, 1.66, 1.88)
        for index, human in enumerate(('Hips', 'Spine', 'Chest', 'UpperChest', 'Neck', None, 'Head')):
            name = f'DEF-spine.{index:03d}' if index else 'DEF-spine'
            head = (0, 0, spine_heights[index])
            tail = (0, 0, spine_heights[index + 1])
            add(name, parent, head, tail, human=human)
            add(name.replace('DEF-', 'ORG-'), 'torso', head, tail)
            parent = name

        for side, sign, human_side in (('L', 1, 'Left'), ('R', -1, 'Right')):
            def chain(parent, joints):
                for name, human, head, tail in joints:
                    head = (head[0] * sign, *head[1:])
                    tail = (tail[0] * sign, *tail[1:])
                    suffix = f'{name}.{side}'
                    add(f'DEF-{suffix}', parent, head, tail, human=human_side + human)
                    add(f'ORG-{suffix}', 'torso', head, tail)
                    parent = f'DEF-{suffix}'

            chain('DEF-spine.003', (
                ('shoulder', 'Shoulder', (0.03, 0, 1.49), (0.19, 0, 1.49)),
                ('upper_arm', 'UpperArm', (0.19, 0, 1.49), (0.46, 0.03, 1.49)),
                ('forearm', 'LowerArm', (0.46, 0.03, 1.49), (0.7, 0, 1.49)),
                ('hand', 'Hand', (0.7, 0, 1.49), (0.82, 0, 1.49)),
            ))
            chain('DEF-spine', (
                ('thigh', 'UpperLeg', (0.11, 0, 1), (0.11, -0.04, 0.54)),
                ('shin', 'LowerLeg', (0.11, -0.04, 0.54), (0.11, 0, 0.12)),
                ('foot', 'Foot', (0.11, 0, 0.12), (0.11, -0.15, 0.05)),
                ('toe', 'Toes', (0.11, -0.15, 0.05), (0.11, -0.24, 0.05)),
            ))
            for control in ('thigh_ik', 'hand_ik', 'MCH-thigh_ik'):
                add(f'{control}.{side}', 'torso', (0.11 * sign, 0, 1), (0.11 * sign, 0, 0.7))
        bpy.ops.object.mode_set(mode='OBJECT')

        self.assertTrue(REQUIRED_HUMAN_BONES <= expected.keys())
        self.assertEqual(bpy.ops.dotanim.auto_map_bones(), {'FINISHED'})
        self.assertEqual(get_stored_bone_map(self.arm), expected)
        values = {'Spine Front-Back': 0.35, 'Left Arm Down-Up': -0.25, 'Right Lower Leg Stretch': 0.4}
        self.import_clip(AnimClipIR('Rigify Motion', ClipType.HUMANOID, 24, float_tracks=[
            FloatTrack('', name, 95, [Keyframe(0, 0), Keyframe(0.5, value)]) for name, value in values.items()
        ]))
        action = self.arm.animation_data.action
        paths = {curve.data_path for curve in iter_slot_fcurves(action, active_action_slot(self.arm))}
        for human in ('Spine', 'LeftUpperArm', 'RightLowerLeg'):
            bone = self.arm.pose.bones[expected[human]]
            self.assertIn(bone.path_from_id('rotation_quaternion'), paths)
        self.assertTrue(all(path.startswith('pose.bones["DEF-') for path in paths), paths)

        self.scene.frame_set(4)
        for mode in ('FCURVE', 'AUTO', 'DEPSGRAPH'):
            with self.subTest(mode=mode):
                result = self.export(mode)
                self.assertEqual(result.clip_type, ClipType.HUMANOID)
                self.assertEqual(result.sample_rate, 24)
                tracks = {track.attribute: track.keyframes for track in result.float_tracks}
                for name, value in values.items():
                    with self.subTest(muscle=name):
                        self.assertAlmostEqual(evaluate_curve(tracks[name], 0.), 0., places=4)
                        self.assertAlmostEqual(evaluate_curve(tracks[name], 0.5), value, places=4)
                self.assertEqual(self.scene.frame_current, 4)

    def assert_root_motion(self):
        self.scene.frame_set(3)
        for mode in ('DEPSGRAPH', 'AUTO'):
            with self.subTest(mode=mode):
                result = self.export(mode)
                root = next(track for track in result.float_tracks if track.attribute == 'RootT.x')
                self.assertAlmostEqual(root.keyframes[0].value, 0., places=5)
                self.assertAlmostEqual(root.keyframes[-1].value, -2., places=5)
                self.assertEqual(self.scene.frame_current, 3)

    def test_object_keyed_humanoid_motion(self):
        self.arm.dotanim_settings.export_clip_type = 'HUMANOID'
        for start in (0., 5.):
            with self.subTest(start=start):
                self.key_location(self.arm, start, start + 2.)
                self.assert_root_motion()

    def test_constrained_and_inherited_humanoid_motion(self):
        self.arm.dotanim_settings.export_clip_type = 'HUMANOID'
        self.key_location(self.spine, end=0.)
        target = self.object('Moving stage')
        self.key_location(target, 5., 7.)
        constraint = self.arm.constraints.new('COPY_LOCATION')
        constraint.target = target
        self.assert_root_motion()
        self.arm.constraints.remove(constraint)
        self.arm.parent = target
        self.assert_root_motion()


    def test_redraw_uses_cached_inspector_and_refresh_reads_shape_value_edits(self):
        from dotanim.pipeline import clip_inspector, source_fidelity
        from dotanim.platform import action_io
        from dotanim.ui import panels

        face, _ = self.make_face()
        self.import_clip(AnimClipIR('Cached inspector', float_tracks=[
            FloatTrack(face.name, 'blendShape.Smile', 137, [Keyframe(0, 0), Keyframe(1, 50)]),
        ]))
        action, slot = self.arm.animation_data.action, action_io.active_action_slot(self.arm)
        key = face.data.shape_keys
        curve, = action_io.iter_slot_fcurves(key.animation_data.action, action_io.active_action_slot(key))
        self.assertEqual(bpy.ops.dotanim.refresh_clip_summary(), {'FINISHED'})
        summary = clip_inspector.inspect_rig_clip(self.arm, action, scene_fps=24)
        self.assertEqual(summary.blendshapes[0].max_value, .5)
        owner, handle = action_io.slot_metadata_owner(action, slot)
        owner[source_fidelity.SOURCE_FIDELITY_KEY] = {handle: 'invalid snapshot'} if handle else 'invalid snapshot'
        source_fidelity.clear_snapshot_validation_cache()
        curve.keyframe_points[-1].co.y = .125
        curve.update()
        with (patch.object(source_fidelity, '_load_snapshot', side_effect=AssertionError('snapshot validation')),
              patch.object(source_fidelity.zlib, 'decompressobj', side_effect=AssertionError('decompression')),
              patch.object(action_io, 'iter_slot_fcurves', side_effect=AssertionError('F-Curve traversal')),
              patch.object(Path, 'stat', side_effect=AssertionError('disk access'))):
            self.assertEqual(source_fidelity.inspect_source_fidelity(action, slot, cached_only=True).state,
                             'UNCHECKED')
            self.assertIs(clip_inspector.inspect_rig_clip(self.arm, action, scene_fps=24), summary)
            self.assertEqual(session_state.action_sync_status(action, slot, cached_only=True), 'SYNCED')
            layout = RecordingLayout()
            panels.DOTANIM_PT_main.draw(SimpleNamespace(layout=layout), context)
            panels.DOTANIM_PT_clip_inspector.draw(SimpleNamespace(layout=layout), context)
            self.assertIn('1:1 Passthrough: Unchecked', layout.labels)
        self.assertEqual(bpy.ops.dotanim.refresh_clip_summary(), {'FINISHED'})
        refreshed = clip_inspector.cached_clip_summary(self.arm, action, scene_fps=24)
        self.assertEqual(refreshed.blendshapes[0].max_value, .125)
        self.assertEqual(session_state.action_sync_status(action, slot, cached_only=True), 'DIRTY')
        self.assertEqual(source_fidelity.inspect_source_fidelity(action, slot, cached_only=True).state, 'INVALID')

    def test_second_object_slot_cannot_overwrite_lossy_legacy_link(self):
        from dotanim.platform import action_io

        if not action_io.supports_slotted_actions():
            self.skipTest('Requires native Action slots')
        self.key_location(self.arm)
        action = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        source = self.directory / 'Legacy.anim'
        original = b'AnimationClip:\n  m_PPtrCurves: [{path: Sprite}]\n'
        source.write_bytes(original)
        action['unity_anim_source_path'] = str(source)
        action['unity_anim_skipped_sections'] = ['m_PPtrCurves']
        self.assertEqual(parse_anim_file(source).unsupported_sections, ('m_PPtrCurves',))
        other = self.object('Second rig', self.arm.data)
        slot, _ = action_io.ensure_slot_channelbag(action, 'OBJECT', other.name)
        action_io.assign_action_slot(other, action, slot)
        self.key_location(other)
        for rig in (self.arm, other):
            with self.subTest(rig=rig.name), self.assertRaisesRegex(ValueError, 'm_PPtrCurves'):
                export_anim_file(action, rig, source, options=ExportOptions())
            self.assertEqual(source.read_bytes(), original)

    def test_relinked_object_slot_cannot_overwrite_another_slots_lossy_source(self):
        from dotanim.pipeline.clip_metadata import get_skipped_sections, get_source_path
        from dotanim.platform import action_io

        if not action_io.supports_slotted_actions():
            self.skipTest('Requires native Action slots')
        source = self.directory / 'Lossy.anim'
        original = b'AnimationClip:\n  m_Name: Lossy\n  m_PPtrCurves: [{path: Sprite}]\n  m_Events:\n  - time: 0\n'
        source.write_bytes(original)
        options = ExportOptions()
        import_anim_file(source, self.arm, options=ImportOptions(), scene_fps=self.scene.render.fps)
        action = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        lossy_slot = action_io.active_action_slot(self.arm)
        other = self.object('Second rig', self.arm.data)
        slot, _ = action_io.ensure_slot_channelbag(action, 'OBJECT', other.name)
        action_io.assign_action_slot(other, action, slot)
        self.key_location(other)
        copy = self.directory / 'Copy.anim'
        export_anim_file(action, other, copy, options=options)
        self.assertEqual(get_source_path(action, slot), copy.resolve())
        self.assertEqual(get_skipped_sections(action, slot), ())
        self.assertEqual(get_source_path(action, lossy_slot), source.resolve())
        self.assertEqual(get_skipped_sections(action, lossy_slot), ('m_PPtrCurves',))
        self.assertNotIn('dotanim_skipped_sections', action)

        with self.assertRaisesRegex(ValueError, 'm_PPtrCurves'):
            export_anim_file(action, other, source, options=options)
        self.assertEqual(source.read_bytes(), original)

    def test_live_key_slot_wins_on_upgraded_companion(self):
        from dotanim.platform import action_io
        from dotanim.pipeline.generic_pipeline import export_generic_clip

        if not action_io.supports_slotted_actions():
            self.skipTest('Requires native Action slots')
        face, smile = self.make_face()
        keys = face.data.shape_keys
        self.key_location(self.arm)
        action = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        companion = bpy.data.actions.new('Upgraded KEY Action')
        self.addCleanup(bpy.data.actions.remove, companion)
        action[action_io._LEGACY_KEY_ACTIONS] = {keys.name: companion}
        recorded, recorded_bag = action_io.ensure_slot_channelbag(companion, 'KEY', 'Historical')
        live, live_bag = action_io.ensure_slot_channelbag(companion, 'KEY', 'Live')
        for bag, value in ((recorded_bag, .1), (live_bag, .75)):
            curve = bag.fcurves.new(smile.path_from_id('value'), index=0)
            curve.keyframe_points.insert(1, value)
            curve.keyframe_points.insert(5, value)
        action_io.assign_action_slot(keys, companion, recorded)
        action_io.record_key_slot_owner(keys, companion, recorded)
        self.assertEqual(action_io.find_key_action_slot(action, keys), (companion, recorded))
        keys.animation_data.action_slot = live
        self.assertEqual(action_io.find_key_action_slot(action, keys), (companion, live))
        track, = export_generic_clip(action, self.arm, evaluation_mode='FCURVE').float_tracks
        self.assertAlmostEqual(track.keyframes[-1].value, 75.)

    def test_repeated_quaternion_holds_stay_sharp_in_range_export(self):
        from math import inf, sqrt

        rotation = tuple([Keyframe(0, a, out_slope=inf), Keyframe(.385, b, in_slope=inf), Keyframe(1, a)]
                         for a, b in zip((0, 0, 0, 1), (0, 0, 1, 0), strict=True))
        track = TransformTrack('', rotation=rotation, pre_infinity=3, post_infinity=3)
        self.import_clip(AnimClipIR('Cyclic step', sample_rate=24, transform_tracks=[track]))
        action = self.arm.animation_data.action
        for mode in ('FCURVE', 'DEPSGRAPH'):
            with self.subTest(mode=mode):
                target = self.directory / f'{mode}.anim'
                export_anim_file(action, self.arm, target, options=ExportOptions(
                    evaluation_mode=mode, frame_range=(1, 58), zero_origin=True,
                ))
                keys = parse_anim_file(target).transform_tracks[0].rotation
                for jump in (.385, 1.385):
                    for time, expected_axis in ((jump - .001, 3), (jump + .001, 2)):
                        value = [evaluate_curve(axis, time) for axis in keys]
                        self.assertAlmostEqual(abs(value[expected_axis]) / sqrt(sum(v * v for v in value)),
                                               1., places=3, msg=(mode, time, value))

    def test_scene_range_export_preserves_repeated_blendshape_steps(self):
        from math import inf

        face, _ = self.make_face()
        keys = [Keyframe(0, 0, out_slope=inf), Keyframe(.5, 100, in_slope=inf), Keyframe(1, 100)]
        self.import_clip(AnimClipIR('Cyclic shape step', sample_rate=24, float_tracks=[
            FloatTrack(face.name, 'blendShape.Smile', 137, keys, 3, 3),
        ]))
        self.scene.frame_start, self.scene.frame_end = 25, 49
        target = self.directory / 'scene-range.anim'
        self.assertEqual(bpy.ops.dotanim.export_clip(
            filepath=str(target), evaluation_mode='FCURVE', frame_range_mode='SCENE', zero_origin=True,
        ), {'FINISHED'})
        track, = parse_anim_file(target).float_tracks
        self.assertEqual(evaluate_curve(track.keyframes, .49), 0.)
        self.assertEqual(evaluate_curve(track.keyframes, .5), 100.)

    def test_regular_export_protects_lossy_source_and_unverified_backup(self):
        from dotanim.pipeline import clip_metadata as meta, service
        from dotanim.platform.action_io import active_action_slot
        from dotanim.platform.backup_store import commit_file_with_backup

        self.import_clip(AnimClipIR('Protected', events=[AnimEvent(0, 'Notify')]))
        action = self.arm.animation_data.action
        slot = active_action_slot(self.arm)
        source = self.directory / 'input.anim'
        original = source.read_bytes()
        meta.set_skipped_sections(action, ('m_PPtrCurves',), slot)
        with self.assertRaisesRegex(ValueError, 'Export to a different path'):
            service.export_anim_file(action, self.arm, self.directory / '.' / source.name, options=ExportOptions())
        self.assertEqual(source.read_bytes(), original)
        target = self.directory / 'Saved.anim'
        service.export_anim_file(action, self.arm, target, options=ExportOptions())
        self.assertEqual(parse_anim_file(target).events[0].function_name, 'Notify')
        target.write_bytes(b'invalid original')
        seeded = commit_file_with_backup(target, original)
        self.assertEqual(meta.get_source_path(action, slot), source)
        meta.set_source_path(action, target, slot)
        meta.set_skipped_sections(action, (), slot)
        meta.set_sync_stamp(action, seeded.stamp, slot)
        service.restore_previous_export(action, slot)
        self.assertIn('unverified_backup', meta.get_skipped_sections(action, slot))
        with self.assertRaisesRegex(ValueError, 'Export to a different path'):
            service.export_anim_file(action, self.arm, target, options=ExportOptions())
        self.assertEqual(target.read_bytes(), b'invalid original')

    def test_live_key_slot_wins_over_recorded_owner(self):
        from dotanim.pipeline.generic_pipeline import export_generic_clip
        from dotanim.platform import action_io

        if not action_io.supports_slotted_actions():
            self.skipTest('Requires native Action slots')
        face, smile = self.make_face()
        self.import_clip(AnimClipIR('Face', float_tracks=[FloatTrack(face.name, 'blendShape.Smile', 137,
                                                                  [Keyframe(0, 10), Keyframe(1, 10)])]))
        action = self.arm.animation_data.action
        alternate, bag = action_io.ensure_slot_channelbag(action, 'KEY', 'Alternate take')
        curve = bag.fcurves.new(smile.path_from_id('value'), index=0)
        curve.keyframe_points.insert(1, .9)
        curve.keyframe_points.insert(25, .9)
        face.data.shape_keys.animation_data.action_slot = alternate
        clip = export_generic_clip(action, self.arm, evaluation_mode='FCURVE')
        track, = clip.float_tracks
        self.assertAlmostEqual(track.keyframes[0].value, 90, places=4)

    def test_object_slot_metadata_is_isolated(self):
        from dotanim.pipeline.generic_pipeline import export_generic_clip
        from dotanim.platform import action_io

        if not action_io.supports_slotted_actions():
            self.skipTest('Requires native Action slots')
        self.import_clip(AnimClipIR('A', ClipType.LEGACY, sample_rate=45, settings=ClipSettings(loop_time=True),
                                   events=[AnimEvent(0, 'OnlyFirst')],
                                   float_tracks=[FloatTrack('Other', 'value', 114, [Keyframe(0, 1)])]))
        action = self.arm.animation_data.action
        other = self.object('Second rig', self.arm.data)
        second, _ = action_io.ensure_slot_channelbag(action, 'OBJECT', other.name)
        action_io.assign_action_slot(other, action, second)
        self.key_location(other.pose.bones['Hips'])
        action['unity_anim_clip_events'] = '[{"time": 0, "function_name": "Legacy"}]'
        action['unity_anim_clip_type'] = 'legacy'
        clip = export_anim_file(action, other, self.directory / 'B.anim', options=ExportOptions()).clip
        self.assertEqual((clip.events, clip.float_tracks, clip.settings.loop_time), ([], [], False))
        self.assertEqual((clip.clip_type, clip.sample_rate), (ClipType.GENERIC, 24))
        first = export_generic_clip(action, self.arm, evaluation_mode='FCURVE')
        self.assertEqual((first.events[0].function_name, first.sample_rate), ('OnlyFirst', 45))
        self.assertTrue(first.settings.loop_time)
        self.assertEqual(first.float_tracks[0].attribute, 'value')

    def test_facial_only_visual_export_suspends_unrelated_armature_action(self):
        from dotanim.pipeline.generic_pipeline import export_generic_clip
        from dotanim.pipeline.visual_binding import visual_evaluation
        from dotanim.platform import action_io

        face, smile = self.make_face()
        self.key_location(self.arm)
        walking = self.arm.animation_data.action
        walking_slot = action_io.active_action_slot(self.arm)
        self.addCleanup(bpy.data.actions.remove, walking)
        for frame, value in ((1, .1), (5, .9)):
            smile.value = value
            smile.keyframe_insert('value', frame=frame)
        keys = face.data.shape_keys
        facial = keys.animation_data.action
        self.addCleanup(bpy.data.actions.remove, facial)
        facial_slot = action_io.active_action_slot(keys)
        with visual_evaluation(self.scene, self.arm, {self.arm: (facial, None), keys: (facial, facial_slot)}):
            self.assertIsNone(self.arm.animation_data.action)
        clip = export_generic_clip(facial, self.arm, evaluation_mode='DEPSGRAPH')
        self.assertEqual(clip.transform_tracks, [])
        self.assertEqual(clip.float_tracks[0].attribute, 'blendShape.Smile')
        self.assertEqual(self.arm.animation_data.action, walking)
        self.assertEqual(action_io.active_action_slot(self.arm), walking_slot)

    def test_generator_only_fcurve_exports_in_direct_and_auto_modes(self):
        from dotanim.platform import action_io

        action = bpy.data.actions.new('Generator')
        self.addCleanup(bpy.data.actions.remove, action)
        slot, bag = action_io.ensure_slot_channelbag(action, 'OBJECT', self.arm.name)
        action_io.assign_action_slot(self.arm, action, slot)
        curve = bag.fcurves.new('location', index=0)
        generator = curve.modifiers.new('GENERATOR')
        generator.coefficients = (0, 1)
        self.assertFalse(curve.keyframe_points or curve.sampled_points)
        for mode in ('FCURVE', 'AUTO'):
            with self.subTest(mode=mode):
                clip = export_anim_file(action, self.arm, self.directory / f'{mode}.anim', options=ExportOptions(
                    evaluation_mode=mode, frame_range=(1, 7),
                )).clip
                track, = clip.transform_tracks
                self.assertTrue(track.position[0])
                self.assertAlmostEqual(abs(evaluate_curve(track.position[0], 3 / clip.sample_rate)), 4., places=4)

    def test_quaternion_crop_keeps_hold_until_end_boundary(self):
        from math import inf, sqrt
        from dotanim.pipeline.service import _sample_crop_clip_range

        rotation = tuple([Keyframe(0, a, out_slope=inf), Keyframe(.75, b, in_slope=inf)]
                         for a, b in zip((0, 0, 0, 1), (0, 0, 1, 0), strict=True))
        for zero in (False, True):
            clip = AnimClipIR('Stepped', sample_rate=2, transform_tracks=[TransformTrack('', rotation=rotation)])
            _sample_crop_clip_range(clip, .25, .75, zero_origin=zero)
            keys = clip.transform_tracks[0].rotation
            offset = .25 if zero else 0
            value = [evaluate_curve(axis, .74 - offset) for axis in keys]
            self.assertEqual(tuple(v / sqrt(sum(x*x for x in value)) for v in value), (0, 0, 0, 1))
            self.assertEqual(tuple(evaluate_curve(axis, .75 - offset) for axis in keys), (0, 0, 1, 0))

    def test_reexport_preserves_imported_bone_path_and_binding_hash(self):
        from dotanim.core.codec.yaml_bindings import binding_hash

        position = tuple([Keyframe(0, 0), Keyframe(1, value)] for value in (1, 0, 0))
        for kind, path, use_prefix in (
            (ClipType.GENERIC, 'Hips', True),
            (ClipType.LEGACY, f'{self.arm.name}/Hips', False),
        ):
            with self.subTest(kind=kind):
                self.arm.dotanim_settings.export_include_armature_prefix = use_prefix
                source = self.directory / f'{kind.value}.anim'
                write_anim_file(AnimClipIR(f'{kind.value} binding', kind, transform_tracks=[
                    TransformTrack(path, position=position),
                ]), source)
                self.assertEqual(bpy.ops.dotanim.import_clip(filepath=str(source)), {'FINISHED'})
                action = self.arm.animation_data.action
                self.addCleanup(bpy.data.actions.remove, action)
                self.assertEqual(bpy.ops.dotanim.quick_reexport(), {'FINISHED'})
                result = parse_anim_file(source)
                self.assertEqual([track.path for track in result.transform_tracks], [path])
                self.assertIn(f'      path: {binding_hash(path)}\n', source.read_text(encoding='utf-8'))

        self.arm.animation_data.action = None
        self.key_location(self.arm.pose.bones['Hips'])
        action = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        target = self.directory / 'native.anim'
        self.assertEqual(bpy.ops.dotanim.export_clip(filepath=str(target), include_armature_prefix=True), {'FINISHED'})
        track, = parse_anim_file(target).transform_tracks
        self.assertEqual(track.path, f'{self.arm.name}/Hips')

    def test_regular_export_to_linked_source_honors_explicit_prefix(self):
        from dotanim.core.codec.yaml_bindings import binding_hash

        position = tuple([Keyframe(0, 0), Keyframe(1, value)] for value in (1, 0, 0))
        prefixed = f'{self.arm.name}/Hips'
        for path, prefix, expected in (('Hips', True, prefixed), (prefixed, False, 'Hips')):
            with self.subTest(path=path, prefix=prefix):
                source = self.directory / f'source-{prefix}.anim'
                write_anim_file(AnimClipIR(f'Prefix {prefix}', transform_tracks=[
                    TransformTrack(path, position=position),
                ]), source)
                self.assertEqual(bpy.ops.dotanim.import_clip(filepath=str(source)), {'FINISHED'})
                self.addCleanup(bpy.data.actions.remove, self.arm.animation_data.action)
                self.assertEqual(bpy.ops.dotanim.export_clip(filepath=str(source), include_armature_prefix=prefix),
                                 {'FINISHED'})
                clip = parse_anim_file(source)
                self.assertEqual([track.path for track in clip.transform_tracks], [expected])
                self.assertIn(f'      path: {binding_hash(expected)}\n', source.read_text(encoding='utf-8'))

    def test_quick_reexport_keeps_prefix_from_newly_linked_clip(self):
        from dotanim.core.codec.yaml_bindings import binding_hash
        from dotanim.core.ir import ClipBinding
        from dotanim.pipeline.clip_metadata import get_source_path, get_sync_stamp
        from dotanim.platform.action_io import active_action_slot
        from dotanim.platform.backup_store import capture_sync_stamp

        position = tuple([Keyframe(0, 0), Keyframe(1, value)] for value in (1, 0, 0))
        source = self.directory / 'source.anim'
        target = self.directory / 'new.anim'
        expected = f'{self.arm.name}/Hips'
        write_anim_file(AnimClipIR('New link', transform_tracks=[TransformTrack('Hips', position=position)],
                                   bindings=(ClipBinding(binding_hash('Hips'), 1, 4, custom_type=22),)), source)
        self.assertEqual(bpy.ops.dotanim.import_clip(filepath=str(source)), {'FINISHED'})
        action = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        slot = active_action_slot(self.arm)
        self.arm.dotanim_settings.export_include_armature_prefix = False
        self.assertEqual(bpy.ops.dotanim.export_clip(filepath=str(target), include_armature_prefix=True), {'FINISHED'})
        self.assertEqual(get_source_path(action, slot), target.resolve())
        self.assertEqual(get_sync_stamp(action, slot), capture_sync_stamp(target))
        self.assertEqual([track.path for track in parse_anim_file(target).transform_tracks], [expected])

        self.assertEqual(bpy.ops.dotanim.quick_reexport(), {'FINISHED'})
        clip = parse_anim_file(target)
        self.assertEqual([track.path for track in clip.transform_tracks], [expected])
        self.assertEqual([(binding.path, binding.custom_type) for binding in clip.bindings],
                         [(binding_hash(expected), 22)])
        self.assertEqual(get_sync_stamp(action, slot), capture_sync_stamp(target))

    def test_regular_and_batch_export_honor_prefix_for_imported_paths(self):
        from dotanim.pipeline.service import batch_export_actions

        position = tuple([Keyframe(0, 0), Keyframe(1, value)] for value in (1, 0, 0))
        for index, path in enumerate(('Hips', f'{self.arm.name}/Hips', 'Character/Skeleton/Hips')):
            with self.subTest(path=path):
                source = self.directory / f'prefix-source-{index}.anim'
                write_anim_file(AnimClipIR(f'Prefix {index}', transform_tracks=[TransformTrack(path, position=position)]),
                                source)
                action = import_anim_file(source, self.arm, scene_fps=24, options=ImportOptions()).action
                self.addCleanup(bpy.data.actions.remove, action)
                for prefix in (False, True):
                    expected = path if index == 2 else (f'{self.arm.name}/Hips' if prefix else 'Hips')
                    target = self.directory / f'prefix-export-{index}-{prefix}.anim'
                    self.assertEqual(bpy.ops.dotanim.export_clip(filepath=str(target), include_armature_prefix=prefix),
                                     {'FINISHED'})
                    self.assertEqual([track.path for track in parse_anim_file(target).transform_tracks], [expected])
                    batch = batch_export_actions([action], self.arm, self.directory,
                                                 options=ExportOptions(include_armature_prefix=prefix))
                    self.assertEqual(batch.failed, ())
                    output, = batch.exported
                    self.assertEqual([track.path for track in parse_anim_file(output).transform_tracks], [expected])

    def test_fallback_bone_match_reexports_original_unity_path(self):
        from dotanim.pipeline.service import quick_reexport_action
        from dotanim.platform.action_io import active_action_slot
        from dotanim.platform.clip_properties import CONFLICTING_BONE_PATHS, get_clip_property, set_clip_property

        path = 'Character/Skeleton/Hips'
        position = tuple([Keyframe(0, 0), Keyframe(1, value)] for value in (1, 0, 0))
        self.import_clip(AnimClipIR('Fallback', transform_tracks=[TransformTrack(path, position=position)]))
        action = self.arm.animation_data.action
        slot = active_action_slot(self.arm)
        self.assertEqual(json.loads(get_clip_property(action, slot, CONFLICTING_BONE_PATHS)), {'Hips': path})
        old_name = self.arm.name
        self.arm.name = 'Renamed Rig'
        for legacy in (False, True):
            with self.subTest(legacy=legacy):
                if legacy:
                    set_clip_property(action, slot, CONFLICTING_BONE_PATHS, json.dumps({f'{old_name}/Hips': path}))
                result = quick_reexport_action(action, self.arm, options=ExportOptions(include_armature_prefix=False))
                self.assertEqual([track.path for track in result.clip.transform_tracks], [path])

    def test_scalar_transform_axes_keep_independent_infinity(self):
        keys = [Keyframe(0, 0, out_slope=1), Keyframe(1, 1, in_slope=1)]
        self.import_clip(AnimClipIR('Mixed infinity', sample_rate=24, settings=ClipSettings(stop_time=3), float_tracks=[
            FloatTrack('', 'm_LocalPosition.x', 4, keys, 3, 3),
            FloatTrack('', 'm_LocalPosition.y', 4, keys, 2, 2),
        ]))
        track, = self.export('FCURVE').transform_tracks
        for time in (.25, .65, 1.25, 1.9, 2.25, 2.95):
            self.assertAlmostEqual(evaluate_curve(track.position[0], time), evaluate_curve(keys, time, 3, 3), places=4)
            self.assertAlmostEqual(evaluate_curve(track.position[1], time), evaluate_curve(keys, time, 2, 2), places=4)

    def test_read_only_armature_blocks_mapping_edits(self):
        from dotanim.state.rig_profile import get_stored_bone_map, set_stored_bone_map
        from dotanim.ui import ops_mapping

        original = {'Hips': 'Hips'}
        set_stored_bone_map(self.arm, original)
        linked = Mock(wraps=self.arm, is_editable=False)
        message = 'The armature is not editable'
        with patch.object(ops_mapping, 'active_armature', return_value=linked):
            for name in ('initialize_rig', 'auto_map_bones', 'clear_mapping', 'pick_active_bone_for_slot',
                         'mirror_mapping', 'clear_slot', 'clear_invalid_mappings', 'freeze_tpose_snapshot',
                         'clear_tpose_snapshot', 'load_mapping_preset', 'load_meta_mapping'):
                with self.subTest(operator=name):
                    self.assertFalse(getattr(bpy.ops.dotanim, name).poll())
            for name in ('save_human_template', 'save_fbx_meta', 'save_mapping_preset', 'focus_mapped_bone',
                         'preview_tpose_snapshot', 'delete_mapping_preset'):
                with self.subTest(operator=name):
                    self.assertTrue(getattr(bpy.ops.dotanim, name).poll())
            with self.assertRaisesRegex(RuntimeError, message):
                bpy.ops.dotanim.auto_map_bones()
            operator = Mock()
            self.assertEqual(ops_mapping.DOTANIM_OT_auto_map_bones.execute(operator, context), {'CANCELLED'})
            operator.report.assert_called_once_with({'WARNING'}, message)
        self.assertEqual(get_stored_bone_map(self.arm), original)

    def add_nla_strip_modifier(self, kind):
        area = context.screen.areas[0]
        original_type = area.type
        try:
            area.type = 'NLA_EDITOR'
            region = next(region for region in area.regions if region.type == 'WINDOW')
            with context.temp_override(area=area, region=region):
                self.assertEqual(bpy.ops.nla.fmodifier_add(type=kind, only_active=False), {'FINISHED'})
        finally:
            area.type = original_type

    def test_strip_modifier_and_manual_blends_survive_failed_action_removal(self):
        from dotanim.pipeline import clip_switcher
        from dotanim.platform.action_io import curve_modifier_state, nla_strip_slot

        self.key_location(self.arm)
        animation = self.arm.animation_data
        action = animation.action
        track = animation.nla_tracks.new()
        strip = track.strips.new('Modified strip', 10, action)
        strip.frame_start_raw, strip.frame_end_raw = 10.25, 23.5
        strip.use_auto_blend = False
        strip.blend_in, strip.blend_out = 4, 2
        self.add_nla_strip_modifier('NOISE')
        modifier, = strip.modifiers
        modifier.strength, modifier.phase = .25, 1.75
        expected_modifier = curve_modifier_state(modifier)
        expected_slot = nla_strip_slot(strip)

        def fail_removal(target):
            self.assertEqual(target, action)
            self.assertIsNone(animation.action)
            self.assertIsNone(track.strips[0].action)
            raise RuntimeError('Final Action removal failed')

        with patch.object(clip_switcher, 'remove_action_and_unused_companions', side_effect=fail_removal):
            with self.assertRaisesRegex(RuntimeError, 'Final Action removal failed'):
                clip_switcher.delete_rig_action(self.arm, action)
        restored, = track.strips
        self.assertEqual(restored.action, action)
        self.assertEqual(nla_strip_slot(restored), expected_slot)
        self.assertEqual((restored.frame_start, restored.frame_end), (10.25, 23.5))
        self.assertEqual((restored.blend_in, restored.blend_out), (4, 2))
        self.assertEqual([curve_modifier_state(item) for item in restored.modifiers], [expected_modifier])
        self.assertTrue(clip_switcher.delete_rig_action(self.arm, action))
        self.assertFalse(track.strips)

    def test_late_action_removal_failure_restores_nla_strip(self):
        from dotanim.pipeline import clip_switcher
        from dotanim.platform.action_io import active_action_slot, curve_modifier_state, nla_strip_slot

        self.key_location(self.arm)
        animation = self.arm.animation_data
        action, slot = animation.action, active_action_slot(self.arm)
        self.addCleanup(bpy.data.actions.remove, action)
        track = animation.nla_tracks.new()
        strip = track.strips.new('Walking', 4, action)
        strip.action_frame_start = 1.5
        strip.action_frame_end = 4.5
        strip.scale = 1.25
        strip.frame_start_raw = 4.25
        strip.frame_end_raw = 12.25
        strip.use_auto_blend = False
        strip.blend_in, strip.blend_out = 4, 2
        strip.mute = True
        strip.blend_type = 'ADD'
        strip.extrapolation = 'HOLD_FORWARD'
        strip.influence = .375
        strip.use_animated_influence = True
        strip.use_animated_time = True
        strip.use_animated_time_cyclic = True
        strip.strip_time = 2.75
        for curve in strip.fcurves:
            curve.keyframe_points.clear()
            for index, (frame, value) in enumerate(((4.25, .375), (6.5, .625), (8.25, .25))):
                if curve.data_path == 'strip_time':
                    value *= 4
                point = curve.keyframe_points.insert(frame, value)
                point.interpolation = ('BEZIER', 'BACK', 'ELASTIC')[index]
                point.handle_left_type = point.handle_right_type = 'FREE'
                point.handle_left = (frame - .25, value + .125)
                point.handle_right = (frame + .5, value - .25)
                point.easing = ('EASE_IN', 'EASE_OUT', 'EASE_IN_OUT')[index]
                point.back, point.amplitude, point.period = 2.25 + index, .5 + index, .75 + index
            curve.extrapolation = 'LINEAR'
            curve.mute, curve.lock = True, True
            if hasattr(curve, 'auto_smoothing'):
                curve.auto_smoothing = 'CONT_ACCEL'
        strip.use_animated_time = False  # Blender retains the curve when its control is disabled.
        influence = next(curve for curve in strip.fcurves if curve.data_path == 'influence')
        noise = influence.modifiers.new('NOISE')
        noise.use_restricted_range = True
        noise.frame_start, noise.frame_end = 4.25, 8.25
        noise.blend_in, noise.blend_out = .25, .75
        noise.use_influence, noise.influence = True, .625
        noise.scale, noise.strength, noise.phase = 2.5, .25, 1.75
        noise.mute, noise.show_expanded = True, False
        generator = influence.modifiers.new('GENERATOR')
        generator.poly_order = 2
        generator.coefficients = (.25, -1.25, 2.5)
        influence.modifiers.active = generator

        def curve_state(strip):
            return {
                (curve.data_path, curve.array_index): (
                    curve.extrapolation, curve.mute, curve.lock, getattr(curve, 'auto_smoothing', None),
                    [(tuple(key.co), tuple(key.handle_left), tuple(key.handle_right), key.interpolation,
                      key.handle_left_type, key.handle_right_type, key.easing, key.back, key.amplitude, key.period)
                     for key in curve.keyframe_points],
                    [(curve_modifier_state(modifier), modifier.active, modifier.show_expanded)
                     for modifier in curve.modifiers],
                )
                for curve in strip.fcurves
            }

        expected_curves = curve_state(strip)
        self.assertEqual(set(expected_curves), {('influence', 0), ('strip_time', 0)})
        properties = ('name', 'action', 'frame_start', 'frame_end', 'action_frame_start', 'action_frame_end',
                      'scale', 'mute', 'blend_type', 'blend_in', 'blend_out', 'extrapolation', 'influence',
                      'strip_time', 'use_animated_influence', 'use_animated_time', 'use_animated_time_cyclic')
        expected = tuple(getattr(strip, prop) for prop in properties)
        expected_slot = nla_strip_slot(strip)

        def fail_remove(target):
            self.assertEqual(target, action)
            self.assertFalse(track.strips)
            self.assertIsNone(animation.action)
            raise RuntimeError('Final Action removal failed')

        with patch.object(clip_switcher, 'remove_action_and_unused_companions', side_effect=fail_remove):
            with self.assertRaisesRegex(RuntimeError, 'Final Action removal failed'):
                clip_switcher.delete_rig_action(self.arm, action, force_remove_shared=True)
        restored, = track.strips
        self.assertEqual(tuple(getattr(restored, prop) for prop in properties), expected)
        self.assertEqual(curve_state(restored), expected_curves)
        self.assertEqual(nla_strip_slot(restored), expected_slot)
        self.assertEqual(animation.action, action)
        self.assertEqual(active_action_slot(self.arm), slot)

    def test_unsupported_nla_modifier_blocks_deletion_before_removing_any_strip(self):
        from dotanim.pipeline import clip_switcher

        self.key_location(self.arm)
        animation = self.arm.animation_data
        action = animation.action
        self.addCleanup(bpy.data.actions.remove, action)
        track = animation.nla_tracks.new()
        first = track.strips.new('First', 1, action)
        second = track.strips.new('Second', 25, action)
        first.name = 'First'
        expected_pointers = [strip.as_pointer() for strip in track.strips]
        second.use_animated_influence = True
        envelope = second.fcurves[0].modifiers.new('ENVELOPE')
        point = envelope.control_points.add(25)
        point.min, point.max = -.25, .75

        with patch.object(clip_switcher, 'remove_action_and_unused_companions') as remove_action:
            with self.assertRaisesRegex(ValueError, 'unsupported NLA control curve modifier'):
                clip_switcher.delete_rig_action(self.arm, action, force_remove_shared=True)
        remove_action.assert_not_called()
        self.assertEqual([strip.as_pointer() for strip in track.strips], expected_pointers)
        self.assertEqual(first.name, 'First')
        self.assertEqual(tuple((key.frame, key.min, key.max) for key in envelope.control_points), ((25, -.25, .75),))
        self.assertEqual(animation.action, action)

    def test_unsupported_strip_modifier_blocks_deletion_before_removing_any_strip(self):
        from dotanim.pipeline import clip_switcher

        self.key_location(self.arm)
        animation = self.arm.animation_data
        action = animation.action
        self.addCleanup(bpy.data.actions.remove, action)
        track = animation.nla_tracks.new()
        first = track.strips.new('First', 1, action)
        second = track.strips.new('Second', 25, action)
        first.select = False
        self.add_nla_strip_modifier('ENVELOPE')
        envelope, = second.modifiers
        envelope.control_points.add(25)
        expected_points = tuple((key.frame, key.min, key.max) for key in envelope.control_points)
        expected_pointers = [strip.as_pointer() for strip in track.strips]

        with patch.object(clip_switcher, 'remove_action_and_unused_companions') as remove_action:
            with self.assertRaisesRegex(ValueError, 'unsupported NLA strip modifier'):
                clip_switcher.delete_rig_action(self.arm, action)
        remove_action.assert_not_called()
        self.assertEqual([strip.as_pointer() for strip in track.strips], expected_pointers)
        self.assertEqual(tuple((key.frame, key.min, key.max) for key in envelope.control_points), expected_points)
        self.assertEqual(animation.action, action)

    def test_clip_deletion_reports_nla_tweak_mode(self):
        self.key_location(self.arm)
        animation = self.arm.animation_data
        action = animation.action
        self.addCleanup(bpy.data.actions.remove, action)
        track = animation.nla_tracks.new()
        strip = track.strips.new('Tweak target', 1, action)
        track.select = strip.select = True
        animation.use_tweak_mode = True
        try:
            self.assertTrue(animation.use_tweak_mode)
            self.assertEqual(bpy.ops.dotanim.delete_clip(action_name=action.name), {'CANCELLED'})
            self.assertEqual(list(track.strips), [strip])
        finally:
            animation.use_tweak_mode = False
        self.assertEqual(animation.action, action)

    def test_malformed_metadata_and_events_dirty(self):
        from dotanim.platform.clip_properties import set_clip_property
        from dotanim.pipeline.generic_pipeline import export_generic_clip
        from dotanim.pipeline.source_fidelity import SOURCE_FIDELITY_KEY, inspect_source_fidelity
        from dotanim.platform.action_io import active_action_slot, slot_metadata_owner

        self.import_clip(AnimClipIR('Metadata', events=[AnimEvent(.25, 'Original')]))
        action, slot = self.arm.animation_data.action, active_action_slot(self.arm)
        self.assertEqual(session_state.action_sync_status(action, slot), 'SYNCED')
        set_clip_property(action, slot, 'unity_anim_clip_events', '[{"time": 0, "function_name": "Edited"}]')
        self.assertEqual(session_state.refresh_action_sync_status(action, slot), 'DIRTY')
        set_clip_property(action, slot, 'unity_anim_clip_settings', 'bad')
        self.assertFalse(export_generic_clip(action, self.arm, evaluation_mode='FCURVE').settings.loop_time)
        set_clip_property(action, slot, 'unity_anim_clip_events', '{malformed')
        set_clip_property(action, slot, 'unity_anim_clip_passthrough_floats', '42')
        with self.assertRaisesRegex(ValueError, 'Export to a different path'):
            export_anim_file(action, self.arm, self.directory / 'input.anim', options=ExportOptions())
        owner, handle = slot_metadata_owner(action, slot)
        owner[SOURCE_FIDELITY_KEY] = {handle: '7-bytes'} if handle else '7-bytes'
        self.assertEqual(inspect_source_fidelity(action, slot).state, 'INVALID')

    def test_quick_reexport_preserves_yaml_version_without_binding_metadata(self):
        from dotanim.platform.action_io import active_action_slot
        from dotanim.platform.clip_properties import (
            BINDING_METADATA, SLOT_METADATA, clip_metadata_digest, get_clip_property, object_slot_handle,
        )

        self.assertEqual(self.arm.dotanim_settings.export_yaml_version, 'V7')
        for version in (6, 7, 8):
            with self.subTest(version=version):
                source = self.directory / f'v{version}.anim'
                write_anim_file(AnimClipIR(f'Version {version}', yaml_version=version, events=[AnimEvent()]), source)
                self.assertEqual(bpy.ops.dotanim.import_clip(filepath=str(source)), {'FINISHED'})
                action = self.arm.animation_data.action
                self.addCleanup(bpy.data.actions.remove, action)
                slot = active_action_slot(self.arm)
                self.assertIsNone(get_clip_property(action, slot, BINDING_METADATA))
                self.assertEqual(bpy.ops.dotanim.quick_reexport(), {'FINISHED'})
                self.assertEqual(parse_anim_file(source).yaml_version, version)
                if version == 8:
                    digest = clip_metadata_digest(action, slot)
                    handle = object_slot_handle(action, slot)
                    if handle:
                        self.assertEqual(action[SLOT_METADATA][handle]['yaml_version'], version)
                    action['unity_anim_clip_metadata']['yaml_version'] = 7
                    self.assertNotEqual(clip_metadata_digest(action, slot), digest)

    def test_unknown_yaml_version_blocks_linked_overwrites(self):
        from dotanim.core.codec import write_anim_text
        from dotanim.pipeline.clip_metadata import get_skipped_sections
        from dotanim.pipeline.service import quick_reexport_action
        from dotanim.platform.action_io import active_action_slot

        source = self.directory / 'future.anim'
        original = write_anim_text(AnimClipIR('Future', events=[AnimEvent()])).replace(
            '  serializedVersion: 7\n', '  serializedVersion: 9\n  m_FutureField: 1\n', 1,
        ).encode('utf-8')
        source.write_bytes(original)
        action = import_anim_file(source, self.arm, scene_fps=24, options=ImportOptions()).action
        self.addCleanup(bpy.data.actions.remove, action)
        self.assertEqual(get_skipped_sections(action, active_action_slot(self.arm)), ('serializedVersion',))
        with self.assertRaisesRegex(ValueError, 'skipped sections.*serializedVersion'):
            quick_reexport_action(action, self.arm, options=ExportOptions(), allow_overwrite_conflict=True)
        with self.assertRaisesRegex(ValueError, 'skipped sections.*serializedVersion'):
            export_anim_file(action, self.arm, source, options=ExportOptions())
        self.assertEqual(source.read_bytes(), original)
        target = self.directory / 'compatible.anim'
        export_anim_file(action, self.arm, target, options=ExportOptions())
        self.assertEqual(parse_anim_file(target).yaml_version, 7)

    def _partial_copy_source(self, *, skipped=False, activation=False, integer=False):
        from dotanim.core.codec import write_anim_text
        from dotanim.core.codec.yaml_bindings import make_activation_float_track
        from dotanim.pipeline.clip_metadata import get_source_path, get_sync_stamp
        from dotanim.platform.action_io import active_action_slot

        tracks = []
        if activation:
            tracks.append(make_activation_float_track('', [(0, 1), (1, 0)]))
        if integer:
            tracks.append(FloatTrack('Renderer', 'm_Enabled', 23, [Keyframe(0, 1)], is_int_curve=True))
        source = self.directory / 'original.anim'
        yaml = write_anim_text(AnimClipIR('Original', float_tracks=tracks, events=[AnimEvent(function_name='Keep')]))
        if skipped:
            yaml = yaml.replace('m_PPtrCurves: []', 'm_PPtrCurves: [unsupported]')
        source.write_text(yaml, encoding='utf-8')
        action = import_anim_file(source, self.arm, scene_fps=24,
                                  options=ImportOptions(include_activation_tracks=activation)).action
        self.addCleanup(bpy.data.actions.remove, action)
        slot = active_action_slot(self.arm)
        stamp = get_sync_stamp(action, slot)
        original = source.read_bytes()
        self.assertIsNotNone(stamp)

        def check_source():
            self.assertEqual(get_source_path(action, slot), source.resolve())
            self.assertEqual(get_sync_stamp(action, slot), stamp)
            self.assertEqual(source.read_bytes(), original)

        return check_source

    def _check_partial_copy(self, save, check_source):
        target = self.directory / 'copy.anim'
        with patch('dotanim.pipeline.service.temporary_file') as temporary:
            self.assertEqual(save(target, False), {'CANCELLED'})
            temporary.assert_not_called()
        self.assertFalse(target.exists())
        self.assertEqual(list(self.directory.glob('.dotanim_*.tmp')), [])
        check_source()
        self.assertEqual(save(target, True), {'FINISHED'})
        check_source()
        copy = parse_anim_file(target)
        self.assertEqual(copy.events[0].function_name, 'Keep')
        return copy

    def _browser_partial_copy(self, check_source, warning, **toggle):
        from dotanim.ui.ops_export import DOTANIM_OT_export_anim as operator

        execute = operator.execute
        copies = []

        def browse(owner, current):
            picker = SimpleNamespace(active_object=self.arm, scene=self.scene, window_manager=Mock())
            self.assertEqual(owner.invoke(picker, None), {'RUNNING_MODAL'})
            picker.window_manager.fileselect_add.assert_called_once_with(owner)
            for name, value in toggle.items():
                self.assertFalse(owner._copy_warnings)
                previous = getattr(owner, name)
                setattr(owner, name, value)
                self.assertTrue(owner.check(current))
                self.assertIn(warning, ' '.join(owner._copy_warnings))
                setattr(owner, name, previous)
                self.assertTrue(owner.check(current))
                self.assertFalse(owner._copy_warnings)
                setattr(owner, name, value)
                self.assertTrue(owner.check(current))
            self.assertIn(warning, ' '.join(owner._copy_warnings))
            self.assertFalse(owner.allow_partial_copy)

            def save(target, allow):
                owner.filepath = str(target)
                owner.allow_partial_copy = allow
                result = execute(owner, current)
                self.assertIn(warning, ' '.join(owner._copy_warnings))
                return result

            copies.append(self._check_partial_copy(save, check_source))
            return {'FINISHED'}

        with patch.object(operator, 'execute', browse):
            self.assertEqual(bpy.ops.dotanim.export_clip(include_activation_tracks=True, yaml_version='V7'),
                             {'FINISHED'})
        return copies[0]

    def test_browser_partial_copy_skipped_sections(self):
        check_source = self._partial_copy_source(skipped=True)
        self._browser_partial_copy(check_source, 'm_PPtrCurves')

    def test_browser_partial_copy_activation_toggle(self):
        check_source = self._partial_copy_source(activation=True)
        copy = self._browser_partial_copy(check_source, 'Bridged Unity Activation Tracks', include_activation_tracks=False)
        self.assertFalse(copy.float_tracks)

    def test_browser_partial_copy_integer_downgrade(self):
        check_source = self._partial_copy_source(integer=True)
        copy = self._browser_partial_copy(check_source, 'isIntCurve', yaml_version='V6')
        self.assertEqual(copy.yaml_version, 6)
        self.assertFalse(copy.float_tracks[0].is_int_curve)

    def test_direct_partial_copy_skipped_and_activation(self):
        check_source = self._partial_copy_source(skipped=True, activation=True)

        def save(target, allow):
            return bpy.ops.dotanim.export_clip(filepath=str(target), include_activation_tracks=False,
                                               allow_partial_copy=allow)

        self.assertFalse(self._check_partial_copy(save, check_source).float_tracks)

    def test_v7_custom_type_and_integer_curve_survive_linked_reexport(self):
        from dotanim.core.codec import write_anim_text
        from dotanim.pipeline.service import INT_CURVE_DOWNGRADE_WARNING, quick_reexport_action
        from dotanim.platform.backup_store import latest_backup

        track = FloatTrack('Renderer', 'm_Enabled', 23, [Keyframe(0, 1)], is_int_curve=True)
        source = self.directory / 'Renderer.anim'
        source.write_text(write_anim_text(AnimClipIR('Renderer', float_tracks=[track])).replace(
            '      customType: 0\n', '      customType: 22\n'), encoding='utf-8', newline='\n')
        action = import_anim_file(source, self.arm, scene_fps=24, options=ImportOptions()).action
        self.addCleanup(bpy.data.actions.remove, action)

        self.assertEqual(bpy.ops.dotanim.quick_reexport(), {'FINISHED'})
        original = source.read_bytes()
        self.assertIn(b'customType: 22\n', original)
        clip = parse_anim_file(source)
        self.assertTrue(clip.float_tracks[0].is_int_curve)
        self.assertEqual(clip.unsupported_sections, ())
        backup = latest_backup(source)
        options = ExportOptions(yaml_version=6)
        for export, args in ((quick_reexport_action, (action, self.arm)),
                             (export_anim_file, (action, self.arm, source))):
            with self.subTest(export=export.__name__), self.assertRaisesRegex(ValueError, 'drops isIntCurve') as caught:
                export(*args, options=options)
            self.assertIn(INT_CURVE_DOWNGRADE_WARNING, caught.exception.warnings)
            self.assertEqual(source.read_bytes(), original)
            self.assertEqual(latest_backup(source), backup)

        target = self.directory / 'Renderer-v6.anim'
        result = export_anim_file(action, self.arm, target, options=options)
        self.assertIn(INT_CURVE_DOWNGRADE_WARNING, result.warnings)
        written = parse_anim_file(target)
        self.assertEqual(written.yaml_version, 6)
        self.assertFalse(written.float_tracks[0].is_int_curve)
        self.assertEqual(written.bindings[0].custom_type, 22)

    def test_v6_downgrade_detects_integer_flag_on_editable_blendshape(self):
        from dotanim.pipeline.service import INT_CURVE_DOWNGRADE_WARNING

        face, _ = self.make_face()
        self.import_clip(AnimClipIR('Integer', float_tracks=[
            FloatTrack(face.name, 'blendShape.Smile', 137, [Keyframe(0, 1)], is_int_curve=True),
        ]))
        action = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        target = self.directory / 'Integer-v6.anim'
        result = export_anim_file(action, self.arm, target, options=ExportOptions(yaml_version=6))
        self.assertIn(INT_CURVE_DOWNGRADE_WARNING, result.warnings)
        self.assertTrue(result.clip.float_tracks[0].is_int_curve)
        self.assertFalse(parse_anim_file(target).float_tracks[0].is_int_curve)

    def test_v8_binding_metadata_survives_linked_reexport(self):
        from dotanim.core.codec import write_anim_text

        clip = AnimClipIR('Bindings', yaml_version=8, float_tracks=[
            FloatTrack('Child', 'm_Enabled', 114, [Keyframe(0, 1)]),
        ])
        source = self.directory / 'V8.anim'
        text = write_anim_text(clip).replace('isSerializeReferenceCurve: 0', 'isSerializeReferenceCurve: 1')
        source.write_text(text.replace('metaData: 0', 'metaData: 68719476736'), encoding='utf-8')
        action = import_anim_file(source, self.arm, scene_fps=24, options=ImportOptions()).action
        self.addCleanup(bpy.data.actions.remove, action)
        self.assertEqual(bpy.ops.dotanim.quick_reexport(), {'FINISHED'})
        written = parse_anim_file(source)
        self.assertEqual(written.yaml_version, 8)
        binding, = written.bindings
        self.assertEqual((binding.is_serialize_reference_curve, binding.metadata), (True, 68719476736))

    def test_deep_and_oversized_pending_profile_are_ignored(self):
        from dotanim.state import rig_profile, rig_profile_codec

        for payload in ('[' * 4000 + '0' + ']' * 4000, ' ' * (rig_profile_codec.MAX_PROFILE_CHARS + 1)):
            self.arm[rig_profile.PROFILE_KEY] = payload
            self.assertEqual(rig_profile.peek_stored_bone_map(self.arm), {})
            self.assertFalse(rig_profile.hydrate_rig_profile(self.arm))

    def test_malformed_legacy_companions_do_not_break_clip_operations(self):
        from dotanim.pipeline.clip_inspector import refresh_clip_list_cache
        from dotanim.platform import action_io

        face, _ = self.make_face()
        keys = face.data.shape_keys
        self.key_location(self.spine)
        action = self.arm.animation_data.action
        unrelated = bpy.data.actions.new('Unrelated malformed companion property')
        self.addCleanup(bpy.data.actions.remove, unrelated)
        self.addCleanup(bpy.data.actions.remove, action)
        unrelated[action_io._LEGACY_KEY_ACTIONS] = 'not a mapping'
        refresh_clip_list_cache(self.arm, scene=self.scene)
        self.assertFalse(action_io.is_companion_action(action))
        for malformed in ('not a mapping', {'not an action': 'also malformed'}):
            action[action_io._LEGACY_KEY_ACTIONS] = malformed
            self.assertEqual(action_io.companion_actions(action), ())
            self.assertEqual(action_io.other_action_users(action, self.arm), ())
            self.assertIsNone(action_io.find_legacy_companion_key_action(action, keys))
            self.assertEqual(action_io.action_frame_range(action), (1, 5))

    def test_key_slot_lookup_and_scene_range_respect_rig_bindings(self):
        from dotanim.pipeline.clip_switcher import switch_rig_action
        from dotanim.platform import action_io

        face, _ = self.make_face()
        keys = face.data.shape_keys
        remote_mesh = face.data.copy()
        self.addCleanup(bpy.data.meshes.remove, remote_mesh)
        remote_keys = remote_mesh.shape_keys
        remote_scene = bpy.data.scenes.new('Remote Key Scene')
        self.addCleanup(bpy.data.scenes.remove, remote_scene)
        remote_face = bpy.data.objects.new('Remote Face', remote_mesh)
        self.addCleanup(bpy.data.objects.remove, remote_face, do_unlink=True)
        remote_scene.collection.objects.link(remote_face)
        self.key_location(self.spine)
        action = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        self.addCleanup(setattr, self.scene, 'frame_end', self.scene.frame_end)
        self.addCleanup(setattr, self.scene, 'frame_start', self.scene.frame_start)
        remote_slot, _ = action_io.ensure_slot_channelbag(action, 'KEY', keys.name)
        remote_action = action if action_io.supports_slotted_actions() else remote_slot.target
        if remote_action != action:
            self.addCleanup(bpy.data.actions.remove, remote_action)
        action_io.assign_action_slot(remote_keys, remote_action, remote_slot, record_owner=False)
        remote_keys.key_blocks['Smile'].keyframe_insert(data_path='value', frame=600)
        for index in (None, action_io.index_slot_bindings()):
            self.assertIsNone(action_io.find_action_slot(action, keys, 'KEY', bindings=index))
        self.assertEqual(action_io.action_frame_range(action), (1, 600))
        self.assertEqual(action_io.action_frame_range(action, key_slots=()), (1, 5))
        self.assertEqual(action_io.action_frame_range(action, key_slots=(remote_slot,)), (1, 600))
        self.assertEqual(switch_rig_action(self.arm, action, scene=self.scene, sync_scene_range=True), (1, 5))

        local_face, smile = self.make_face()
        local_keys = local_face.data.shape_keys
        local_slot, _ = action_io.ensure_slot_channelbag(action, 'KEY', local_keys.name)
        local_action = action if action_io.supports_slotted_actions() else local_slot.target
        if local_action != action:
            self.addCleanup(bpy.data.actions.remove, local_action)
        action_io.assign_action_slot(local_keys, local_action, local_slot)
        smile.keyframe_insert(data_path='value', frame=20)
        action_io.clear_action_binding(local_keys)
        self.assertEqual(switch_rig_action(self.arm, action, scene=self.scene, sync_scene_range=True), (1, 20))

    def test_reset_neutral_and_clip_switch_preserve_linked_key_on_local_mesh_object(self):
        from dotanim.pipeline.clip_switcher import reset_rig_neutral, switch_rig_action
        from dotanim.platform import action_io
        from dotanim.platform.rig_inspector import shared_shape_keys

        face, smile = self.make_face()
        smile.value = .625
        library = self.directory / 'keys.blend'
        bpy.data.libraries.write(str(library), {face.data})
        with bpy.data.libraries.load(str(library), link=True) as (_, requested):
            requested.meshes = [face.data.name]
        mesh, = requested.meshes
        self.addCleanup(bpy.data.meshes.remove, mesh)
        linked_face = self.object('Local object with linked Keys', mesh)
        linked_face.parent = self.arm
        keys = mesh.shape_keys
        self.assertFalse(keys.is_editable)
        self.assertEqual(shared_shape_keys({keys}, self.arm, self.scene), {keys})
        reset_rig_neutral(self.arm, scene=self.scene)
        self.assertAlmostEqual(keys.key_blocks['Smile'].value, .625)
        self.key_location(self.spine)
        action = self.arm.animation_data.action
        self.addCleanup(bpy.data.actions.remove, action)
        slot, _ = action_io.ensure_slot_channelbag(action, 'KEY', keys.name)
        if not action_io.supports_slotted_actions():
            self.addCleanup(bpy.data.actions.remove, slot.target)
        self.assertIsNotNone(action_io.find_key_action_slot(action, keys)[1])
        switch_rig_action(self.arm, action, scene=self.scene, meshes=(linked_face,))
        self.assertIsNone(keys.animation_data)
        self.assertAlmostEqual(keys.key_blocks['Smile'].value, .625)

    def test_linked_rig_reads_portable_mapping_without_allocating_settings(self):
        from dotanim.platform.namespace import RIG_PROPERTY
        from dotanim.state import rig_profile

        mapping = {'Hips': 'Hips', 'Spine': 'Spine'}
        for key in (rig_profile.PROFILE_KEY, rig_profile._LEGACY_PROFILE_KEY):
            with self.subTest(key=key):
                self.arm[key] = json.dumps({'bone_map': mapping})
                library = self.directory / f'{key}.blend'
                bpy.data.libraries.write(str(library), {self.arm})
                del self.arm[key]
                with bpy.data.libraries.load(str(library), link=True) as (_, requested):
                    requested.objects = [self.arm.name]
                rig, = requested.objects
                self.addCleanup(bpy.data.objects.remove, rig, do_unlink=True)
                self.assertFalse(rig.is_editable)
                self.assertNotIn(RIG_PROPERTY, rig)
                self.assertFalse(rig_profile.hydrate_rig_profile(rig))
                self.assertEqual(rig_profile.peek_stored_bone_map(rig), mapping)
                self.assertEqual(rig_profile.get_stored_bone_map(rig), mapping)
                self.assertNotIn(RIG_PROPERTY, rig)

    def test_rig_profile_rejects_embedded_nul_in_bone_names(self):
        from dotanim.state import rig_profile

        invalid = {'Hips': 'root\x00end', 'Spine': 'Spine'}
        with self.assertRaisesRegex(ValueError, 'valid UTF-8 strings'):
            rig_profile.set_stored_bone_map(self.arm, invalid)
        self.arm[rig_profile.PROFILE_KEY] = json.dumps({'bone_map': invalid})
        self.assertEqual(rig_profile.peek_stored_bone_map(self.arm), {'Spine': 'Spine'})
        self.assertEqual(rig_profile.get_stored_bone_map(self.arm), {'Spine': 'Spine'})


class SnapshotUndo(unittest.TestCase):
    def test_file_reload_starts_linked(self):
        from dotanim.platform import action_io
        from dotanim.pipeline import clip_metadata as meta
        dotanim.register()
        self.addCleanup(dotanim.unregister)
        directory = Path(self.enterContext(TemporaryDirectory()))
        data = bpy.data.armatures.new('Reload data')
        rig = bpy.data.objects.new('Reload rig', data)
        context.scene.collection.objects.link(rig)
        action = bpy.data.actions.new('Reload link')
        slot, _ = action_io.ensure_slot_channelbag(action, 'OBJECT', rig.name)
        action_io.assign_action_slot(rig, action, slot)
        target = (directory / 'Linked.anim').resolve()
        target.write_bytes(b'original')
        meta.set_source_path(action, target, slot)
        session_state.approve_export_path(action, slot, target)
        self.assertTrue(session_state.is_export_path_approved(action, slot, target))
        session_state.mark_action_synced(action, slot)
        blend = str(directory / 'reload.blend')
        self.assertEqual(bpy.ops.wm.save_as_mainfile(filepath=blend, copy=True), {'FINISHED'})
        self.assertEqual(bpy.ops.wm.open_mainfile(filepath=blend), {'FINISHED'})
        rig = bpy.data.objects['Reload rig']
        slot = action_io.active_action_slot(rig)
        self.assertEqual(meta.get_source_path(rig.animation_data.action, slot), target)
        self.assertFalse(session_state.is_export_path_approved(rig.animation_data.action, slot, target))
        self.assertEqual(session_state.action_sync_status(rig.animation_data.action, slot), 'UNKNOWN')

    def test_clear_and_undo_restore_slot_payload(self):
        from dotanim.pipeline.source_fidelity import SOURCE_FIDELITY_KEY, inspect_source_fidelity
        from dotanim.platform.action_io import active_action_slot, assign_action_slot, ensure_slot_channelbag, slot_metadata_owner

        dotanim.register()
        self.addCleanup(dotanim.unregister)
        data = bpy.data.armatures.new('Snapshot Undo Bones')
        rig = bpy.data.objects.new('Snapshot Undo Rig', data)
        context.scene.collection.objects.link(rig)
        context.view_layer.objects.active = rig
        action = bpy.data.actions.new('Snapshot Undo Clip')
        slot, _ = ensure_slot_channelbag(action, 'OBJECT', rig.name)
        assign_action_slot(rig, action, slot)
        owner, handle = slot_metadata_owner(action, slot)
        owner[SOURCE_FIDELITY_KEY] = {handle: 'saved payload'} if handle else 'saved payload'
        session_state.mark_action_synced(action, slot)
        bpy.ops.ed.undo_push(message='Before clearing')
        self.assertEqual(bpy.ops.dotanim.clear_source_snapshot(), {'FINISHED'})
        self.assertEqual(inspect_source_fidelity(action, slot).state, 'NONE')
        self.assertEqual(session_state.refresh_action_sync_status(action, slot), 'DIRTY')
        bpy.ops.ed.undo_push(message='After clearing')
        self.assertEqual(bpy.ops.ed.undo(), {'FINISHED'})
        rig = context.active_object
        action = rig.animation_data.action
        self.assertEqual(inspect_source_fidelity(action, active_action_slot(rig)).size_bytes, len('saved payload'))
        self.assertEqual(session_state.refresh_action_sync_status(action, active_action_slot(rig)), 'SYNCED')
        self.assertEqual(bpy.ops.ed.redo(), {'FINISHED'})
        rig = context.active_object
        action = rig.animation_data.action
        self.assertEqual(session_state.refresh_action_sync_status(action, active_action_slot(rig)), 'DIRTY')


    def test_undo_restores_inspector_shapekey_mute_without_handler(self):
        from dotanim.pipeline.clip_inspector import cached_clip_summary, inspect_rig_clip
        from dotanim.pipeline.generic_pipeline import import_generic_clip
        from dotanim.platform.action_io import active_action_slot, iter_slot_fcurves

        dotanim.register()
        self.addCleanup(dotanim.unregister)
        rig = bpy.data.objects.new('Mute Undo Rig', bpy.data.armatures.new('Mute Undo Bones'))
        context.scene.collection.objects.link(rig)
        context.view_layer.objects.active = rig
        mesh = bpy.data.meshes.new('Mute Undo Mesh')
        mesh.from_pydata([(0, 0, 0)], [], [])
        face = bpy.data.objects.new('Mute Undo Face', mesh)
        context.scene.collection.objects.link(face)
        face.parent = rig
        face.shape_key_add(name='Basis')
        face.shape_key_add(name='Smile')
        action = import_generic_clip(AnimClipIR('Mute Undo Clip', float_tracks=[
            FloatTrack(face.name, 'blendShape.Smile', 137, [Keyframe(0, 0), Keyframe(1, 80)]),
        ]), rig)
        keys = face.data.shape_keys
        key_action = keys.animation_data.action
        curve, = iter_slot_fcurves(key_action, active_action_slot(keys))
        session_state.mark_action_synced(action, active_action_slot(rig))
        self.assertFalse(inspect_rig_clip(rig, action).blendshapes[0].muted)
        bpy.ops.ed.undo_push(message='Before mute')
        curve.mute = True
        self.assertFalse(cached_clip_summary(rig, action, scene_fps=60).blendshapes[0].muted)
        self.assertTrue(inspect_rig_clip(rig, action, force=True).blendshapes[0].muted)
        self.assertEqual(session_state.action_sync_status(action, active_action_slot(rig)), 'DIRTY')
        bpy.ops.ed.undo_push(message='After mute')
        self.assertEqual(bpy.ops.ed.undo(), {'FINISHED'})
        rig = context.active_object
        action = rig.animation_data.action
        self.assertFalse(inspect_rig_clip(rig, action, force=True).blendshapes[0].muted)
        self.assertEqual(session_state.action_sync_status(action, active_action_slot(rig)), 'SYNCED')


def load_tests(loader, tests, pattern):
    """Keep file reload and undo tests after all other legacy cases."""
    regular = unittest.TestSuite()
    undo = unittest.TestSuite()
    for group in tests:
        for case in group:
            target = undo if isinstance(case, SnapshotUndo) else regular
            target.addTest(case)
    regular.addTests(undo)
    return regular


if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        sys.exit(1)
