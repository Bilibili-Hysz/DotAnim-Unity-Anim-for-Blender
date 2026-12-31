# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Check the standalone extension's source and manifest without importing Blender."""

import ast
from collections import defaultdict
from graphlib import TopologicalSorter
from importlib.util import resolve_name
from pathlib import Path
import re
from string import Formatter
from sys import stdlib_module_names
import tomllib
import unittest

import _core_import  # noqa: F401 - expose standalone modules before importing dotanim

from dotanim.platform.i18n_catalog import CONTEXT, TRANSLATIONS_DICT


PACKAGE = Path(__file__).resolve().parents[1] / 'dotanim'
LAYERS = ('core', 'platform', 'state', 'pipeline', 'ui', '__init__')


def _imported_modules(imports):
    for node in imports:
        if isinstance(node, ast.Import):
            yield from (alias.name.split('.')[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            yield node.module.split('.')[0]


def _package_imports(path, imports, modules):
    package = '.'.join(('dotanim', *path.parts[:-1]))
    for node in imports:
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name('.' * node.level + (node.module or ''), package)
            names = []
            for alias in node.names:
                candidate = f'{base}.{alias.name}'
                names.append(candidate if candidate in modules or node.module is None else base)
        else:
            continue
        for name in names:
            if name == 'dotanim' or name.startswith('dotanim.'):
                yield node.lineno, name


class ASTIndex:
    """Collect node types and function-local imports during one traversal per source."""

    def __init__(self, path, source):
        self.tree = ast.parse(source, filename=str(path))
        self.by_type = defaultdict(list)
        self.local_imports = []
        self._visit(self.tree, None)
        self.imports = tuple(self.nodes(ast.Import, ast.ImportFrom))
        self.external = set(_imported_modules(self.imports))

    def _visit(self, node, function):
        self.by_type[type(node)].append(node)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            function = node.name
        if function and isinstance(node, ast.ImportFrom) and node.level:
            self.local_imports.append((function, node.lineno))
        for child in ast.iter_child_nodes(node):
            self._visit(child, function)

    def nodes(self, *types):
        for kind in types:
            yield from self.by_type.get(kind, ())


class StaticGuards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.paths = tuple(path.relative_to(PACKAGE) for path in PACKAGE.rglob('*'))
        cls.files = {path: (PACKAGE / path).read_bytes() for path in cls.paths
                     if '__pycache__' not in path.parts and (PACKAGE / path).is_file()}
        cls.sources = {path: data for path, data in cls.files.items() if path.suffix == '.py'}
        cls.index = {path: ASTIndex(path, data) for path, data in cls.sources.items()}
        cls.trees = {path: index.tree for path, index in cls.index.items()}
        cls.modules = {
            '.'.join(('dotanim', *parts)): path
            for path in cls.trees
            for parts in (path.parts[:-1] if path.name == '__init__.py' else path.with_suffix('').parts,)
        }
        cls.dependencies = {path: tuple(_package_imports(path, index.imports, cls.modules))
                            for path, index in cls.index.items()}
        cls.manifest = tomllib.loads(cls.files[Path('blender_manifest.toml')].decode('utf-8'))

    def test_core_has_no_blender_imports(self):
        blender_modules = {'bpy', 'bmesh', 'mathutils', 'gpu', 'gpu_extras', 'blf', 'bgl'}
        for path, index in self.index.items():
            if path.parts[0] == 'core':
                with self.subTest(path=path):
                    self.assertFalse(blender_modules.intersection(index.external))

    def test_no_custom_translation_dispatch(self):
        self.assertFalse((PACKAGE / 'core/diagnostics.py').exists())
        forbidden = rb'\b(?:Message|translate_message|message_from_error|format_report)\b'
        for path, source in self.sources.items():
            with self.subTest(path=path):
                self.assertNotRegex(source, forbidden)

    def test_translation_catalog_is_only_accessed_during_registration(self):
        allowed = {Path('__init__.py'), Path('platform/i18n_catalog.py')}
        for path, source in self.sources.items():
            if path not in allowed:
                with self.subTest(path=path):
                    self.assertNotRegex(source, rb'\bTRANSLATIONS_DICT\b')

    def test_humanoid_reexports_without_a_duplicate_export_list(self):
        index = self.index[Path('core/humanoid/__init__.py')]
        self.assertFalse(any(node.id == '__all__' for node in index.nodes(ast.Name)))

    def test_core_has_no_catalog_or_private_yaml_modules(self):
        for path in self.sources:
            if path.parts[0] == 'core':
                with self.subTest(path=path):
                    for part in path.with_suffix('').parts:
                        self.assertNotEqual(part, 'i18n_catalog')
                        self.assertFalse(part.startswith('_yaml_'))

    def test_extension_has_no_tomllib_imports(self):
        for path, index in self.index.items():
            with self.subTest(path=path):
                self.assertNotIn('tomllib', index.external)

    def test_dependency_layers(self):
        blender_imports = {
            'core': set(),
            'platform': {'bpy', 'gpu', 'gpu_extras', 'blf', 'mathutils', 'idprop'},
            'state': {'bpy'},
            'pipeline': {'bpy', 'mathutils', 'idprop'},
            'ui': {'bpy'},
            '__init__': {'bpy'},
        }
        for path, index in self.index.items():
            layer = path.parts[0] if len(path.parts) > 1 else path.stem
            allowed = LAYERS[:LAYERS.index(layer) + 1] if layer in LAYERS else ()
            with self.subTest(path=path):
                self.assertIn(layer, blender_imports)
                external = index.external - {'dotanim'}
                self.assertLessEqual(external, stdlib_module_names | blender_imports[layer])
            for line, name in self.dependencies[path]:
                with self.subTest(path=path, line=line, module=name):
                    self.assertIn(name, self.modules)
                    target_layer = name.removeprefix('dotanim.').split('.')[0]
                    self.assertIn(target_layer, allowed)

    def test_module_imports_are_acyclic(self):
        graph = {
            name: {dependency for _, dependency in self.dependencies[path]}
            for name, path in self.modules.items()
        }
        TopologicalSorter(graph).prepare()

    def test_extension_entry_point_has_no_import_time_registration_or_private_menu_access(self):
        path = Path('__init__.py')
        self.assertNotRegex(self.sources[path], rb'\b_draw_funcs\b')

        pending = list(self.trees[path].body)
        while pending:
            node = pending.pop()
            if isinstance(node, ast.Call):
                function = ast.unparse(node.func).rsplit('.', 1)[-1]
                self.assertNotIn(function, {'register', 'unregister'}, f'{path}:{node.lineno}')
            for field, value in ast.iter_fields(node):
                if field == 'body' and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                    continue
                if isinstance(value, ast.AST):
                    pending.append(value)
                elif isinstance(value, list):
                    pending.extend(item for item in value if isinstance(item, ast.AST))

    def test_reload_order_contains_every_submodule(self):
        packages = {name for name, path in self.modules.items() if path.name == '__init__.py'}
        self.assertEqual(len(packages), 8)
        order = []

        def visit(name):
            if name in packages:
                tree = self.trees[self.modules[name]]
                reload_block = next(node for node in tree.body if isinstance(node, ast.If)
                                    and isinstance(node.test, ast.Compare))
                imports, = reload_block.orelse
                self.assertIsInstance(imports, ast.ImportFrom)
                self.assertEqual(imports.level, 1)
                self.assertIsNone(imports.module)
                children = [alias.name for alias in imports.names]
                with self.subTest(package=name):
                    self.assertCountEqual(
                        [f'{name}.{child}' for child in children],
                        [module for module in self.modules if module.rpartition('.')[0] == name],
                    )
                    sentinel = 'bpy' if name == 'dotanim' else children[0]
                    self.assertEqual(ast.unparse(reload_block.test), f'{sentinel!r} in locals()')
                    if name == 'dotanim':
                        start = tree.body.index(reload_block) + 1
                        self.assertEqual(ast.unparse(tree.body[start]), 'import bpy')
                    self.assertEqual(
                        [ast.unparse(node) for node in reload_block.body],
                        ['import importlib', *(f'{child} = importlib.reload({child})' for child in children)],
                    )
                    for node in tree.body:
                        if isinstance(node, ast.ImportFrom) and node.module in children:
                            self.assertGreater(node.lineno, reload_block.end_lineno)
                for child in children:
                    visit(f'{name}.{child}')
            order.append(name)

        visit('dotanim')
        self.assertCountEqual(order, self.modules)
        positions = {name: index for index, name in enumerate(order)}
        for name, path in self.modules.items():
            for line, dependency in self.dependencies[path]:
                with self.subTest(path=path, line=line, dependency=dependency):
                    self.assertLess(positions[dependency], positions[name])
        self.assertNotIn(b'_SUBMODULES', self.sources[Path('__init__.py')])

    def test_no_hardcoded_extension_repository_namespace(self):
        for path, source in self.files.items():
            with self.subTest(path=path):
                self.assertNotRegex(source, rb'bl_ext|user_default')

    def test_diagnostics_has_no_platform_module_calls(self):
        path = Path('platform/diagnostics_env.py')
        self.assertNotIn('platform', self.index[path].external)
        self.assertNotIn(b'platform.system', self.sources[path])

    def test_extension_review_restrictions(self):
        self.assertFalse((PACKAGE / 'addon.py').exists())
        self.assertFalse((PACKAGE / 'platform/registry.py').exists())
        self.assertFalse((PACKAGE / 'platform/i18n.py').exists())
        for path, index in self.index.items():
            forbidden = {'bpy.app.timers', 'bpy.msgbus', 'sys.modules', 'import_module',
                         'depsgraph_update_post', 'undo_post', 'redo_post', 'language_override', 'localized_enum'}
            if path != Path('__init__.py'):
                forbidden.add('bpy.app.handlers')
            for node in index.nodes(ast.Name, ast.Attribute, ast.FunctionDef, ast.alias, ast.AnnAssign, ast.Call):
                with self.subTest(path=path, line=getattr(node, 'lineno', None)):
                    if isinstance(node, (ast.Name, ast.Attribute)):
                        name = ast.unparse(node)
                        self.assertNotIn(name, forbidden)
                        self.assertNotIn(name.rsplit('.', 1)[-1], forbidden)
                        self.assertFalse(name.endswith('keymaps.new'))
                    if isinstance(node, (ast.FunctionDef, ast.alias)):
                        self.assertNotIn(node.name, forbidden)
                    if isinstance(node, ast.AnnAssign):
                        self.assertNotIn(ast.unparse(node.target), forbidden)
                    if isinstance(node, ast.Call):
                        keywords = {keyword.arg: keyword.value for keyword in node.keywords}
                        translate = keywords.get('translate')
                        if isinstance(translate, ast.Constant) and translate.value is False:
                            self.assertNotIsInstance(keywords.get('text'), ast.Constant)
                            self.assertNotIn('text_ctxt', keywords)
                        function = ast.unparse(node.func)
                        self.assertNotEqual(function, 'globals')
                        if path != Path('__init__.py') and function in {'setattr', 'delattr'} and node.args:
                            self.assertFalse(ast.unparse(node.args[0]).startswith('bpy.types'))

    def test_legacy_package_is_removed_and_module_names_are_public(self):
        self.assertFalse((PACKAGE / 'blender_io').exists())
        for path, source in self.sources.items():
            with self.subTest(path=path):
                self.assertTrue(path.name == '__init__.py' or not path.name.startswith('_'))
                self.assertNotIn(b'blender_io', source)

    def test_relative_imports_are_at_module_scope(self):
        for path, index in self.index.items():
            with self.subTest(path=path):
                self.assertEqual(index.local_imports, [])

    def test_gpu_imports_are_limited_to_diagnostics_and_hud(self):
        allowed = {Path('platform/diagnostics_env.py'), Path('platform/gpu_hud.py')}
        for path, index in self.index.items():
            with self.subTest(path=path):
                imports = index.external
                self.assertNotIn('bgl', imports)
                if path not in allowed:
                    self.assertFalse({'gpu', 'blf', 'gpu_extras'} & imports)

    def test_relative_imports_do_not_import_private_members_or_reexport(self):
        for path, index in self.index.items():
            for node in index.nodes(ast.ImportFrom):
                if node.level:
                    for alias in node.names:
                        with self.subTest(path=path, line=alias.lineno, name=alias.name):
                            if node.module is not None:
                                self.assertFalse(alias.name.startswith('_'), 'Relative import of a private member')
                            self.assertNotEqual(alias.name, alias.asname, 'Relative import re-export')

    def test_exception_handlers_name_specific_types(self):
        for path, index in self.index.items():
            for node in index.nodes(ast.ExceptHandler):
                with self.subTest(path=path, line=node.lineno):
                    self.assertIsNotNone(node.type)
                    self.assertFalse(any(
                        isinstance(item, ast.Name) and item.id in {'Exception', 'BaseException'}
                        or isinstance(item, ast.Attribute) and item.attr in {'Exception', 'BaseException'}
                        for item in ast.walk(node.type)
                    ))

    def test_fcurves_are_accessed_through_action_io(self):
        for path, index in self.index.items():
            if path != Path('platform/action_io.py'):
                with self.subTest(path=path):
                    self.assertFalse(any(
                        node.attr == 'fcurves' for node in index.nodes(ast.Attribute)
                    ))

    def test_namespace_literals_match_manifest(self):
        manifest = self.manifest
        names = {'EXTENSION_ID': 'id', 'DISPLAY_NAME': 'name', 'VERSION': 'version', 'WEBSITE': 'website'}
        namespace = self.trees[Path('platform/namespace.py')]
        assignments = {
            target.id: node.value
            for node in namespace.body if isinstance(node, ast.Assign)
            for target in node.targets if isinstance(target, ast.Name) and target.id in names
        }
        for name, manifest_key in names.items():
            with self.subTest(name=name):
                value = assignments[name]
                self.assertIsInstance(value, ast.Constant)
                self.assertIsInstance(value.value, str)
                self.assertEqual(value.value, manifest[manifest_key])

    def test_python_sources_have_spdx_headers_and_lf_endings(self):
        for path, source in self.sources.items():
            with self.subTest(path=path):
                self.assertTrue(source.startswith(b'# SPDX-License-Identifier: '))
                self.assertNotIn(b'\r', source)

    def test_final_polish_messages_are_translated(self):
        messages = {
            ('*', 'Invalid Unity YAML flow collection'),
            ('*', 'Expected a Unity YAML mapping entry'),
            ('*', 'Exit NLA Tweak Mode before changing clips'),
            (CONTEXT, '1:1 Passthrough: Unchecked'),
            (CONTEXT, 'Rig bone {name} does not exist'),
            (CONTEXT, 'Rig bone {name} is bound to multiple slots'),
        }
        for locale in ('zh_HANS', 'zh_HANT', 'ja_JP'):
            for key in sorted(messages):
                with self.subTest(locale=locale, key=key):
                    self.assertNotEqual(TRANSLATIONS_DICT[locale][key], key[1])

    def test_tier_one_ui_translations(self):
        messages = (
            'Pose Source',
            'Direct Keyframes',
            'Baked Visual Pose',
            'Unity Format',
            'Unity 2019–2021 (v6 Legacy)',
            'Include Root Path ("Armature/...")',
            'Bone Stretch (Translate DoF)',
            'Bone Stretch',
            'Custom T-Pose',
            'Use Custom T-Pose',
            'Custom T-Pose: {count} bones',
            'Capture T-Pose',
            'Preview T-Pose',
            'Clear T-Pose',
            'Previewing {count} custom T-pose bones',
            'Preview the custom T-pose on the active rig',
            'DotAnim: Clear Original .anim Passthrough (1:1)',
            'Discard the original keyframes and export directly from Blender curves',
            'The Action has no original .anim data',
            'Passthrough cleared. Export will use Blender curves',
            '1:1 Passthrough: Active',
            '1:1 Passthrough: Partial ({kb:.1f} KB)',
            '1:1 Passthrough: Invalid',
            '1:1 Passthrough: Off',
            '1:1 Passthrough: Unchecked',
            'Clear Passthrough',
            'Sync',
            'FBX & Unity Naming',
            'Scale: {scale} · Names: {names}',
            'Templates & Presets',
            'Blender Action exports as Generic in Auto mode — choose Humanoid if needed',
            'Auto (Keep Source)',
            'Rebalance Parallel Twist',
            'Twist Off',
            'Auto-Map Off',
            'Repair Off',
            'Always Repair',
            'Save Partial Copy (Keep Original Safe)',
            'Confirm the partial copy before saving',
            'DotAnim: Capture T-Pose',
            'DotAnim: Preview T-Pose',
            'DotAnim: Clear T-Pose',
        )
        for message in messages:
            for locale in ('zh_HANS', 'zh_HANT', 'ja_JP'):
                catalog = TRANSLATIONS_DICT[locale]
                with self.subTest(locale=locale, message=message):
                    value = catalog.get((CONTEXT, message), catalog.get(('*', message)))
                    self.assertTrue(value)
                    self.assertNotEqual(value, message)

    def test_opaque_omission_translations(self):
        from dotanim.core.export_plan import OPAQUE_COPY_WARNING, ExportPlanInputs, build_export_plan
        from dotanim.core.ir import ClipType

        for sections in (('m_PPtrCurves',), ('m_ClipBindingConstant', 'm_PPtrCurves')):
            plan = build_export_plan(ExportPlanInputs(ClipType.GENERIC, opaque_omissions=sections))
            self.assertEqual(plan.warnings, (OPAQUE_COPY_WARNING.format(sections=', '.join(sections)),))
            for message in (plan.blockers[0].reason, OPAQUE_COPY_WARNING):
                for locale in ('zh_HANS', 'zh_HANT', 'ja_JP'):
                    with self.subTest(locale=locale, message=message):
                        text = TRANSLATIONS_DICT[locale][CONTEXT, message]
                        self.assertRegex(text, r'[\u3040-\u30ff\u3400-\u9fff]')

    def test_catalog_messages_have_source_references(self):
        from dotanim.core.humanoid import HUMAN_BONES

        catalog_path = Path('platform/i18n_catalog.py')
        messages = set(HUMAN_BONES)
        for path, index in self.index.items():
            if path != catalog_path:
                messages.update(node.value for node in index.nodes(ast.Constant) if isinstance(node.value, str))
        self.assertLessEqual({message for _, message in TRANSLATIONS_DICT['ja_JP']}, messages)

    def test_native_translation_catalog(self):
        catalog = TRANSLATIONS_DICT
        self.assertEqual(set(catalog), {'zh_HANS', 'zh_HANT', 'ja_JP'})
        path = Path('platform/i18n_catalog.py')
        source = self.sources[path].decode('utf-8', errors='strict')
        self.assertNotRegex(source, r'\?\?|\ufffd')
        context, translations = self.trees[path].body[:2]
        self.assertEqual(ast.unparse(context), "CONTEXT = 'DotAnim'")
        self.assertIsInstance(translations, ast.AnnAssign)
        self.assertEqual(ast.unparse(translations.target), '_RAW_TRANSLATIONS')
        self.assertIsInstance(translations.value, ast.Dict)
        raw = ast.literal_eval(translations.value)
        self.assertEqual(raw.keys(), catalog.keys())
        for key, locale_dict in zip(translations.value.keys, translations.value.values, strict=True):
            self.assertIsInstance(locale_dict, ast.Dict)
            entries = raw[ast.literal_eval(key)]
            self.assertEqual(len(locale_dict.keys), len(entries))
            self.assertEqual(entries.keys(), raw['ja_JP'].keys())
        formatter = Formatter()

        def fields(text):
            return sorted((field, spec, conversion or '') for _, field, spec, conversion in formatter.parse(text)
                          if field is not None)

        for locale, entries in catalog.items():
            with self.subTest(locale=locale):
                expected = {
                    (context, message): raw[locale].get((CONTEXT, message), text)
                    for (_, message), text in raw[locale].items()
                    for context in (CONTEXT, '*')
                }
                self.assertEqual(entries, expected)
                self.assertEqual(entries.keys(), catalog['ja_JP'].keys())
                self.assertTrue(entries)
                for (context, message), text in entries.items():
                    self.assertIn(context, {'*', CONTEXT})
                    self.assertTrue(text.strip(), message)
                    self.assertNotIn('??', text, message)
                    self.assertEqual(fields(text), fields(message), message)
                for message in (
                    'Inspect Clip',
                    'This Action appears to be a copy or was renamed',
                    'This Action appears to be a copy or was renamed; confirm before overwriting',
                ):
                    text = entries.get((CONTEXT, message), entries.get(('*', message)))
                    self.assertIsNotNone(text, message)
                    self.assertRegex(text, r'[\u3040-\u30ff\u3400-\u9fff]')
                    self.assertNotRegex(text, r'[?\ufffd\ue000-\uf8ff]')

    def test_message_labels_use_native_interface_translation(self):
        tree = self.trees[Path('ui/common.py')]
        for name in ('label_joined', 'label_multiline'):
            with self.subTest(function=name):
                function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
                calls = [node for node in ast.walk(function) if isinstance(node, ast.Call)]
                self.assertTrue(any(isinstance(node, ast.Attribute) and node.attr == 'pgettext_iface'
                                    for node in ast.walk(function)))
                for call in calls:
                    if isinstance(call.func, ast.Attribute) and call.func.attr == 'label':
                        flags = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords if kw.arg == 'translate'}
                        self.assertEqual(flags, {'translate': False})

    def test_operators_define_descriptions_and_native_strings(self):
        native = set()
        operators = []
        for path, index in self.index.items():
            if path.parts[0] != 'ui':
                continue
            for node in index.nodes(ast.ClassDef, ast.Call):
                if isinstance(node, ast.ClassDef) and any(ast.unparse(base) == 'bpy.types.Operator'
                                                          for base in node.bases):
                    with self.subTest(operator=node.name):
                        description = next((item.value for item in node.body if isinstance(item, ast.Assign)
                                            and ast.unparse(item.targets[0]) == 'bl_description'), None)
                        self.assertIsNotNone(description)
                        value = ast.get_docstring(node) if ast.unparse(description) == '__doc__' else ast.literal_eval(description)
                        self.assertTrue(value and value.strip())
                        self.assertNotIn('undocumented operator', value.lower())
                        operators.append(node.name)
                        native.add(value)
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.args:
                    text = node.args[-1]
                    if node.func.attr == 'poll_message_set':
                        self.assertIsInstance(text, ast.Constant)
                    if node.func.attr in {'report', 'poll_message_set'} and isinstance(text, ast.Constant):
                        native.add(text.value)
                    if node.func.attr == 'report' and isinstance(text, ast.Call):
                        self.assertFalse(ast.unparse(text.func).endswith('.pgettext_rpt'), 'Use a native fixed report')
        self.assertTrue(operators)
        native.add('Unity AnimationClip or Avatar Mapping')
        for entries in TRANSLATIONS_DICT.values():
            self.assertLessEqual({('*', message) for message in native}, entries.keys())

    def test_native_rna_tooltips_use_the_default_context(self):
        constants = {target.id: node.value.value for tree in self.trees.values() for node in tree.body
                     if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
                     for target in node.targets if isinstance(target, ast.Name)}

        def string(node):
            return constants[node.id] if isinstance(node, ast.Name) else ast.literal_eval(node)

        tooltips = set()
        for path, index in self.index.items():
            if path.parts[0] not in {'state', 'ui'}:
                continue
            for node in index.nodes(ast.ClassDef, ast.Call, ast.Tuple):
                if isinstance(node, ast.ClassDef):
                    for assignment in node.body:
                        if isinstance(assignment, ast.Assign) and any(
                            isinstance(target, ast.Name) and target.id == 'bl_description'
                            for target in assignment.targets
                        ):
                            value = assignment.value
                            tooltips.add(ast.get_docstring(node) if ast.unparse(value) == '__doc__' else string(value))
                elif isinstance(node, ast.Call) and ast.unparse(node.func).startswith('bpy.props.'):
                    tooltips.update(string(keyword.value) for keyword in node.keywords if keyword.arg == 'description')
                elif isinstance(node, ast.Tuple) and len(node.elts) >= 3:
                    identifier, label, description = node.elts[:3]
                    if (all(isinstance(item, ast.Constant) and isinstance(item.value, str)
                            for item in (identifier, label, description)) and identifier.value.isupper()):
                        tooltips.add(description.value)
        tooltips.discard('')
        self.assertTrue(tooltips)
        for locale in ('zh_HANS', 'zh_HANT', 'ja_JP'):
            with self.subTest(locale=locale):
                self.assertLessEqual({('*', message) for message in tooltips}, TRANSLATIONS_DICT[locale].keys())

    def test_audit_messages_and_manifest(self):
        messages = ('Linked \u00b7 {name}', 'Unsynced edits \u00b7 {name}', 'Overwrite',
                    'Restore {name} from {time}?', 'Select an Action slot', 'This Action uses a newer clip metadata version',
                    'The linked file has changed or has no verified baseline', 'Keep Action in File', 'Bone Stretch (Translate DoF)',
                    'Current disk contents are saved as a recoverable backup', 'The Blender Action keeps its current curves')
        for locale in ('zh_HANS', 'zh_HANT', 'ja_JP'):
            entries = TRANSLATIONS_DICT[locale]
            self.assertTrue(all((CONTEXT, message) in entries or ('*', message) in entries for message in messages))
        manifest = self.files[Path('blender_manifest.toml')]
        self.assertIn(b'SPDX-License-Identifier:', manifest.splitlines()[0])
        self.assertIn(b'SPDX-License-Identifier:', self.files[Path('NOTICE.md')].splitlines()[0])
        data = self.manifest
        self.assertEqual(data['permissions']['clipboard'], 'Copy names and diagnostics on user request')
        self.assertIn('.ruff_cache/', data['build']['paths_exclude_pattern'])
        self.assertFalse(any(path.name in {'.ruff_cache', 'CACHEDIR.TAG'} for path in self.paths))

    def test_minimalist_import_boundary(self):
        forbidden = re.compile(rb'core[./\\](?:curves|authoring|ecosystems)\b|\baction_nla\b|fit_tolerance|'
                               rb'curve_crop|de_casteljau|sparse_bezier|editable bezier|\.unitypackage|push_to_nla|\b(?:studio|commercial|lite|pro)\b', re.I)
        for path, source in self.sources.items():
            with self.subTest(path=path):
                self.assertIsNone(forbidden.search(source))
                self.assertFalse({'curves', 'authoring', 'ecosystems'} & set(path.parts))
        from dotanim.core.evaluator import align_keys
        self.assertTrue(callable(align_keys))

    def test_extension_has_no_multi_edition_terms(self):
        forbidden = re.compile(rb'dotanim_pro|_edition|\bis_pro\b|workspace_yielded', re.IGNORECASE)
        for path, source in self.files.items():
            if path.suffix != '.pyc':
                with self.subTest(path=path):
                    self.assertIsNone(forbidden.search(source))


if __name__ == '__main__':
    unittest.main()
