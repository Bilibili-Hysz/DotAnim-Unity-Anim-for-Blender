# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Check the standalone extension's source and manifest without importing Blender."""

import ast
from importlib.util import resolve_name
from pathlib import Path
import re
from string import Formatter
import tomllib
import unittest

from dotanim.platform.i18n_catalog import TRANSLATIONS


PACKAGE = Path(__file__).resolve().parents[1] / 'dotanim'


def _imported_modules(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name.split('.')[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            yield node.module.split('.')[0]


class StaticGuards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sources = {path.relative_to(PACKAGE): path.read_bytes() for path in PACKAGE.rglob('*.py')}
        cls.trees = {path: ast.parse(source, filename=str(path)) for path, source in cls.sources.items()}

    def test_core_has_no_blender_imports(self):
        blender_modules = {'bpy', 'bmesh', 'mathutils', 'gpu'}
        for path, tree in self.trees.items():
            if path.parts[0] == 'core':
                with self.subTest(path=path):
                    self.assertFalse(blender_modules.intersection(_imported_modules(tree)))

    def test_diagnostics_imports_only_stdlib(self):
        tree = self.trees[Path('core/diagnostics.py')]
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0)
        self.assertLessEqual(set(_imported_modules(tree)), {'__future__', 'typing'})

    def test_core_has_no_catalog_or_private_yaml_modules(self):
        for path in self.sources:
            if path.parts[0] == 'core':
                with self.subTest(path=path):
                    for part in path.with_suffix('').parts:
                        self.assertNotEqual(part, 'i18n_catalog')
                        self.assertFalse(part.startswith('_yaml_'))

    def test_extension_has_no_tomllib_imports(self):
        for path, tree in self.trees.items():
            with self.subTest(path=path):
                self.assertNotIn('tomllib', _imported_modules(tree))

    def test_platform_and_state_do_not_import_higher_layers(self):
        forbidden_by_layer = {
            'platform': {'state', 'pipeline', 'ui', 'blender_io'},
            'state': {'pipeline', 'ui', 'blender_io'},
        }
        for path, tree in self.trees.items():
            forbidden = forbidden_by_layer.get(path.parts[0])
            if forbidden is None:
                continue
            package = '.'.join(('dotanim', *path.parts[:-1]))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    module = resolve_name('.' * node.level + (node.module or ''), package)
                    modules = [f'{module}.{alias.name}' for alias in node.names]
                else:
                    continue
                for module in modules:
                    root, _, layer = module.partition('.')
                    if root == 'dotanim':
                        with self.subTest(path=path, line=node.lineno, module=module):
                            self.assertNotIn(layer.split('.')[0], forbidden)

    def test_relative_imports_are_at_module_scope(self):
        for path, tree in self.trees.items():
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    with self.subTest(path=path, function=node.name):
                        self.assertFalse(any(
                            isinstance(item, ast.ImportFrom) and item.level for item in ast.walk(node)
                        ))

    def test_gpu_is_imported_only_by_environment_diagnostics(self):
        for path, tree in self.trees.items():
            if path != Path('platform/diagnostics_env.py'):
                with self.subTest(path=path):
                    self.assertNotIn('gpu', _imported_modules(tree))

    def test_relative_imports_do_not_import_private_members_or_reexport(self):
        for path, tree in self.trees.items():
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.level:
                    for alias in node.names:
                        with self.subTest(path=path, line=alias.lineno, name=alias.name):
                            if node.module is not None:
                                self.assertFalse(alias.name.startswith('_'), 'Relative import of a private member')
                            self.assertNotEqual(alias.name, alias.asname, 'Relative import re-export')

    def test_exception_handlers_name_specific_types(self):
        for path, tree in self.trees.items():
            for node in ast.walk(tree):
                if isinstance(node, ast.ExceptHandler):
                    with self.subTest(path=path, line=node.lineno):
                        self.assertIsNotNone(node.type)
                        self.assertFalse(any(
                            isinstance(item, ast.Name) and item.id in {'Exception', 'BaseException'}
                            or isinstance(item, ast.Attribute) and item.attr in {'Exception', 'BaseException'}
                            for item in ast.walk(node.type)
                        ))

    def test_fcurves_are_accessed_through_action_io(self):
        for path, tree in self.trees.items():
            if path != Path('platform/action_io.py'):
                with self.subTest(path=path):
                    self.assertFalse(any(
                        isinstance(node, ast.Attribute) and node.attr == 'fcurves'
                        for node in ast.walk(tree)
                    ))

    def test_namespace_literals_match_manifest(self):
        with (PACKAGE / 'blender_manifest.toml').open('rb') as source:
            manifest = tomllib.load(source)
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

    def test_catalog_has_four_complete_languages(self):
        self.assertEqual(set(TRANSLATIONS), {'en_US', 'zh_HANS', 'zh_HANT', 'ja_JP', 'zh_CN', 'zh_TW'})
        self.assertEqual(TRANSLATIONS['zh_CN'], TRANSLATIONS['zh_HANS'])
        self.assertEqual(TRANSLATIONS['zh_TW'], TRANSLATIONS['zh_HANT'])
        english = TRANSLATIONS['en_US']
        formatter = Formatter()

        def fields(text):
            return sorted(field for _, field, _, _ in formatter.parse(text) if field is not None)

        self.assertTrue(english)
        for locale in ('zh_HANS', 'zh_HANT', 'ja_JP'):
            with self.subTest(locale=locale):
                translated = TRANSLATIONS[locale]
                self.assertEqual(translated.keys(), english.keys())
                for key, text in translated.items():
                    self.assertTrue(text.strip(), key)
                    self.assertEqual(fields(text), fields(english[key]), key)

    def test_extension_has_no_multi_edition_terms(self):
        forbidden = re.compile(rb'dotanim_pro|_edition|\bis_pro\b|workspace_yielded', re.IGNORECASE)
        for path in PACKAGE.rglob('*'):
            if not path.is_file() or '__pycache__' in path.parts or path.suffix == '.pyc':
                continue
            with self.subTest(path=path.relative_to(PACKAGE)):
                self.assertIsNone(forbidden.search(path.read_bytes()))


if __name__ == '__main__':
    unittest.main()
