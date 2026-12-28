# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Check namespace resolution and the Unity Editor runner without Blender or Unity."""

import ast
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[1]
NAMESPACE = ROOT / 'dotanim/platform/namespace.py'
HELPER = ROOT / 'unity-helper/DotAnimUnityHelper.cs'
CS_LITERALS_AND_COMMENTS = re.compile(
    r'''//[^\n]*|/\*.*?\*/|@"(?:""|[^"])*"|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*' ''',
    re.DOTALL | re.VERBOSE,
)


class NamespaceTests(unittest.TestCase):
    def test_no_parent_imports(self):
        for node in ast.walk(ast.parse(NAMESPACE.read_bytes())):
            if isinstance(node, ast.ImportFrom):
                self.assertLessEqual(node.level, 1)
                self.assertIsNotNone(node.module)

    def test_extension_module(self):
        code = compile(NAMESPACE.read_bytes(), str(NAMESPACE), 'exec')
        for package, expected in (
            ('dotanim.platform', 'dotanim'),
            ('bl_ext.user_default.dotanim.platform', 'bl_ext.user_default.dotanim'),
            ('', 'dotanim'),
            (None, 'dotanim'),
        ):
            with self.subTest(package=package):
                scope = {'__package__': package}
                exec(code, scope)
                self.assertEqual(scope['EXTENSION_MODULE'], expected)


class UnityHelperTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = HELPER.read_bytes().decode('utf-8')
        cls.runner = cls.source.split('class StudioCliRunnerWindow', 1)[1]

    def method(self, name):
        match = re.search(rf'private void {name}\([^)]*\)\s*{{(.*?)^            }}', self.runner, re.M | re.S)
        self.assertIsNotNone(match, name)
        return match[1]

    def test_format_and_braces(self):
        self.assertTrue(self.source.startswith('// SPDX-License-Identifier: MIT\n'))
        self.assertNotIn('\r', self.source)
        depth = 0
        for brace in re.findall('[{}]', CS_LITERALS_AND_COMMENTS.sub('', self.source)):
            depth += 1 if brace == '{' else -1
            self.assertGreaterEqual(depth, 0)
        self.assertEqual(depth, 0)

    def test_nonblocking_start_and_poll(self):
        gui = self.method('OnGUI')
        start = self.method('StartOfflineProcess')
        self.assertNotIn('WaitForExit', gui + start)
        self.assertNotRegex(self.runner, r'WaitForExit\s*\(\s*\)')
        self.assertIn('EditorGUI.DisabledScope(_isRunning)', gui)
        self.assertIn('EditorApplication.update += PollActiveProcess', start)
        for stream in ('Output', 'Error'):
            self.assertIn(f'Begin{stream}ReadLine()', start)
            handler = start.split(f'{stream}DataReceived +=', 1)[1].split('};', 1)[0]
            self.assertRegex(handler, r'lock\s*\(_outputLock\)\s*\{[^}]*AppendLine')
        self.assertIn('lock (_outputLock)', self.runner.split('private string SnapshotOutput()', 1)[1].split('}', 1)[0])
        poll = self.method('PollActiveProcess')
        self.assertIn('_activeProcess.HasExited', poll)
        self.assertIn('_activeProcess.ExitCode', poll)
        self.assertIn('EditorGUILayout.Popup("Timeout"', gui)
        self.assertIn('TimeoutSeconds = { 60, 300, 0 }', self.runner)
        self.assertIn('EditorApplication.timeSinceStartup', poll)
        self.assertIn('int timeout = TimeoutSeconds[_timeoutIndex]', poll)
        self.assertIn('timeout > 0 && now - _startedAt >= timeout', poll)
        self.assertIn('CLI process timed out after {timeout} seconds.', poll)

    def test_selected_input_utf8_and_asset_refresh(self):
        gui = self.method('OnGUI')
        self.assertIn('GUILayout.Button("Use Selected"', gui)
        self.assertIn('GetSelectedAssetPaths()', gui)
        start = self.method('StartOfflineProcess')
        for stream in ('Output', 'Error'):
            self.assertIn(f'Standard{stream}Encoding = Encoding.UTF8', start)
        self.assertIn('Environment["PYTHONUTF8"] = "1"', start)
        self.assertIn('Environment["PYTHONIOENCODING"] = "utf-8"', start)
        self.assertIn('_refreshOnSuccess = IsAssetOutput(outputPath)', start)
        self.assertIn('Path.GetFullPath(Application.dataPath)', self.runner)
        self.assertIn('output.StartsWith(assets + Path.DirectorySeparatorChar', self.runner)
        self.assertIn('if (exitCode == 0 && _refreshOnSuccess) AssetDatabase.Refresh()', self.method('FinishProcess'))

    def test_cancel_and_cleanup(self):
        self.assertIn('GUILayout.Button("Cancel")', self.method('OnGUI'))
        self.assertIn('FinishProcess("CLI process cancelled.', self.method('CancelActiveProcess'))
        self.assertIn('CleanupProcess()', self.method('FinishProcess'))
        self.assertIn('EditorApplication.update -= PollActiveProcess', self.method('CleanupProcess'))
        self.assertIn('process.Kill()', self.method('CleanupProcess'))
        event = 'AssemblyReloadEvents.beforeAssemblyReload'
        self.assertIn(f'{event} += OnBeforeAssemblyReload', self.method('OnEnable'))
        self.assertIn(f'{event} -= OnBeforeAssemblyReload', self.method('OnDisable'))
        self.assertIn('OnDisable()', self.method('OnDestroy'))
        self.assertIn('OnBeforeAssemblyReload()', self.method('OnDisable'))
        self.assertIn('CleanupProcess()', self.method('OnBeforeAssemblyReload'))
