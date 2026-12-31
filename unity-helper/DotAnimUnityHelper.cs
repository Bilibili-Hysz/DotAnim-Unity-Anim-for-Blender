// SPDX-License-Identifier: MIT
// Optional standalone Unity Editor helper for DotAnim / DotAnim Studio.
// Drop into any Assets/Editor/ folder. Editor-only (#if UNITY_EDITOR), zero runtime footprint, zero networking.

#if UNITY_EDITOR
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Text;
using UnityEditor;
using UnityEngine;
using Debug = UnityEngine.Debug;

namespace HyszStudio.DotAnim
{
    public sealed class PreflightReport
    {
        public bool IsTextYaml;
        public int SerializedVersion;
        public string ClipType;
        public int ActivationTracks;
        public string[] UnsupportedSections;
        public string[] OpaquePassthroughSections = Array.Empty<string>();
        public string[] UnityOwnedComponents;
        public string Summary;

        public override string ToString()
        {
            return Summary ?? string.Empty;
        }
    }

    public static class DotAnimUnityHelper
    {
        private const string ForceTextGuidance =
            "Unity Asset Serialization Mode is not set to 'Force Text'. " +
            "Set Project Settings > Editor > Asset Serialization Mode > Force Text so DotAnim can read .anim YAML.";

        private static readonly string[] UnsupportedSectionNames =
        {
            "m_CompressedRotationCurves",
        };

        private static readonly string[] OpaquePassthroughSectionNames =
        {
            "m_PPtrCurves",
            "m_IntCurves",
        };

        // ---------------------------------------------------------------------
        // 1. Extract Editable .anim Copy (FBX embedded clips or read-only clips)
        // ---------------------------------------------------------------------

        [MenuItem("Tools/DotAnim/Extract Editable .anim Copy", false, 100)]
        [MenuItem("Assets/DotAnim/Extract Editable .anim Copy", false, 2000)]
        public static void ExtractSelectedClipsMenu()
        {
            var paths = GetSelectedAssetPaths();
            if (paths.Length == 0)
            {
                Notify("Select one or more AnimationClip or FBX assets in the Project window.", true);
                return;
            }

            var created = new List<string>();
            foreach (var assetPath in paths)
            {
                created.AddRange(ExtractEditableClips(assetPath, null, created.Count == 0));
            }

            if (created.Count == 0)
            {
                Notify("No AnimationClip sub-assets were found in the current selection.", true);
                return;
            }

            Notify("Extracted " + created.Count + " editable .anim copy(s):\n" + string.Join("\n", created), false);
        }

        public static string[] ExtractEditableClips(string assetPath, string outputDirectory = null)
        {
            return ExtractEditableClips(assetPath, outputDirectory, true);
        }

        private static string[] ExtractEditableClips(string assetPath, string outputDirectory, bool warnAboutSerialization)
        {
            if (string.IsNullOrEmpty(assetPath))
            {
                return Array.Empty<string>();
            }

            var clips = new List<AnimationClip>();
            foreach (var asset in AssetDatabase.LoadAllAssetsAtPath(assetPath))
            {
                if (asset is AnimationClip clip && !clip.name.StartsWith("__preview__", StringComparison.Ordinal))
                {
                    clips.Add(clip);
                }
            }

            if (clips.Count == 0)
            {
                return Array.Empty<string>();
            }

            if (warnAboutSerialization && EditorSettings.serializationMode != SerializationMode.ForceText)
            {
                Debug.LogWarning("[DotAnim] " + ForceTextGuidance);
                if (!Application.isBatchMode)
                {
                    EditorUtility.DisplayDialog("DotAnim — Force Text Recommended", ForceTextGuidance, "OK");
                }
            }

            string targetDir = string.IsNullOrEmpty(outputDirectory)
                ? (Path.GetDirectoryName(assetPath) ?? "Assets").Replace('\\', '/')
                : outputDirectory.Replace('\\', '/').TrimEnd('/');

            try
            {
                if (targetDir.StartsWith("Packages/", StringComparison.Ordinal))
                {
                    targetDir = "Assets/DotAnim_Extracted";
                    if (!AssetDatabase.IsValidFolder(targetDir))
                    {
                        AssetDatabase.CreateFolder("Assets", "DotAnim_Extracted");
                        if (!AssetDatabase.IsValidFolder(targetDir))
                        {
                            throw new IOException("Could not create " + targetDir);
                        }
                    }
                }
                else if (!Directory.Exists(targetDir))
                {
                    Directory.CreateDirectory(targetDir);
                }
            }
            catch (Exception ex) when (ex is IOException || ex is UnauthorizedAccessException || ex is UnityException)
            {
                ReportExtractionError(targetDir, ex);
                return Array.Empty<string>();
            }

            var outputs = new List<string>();
            foreach (var source in clips)
            {
                var copy = UnityEngine.Object.Instantiate(source);
                string cleanName = SanitizeFileName(string.IsNullOrEmpty(source.name) ? "Clip" : source.name);
                copy.name = cleanName + "_Editable";
                string candidate = targetDir + "/" + copy.name + ".anim";
                string uniquePath = AssetDatabase.GenerateUniqueAssetPath(candidate);
                try
                {
                    AssetDatabase.CreateAsset(copy, uniquePath);
                    if (!AssetDatabase.Contains(copy))
                    {
                        throw new IOException("Unity did not create the asset.");
                    }
                    outputs.Add(uniquePath);
                }
                catch (Exception ex) when (ex is UnityException || ex is IOException || ex is UnauthorizedAccessException)
                {
                    if (!AssetDatabase.Contains(copy)) UnityEngine.Object.DestroyImmediate(copy);
                    ReportExtractionError(uniquePath, ex);
                }
            }

            AssetDatabase.SaveAssets();
            AssetDatabase.Refresh();
            return outputs.ToArray();
        }

        private static void ReportExtractionError(string path, Exception error)
        {
            string message = "Could not write " + path + ". Check folder permissions.\n" + error.Message;
            Debug.LogError("[DotAnim] " + message);
            if (!Application.isBatchMode) EditorUtility.DisplayDialog("DotAnim Extraction Failed", message, "OK");
        }

        // ---------------------------------------------------------------------
        // 2. Export Humanoid Mapping (.ht) for DotAnim Load Avatar
        // ---------------------------------------------------------------------

        [MenuItem("Tools/DotAnim/Export Humanoid Mapping (.ht)", false, 101)]
        [MenuItem("Assets/DotAnim/Export Humanoid Mapping (.ht)", false, 2001)]
        public static void ExportSelectedHumanTemplateMenu()
        {
            var paths = GetSelectedAssetPaths();
            if (paths.Length == 0)
            {
                Notify("Select a Humanoid Avatar or FBX asset in the Project window.", true);
                return;
            }

            string sourcePath = paths[0];
            string defaultDir = Path.GetDirectoryName(Path.GetFullPath(sourcePath)) ?? Application.dataPath;
            string defaultName = SanitizeFileName(Path.GetFileNameWithoutExtension(sourcePath)) + ".ht";
            string outputPath = EditorUtility.SaveFilePanel("Export Unity HumanTemplate (.ht)", defaultDir, defaultName, "ht");
            if (string.IsNullOrEmpty(outputPath))
            {
                return;
            }

            try
            {
                string written = ExportHumanTemplate(sourcePath, outputPath);
                Notify("Exported Humanoid template:\n" + written, false);
            }
            catch (Exception ex)
            {
                Notify("Could not export Humanoid template:\n" + ex.Message, true);
            }
        }

        public static string ExportHumanTemplate(string assetPath, string outputPath)
        {
            if (string.IsNullOrEmpty(assetPath))
            {
                throw new ArgumentException("Asset path is required.", nameof(assetPath));
            }
            if (string.IsNullOrEmpty(outputPath))
            {
                throw new ArgumentException("Output path is required.", nameof(outputPath));
            }

            HumanDescription description;
            if (!TryGetHumanDescription(assetPath, out description) || description.human == null || description.human.Length == 0)
            {
                throw new InvalidOperationException("No valid Humanoid HumanDescription found on '" + assetPath + "'.");
            }

            string templateName = Path.GetFileNameWithoutExtension(outputPath);
            var sb = new StringBuilder();
            sb.Append("%YAML 1.1\n");
            sb.Append("%TAG !u! tag:unity3d.com,2011:\n");
            sb.Append("--- !u!1105 &110500000\n");
            sb.Append("HumanTemplate:\n");
            sb.Append("  m_ObjectHideFlags: 0\n");
            sb.Append("  m_CorrespondingSourceObject: {fileID: 0}\n");
            sb.Append("  m_PrefabInstance: {fileID: 0}\n");
            sb.Append("  m_PrefabAsset: {fileID: 0}\n");
            sb.Append("  m_Name: ").Append(FormatYamlScalar(templateName)).Append('\n');
            sb.Append("  m_BoneTemplate:\n");

            foreach (var bone in description.human)
            {
                if (string.IsNullOrEmpty(bone.humanName) || string.IsNullOrEmpty(bone.boneName))
                {
                    continue;
                }
                sb.Append("    ")
                  .Append(FormatYamlScalar(bone.humanName))
                  .Append(": ")
                  .Append(FormatYamlScalar(bone.boneName))
                  .Append('\n');
            }

            string parent = Path.GetDirectoryName(outputPath);
            if (!string.IsNullOrEmpty(parent) && !Directory.Exists(parent))
            {
                Directory.CreateDirectory(parent);
            }

            File.WriteAllText(outputPath, sb.ToString(), new UTF8Encoding(false));
            return outputPath;
        }

        private static bool TryGetHumanDescription(string assetPath, out HumanDescription description)
        {
            var avatar = AssetDatabase.LoadAssetAtPath<Avatar>(assetPath);
            if (avatar == null)
            {
                foreach (var obj in AssetDatabase.LoadAllAssetsAtPath(assetPath))
                {
                    if (obj is Avatar subAvatar)
                    {
                        avatar = subAvatar;
                        break;
                    }
                }
            }

            if (avatar != null && avatar.isValid && avatar.isHuman && avatar.humanDescription.human != null && avatar.humanDescription.human.Length > 0)
            {
                description = avatar.humanDescription;
                return true;
            }

            if (AssetImporter.GetAtPath(assetPath) is ModelImporter importer &&
                importer.animationType == ModelImporterAnimationType.Human &&
                importer.humanDescription.human != null &&
                importer.humanDescription.human.Length > 0)
            {
                description = importer.humanDescription;
                return true;
            }

            description = default;
            return false;
        }

        // ---------------------------------------------------------------------
        // 3. Preflight Check Selected .anim
        // ---------------------------------------------------------------------

        [MenuItem("Tools/DotAnim/Preflight Check Selected .anim", false, 102)]
        [MenuItem("Assets/DotAnim/Preflight Check Selected .anim", false, 2002)]
        public static void PreflightSelectedMenu()
        {
            var paths = GetSelectedAssetPaths();
            var summaries = new List<string>();
            foreach (var assetPath in paths)
            {
                if (!assetPath.EndsWith(".anim", StringComparison.OrdinalIgnoreCase))
                {
                    continue;
                }
                try
                {
                    var report = InspectAnimFile(ResolveAssetPath(assetPath));
                    Debug.Log("[DotAnim Preflight] " + assetPath + ": " + report.Summary);
                    summaries.Add(Path.GetFileName(assetPath) + "\n  " + report.Summary);
                }
                catch (Exception ex) when (ex is IOException || ex is UnauthorizedAccessException)
                {
                    string message = "Cannot read " + assetPath + ". Check the file and its permissions.\n" + ex.Message;
                    Debug.LogError("[DotAnim Preflight] " + message);
                    summaries.Add(message);
                }
            }

            if (summaries.Count == 0)
            {
                Notify("Select one or more .anim files in the Project window.", true);
                return;
            }

            Notify(string.Join("\n\n", summaries), false);
        }

        private static string ResolveAssetPath(string assetPath)
        {
            if (assetPath.StartsWith("Packages/", StringComparison.Ordinal))
            {
                var package = UnityEditor.PackageManager.PackageInfo.FindForAssetPath(assetPath);
                if (package != null && !string.IsNullOrEmpty(package.resolvedPath))
                {
                    string prefix = package.assetPath + "/";
                    if (assetPath.StartsWith(prefix, StringComparison.Ordinal))
                    {
                        return Path.Combine(package.resolvedPath, assetPath.Substring(prefix.Length));
                    }
                }
            }
            return Path.GetFullPath(assetPath);
        }

        public static PreflightReport InspectAnimFile(string filePath)
        {
            byte[] raw = File.ReadAllBytes(filePath);
            if (raw.Length == 0 || Array.IndexOf(raw, (byte)0) >= 0)
            {
                return BuildBinaryReport();
            }

            string text;
            try
            {
                var strictUtf8 = new UTF8Encoding(false, true);
                int offset = raw.Length >= 3 && raw[0] == 0xEF && raw[1] == 0xBB && raw[2] == 0xBF ? 3 : 0;
                text = strictUtf8.GetString(raw, offset, raw.Length - offset);
            }
            catch (DecoderFallbackException)
            {
                return BuildBinaryReport();
            }

            string[] lines = text.Replace("\r\n", "\n").Replace('\r', '\n').Split('\n');
            int clipIndex = -1;
            for (int i = 0; i < lines.Length; i++)
            {
                if (lines[i].StartsWith("AnimationClip:", StringComparison.Ordinal))
                {
                    clipIndex = i;
                    break;
                }
            }

            if (clipIndex < 0)
            {
                return BuildBinaryReport();
            }

            int serializedVersion = 0;
            bool isLegacy = false;
            bool hasSampleRate = false;
            bool hasHumanoidStream = false;
            int activationTracks = 0;
            var unsupported = new List<string>();
            var opaque = new List<string>();
            var unityOwned = new List<string>();
            var seenOwned = new HashSet<string>(StringComparer.Ordinal);

            string currentSection = string.Empty;
            List<string> sectionList = null;
            string pendingAttribute = null;
            int pendingClassId = -1;

            Action flushFloatCurve = () =>
            {
                if (pendingAttribute == null)
                {
                    return;
                }
                if (pendingClassId == 95)
                {
                    hasHumanoidStream = true;
                }
                else if (pendingAttribute == "m_IsActive" && pendingClassId == 1)
                {
                    activationTracks++;
                }
                else if (pendingAttribute == "m_Enabled" ||
                         pendingAttribute.StartsWith("material.", StringComparison.Ordinal) ||
                         pendingAttribute == "field of view")
                {
                    string label = pendingAttribute.StartsWith("material.", StringComparison.Ordinal)
                        ? "material.*"
                        : pendingAttribute;
                    if (seenOwned.Add(label))
                    {
                        unityOwned.Add(label);
                    }
                }
                pendingAttribute = null;
                pendingClassId = -1;
            };

            for (int i = clipIndex + 1; i < lines.Length; i++)
            {
                string line = lines[i];
                if (line.StartsWith("---", StringComparison.Ordinal))
                {
                    break;
                }
                if (string.IsNullOrWhiteSpace(line))
                {
                    continue;
                }

                int indent = CountLeadingSpaces(line);
                string trimmed = line.Trim();

                if (indent == 2 && !trimmed.StartsWith("-", StringComparison.Ordinal))
                {
                    flushFloatCurve();
                    int colon = trimmed.IndexOf(':');
                    if (colon <= 0)
                    {
                        continue;
                    }
                    string key = trimmed.Substring(0, colon);
                    string val = trimmed.Substring(colon + 1).Trim();
                    currentSection = key;
                    sectionList = null;

                    if (key == "serializedVersion" && int.TryParse(val, out int ver))
                    {
                        serializedVersion = ver;
                    }
                    else if (key == "m_SampleRate" && !string.IsNullOrEmpty(val))
                    {
                        hasSampleRate = true;
                    }
                    else if (key == "m_Legacy")
                    {
                        isLegacy = val == "1" || val.Equals("true", StringComparison.OrdinalIgnoreCase);
                    }
                    else if (Array.IndexOf(UnsupportedSectionNames, key) >= 0)
                    {
                        sectionList = unsupported;
                    }
                    else if (Array.IndexOf(OpaquePassthroughSectionNames, key) >= 0)
                    {
                        sectionList = opaque;
                    }
                    if (sectionList != null && val.Length > 0 && val != "[]" && val != "{}" && !sectionList.Contains(key))
                    {
                        sectionList.Add(key);
                    }
                    continue;
                }

                if (sectionList != null)
                {
                    if (trimmed.StartsWith("-", StringComparison.Ordinal) && !sectionList.Contains(currentSection))
                    {
                        sectionList.Add(currentSection);
                    }
                    continue;
                }

                if (currentSection == "m_FloatCurves")
                {
                    if (indent == 2 || (indent <= 4 && trimmed.StartsWith("-", StringComparison.Ordinal)))
                    {
                        flushFloatCurve();
                    }
                    if (trimmed.StartsWith("attribute:", StringComparison.Ordinal))
                    {
                        pendingAttribute = UnquoteYamlScalar(trimmed.Substring("attribute:".Length).Trim());
                    }
                    else if (trimmed.StartsWith("classID:", StringComparison.Ordinal) &&
                             int.TryParse(trimmed.Substring("classID:".Length).Trim(), out int cid))
                    {
                        pendingClassId = cid;
                    }
                }
            }

            flushFloatCurve();

            if (serializedVersion <= 0 || !hasSampleRate)
            {
                return new PreflightReport
                {
                    IsTextYaml = false,
                    SerializedVersion = serializedVersion,
                    ClipType = "Malformed",
                    ActivationTracks = activationTracks,
                    UnsupportedSections = unsupported.ToArray(),
                    OpaquePassthroughSections = opaque.ToArray(),
                    UnityOwnedComponents = unityOwned.ToArray(),
                    Summary = "Incomplete or malformed AnimationClip YAML (missing serializedVersion or m_SampleRate).",
                };
            }

            string clipType = isLegacy ? "Legacy" : (hasHumanoidStream ? "Humanoid" : "Generic");
            var notes = new List<string>
            {
                "Text YAML v" + serializedVersion,
                "Type: " + clipType,
            };

            if (unsupported.Count > 0)
            {
                notes.Add("Unsupported/protected sections: " + string.Join(", ", unsupported) + " (DotAnim blocks destructive overwrite)");
            }
            if (opaque.Count > 0)
            {
                notes.Add("Opaque passthrough: " + string.Join(", ", opaque) + " (preserved on exact, unchanged exports)");
            }
            if (activationTracks > 0)
            {
                notes.Add("Activation tracks (m_IsActive): " + activationTracks + " (enable 'Unity Activation Tracks' in DotAnim to edit)");
            }
            if (unityOwned.Count > 0)
            {
                notes.Add("Unity-owned curves: " + string.Join(", ", unityOwned));
            }
            if (unsupported.Count == 0 && opaque.Count == 0 && activationTracks == 0 && unityOwned.Count == 0)
            {
                notes.Add("Ready for direct DotAnim import & sync");
            }

            return new PreflightReport
            {
                IsTextYaml = true,
                SerializedVersion = serializedVersion,
                ClipType = clipType,
                ActivationTracks = activationTracks,
                UnsupportedSections = unsupported.ToArray(),
                OpaquePassthroughSections = opaque.ToArray(),
                UnityOwnedComponents = unityOwned.ToArray(),
                Summary = string.Join(" | ", notes),
            };
        }

        private static PreflightReport BuildBinaryReport()
        {
            return new PreflightReport
            {
                IsTextYaml = false,
                SerializedVersion = 0,
                ClipType = "Unknown",
                ActivationTracks = 0,
                UnsupportedSections = Array.Empty<string>(),
                UnityOwnedComponents = Array.Empty<string>(),
                Summary = "Binary .anim detected — " + ForceTextGuidance,
            };
        }

        // ---------------------------------------------------------------------
        // 4. Optional Offline DotAnim Studio CLI Batch Runner Window
        // ---------------------------------------------------------------------

        [MenuItem("Tools/DotAnim/CLI Batch Runner…", false, 120)]
        public static void OpenStudioCliRunner()
        {
            StudioCliRunnerWindow.ShowWindow();
        }

        public static string BuildCliArguments(string subcommand, string inputPath, string outputDir, string extraArgs)
        {
            var parts = new List<string>();
            if (!string.IsNullOrWhiteSpace(subcommand))
            {
                parts.Add(subcommand.Trim());
            }
            if (!string.IsNullOrWhiteSpace(inputPath))
            {
                parts.Add(QuoteArgument(inputPath.Trim()));
            }
            if (!string.IsNullOrWhiteSpace(outputDir) &&
                !string.Equals(subcommand == null ? string.Empty : subcommand.Trim(), "inspect", StringComparison.OrdinalIgnoreCase))
            {
                parts.Add("--output-dir");
                parts.Add(QuoteArgument(outputDir.Trim()));
            }
            if (!string.IsNullOrWhiteSpace(extraArgs))
            {
                parts.Add(extraArgs.Trim());
            }
            return string.Join(" ", parts);
        }

        public static void BuildCliInvocation(bool useStandaloneExe, string executablePath, string cliEntry,
            string subcommand, string inputPath, string outputDir, string extraArgs,
            out string fileName, out string arguments)
        {
            string cliArgs = BuildCliArguments(subcommand, inputPath, outputDir, extraArgs);
            if (useStandaloneExe)
            {
                fileName = (executablePath ?? string.Empty).Trim();
                arguments = cliArgs;
                return;
            }

            fileName = string.IsNullOrWhiteSpace(executablePath) ? "python" : executablePath.Trim();
            string entry = string.IsNullOrWhiteSpace(cliEntry) ? string.Empty : cliEntry.Trim();
            if (entry.EndsWith(".pyz", StringComparison.OrdinalIgnoreCase) && entry.IndexOf(' ') >= 0 &&
                !(entry.StartsWith("\"", StringComparison.Ordinal) && entry.EndsWith("\"", StringComparison.Ordinal)))
            {
                entry = QuoteArgument(entry);
            }
            arguments = string.IsNullOrWhiteSpace(entry) ? cliArgs : entry + " " + cliArgs;
        }

        // ---------------------------------------------------------------------
        // Shared Utilities
        // ---------------------------------------------------------------------

        private static string[] GetSelectedAssetPaths()
        {
            var paths = new List<string>();
            var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            foreach (var obj in Selection.objects)
            {
                string path = AssetDatabase.GetAssetPath(obj);
                if (!string.IsNullOrEmpty(path) && seen.Add(path))
                {
                    paths.Add(path);
                }
            }
            return paths.ToArray();
        }

        private static void Notify(string message, bool warning)
        {
            if (warning)
            {
                Debug.LogWarning("[DotAnim] " + message);
            }
            else
            {
                Debug.Log("[DotAnim] " + message);
            }
            if (!Application.isBatchMode)
            {
                EditorUtility.DisplayDialog("DotAnim Unity Helper", message, "OK");
            }
        }

        private static int CountLeadingSpaces(string line)
        {
            int count = 0;
            while (count < line.Length && line[count] == ' ')
            {
                count++;
            }
            return count;
        }

        private static string SanitizeFileName(string name)
        {
            var sb = new StringBuilder(name.Length);
            var invalid = Path.GetInvalidFileNameChars();
            foreach (char ch in name)
            {
                sb.Append(Array.IndexOf(invalid, ch) >= 0 ? '_' : ch);
            }
            string clean = sb.ToString().Trim();
            return string.IsNullOrEmpty(clean) ? "Clip" : clean;
        }

        private static string FormatYamlScalar(string value)
        {
            if (string.IsNullOrEmpty(value))
            {
                return "''";
            }
            bool needsQuote = value[0] == ' ' || value[value.Length - 1] == ' ';
            if (!needsQuote)
            {
                for (int i = 0; i < value.Length; i++)
                {
                    char c = value[i];
                    if (c == ':' || c == '#' || c == '\'' || c == '"' || c == '{' || c == '}' ||
                        c == '[' || c == ']' || c == ',' || c == '&' || c == '*' || c == '!' ||
                        c == '|' || c == '>' || c == '%' || c == '@' || c == '`' || c < 32)
                    {
                        needsQuote = true;
                        break;
                    }
                }
            }
            return needsQuote ? "'" + value.Replace("'", "''") + "'" : value;
        }

        private static string UnquoteYamlScalar(string value)
        {
            if (value.Length >= 2 && value[0] == '\'' && value[value.Length - 1] == '\'')
            {
                return value.Substring(1, value.Length - 2).Replace("''", "'");
            }
            if (value.Length >= 2 && value[0] == '"' && value[value.Length - 1] == '"')
            {
                return value.Substring(1, value.Length - 2).Replace("\\\"", "\"");
            }
            return value;
        }

        private static string QuoteArgument(string value)
        {
            if (string.IsNullOrEmpty(value))
            {
                return "\"\"";
            }
            var quoted = new StringBuilder(value.Length + 2);
            quoted.Append('\"');
            int backslashes = 0;
            foreach (char character in value)
            {
                if (character == '\\')
                {
                    backslashes++;
                }
                else if (character == '\"')
                {
                    quoted.Append('\\', backslashes * 2 + 1);
                    quoted.Append('\"');
                    backslashes = 0;
                }
                else
                {
                    quoted.Append('\\', backslashes);
                    quoted.Append(character);
                    backslashes = 0;
                }
            }
            quoted.Append('\\', backslashes * 2);
            quoted.Append('\"');
            return quoted.ToString();
        }

        private sealed class StudioCliRunnerWindow : EditorWindow
        {
            private const string PrefPrefix = "DotAnim.CliRunner.";
            private static readonly string[] Subcommands = { "inspect", "process", "denoise", "split", "split-vrchat", "pose-pack" };
            private static readonly string[] LauncherModes = { "Standalone CLI (dotanim-cli.exe)", "Python (-m / .pyz)" };

            private bool _useStandaloneExe;
            private string _pythonPath;
            private string _cliEntry;
            private int _subcommandIndex;
            private string _inputPath;
            private string _outputPath;
            private string _extraArgs;
            private string _logOutput = string.Empty;
            private static readonly string[] TimeoutLabels = { "60s", "300s", "Unlimited" };
            private static readonly int[] TimeoutSeconds = { 60, 300, 0 };
            private int _timeoutIndex;
            private bool _refreshOnSuccess;
            private const double DrainSeconds = 0.2;
            private readonly object _outputLock = new object();
            private Process _activeProcess;
            private RunOutput _output;
            private bool _isRunning => _activeProcess != null;
            private double _startedAt;
            private double _nextRepaint;
            private double? _drainDeadline;

            private sealed class RunOutput
            {
                public readonly StringBuilder Stdout = new StringBuilder();
                public readonly StringBuilder Stderr = new StringBuilder();
                public int ClosedStreams;
            }

            private Vector2 _scroll;

            public static void ShowWindow()
            {
                var window = GetWindow<StudioCliRunnerWindow>("DotAnim CLI");
                window.minSize = new Vector2(520f, 360f);
                window.Show();
            }

            private void OnEnable()
            {
                AssemblyReloadEvents.beforeAssemblyReload += OnBeforeAssemblyReload;
                _pythonPath = EditorPrefs.GetString(PrefPrefix + "pythonPath", "python");
                _useStandaloneExe = EditorPrefs.GetBool(PrefPrefix + "useStandaloneExe", false);
                _cliEntry = EditorPrefs.GetString(PrefPrefix + "cliEntry", "-m dotanim_studio.cli");
                _subcommandIndex = Mathf.Clamp(EditorPrefs.GetInt(PrefPrefix + "subcommandIndex", 0), 0, Subcommands.Length - 1);
                _inputPath = EditorPrefs.GetString(PrefPrefix + "inputPath", string.Empty);
                _outputPath = EditorPrefs.GetString(PrefPrefix + "outputPath", string.Empty);
                _extraArgs = EditorPrefs.GetString(PrefPrefix + "extraArgs", string.Empty);
                _timeoutIndex = Mathf.Clamp(EditorPrefs.GetInt(PrefPrefix + "timeoutIndex", 1), 0, TimeoutLabels.Length - 1);
            }

            private void OnGUI()
            {
                EditorGUI.BeginChangeCheck();
                _useStandaloneExe = EditorGUILayout.Popup("Launcher Mode", _useStandaloneExe ? 0 : 1, LauncherModes) == 0;
                using (new EditorGUILayout.HorizontalScope())
                {
                    _pythonPath = EditorGUILayout.TextField(_useStandaloneExe ? "CLI Executable" : "Python Executable", _pythonPath);
                    if (GUILayout.Button("Browse…", GUILayout.Width(88f)))
                    {
                        string selected = EditorUtility.OpenFilePanel(
                            _useStandaloneExe ? "Select dotanim-cli executable" : "Select Python executable",
                            "", Application.platform == RuntimePlatform.WindowsEditor ? "exe" : "");
                        if (!string.IsNullOrEmpty(selected))
                        {
                            _pythonPath = selected;
                            GUI.changed = true;
                        }
                    }
                }
                if (!_useStandaloneExe)
                {
                    using (new EditorGUILayout.HorizontalScope())
                    {
                        _cliEntry = EditorGUILayout.TextField("CLI Entry (.pyz / module)", _cliEntry);
                        if (GUILayout.Button("Browse .pyz…", GUILayout.Width(88f)))
                        {
                            string selected = EditorUtility.OpenFilePanel("Select CLI .pyz", "", "pyz");
                            if (!string.IsNullOrEmpty(selected))
                            {
                                _cliEntry = selected;
                                GUI.changed = true;
                            }
                        }
                    }
                }
                _subcommandIndex = EditorGUILayout.Popup("Subcommand", _subcommandIndex, Subcommands);
                using (new EditorGUILayout.HorizontalScope())
                {
                    _inputPath = EditorGUILayout.TextField("Input File / Folder", _inputPath);
                    if (GUILayout.Button("Use Selected", GUILayout.Width(96f)))
                    {
                        var paths = GetSelectedAssetPaths();
                        if (paths.Length > 0)
                        {
                            _inputPath = Path.GetFullPath(paths[0]);
                            GUI.changed = true;
                        }
                        else
                        {
                            ShowNotification(new GUIContent("Select a file or folder in the Project window."));
                        }
                    }
                    if (GUILayout.Button("File…", GUILayout.Width(58f)))
                    {
                        string selected = EditorUtility.OpenFilePanel("Select CLI input file", "", "");
                        if (!string.IsNullOrEmpty(selected))
                        {
                            _inputPath = selected;
                            GUI.changed = true;
                        }
                    }
                    if (GUILayout.Button("Folder…", GUILayout.Width(70f)))
                    {
                        string selected = EditorUtility.OpenFolderPanel("Select CLI input folder", "", "");
                        if (!string.IsNullOrEmpty(selected))
                        {
                            _inputPath = selected;
                            GUI.changed = true;
                        }
                    }
                }
                using (new EditorGUI.DisabledScope(Subcommands[_subcommandIndex] == "inspect"))
                using (new EditorGUILayout.HorizontalScope())
                {
                    _outputPath = EditorGUILayout.TextField("Output Directory", _outputPath);
                    if (GUILayout.Button("Browse…", GUILayout.Width(76f)))
                    {
                        string selected = EditorUtility.OpenFolderPanel("Select CLI output directory", "", "");
                        if (!string.IsNullOrEmpty(selected))
                        {
                            _outputPath = selected;
                            GUI.changed = true;
                        }
                    }
                }
                _extraArgs = EditorGUILayout.TextField("Extra Arguments", _extraArgs);
                using (new EditorGUI.DisabledScope(_isRunning))
                {
                    _timeoutIndex = EditorGUILayout.Popup("Timeout", _timeoutIndex, TimeoutLabels);
                }
                if (EditorGUI.EndChangeCheck())
                {
                    EditorPrefs.SetString(PrefPrefix + "pythonPath", _pythonPath);
                    EditorPrefs.SetBool(PrefPrefix + "useStandaloneExe", _useStandaloneExe);
                    EditorPrefs.SetString(PrefPrefix + "cliEntry", _cliEntry);
                    EditorPrefs.SetInt(PrefPrefix + "subcommandIndex", _subcommandIndex);
                    EditorPrefs.SetString(PrefPrefix + "inputPath", _inputPath);
                    EditorPrefs.SetString(PrefPrefix + "outputPath", _outputPath);
                    EditorPrefs.SetString(PrefPrefix + "extraArgs", _extraArgs);
                    EditorPrefs.SetInt(PrefPrefix + "timeoutIndex", _timeoutIndex);
                }

                string fileName;
                string fullArgs;
                BuildCliInvocation(_useStandaloneExe, _pythonPath, _cliEntry, Subcommands[_subcommandIndex], _inputPath, _outputPath, _extraArgs, out fileName, out fullArgs);
                string preview = QuoteArgument(fileName) + " " + fullArgs;

                EditorGUILayout.Space(4f);
                EditorGUILayout.LabelField("Command Preview", EditorStyles.boldLabel);
                EditorGUILayout.SelectableLabel(preview, EditorStyles.textField, GUILayout.Height(EditorGUIUtility.singleLineHeight * 2f));

                using (new EditorGUILayout.HorizontalScope())
                {
                    if (GUILayout.Button("Copy Command"))
                    {
                        EditorGUIUtility.systemCopyBuffer = preview;
                        if (!_isRunning) _logOutput = "Copied command to clipboard.";
                    }
                    using (new EditorGUI.DisabledScope(_isRunning))
                    {
                        if (GUILayout.Button("Run Offline CLI"))
                            StartOfflineProcess(fileName, fullArgs, Subcommands[_subcommandIndex] == "inspect" ? null : _outputPath);
                        if (_useStandaloneExe && GUILayout.Button("Check --version"))
                            StartOfflineProcess(_pythonPath, "--version");
                    }
                    using (new EditorGUI.DisabledScope(!_isRunning))
                    {
                        if (GUILayout.Button("Cancel")) CancelActiveProcess();
                    }
                }
                if (_isRunning)
                {
                    double elapsed = EditorApplication.timeSinceStartup - _startedAt;
                    EditorGUILayout.HelpBox($"Running CLI ({elapsed:F1}s)", MessageType.Info);
                }

                EditorGUILayout.Space(4f);
                EditorGUILayout.LabelField("Output", EditorStyles.boldLabel);
                _scroll = EditorGUILayout.BeginScrollView(_scroll, GUILayout.ExpandHeight(true));
                EditorGUILayout.TextArea(_logOutput, GUILayout.ExpandHeight(true));
                EditorGUILayout.EndScrollView();
            }

            private static bool IsAssetOutput(string outputPath)
            {
                if (string.IsNullOrWhiteSpace(outputPath)) return false;
                string assets = Path.GetFullPath(Application.dataPath).TrimEnd(Path.DirectorySeparatorChar);
                string output = Path.GetFullPath(outputPath.Trim()).TrimEnd(Path.DirectorySeparatorChar);
                var comparison = Application.platform == RuntimePlatform.WindowsEditor
                    ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal;
                return output.Equals(assets, comparison) || output.StartsWith(assets + Path.DirectorySeparatorChar, comparison);
            }

            private void StartOfflineProcess(string executable, string arguments, string outputPath = null)
            {
                try
                {
                    // The user may edit the next command while this one is running.
                    _refreshOnSuccess = IsAssetOutput(outputPath);
                    var psi = new ProcessStartInfo
                    {
                        FileName = string.IsNullOrWhiteSpace(executable) ? "python" : executable.Trim(),
                        Arguments = arguments,
                        UseShellExecute = false,
                        RedirectStandardOutput = true,
                        RedirectStandardError = true,
                        StandardOutputEncoding = Encoding.UTF8,
                        StandardErrorEncoding = Encoding.UTF8,
                        CreateNoWindow = true,
                    };
                    psi.Environment["PYTHONUTF8"] = "1";
                    psi.Environment["PYTHONIOENCODING"] = "utf-8";

                    _activeProcess = Process.Start(psi);
                    if (_activeProcess == null)
                    {
                        _logOutput = "Failed to start CLI process.";
                        return;
                    }
                    _startedAt = EditorApplication.timeSinceStartup;
                    _nextRepaint = _startedAt;
                    _drainDeadline = null;
                    _logOutput = string.Empty;

                    // Capture only this run's buffers, even if callbacks arrive after disposal.
                    var output = new RunOutput();
                    _output = output;
                    _activeProcess.OutputDataReceived += (_, e) =>
                    {
                        lock (_outputLock)
                        {
                            if (e.Data == null) output.ClosedStreams++;
                            else output.Stdout.AppendLine(e.Data);
                        }
                    };
                    _activeProcess.ErrorDataReceived += (_, e) =>
                    {
                        lock (_outputLock)
                        {
                            if (e.Data == null) output.ClosedStreams++;
                            else output.Stderr.AppendLine(e.Data);
                        }
                    };
                    _activeProcess.BeginOutputReadLine();
                    _activeProcess.BeginErrorReadLine();
                    EditorApplication.update += PollActiveProcess;
                }
                catch (Exception ex)
                {
                    FinishProcess("CLI execution failed: " + ex.Message + "\n");
                }
            }

            private string SnapshotOutput()
            {
                lock (_outputLock)
                {
                    return _output == null ? string.Empty : _output.Stdout.ToString() + _output.Stderr.ToString();
                }
            }

            private void PollActiveProcess()
            {
                if (!_isRunning) return;
                double now = EditorApplication.timeSinceStartup;
                try
                {
                    if (_activeProcess.HasExited)
                    {
                        // Wait across editor ticks for EOF. Descendants may keep the pipes open.
                        if (!_drainDeadline.HasValue) _drainDeadline = now + DrainSeconds;
                        lock (_outputLock)
                        {
                            if (_output.ClosedStreams < 2 && now < _drainDeadline.Value) return;
                        }
                        int exitCode = _activeProcess.ExitCode;
                        FinishProcess("Exit code: " + exitCode + "\n", exitCode);
                        return;
                    }
                    int timeout = TimeoutSeconds[_timeoutIndex];
                    if (timeout > 0 && now - _startedAt >= timeout)
                    {
                        FinishProcess($"CLI process timed out after {timeout} seconds.\n");
                        return;
                    }
                }
                catch (Exception ex)
                {
                    FinishProcess("CLI execution failed: " + ex.Message + "\n");
                    return;
                }
                if (now >= _nextRepaint)
                {
                    _nextRepaint = now + 0.1;
                    _logOutput = SnapshotOutput();
                    Repaint();
                }
            }

            private void CancelActiveProcess()
            {
                FinishProcess("CLI process cancelled.\n");
            }

            private void FinishProcess(string status, int? exitCode = null)
            {
                CleanupProcess();
                _logOutput = status + SnapshotOutput();
                _output = null;
                Repaint();
                if (exitCode == 0 && _refreshOnSuccess) AssetDatabase.Refresh();
            }

            private void CleanupProcess()
            {
                EditorApplication.update -= PollActiveProcess;
                var process = _activeProcess;
                _activeProcess = null;
                if (process == null) return;
                try
                {
                    using (process)
                    {
                        if (!process.HasExited) process.Kill();
                    }
                }
                catch (InvalidOperationException) { } // Includes ObjectDisposedException.
                catch (System.ComponentModel.Win32Exception ex)
                {
                    Debug.LogWarning("CLI cleanup failed: " + ex.Message);
                }
            }

            private void OnBeforeAssemblyReload()
            {
                CleanupProcess();
                _output = null;
            }

            private void OnDisable()
            {
                AssemblyReloadEvents.beforeAssemblyReload -= OnBeforeAssemblyReload;
                OnBeforeAssemblyReload();
            }

            private void OnDestroy()
            {
                OnDisable();
            }
        }
    }
}
#endif
