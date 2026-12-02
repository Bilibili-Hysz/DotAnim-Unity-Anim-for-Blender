# DotAnim v1.5.1

- Import keeps displaced Actions available after saving and reopening a `.blend`, including earlier clip imports and ShapeKey Actions. Position-only animation leaves existing rotation modes intact.
- Export keeps each imported clip’s BlendShapes with that clip and still includes independently authored ShapeKey Actions. F-Curve and Visual Depsgraph export use the same time origin. Keyframes added beyond the original duration extend `m_StopTime`, and untouched trailing padding is preserved.
- Unity YAML v7 and v8 preserve integer bindings for passthrough float curves. Updating an existing `.fbx.meta` preserves its `avatarSetup` mode.
- Auto export detects animated constraint influence. Import rejects non-finite keyframe values, and export limits sampling and checks the Action slot against the rig.
- Preset deletion confirms the filename and is limited to valid JSON presets in DotAnim’s user presets folder. An empty export leaves an existing non-empty `.anim` intact.

DotAnim skips populated `m_PPtrCurves` (object references, including sprite swaps) and `m_CompressedRotationCurves`, and names them in the import report. A clip with only these unsupported sections is cancelled. Humanoid IK-goal curves are preserved for re-export as passthrough data. An IK-goal-only clip imports with a report that no skeletal pose curves were authored.
