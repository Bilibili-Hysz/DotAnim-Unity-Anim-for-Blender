# DotAnim changelog

## 1.7.1

- Register translations exclusively through Blender's native `bpy.app.translations` API with proper default-context RNA tooltips, avoiding translation of user datablock names and pre-formatted labels.
- Adopt Blender's standard `'bpy' in locals()` submodule reload pattern with transactional `register()` rollback and idempotent `unregister()`.
- Remove all background depsgraph/undo/redo handlers, timers, msgbus subscriptions, and global keymaps; retain only a single `load_post` cache reset handler registered inside `register()`.
- Keep `Panel.draw()` and `poll()` free of synchronous disk I/O and scene-wide scans, load saved rig profiles on demand, and add a Refresh action in Clip Content to detect manual curve edits.
- Handle 2D Humanoid map clicks only within the owning window's visible overlay and push dedicated Undo steps through `dotanim.silhouette_picker`.
- Detect unbacked `m_EditorCurves` / `m_EulerEditorCurves` before Quick Re-Export, require confirmation before re-exporting copied or renamed Actions, preserve ShapeKey slider limits on neutral resets, and use atomic temp-file replacement for `.ht` and JSON preset exports.

## 1.7.0

- Refactor the extension into dependency-ordered layers and version the clip metadata saved in `.blend` files.
- Preserve original Humanoid keys with Exact Source (1:1) import. The Clip Inspector shows the source snapshot and can clear it for export from Blender curves.
- Map bones with the 2D Humanoid HUD, inspect and switch rig clips, and round-trip ARP parallel forearm twist.
- Sample the scene or preview frame range for export and optionally start the exported clip at 0.0s.
- Quick Sync Back tracks edits, reports exported key counts, and keeps one restorable version in Blender’s extension storage outside Unity Assets.

## 1.5.4

- Fix RNA property lookup when drawing Import and Export file browser options.
- Add Blender regression coverage for UI drawing and Rigify-style Humanoid round trips.

## 1.5.3

- Preserve companion ShapeKey Actions and Unity mesh paths when exporting `.blend` files upgraded from Blender 4.2/4.3 in Blender 4.4–5.3+.
- Keep Humanoid visual export relative to static armature placement, emit sparse TRS channels for position-only Generic/Legacy bone clips, detect keyframed object `delta_*` channels in Auto export, respect muted ActionGroups, and round-trip Cycle/PingPong `m_PreInfinity`/`m_PostInfinity` extrapolation.
- Preserve blank lines, comments, GUID, and unrelated importer fields when updating an existing `.fbx.meta`; upgrade `avatarSetup: 0` to `1` and verify uniqueness and read-back before replacing the file.
- Restore stored external Avatar limits and skeleton poses as tuples from Blender IDProperties, and make the Shift-mirror bone picker non-sticky.
- Remove legacy single-implementation scaffolding, unused re-exports, and import-time manifest I/O; simplify registration and clip I/O; standardize LF line endings.
- Warn and fall back to Unity YAML version 7 on unknown integer `serializedVersion`, reject non-integer values, and localize additional operator error messages.

## 1.5.2

- Give a user-assigned independent ShapeKey Action precedence over an imported clip's bundled facial slot in Auto, F-Curve, and Visual Depsgraph export.
- Preserve an explicit `m_StopTime` shorter than the last keyframe, including `0.0`. Keyframes added beyond the original clip end still extend it.
- Use the full keyframe extent for F-Curve and Visual Depsgraph export when Manual Frame Range is enabled.

## 1.5.1

- Keep displaced Actions available when saving and reopening a `.blend`. Preserve existing rotation modes for position-only imports.
- Isolate each imported clip's BlendShapes and preserve a common time origin across export modes. Preserve trailing padding and extend duration for newly added keys.
- Preserve integer bindings in Unity YAML v7 and v8 and retain the `avatarSetup` mode when updating an existing `.fbx.meta`.
- Detect animated constraint influence in Auto export, validate Action slots, reject non-finite keyframe values, and limit export sampling.
- Confirm preset deletions within DotAnim's user presets folder and preserve existing `.anim` files when an export has no animation to write.

## 1.5.0

- Add support for more bone names and hierarchies from VRChat, VRoid, PMX/MMD, Unreal, MetaHuman, Rigify, Character Creator, and Daz Genesis.
- Import and export Unity Legacy, Generic, and Humanoid `.anim` clips directly in Blender. Save Humanoid mappings and calibration with the armature in the `.blend` file.
- Package DotAnim as a standalone extension for Blender 4.2 LTS and later. Warn and skip populated Unity `m_CompressedRotationCurves` sections on import.
