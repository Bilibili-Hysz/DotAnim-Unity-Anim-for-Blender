# DotAnim changelog

## [2.1.0] - 2027-01-01

- Add structured-index opaque passthrough for `m_PPtrCurves` / `pptrCurveMapping` (including Unity native `customType: 21` material-slot bindings `m_Materials.Array.data[N]` and `customType: 23` `SpriteRenderer.m_Sprite` bindings, verified on Unity 6 `6000.6.11f1`) and `m_IntCurves` on exact/unchanged timelines, while keeping `m_CompressedRotationCurves` and `isSerializeReferenceCurve` hard-blocked and preserving explicit `m_StopTime` / zero-stop bounds.
- Add pre-write limitation disclosure and per-clip scoped partial-copy confirmation (`Save Partial Copy`) to **Export All to Folder** (`dotanim.batch_export_clips`), ensuring unaffected clips continue exporting while newly introduced omissions require explicit re-confirmation.
- Streamline 3D Viewport sidebar UX: compact single-line clip/sync header, clear **Auto** Generic-vs-Humanoid guidance for native Blender Actions, explicit `Auto-map is off` import browser guidance, and unified dual-context (`DotAnim` + `*`) four-language translations (`en_US`, `zh_HANS`, `zh_HANT`, `ja_JP`) with localized Activation Track key counts and error reports.
- Update `unity-helper/DotAnimUnityHelper.cs` preflight classification to distinguish opaque-passthrough `m_PPtrCurves`/`m_IntCurves` from hard-blocked `m_CompressedRotationCurves`, and harden unbound `m_IntCurves` writer guards on Generic/Humanoid clips.

## [2.0.0] - 2026-12-27

DotAnim 2.0.0 is the direct public upgrade from 1.8.0 and includes the hardening work from the internal 1.9.0 milestone.

- Add **Import Unity FBX** to capture signed bind scales and mirrored bone rotation offsets during import. **Capture Bind Scale** can refresh existing rigs. An unrelated reference preserves existing data, and a matching unit-scale reference clears stale compensation.
- Resolve Unity paths across multiple ancestors and preserve original object and bone names in `dotanim_unity_name`. Reject ambiguous relative paths when small bind scales differ significantly.
- Improve Humanoid auto-mapping for the pelvis, chest, and jaw and filter numbered accessory and helper bones.
- Add optional opt-in Unity Activation Tracks for editing GameObject.m_IsActive binary step timelines through _dotanim_unity_active. The feature defaults OFF, stores timeline data only, and was verified on Unity 6 playback.
- Give actionable guidance for binary or embedded FBX .anim files, including Force Text and Ctrl+D.
- Add the optional MIT-licensed Unity Editor helper at unity-helper/DotAnimUnityHelper.cs, verified on Unity 2022.3 LTS and Unity 6. It extracts embedded FBX clips, exports .ht HumanTemplate mappings, preflights .anim files, and launches the offline Studio CLI through dotanim-cli.exe or Python .pyz.
- Harden internal architecture with typed ObjectRef references, read-only ExportPlan preflight previews, a centralized .blend schema key registry, a digest_version snapshot guard with a 13-condition invalidation matrix, Unity 6 golden muscle dataset verification, and the Blender Extensions Game Engine tag.

## 1.8.0

- Speed up Unity YAML parsing and writing with a bit-exact fast path verified by 1,008 differential tests. Parsing and writing each took under a second on a 6.83 MB clip with 25,656 keys.
- Optimize the Shared Kernel Humanoid solver, evaluator, and animation pipeline. Benchmarks showed 1.92× faster imports and 1.84× faster exports with zero numerical drift and byte-identical `.anim` exports.
- Extend dependency-free auto-mapping to UE5 Manny and Quinn (55 bones, automatically excluding helper, twist, and IK bones), VRM 1.0 (including thumb metacarpals), Cascadeur, and zero-indexed MMD thumbs (親指０/１/２).
- Sync multi-level Prefab hierarchies (`EMPTY`, `MESH`, `CAMERA`, `LIGHT`) and child mesh Shape Keys using flat and companion Actions in Blender 4.2–4.3 and native Slotted Actions in 4.4–5.3+.
- Round-trip Camera Transforms exactly by converting between Blender’s `-Z` and Unity’s `+Z` forward axes and preserving non-identity `matrix_parent_inverse` values. Block destructive overwrites of Unity Camera optics and field-of-view (FOV) tracks.

## 1.7.3

- Align Humanoid body orientation, center-of-mass landmarks, `humanScale`, and ground estimation with Unity playback across standard, high-heel/boot, raised, and non-upright or yaw-rotated rest skeletons, ignoring hidden, disabled, foreign-armature, and non-foot prop meshes.
- Improve Humanoid solving and continuity: fold unmapped Shoulder (`Left/RightShoulder` + `Sholder` alias) and Spine-only (`Chest` + `UpperChest`) muscles matching Unity, handle straight-elbow single-segment twist splits, smooth elbow/knee bend continuity across twist boundaries, preserve connected-Hips root travel and reversible `m_Level` BlendShape / unmapped-child transforms, and harden finger token matching and duplicate-bone disambiguation.
- Harden curve and codec fidelity: match Unity `PingPong`/`Loop` wrap codes and cycle boundaries during range crops, decode Unity `m_UseHighQualityCurve: 0` Streamed vs. Dense Humanoid tracks faithfully, align staggered quaternion hemispheres, subdivide large linear quaternion and multi-turn Euler rotations, and preserve vertical Bézier handles and keyed Humanoid cycles.
- Strengthen data safety: block destructive source overwrites when opaque tracks, duplicate Transform bindings, detached facial ShapeKey channels, unrepresentable key components, or removed Humanoid bone mappings cannot be preserved reliably, and re-solve coupled limb edits (such as wrist roll changes) cleanly out of Exact Source passthrough.

## 1.7.2

- Fix Humanoid export on rotated and uniformly scaled armatures. Improve virtual T-pose alignment, hand orientation, ground estimation and root travel on fresh rigs. Existing Avatar calibration and manual snapshots take precedence.
- Reduce sudden arm and leg flips near extension while preserving deliberate fast twist keys. Improve wrist and ankle tracking and numbered limb mapping.
- Recheck export and restore destinations before replacement and protect verified backups during rollback.
- Re-export affected actions from Blender. Existing clips are not rewritten. Check the target Avatar mapping if Unity selects different bones. Twist and skin deformation can still differ.

## 1.7.1

- Use Blender's native `bpy.app.translations` registration (`register` / `unregister` plus standard `pgettext_iface` / `pgettext_rpt`) with a static `TRANSLATIONS_DICT`, removing all custom translation wrappers and language-override preferences.
- Adopt the official Blender Extensions Handbook `if "..." in locals(): importlib.reload(...)` pattern across the root package and all 7 subpackages, with clean standard `register()` / `unregister()` lifecycle functions.
- Remove `lifecycle.py` and all background `depsgraph`, `undo`, and `redo` handlers, timers, msgbus subscriptions, and global keymaps; keep only a single `load_post` handler registered inside `register()` to clear per-file caches and close the 2D HUD overlay on `.blend` load.
- Keep `Panel.draw()`, `poll()`, and `SpaceView3D` HUD callbacks strictly read-only and O(1), scope rig/mesh discovery to the active scene, require editable rigs for mutating operators, preserve saved portable mappings on `Initialize`, and leave fresh rigs untouched on cancelled/failed import or export.
- Harden managed backup/preset storage (`extension_path_user`) against symlink redirection and lock stalls, require first-use destination confirmation before Quick Re-Export overwrites a linked `.anim`, make `Copy Diagnostic Info` strictly read-only, and keep the 2D Humanoid HUD clear of overlapping sidebars with dedicated Undo steps.
- Harden Blender 4.2–5.3 and Unity YAML v6/v7/v8 data integrity: flag populated Unity 6 `m_IntCurves` as unsupported, preserve `m_ObjectHideFlags` and non-default `customType` bindings, isolate per-slot metadata and shared pure-KEY Actions across multi-rig scenes, preserve full 360° linear and equal-endpoint Bézier turns in Humanoid `AUTO` export, preserve live rig pose and bound ShapeKey edits across visual export, and harden NLA strip rollback on clip deletion.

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
