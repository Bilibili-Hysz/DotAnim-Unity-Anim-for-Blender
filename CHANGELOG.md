# DotAnim changelog

## 1.7.1

- Register translations exclusively through Blender's native `bpy.app.translations` API with a pure static `TRANSLATIONS_DICT` literal (referenced only in `__init__.py`), single-context UI & notice lookups, default-context RNA tooltips, complete descriptions across all 41 operators, and zero custom translation wrappers or `Message(str)` formatters.
- Adopt Blender's official handbook `if "..." in locals(): ... else: ...` reloading pattern across root `__init__.py` and all 7 subpackages, with stateless symmetric `register()`/`unregister()`, RNA property ownership verification, and transactional rollback on collision or partial failure.
- Remove all background depsgraph/undo/redo handlers, timers, msgbus subscriptions, global keymaps, and hardcoded repository identifiers (`bl_ext`); retain only a single documented `load_post` cache reset handler registered inside `register()`.
- Keep `Panel.draw()`, `poll()`, and `SpaceView3D` HUD draw callbacks strictly read-only and O(1) without synchronous disk I/O, F-Curve scans, `dotanim_source_fidelity` decompression, or draw-time Blender state mutations; scope rig/mesh discovery to the active scene, gate mutating mapping operators on `armature.is_editable`, and protect shared meshes/ShapeKeys across scenes and multi-rig setups.
- Harden managed storage (`extension_path_user`) against symlink/junction redirection and lock stalls, add first-use full-path confirmation for linked `.anim` re-export, capture per-viewport clip selections before opening the batch export picker, remove partial `.fbx.meta` files on failed exclusive creation, make `Copy Diagnostic Info` strictly read-only with zero subprocess calls, and keep the 2D Humanoid HUD clear of overlapping sidebars with live bone-rename sync and dedicated Undo steps.
- Harden Blender 4.2–5.3 & Unity YAML v6/v7/v8 data integrity: preserve `m_ObjectHideFlags`, non-default `customType` bindings, original imported `yaml_version` on Quick Re-Export, explicit `Include Armature Prefix` on Regular Export with synced link paths, per-OBJECT-slot metadata isolation, live 5.3 KEY slot priority, facial-only visual export isolation, generator-only F-Curve sampling, cyclic stepped curve/quaternion continuity, full NLA strip control F-Curve (easing & modifier) rollback on clip deletion, and uniform 120-column formatting with low function complexity (`C901 <= 15`) across all 65 Python modules.
- Close additional core, platform, state, and pipeline edge cases: flag populated Unity 6 `m_IntCurves` as unsupported (including large-file preview middle scans) while keeping empty sections clean; reject flow-style `humanDescription` and empty/unknown human-bone keys while parsing/preserving inline `human:`/`limit:` settings and ignoring `userData` block text; auto-map `:` and `|` namespaced bones and report duplicate rig-bone bindings; align staggered quaternion knots without sign flips; guard Actions referenced by external Blender properties via `user_of_id`, preserve NLA strip modifiers and manual blends on rollback, harden malformed companion metadata and occupied KEY slots, protect linked ShapeKeys and linked-rig portable mappings without allocating settings; pre-check class/operator/RNA collisions before registration so a duplicate enable never dismantles an active copy; preserve saved portable mappings on `Initialize` and leave fresh rigs untouched on cancelled/failed import/export or read-only refresh; isolate shared pure-KEY Actions per rig across Quick Re-Export/Restore, preserve full 360° linear and equal-endpoint Bézier turns in default Humanoid `AUTO` export, merge excluded-bone hybrid transform channels cleanly on Generic re-export, group `MotionQ` source fidelity atomically, persist explicit YAML version overrides, isolate inactive Action export poses and preserve unapplied live pose edits across visual export, keep skeletal Exact Source active when facial drivers exist with live ShapeKeys off, emit changing body-relative visual IK goals, isolate Blender 4.2 face-only clip switching, and scope inspector/switcher/Sync Scene Range bounds strictly to the active rig's slots.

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
