# DotAnim v1.5.2

- User-assigned independent ShapeKey Actions now take precedence over an imported clip's bundled facial slot across Auto, F-Curve, and Visual Depsgraph export, while sequential clip imports remain isolated.
- Unedited round-trips preserve explicit `m_StopTime` values that are shorter than the clip's last keyframe (including `0.0`), while newly added keyframes past the original clip end still extend `m_StopTime`.
- Visual Depsgraph and F-Curve export now sample the same full keyframe extent even when an Action's Manual Frame Range is enabled.

DotAnim skips populated `m_PPtrCurves` (object references, including sprite swaps) and `m_CompressedRotationCurves`, and names them in the import report. A clip with only these unsupported sections is cancelled. Humanoid IK-goal curves are preserved for re-export as passthrough data. An IK-goal-only clip imports with a report that no skeletal pose curves were authored.
