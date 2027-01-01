# DotAnim — Direct Unity AnimationClip (`.anim`) Sync for Blender

**English** | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

[![Blender Extensions](https://img.shields.io/badge/Blender_Extensions-DotAnim-F5792A?logo=blender&logoColor=white)](https://extensions.blender.org/add-ons/dotanim/)
[![GitHub Release](https://img.shields.io/github/v/release/Bilibili-Hysz/DotAnim-Unity-Anim-for-Blender?label=GitHub%20Releases)](https://github.com/Bilibili-Hysz/DotAnim-Unity-Anim-for-Blender/releases/latest)
[![Blender 4.2–5.3+](https://img.shields.io/badge/Blender-4.2%20LTS%E2%80%935.3%2B-265787)](https://extensions.blender.org/add-ons/dotanim/)

![DotAnim Cover](assets/dotanim_cover_16x9.jpg)

Import and export Unity `.anim` clips directly between **Blender 4.2 LTS–5.3+** and **Unity 2022.3 / Unity 6** — skip FBX round-trips with a pure-Python engine and zero external dependencies.

Ideal for **VRChat / VRM / MMD** avatar animations and BlendShape facial clips, **Unity Humanoid / Generic / Legacy** skeletal animation, and **Prefab / Camera** hierarchy clips.

---

## Live Preview & Screenshots

![DotAnim 1.8 Live Demo — Blender 5.3 and Unity 6000.6 playing the same .anim in lockstep plus BlendShape facial sync](assets/dotanim_demo_preview.gif)

*Real-time lockstep playback of the exact same exported `.anim` clip in Blender 5.3 and Unity 6000.6 (zero FBX round-trip), followed by live BlendShape facial sync.*

![Blender 5.3 and Unity 6000.6 Side-by-Side Comparison](assets/blender_unity_compare.jpg)

![DotAnim 1.8 UI Showcase — 2D Humanoid HUD, Clip Content & Events, BlendShapes, Prefab & Camera Sync](assets/dotanim_ui_showcase.jpg)

---

## Install & Quick Start

1. **Install from Blender Extensions (Recommended — built-in search & auto-updates)**:
   - In Blender 4.2+, open **Edit → Preferences → Get Extensions**, search for **`DotAnim`**, and click **Install** — or install directly from [extensions.blender.org/add-ons/dotanim](https://extensions.blender.org/add-ons/dotanim/).
   - **Alternative — Offline ZIP**: Download `dotanim-<version>.zip` (keep it zipped) from [GitHub Releases](https://github.com/Bilibili-Hysz/DotAnim-Unity-Anim-for-Blender/releases/latest), then open **Get Extensions → top-right menu → Install from Disk**.
   - **Alternative — Self-Hosted Remote Repository**: Add `https://bilibili-hysz.github.io/DotAnim-Unity-Anim-for-Blender/index.json` under **Get Extensions → Repositories → + → Add Remote Repository**.
2. Select an Armature, Camera, Empty (Prefab root), Mesh, or Light directly and open the **DotAnim** tab in the 3D View sidebar (`N`).
3. DotAnim follows Blender's native Interface Language (**Edit → Preferences → Interface → Translation**) with built-in **English**, **简体中文**, **繁體中文**, and **日本語** UI and tooltips.

---

## Key Features

DotAnim is a standalone, free & open-source extension for direct Blender ↔ Unity `.anim` workflows:

- **Exact Source (1:1) Bidirectional `.anim` I/O & Opaque Passthrough**: Import and export **Legacy**, **Generic**, and **Humanoid** YAML `.anim` clips without FBX re-imports, preserving original Humanoid keys via source snapshot passthrough plus supported clip metadata (`m_WrapMode`, `m_Bounds`, `m_HasMotionFloatCurves`, events, integer binding flags, passthrough tracks, and opaque `m_PPtrCurves` / `pptrCurveMapping` / `m_IntCurves` on exact timelines — including Unity native material-slot and `SpriteRenderer.m_Sprite` bindings) while keeping previously bound Actions safe across save/reopen.
- **Import Unity FBX & Bind Scale Preservation**: Capture signed bind scales and original Unity object/bone paths (`dotanim_unity_name`) during FBX import, plus opt-in **Unity Activation Tracks** (`GameObject.m_IsActive`) and the optional MIT-licensed **Unity Editor Helper** (`unity-helper/DotAnimUnityHelper.cs`).
- **Unity YAML `v7` / `v8` / `v6` Export**: Defaults to Unity 2022.3 (`serializedVersion: 7`), with selectable Unity 6 (`v8`) and legacy (`v6`) formats verified against real Unity Editor output.
- **Prefab hierarchies and cameras** — Select the root to sync Transforms across multiple levels and Shape Keys on child meshes. DotAnim converts Camera orientation between Blender and Unity and blocks exports that would overwrite Unity optics or field-of-view (FOV) tracks.
- **BlendShapes Included**: Automatic facial & ShapeKey sync (`KEY` Action slot on Blender 4.4–5.3+, companion ShapeKey Action on Blender 4.2–4.3, legacy file compatibility, plus independently animated ShapeKey Actions).
- **2D Humanoid Silhouette HUD, Auto-Map & Calibration**: One-click **Auto-Map** supporting Unity FBX, VRChat / BOOTH / VRoid, PMX / MMD (Japanese, `mmd_tools`, Chinese), UE4 / UE5 / MetaHuman, Rigify, Character Creator, Daz Genesis, Mixamo, and Auto-Rig Pro deform-bone filtering & parallel forearm twist decoding — plus an interactive **2D Humanoid Silhouette HUD**, manual 55-bone editing, `.ht` HumanTemplate & `.fbx.meta` import/export, and reusable JSON presets.
- **New in 1.8.0** — Auto-Map recognizes UE5 Manny and Quinn (55 bones, excluding helpers, twist bones, and IK controls), VRM 1.0 thumb metacarpals, Cascadeur rigs, and zero-indexed MMD thumbs (親指０/１/２).
- **Clip Content Switcher, Frame Range & Safe Quick Re-Export**: Inspect and switch body/facial clips and AnimationEvents in one panel, view or clear the source snapshot, refresh clip inspection after manual curve edits, export full Actions or sampled **Scene / Preview** frame ranges (optionally starting at `0.0s`), and re-export safely with external conflict / copied-Action confirmation and one restorable pre-overwrite backup stored inside Blender's extension user directory (`extension_path_user`, never cluttering Unity `Assets/`).
- **Visual Depsgraph Export**: Choose **Auto**, **F-Curve**, or **Visual Depsgraph** when exporting an Action so constrained, IK, and driver-driven rigs export accurate motion out of the box.
- **Offline, Zero Dependencies & Four Languages**: Pure Python 3.11–3.13 standard library, running 100% offline across Blender 4.2 LTS–5.3+ with native **English**, **Simplified Chinese**, **Traditional Chinese**, and **Japanese** UI. Illustrated PDF user manuals (EN / ZH / JA) are attached to [GitHub Releases](https://github.com/Bilibili-Hysz/DotAnim-Unity-Anim-for-Blender/releases/latest).

---

## Quick Troubleshooting

- **Yellow `(Missing!)` tracks in Unity's Animation window**: The relative hierarchy path or capitalization under the `Animator` root does not match the target object (e.g., `Body` vs `Avatar/Body`). Verify **Include Armature Prefix** and target mesh paths before exporting.
- **Opaque passthrough & unsupported curve sections**: Valid `m_PPtrCurves` (material swaps, sprite references, etc.) and `m_IntCurves` are preserved via opaque passthrough on unchanged timelines (explicitly disclosed and gated before any range crop or YAML v6 downgrade). Populated `m_CompressedRotationCurves` and `isSerializeReferenceCurve` tracks remain hard-blocked to prevent destructive overwrite. Authored Humanoid IK-goal curves are preserved for round-trip export as passthrough data; an IK-goal-only clip does not synthesize playable skeletal pose curves in Blender.
- **VRChat FX / Gesture states stuck or resetting**: Match your controller's Write Defaults (WD On / WD Off) convention across interacting layers and verify final Avatar Masks on a test avatar.
- **macOS on Apple Silicon**: The pure-Python core and `.anim` I/O run cross-platform. If you encounter any macOS-specific UI behavior, please open an issue with your diagnostic info attached.

---

## Maintainer & Support

Developed and maintained by **Hysz Studio** (**`KEJIA-SHI`** on [Blender Extensions](https://extensions.blender.org/add-ons/dotanim/)) — an independent tool studio focused on Blender, Unity, and 3D animation asset pipelines.

- **Bug reports & compatibility**: [GitHub Issues](https://github.com/Bilibili-Hysz/DotAnim-Unity-Anim-for-Blender/issues) — please click **Copy Diagnostic Info** in Add-on Preferences and paste the sanitized summary.
- **General inquiries**: `shij8878@gmail.com` (EN / JA) · `9395885979@qq.com` (ZH).
- **Response schedule**: Independent maintenance — typically replied within **72 hours** or batched on **weekends**.
- **Optional commercial edition**: Need Sparse Cubic Bézier compression, AI/mocap zero-phase denoising, Soft-IK foot lock, Unity CoM root motion, cross-rig batch retargeting, VRChat AV3 Action+FX split, or a zero-`bpy` CLI? See standalone **DotAnim Studio** on [Gumroad](https://shijester.gumroad.com/l/dotanim-studio) or [BOOTH](https://hysz001.booth.pm/items/9457363).

---

## Licensing & Trademarks

- Extension entry point, Blender adapter, and bundled documentation: `GPL-3.0-or-later` ([LICENSE](LICENSE))
- Pure-Python `dotanim/core/` modules: `MIT OR GPL-3.0-or-later` ([LICENSE-MIT](LICENSE-MIT))
- Brand, trademark, and non-affiliation notices: [NOTICE.md](NOTICE.md)

*DotAnim is an independent project by Hysz Studio and is not sponsored by, endorsed by, or affiliated with Unity Technologies or the Blender Foundation. Unity is a trademark or registered trademark of Unity Technologies or its affiliates in the U.S. and elsewhere. Blender is a trademark of the Blender Foundation.*
