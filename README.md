# DotAnim — Direct Unity AnimationClip (`.anim`) Sync for Blender

**English** | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

![DotAnim Cover](assets/dotanim_cover_16x9.jpg)

Import and export Unity `.anim` clips directly between **Blender 4.2 LTS–5.3+** and **Unity 2022.3 / Unity 6** — skip FBX round-trips with a pure-Python engine and zero external dependencies.

---

## Install & Quick Start

1. Install via **Blender 4.2+ Remote Repository** (recommended) or **GitHub Releases**:
   - **Remote Repository URL** (auto-updates inside Blender): `https://bilibili-hysz.github.io/DotAnim-Unity-Anim-for-Blender/index.json`
     In Blender 4.2+, open **Edit → Preferences → Get Extensions** → **Repositories** → **+** → **Add Remote Repository**, paste the URL above, and install **DotAnim**.
   - **Offline ZIP**: Download `dotanim-1.4.0.zip` (keep it zipped) from [GitHub Releases](https://github.com/Bilibili-Hysz/DotAnim-Unity-Anim-for-Blender/releases/latest), then choose **Install from Disk** in **Get Extensions**.
2. Select an armature and open the **DotAnim** tab in the 3D View sidebar (`N`).
3. In Add-on Preferences, follow Blender's language or switch live between **English**, **简体中文**, **繁體中文**, and **日本語**.

---

## What DotAnim Includes

DotAnim is a complete, standalone, free & open-source extension for direct Blender ↔ Unity `.anim` round-trips:

- **Bidirectional `.anim` I/O**: Import and export **Legacy**, **Generic**, and **Humanoid** YAML `.anim` clips without FBX re-imports.
- **Unity YAML `v7` / `v8` / `v6` Export**: Defaults to Unity 2022.3 (`serializedVersion: 7`), with selectable Unity 6 (`v8`) and legacy (`v6`) formats verified against real Unity Editor output.
- **BlendShapes Included**: Automatic facial & ShapeKey sync (`KEY` Action slot on Blender 4.4+, companion ShapeKey Action on Blender 4.2–4.3).
- **Humanoid Mapping & Calibration**: One-click **Auto-Map** (supporting Unity FBX, Auto-Rig Pro deform-bone filtering, Mixamo, VRM, MMD, and UE5 rigs), manual 55-bone editor, `.ht` HumanTemplate & `.fbx.meta` import/export, and reusable mapping presets.
- **Single-Action Visual Depsgraph Export**: Choose **Auto**, **F-Curve**, or **Visual Depsgraph** when exporting a full Action so Auto-Rig Pro, Rigify, and constraint/IK/driver rigs export clean motion out of the box.
- **Zero Dependencies & Four Languages**: Pure Python 3.11–3.13 standard library, supporting Blender 4.2 LTS–5.3+ with native **English**, **Simplified Chinese**, **Traditional Chinese**, and **Japanese** UI.

---

## DotAnim Pro

For animators, VRChat creators, and studios who need advanced curve editing, cleanup, and batch pipelines, **DotAnim Pro** builds on everything in DotAnim and adds:

- **Editable Curves & Motion Cleanup**: Editable sparse Bezier import, singularity-guarded continuous `YXZ`/`XYZ` Euler unwrap, dense mocap curve fitting (with `_RawExact` backup), and non-destructive NLA `COMBINE` tweak layers (`Unity_Base` + `_Tweak`).
- **Frame Range Cropping**: 2D De Casteljau Scene / Preview range crop with zero-origin export.
- **Auto-Rig Pro Twist Fidelity**: Parallel forearm twist rebalancing that preserves natural wrist roll.
- **Humanoid Workbench & Locomotion**: 7 Macro + 95 Muscle real-time workbench, analytic Soft-IK foot lock & pinning, Center-of-Mass Root Motion preview, and Loop Match / Loop Pose closure.
- **Visual Diagnostics & Source Rig**: Vulkan 2D/3D viewport diagnostic overlays and 55-bone independent Source Rig generation for locked control rigs.
- **VRChat & Batch Pipelines**: One-click **VRChat AV3** Action + FX dual-track `.anim` splitting, M × N batch retargeting, multi-process headless CLI, external motion compilers (**SMPL-X**, **BVH**, **MMD VMD**, **ARKit / Audio2Face**), and **ComfyUI** nodes.

*DotAnim Pro storefronts are temporarily paused while we complete the sparse Bezier curve engine and a clean Standard / Pro architecture separation.*

---

## Seamless Upgrade to DotAnim Pro

- **Zero Conflict Coexistence**: DotAnim (`dotanim`) and DotAnim Pro (`dotanim_pro`) use isolated extension IDs and namespaces. If both are enabled at once, DotAnim silently yields its sidebar panels and File menu entries.
- **Zero Reconfiguration**: Humanoid bone mappings and calibration profiles are stored in a shared `.blend` property (`dotanim_rig_profile_v1`), so existing projects open directly in DotAnim Pro with no remapping.
- **Automatic Preset Migration**: On first startup, DotAnim Pro read-only copies your local DotAnim mapping presets without modifying or deleting the originals.

---

## Quick Troubleshooting

- **Yellow `(Missing!)` tracks in Unity's Animation window**: The relative hierarchy path or capitalization under the `Animator` root does not match the target object (e.g., `Body` vs `Avatar/Body`). Verify **Include Armature Prefix** and target mesh paths before exporting.
- **VRChat FX / Gesture states stuck or resetting**: Match your controller's Write Defaults (WD On / WD Off) convention across interacting layers and verify final Avatar Masks on a test avatar.
- **macOS on Apple Silicon**: The pure-Python core and `.anim` I/O run cross-platform. If you encounter any macOS-specific UI or viewport behavior, please open an issue with your diagnostic info attached.

---

## Maintainer & Support

Developed and maintained by **Hysz Studio** — an independent tool studio focused on Blender, Unity, and VRChat animation and 3D asset pipelines.

- **Bug reports & compatibility**: [GitHub Issues](https://github.com/Bilibili-Hysz/DotAnim-Unity-Anim-for-Blender/issues) — please click **Copy Diagnostic Info** in Add-on Preferences and paste the sanitized summary.
- **General inquiries**: `shij8878@gmail.com` (EN / JA) · `9395885979@qq.com` (ZH).
- **Response schedule**: Indie hobbyist maintenance — typically replied within **72 hours** or batched on **weekends**.

---

## Licensing & Trademarks

- Extension entry point and Blender adapter: `GPL-3.0-or-later` ([LICENSE](LICENSE))
- Pure-Python `dotanim/core/` modules: `MIT OR GPL-3.0-or-later` ([LICENSE-MIT](LICENSE-MIT))
- Brand, trademark, and non-affiliation notices: [NOTICE.md](NOTICE.md)

*DotAnim is an independent project by Hysz Studio and is not sponsored by, endorsed by, or affiliated with Unity Technologies or the Blender Foundation. Unity is a trademark or registered trademark of Unity Technologies or its affiliates in the U.S. and elsewhere. Blender is a trademark of the Blender Foundation.*
