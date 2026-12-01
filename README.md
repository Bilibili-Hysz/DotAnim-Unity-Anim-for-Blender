# DotAnim — Direct Unity `.anim` Sync for Blender

Import and export Unity `.anim` clips directly between **Blender 4.2 LTS–5.3+** and **Unity 2022.3 / Unity 6**, skipping FBX round-trips with a pure-Python engine and zero external dependencies.

> **Try DotAnim (Free & Open-Source) first!** Everything needed for Legacy, Generic, and Humanoid `.anim` round-trips—including BlendShapes, Auto-Map, `.ht`/`.fbx.meta`, and single-action Visual Depsgraph export for constrained rigs—is included free in this repository.

## Download & Install

1. Download `dotanim-1.4.0.zip` from [Releases](https://github.com/Bilibili-Hysz/dotanim/releases/latest) (keep it zipped).
2. In Blender 4.2+, open **Edit → Preferences → Get Extensions** → top-right menu → **Install from Disk** and select `dotanim-1.4.0.zip`.
3. Select an armature and open the **DotAnim** tab in the 3D View sidebar (`N`).
4. In Add-on Preferences, follow Blender's language or switch live between **English**, **简体中文**, **繁體中文**, and **日本語**.

## DotAnim (Lite) vs DotAnim Pro

| Capability | DotAnim (Free, Open-Source) | DotAnim Pro |
| :--- | :---: | :---: |
| Legacy / Generic / Humanoid `.anim` bidirectional import & export | Included | Included |
| BlendShapes (`KEY` slot on 4.4+ / companion Action on 4.2–4.3) | Included | Included |
| Unity YAML `v7` (2022.3 default), `v8` (Unity 6), and `v6` export | Included | Included |
| Humanoid Auto-Map (incl. ARP deform-bone filtering), manual 55-bone list, `.ht` & `.fbx.meta`, presets | Included | Included |
| Single-action full-range Visual Depsgraph export (ARP / Rigify / constraints) | Included | Included |
| 4-language UI (`en_US`, `zh_HANS`, `zh_HANT`, `ja_JP`) & Blender 4.2–5.3+ | Included | Included |
| Editable sparse Bezier import, continuous YXZ/XYZ Euler unwrap & mocap curve fitting | — | Included |
| Scene / Preview range De Casteljau crop & zero-origin export | — | Included |
| Non-destructive NLA `COMBINE` tweak layer (`Unity_Base` + `_Tweak`) | — | Included |
| Auto-Rig Pro parallel forearm twist rebalancing | — | Included |
| 7 Macro + 95 Muscle real-time workbench, Soft-IK foot lock & Root Motion / Loop Pose | — | Included |
| Vulkan 2D/3D diagnostic overlays & 55-bone Source Rig builder | — | Included |
| VRChat AV3 Action + FX automatic dual-track split | — | Included |
| M × N batch retargeting, headless CLI, SMPL-X / BVH / VMD / Audio2Face compilers & ComfyUI nodes | — | Included |

*DotAnim Pro is available on **BOOTH** and **Gumroad** (one-time purchase, permanent ownership, free updates across `v1.x`, full GPL-3.0-or-later Python source included).*

## Upgrading from Lite to Pro

DotAnim (`dotanim`) and DotAnim Pro (`dotanim_pro`) use isolated extension IDs and namespaces. If both are enabled at once, Lite silently yields its sidebar panels and File menu entries. Your `.blend` rig profiles (`dotanim_rig_profile_v1`) and user presets migrate automatically with zero reconfiguration.

## Maintainer & Support

Maintained by **Hysz Studio** — independent tool studio focusing on Blender, Unity, and VRChat animation and 3D asset pipelines.

- **Bug reports & compatibility**: [GitHub Issues](https://github.com/Bilibili-Hysz/dotanim/issues) (please click **Copy Diagnostic Info** in Add-on Preferences and paste the sanitized summary).
- **Order & store inquiries**: BOOTH / Gumroad messages, or `shij8878@gmail.com` (EN / JA) · `9395885979@qq.com` (ZH).
- **Response schedule**: Indie hobbyist maintenance — typically replied within **72 hours** or batched on **weekends**.

## Licensing & Trademarks

- Extension entry point and Blender adapter: `GPL-3.0-or-later` ([LICENSE](LICENSE))
- Pure-Python `dotanim/core/` modules: `MIT OR GPL-3.0-or-later` ([LICENSE-MIT](LICENSE-MIT))
- Brand, trademark, and non-affiliation notices: [NOTICE.md](NOTICE.md)

*DotAnim is an independent project by Hysz Studio and is not sponsored by, endorsed by, or affiliated with Unity Technologies or the Blender Foundation. Unity is a trademark or registered trademark of Unity Technologies or its affiliates in the U.S. and elsewhere. Blender is a trademark of the Blender Foundation.*
