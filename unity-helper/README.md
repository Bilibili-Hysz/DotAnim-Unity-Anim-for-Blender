# DotAnim Unity Editor Helper (`DotAnimUnityHelper.cs`)

Optional, MIT-licensed, zero-dependency **Editor-only** C# helper for **Unity 2022.3 LTS** and **Unity 6 (`6000.x`)**.

- Wrapped entirely in `#if UNITY_EDITOR` — **zero runtime footprint**, never compiled into game or avatar builds.
- **100% offline** — zero network calls, zero external packages.
- **100% optional** — DotAnim in Blender works standalone without this script.

## Installation

1. Copy [`DotAnimUnityHelper.cs`](./DotAnimUnityHelper.cs) into any `Assets/Editor/` folder in your Unity project.
2. Access all 4 actions from **`Tools → DotAnim`** or by right-clicking assets in the Project window (**`Assets → DotAnim`**).

## Commands

| Menu Command | What It Does |
| --- | --- |
| **Extract Editable .anim Copy** | Duplicates selected `.anim` or embedded `.fbx` `AnimationClip` sub-assets into standalone editable `.anim` files (with a `Force Text` serialization check). |
| **Export Humanoid Mapping (.ht)** | Exports a Humanoid `Avatar` or `.fbx` `ModelImporter` bone mapping as a Unity `HumanTemplate` (`.ht`) ready for DotAnim's **Load Avatar**. |
| **Preflight Check Selected .anim** | Scans selected `.anim` files offline and reports Text YAML vs. Binary, `serializedVersion`, clip type (`Legacy`/`Generic`/`Humanoid`), `m_IsActive` activation track count, protected sections (`m_PPtrCurves`, `m_CompressedRotationCurves`, `m_IntCurves`), and Unity-owned curves (`m_Enabled`, `material.*`, Camera FOV). |
| **Studio CLI Batch Runner…** | Optional offline launcher for **DotAnim Studio** Studio CLI. Choose **Standalone CLI (dotanim-cli.exe)** or **Python (-m / .pyz)**. Available subcommands are inspect, process, denoise, split, split-vrchat, and pose-pack. |

---

## 中文快速开始

将 [`DotAnimUnityHelper.cs`](./DotAnimUnityHelper.cs) 放入 Unity 项目的任意 `Assets/Editor/` 文件夹即可使用（兼容 **Unity 2022.3 LTS** 与 **Unity 6**），全部代码包裹在 `#if UNITY_EDITOR` 内，不会进入运行时构建，零外部依赖、完全离线。

通过顶部菜单 **`Tools → DotAnim`** 或 Project 窗口右键 **`Assets → DotAnim`** 使用以下四项功能：

1. **Extract Editable .anim Copy**：一键从 `.fbx` 内嵌只读片段或选中片段提取独立可编辑 `.anim` 副本，并自动检查项目是否为 `Force Text` 文本序列化模式。
2. **Export Humanoid Mapping (.ht)**：从 Humanoid `Avatar` 或 `.fbx` 导出标准 `.ht` 映射模板，可直接导入 Blender 端 DotAnim 的 **Load Avatar**。
3. **Preflight Check Selected .anim**：在 Unity 侧一键预检 `.anim`（识别二进制/文本 YAML、版本号、片段类型、`m_IsActive` 激活轨道计数、受保护区块及 Unity 专属组件曲线）。
4. **Studio CLI Batch Runner…**：面向 **DotAnim Studio** 用户的可选离线 CLI 批处理启动窗口，支持独立 dotanim-cli.exe 或 Python -m dotanim_studio.cli / .pyz，可用子命令为 inspect、process、denoise、split、split-vrchat 和 pose-pack。
