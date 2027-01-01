# DotAnim — 在 Unity 与 Blender 之间直接同步 AnimationClip (`.anim`)

[English](README.md) | **简体中文** | [日本語](README.ja.md)

[![Blender Extensions](https://img.shields.io/badge/Blender_Extensions-DotAnim-F5792A?logo=blender&logoColor=white)](https://extensions.blender.org/add-ons/dotanim/)
[![GitHub Release](https://img.shields.io/github/v/release/Bilibili-Hysz/DotAnim-Unity-Anim-for-Blender?label=GitHub%20Releases)](https://github.com/Bilibili-Hysz/DotAnim-Unity-Anim-for-Blender/releases/latest)
[![Blender 4.2–5.3+](https://img.shields.io/badge/Blender-4.2%20LTS%E2%80%935.3%2B-265787)](https://extensions.blender.org/add-ons/dotanim/)

![DotAnim Cover](assets/dotanim_cover_16x9.jpg)

在 **Blender 4.2 LTS–5.3+** 与 **Unity 2022.3 / Unity 6** 之间直接双向读写 `.anim` 动画文件——纯 Python 零外部依赖，彻底告别繁琐的 FBX 反复导入导出。

适合 **VRChat / VRM / MMD** 角色动作与 BlendShape 表情 Clip 编辑、**Unity Humanoid / Generic / Legacy** 骨骼动画制作，以及 **Prefab / Camera** 多层层级变换动画同步。

---

## 实机对比与界面预览

![DotAnim 1.8 实机演示 — Blender 5.3 与 Unity 6000.6 同 .anim 锁步播放与 BlendShape 表情同步](assets/dotanim_demo_preview.gif)

*同一导出的 `.anim` 在 Blender 5.3 与 Unity 6000.6 中逐帧锁步回放（全程零 FBX 中转），以及 VRChat / VRM 形态键表情实时同步。*

![Blender 5.3 与 Unity 6000.6 同帧并排实机对比](assets/blender_unity_compare.jpg)

![DotAnim 1.8 核心界面一览 — 2D 人形骨骼图、片段内容与事件、表情形态键、多层 Prefab 与相机同步](assets/dotanim_ui_showcase.jpg)

---

## 安装与快速上手

1. **通过 Blender 官方扩展商店安装（推荐，免配置且支持自动更新）**：
   - 在 Blender 4.2+ 中打开 **编辑 → 偏好设置 → 获取扩展**，直接搜索 **`DotAnim`** 点击安装，或访问 [extensions.blender.org/add-ons/dotanim](https://extensions.blender.org/add-ons/dotanim/) 页面一键安装。
   - **备选 — GitHub 离线 ZIP 安装包**：从 [GitHub Releases](https://github.com/Bilibili-Hysz/DotAnim-Unity-Anim-for-Blender/releases/latest) 下载 `dotanim-<version>.zip`（**无需解压**），在 **获取扩展 → 右上角菜单 → 从磁盘安装** 中选择即可。
   - **备选 — 自建远程扩展源**：在 **获取扩展 → 仓库 → + → 添加远程仓库** 中填入 `https://bilibili-hysz.github.io/DotAnim-Unity-Anim-for-Blender/index.json`。
2. 直接选中骨架、相机、空物体（Prefab 根节点）、网格或灯光，打开 3D 视图侧边栏（`N` 键）中的 **DotAnim** 标签页。
3. DotAnim 原生接入 Blender 翻译系统，自动跟随 Blender 界面语言（**编辑 → 偏好设置 → 界面 → 翻译**），内置 **简体中文**、**繁體中文**、**English** 与 **日本語** 界面与悬浮提示（Tooltip）。

---

## 核心特性

DotAnim 是一款完全独立、免费开源的 Blender ↔ Unity `.anim` 双向同步扩展：

- **精确源保真（1:1）全类型 `.anim` 双向读写与不透明透传**：支持 **Legacy**、**Generic** 与 **Humanoid** 文本 `.anim` 双向导入导出，无需经由 FBX 中转，通过源快照透传保留原始 Humanoid 关键帧及受支持的剪辑元数据（`m_WrapMode`、`m_Bounds`、`m_HasMotionFloatCurves`、事件、整数绑定标志、透传轨道，以及原样时间轴下的 `m_PPtrCurves` / `pptrCurveMapping` / `m_IntCurves` 不透明透传——含 Unity 原生材质槽与 `SpriteRenderer.m_Sprite` 绑定），并在顺序导入时自动保护原有 Action 不被清理。
- **Import Unity FBX、绑定缩放补偿与 Unity 辅助脚本**：导入 FBX 时自动采集带符号绑定缩放与原始 Unity 路径（`dotanim_unity_name`）；支持可选开启的 **Unity Activation Tracks**（`GameObject.m_IsActive`）及随附 MIT 开源 **Unity Editor Helper**（`unity-helper/DotAnimUnityHelper.cs`）。
- **Unity YAML `v7` / `v8` / `v6` 协议兼容**：默认导出 Unity 2022.3（`serializedVersion: 7`），并可切换 Unity 6（`v8`）或旧版（`v6`），均经真实 Unity 编辑器样本校验。
- **多层预制体与相机**：选中预制体根物体即可同步各层物体的变换和子网格的形态键。DotAnim 自动转换 Blender 与 Unity 的相机朝向，并阻止会覆盖 Unity 相机光学参数或视野角（FOV）曲线的导出。
- **表情与 BlendShape 同步**：自动同步形态键（支持 Blender 4.4–5.3+ 原生 `KEY` 槽位、4.2–4.3 伴生动作与旧工程兼容读取，以及网格上独立动画化的形态键动作）。
- **2D 人形骨骼图、自动映射与校准**：一键 **自动映射** 支持 Unity FBX、VRChat / BOOTH / VRoid、PMX / MMD（日文 / `mmd_tools` / 简体中文）、UE4 / UE5 / MetaHuman、Rigify、Character Creator、Daz Genesis、Mixamo 与 Auto-Rig Pro 变形骨过滤及并联前臂扭转解码；内置交互式 **2D 人形骨骼图 HUD**、55 骨手动编辑、`.ht` 模板与 `.fbx.meta` 导入导出及 JSON 映射预设。
- **1.8.0 新增自动映射**：支持 UE5 Manny 和 Quinn（55 根骨骼，自动排除辅助骨、扭转骨和 IK 骨）、VRM 1.0（含拇指掌骨）、Cascadeur，以及从 0 开始编号的 MMD 拇指骨（親指０/１/２）。
- **片段内容切换、帧范围导出与安全快速回写**：在统一面板中切换身体/表情片段与跳转动画事件、查看或清除源快照，手动编辑曲线后可随时点击刷新；支持按 **动作 / 场景 / 预览范围** 采样导出（可选从 `0.0s` 起算）；快速重新导出前会校验磁盘外部改动与复制/重命名动作并在覆盖前将上一份 `.anim` 备份到 Blender 扩展用户目录（`extension_path_user`，绝不污染 Unity `Assets/`）。
- **视觉依赖图导出（Visual Depsgraph）**：导出动作时支持 **自动**、**F 曲线** 与 **视觉依赖图** 三种采样模式，带约束、IK 与驱动器的骨架也能直接导出正确动画。
- **纯离线、零外部依赖与四语界面**：纯 Python 3.11–3.13 标准库实现，100% 离线运行，原生支持 Blender 4.2 LTS–5.3+ 及四语界面。[GitHub Releases](https://github.com/Bilibili-Hysz/DotAnim-Unity-Anim-for-Blender/releases/latest) 随版本附带中/英/日三语全彩 PDF 基本版使用说明书。

---

## 常见排错速查

- **Unity 动画窗出现黄色 `(Missing!)`**：导出曲线的相对层级路径或大小写与 `Animator` 根节点下的物体不一致（例如 `Body` 与 `Avatar/Body`）。请核对「包含骨架前缀」选项与网格路径后重新导出。
- **不透明透传与不支持的曲线段**：结构合法的 `m_PPtrCurves`（材质替换、Sprite 引用等）与 `m_IntCurves` 在原样时间轴下自动不透明透传保留（遇到时间裁剪或 YAML v6 降级时会事前披露并要求显式确认部分副本）；非空的 `m_CompressedRotationCurves` 与 `isSerializeReferenceCurve` 保持硬阻断以防覆盖丢数据。Humanoid IK 目标曲线会作为透传数据保留以便导出往返，但仅含 IK 目标的片段不会在 Blender 中生成骨骼姿态曲线。
- **VRChat FX / Gesture 表情卡住或被重置**：请确保交互状态机遵守统一的 Write Defaults（WD On / WD Off）规范，并在测试 Avatar 上检查最终合并后的 Avatar Mask。
- **macOS Apple Silicon**：纯 Python 核心与 `.anim` 读写可跨平台运行；如遇到 macOS 专属界面差异，欢迎附带诊断信息提交 Issue。

---

## 开发者与技术支持

由 **Hysz Studio**（[Blender Extensions](https://extensions.blender.org/add-ons/dotanim/) 账号 **`KEJIA-SHI`**）独立开发维护——专注 Blender / Unity 动画与 3D 资产管线的独立工具工作室。

- **Bug 反馈与兼容问题**：请统一提交至 [GitHub Issues](https://github.com/Bilibili-Hysz/DotAnim-Unity-Anim-for-Blender/issues)，并附带扩展偏好设置中「复制诊断信息」生成的脱敏文本。
- **其他咨询**：邮件联系 `9395885979@qq.com`（中文）· `shij8878@gmail.com`（EN / JA）。
- **响应节奏**：独立维护，通常在 **72 小时内** 或 **周末集中回复**。
- **进阶商业版（可选）**：如需要稀疏三次贝塞尔拟合、AI/动捕零相位去抖、柔性 IK 锁脚、Unity CoM 根运动烘焙、跨骨架批量重定向、VRChat AV3 拆分或零 `bpy` 无头 CLI，可了解完全独立的商业扩展 **DotAnim Studio**（[Gumroad](https://shijester.gumroad.com/l/dotanim-studio) · [BOOTH](https://hysz001.booth.pm/items/9457363)）。

---

## 开源许可与商标声明

- 扩展入口、Blender 适配层与随包文档：`GPL-3.0-or-later`（[LICENSE](LICENSE)）
- 纯 Python `dotanim/core/` 核心模块：`MIT OR GPL-3.0-or-later`（[LICENSE-MIT](LICENSE-MIT)）
- 品牌、商标与非关联声明：[NOTICE.md](NOTICE.md)

*DotAnim 为 Hysz Studio 独立开发项目，未获 Unity Technologies 或 Blender Foundation 的赞助、背书或关联。Unity 为 Unity Technologies 及其关联公司在美国及其他地区的商标或注册商标；Blender 为 Blender Foundation 的商标。*
