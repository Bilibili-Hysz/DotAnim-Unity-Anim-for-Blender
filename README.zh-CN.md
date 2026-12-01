# DotAnim — 在 Unity 与 Blender 之间直接同步 AnimationClip (`.anim`)

[English](README.md) | **简体中文** | [日本語](README.ja.md)

![DotAnim Cover](assets/dotanim_cover_16x9.jpg)

在 **Blender 4.2 LTS–5.3+** 与 **Unity 2022.3 / Unity 6** 之间直接双向读写 `.anim` 动画文件——纯 Python 零外部依赖，彻底告别繁琐的 FBX 反复导入导出。

---

## 安装与快速上手

1. 从以下任意官方渠道下载 `dotanim-1.4.0.zip`（**无需解压**）：
   - **GitHub Releases**：[最新版本下载](https://github.com/Bilibili-Hysz/DotAnim-Unity-Anim-for-Blender/releases/latest)
   - **Gumroad**：[shijester.gumroad.com/l/dotanim](https://shijester.gumroad.com/l/dotanim)
   - **BOOTH**：[hysz001.booth.pm/items/9267860](https://hysz001.booth.pm/items/9267860)
2. 在 Blender 4.2+ 中打开 **编辑 → 偏好设置 → 获取扩展** → 右上角菜单 → **从磁盘安装**，选中 `dotanim-1.4.0.zip`。
3. 选中任意骨架，打开 3D 视图侧边栏（`N` 键）中的 **DotAnim** 标签页即可使用。
4. 在扩展偏好设置中可跟随 Blender 语言，或实时切换 **简体中文**、**繁體中文**、**English** 与 **日本語**。

---

## DotAnim 支持的能力

DotAnim 本身即为完整、独立、免费开源的 Blender ↔ Unity `.anim` 双向同步扩展：

- **全类型 `.anim` 双向读写**：支持 **Legacy**、**Generic** 与 **Humanoid** 文本 `.anim` 双向导入导出，无需经由 FBX 中转。
- **Unity YAML `v7` / `v8` / `v6` 协议兼容**：默认导出 Unity 2022.3（`serializedVersion: 7`），并可切换 Unity 6（`v8`）或旧版（`v6`），均经真实 Unity 编辑器样本校验。
- **表情与 BlendShape 同步**：自动同步形态键（Blender 4.4+ 使用原生 `KEY` 槽位，4.2–4.3 自动兼容伴生动作）。
- **人形骨骼映射与校准**：一键 **自动映射**（支持 Unity FBX、Auto-Rig Pro 变形骨过滤、Mixamo、VRM、MMD、UE5 骨架）、55 骨手动映射列表、`.ht` 模板与 `.fbx.meta` 导入导出，以及自定义映射预设。
- **单动作视觉依赖图导出（Visual Depsgraph）**：导出单个完整动作时支持 **自动**、**F 曲线** 与 **视觉依赖图** 三种采样模式，Auto-Rig Pro、Rigify 及带 IK/约束/驱动器的骨架也能直接导出正确动画。
- **零外部依赖与四语界面**：纯 Python 3.11–3.13 标准库实现，原生支持 Blender 4.2 LTS–5.3+ 及四语界面。

---

## DotAnim Pro 扩展能力

面向需要深度曲线精修、动捕清洗、VRChat 自动化与批量管线的动画师和工作室，**DotAnim Pro** 在包含 DotAnim 全部能力的基础上，额外提供：

- **可编辑曲线与动捕精修**：稀疏贝塞尔导入、防万向锁连续 `YXZ`/`XYZ` 欧拉解缠、密集动捕一键曲线拟合（自动保留 `_RawExact` 备份），以及无损 NLA `COMBINE` 精修层（`Unity_Base` + `_Tweak`）。
- **区间裁剪与零起点导出**：基于 2D De Casteljau 的场景范围 / 预览范围无损裁剪，自动归零起始时间。
- **Auto-Rig Pro 并行扭转修正**：前臂并行扭转重分配，导出大角度扭转时保留自然手腕滚转体积。
- **人形肌肉工作台与抗滑步**：7 宏 + 95 单肌实时工作台、解析式 Soft-IK 锁脚钉脚、质心 Root Motion 预览及 Loop Match / Loop Pose 循环首尾闭合。
- **2D/3D 实时诊断与独立源骨架**：Vulkan 2D/3D 视口诊断叠加层，以及面向锁定控制骨架的 55 骨独立 Source Rig 生成。
- **VRChat 与批量管线**：一键 **VRChat AV3** Action 身体 + FX 表情双轨拆分、`M × N` 批量重定向、多进程无头 CLI、外部动捕编译器（**SMPL-X** / **BVH** / **MMD VMD** / **ARKit & Audio2Face**）及 **ComfyUI** 节点包。

*DotAnim Pro 上架于 **BOOTH** 与 **Gumroad**，采用一次买断制：永久拥有已购版本，免费包含全部 `v1.x` 周期更新（覆盖 Blender 4.2 LTS–5.x），随包交付完整可读的 GPL-3.0-or-later Python 源码。*

---

## 平滑升级至 DotAnim Pro

- **同机共存零冲突**：DotAnim（`dotanim`）与 DotAnim Pro（`dotanim_pro`）拥有完全独立的扩展 ID 与命名空间。即使同时启用，DotAnim 也会静默隐藏侧边栏与文件菜单，绝不报错或重复显示。
- **工程配置零重配**：骨骼映射与校准信息统一保存在 `.blend` 中性属性（`dotanim_rig_profile_v1`）中，升级 Pro 后打开旧工程即可直接继续工作。
- **本地预设自动迁移**：DotAnim Pro 首次启用时会自动只读拷贝你的本地 DotAnim 映射预设，绝不修改或删除原文件。

---

## 常见排错速查

- **Unity 动画窗出现黄色 `(Missing!)`**：导出曲线的相对层级路径或大小写与 `Animator` 根节点下的物体不一致（例如 `Body` 与 `Avatar/Body`）。请核对「包含骨架前缀」选项与网格路径后重新导出。
- **VRChat FX / Gesture 表情卡住或被重置**：请确保交互状态机遵守统一的 Write Defaults（WD On / WD Off）规范，并在测试 Avatar 上检查最终合并后的 Avatar Mask。
- **macOS Apple Silicon**：纯 Python 核心与 `.anim` 读写可跨平台运行；如遇到 macOS 专属界面或视口差异，欢迎附带诊断信息提交 Issue。

---

## 开发者与技术支持

由 **Hysz Studio** 独立开发维护（专注 Blender / Unity / VRChat 动画与 3D 资产管线的独立工具工作室）。

- **Bug 反馈与兼容问题**：请统一提交至 [GitHub Issues](https://github.com/Bilibili-Hysz/DotAnim-Unity-Anim-for-Blender/issues)，并附带扩展偏好设置中「复制诊断信息」生成的脱敏文本。
- **订单与下载咨询**：BOOTH / Gumroad 站内信，或邮件联系 `9395885979@qq.com`（中文）· `shij8878@gmail.com`（EN / JA）。
- **响应节奏**：独立业余维护，通常在 **72 小时内** 或 **周末集中回复**。

---

## 开源许可与商标声明

- 扩展入口与 Blender 适配层：`GPL-3.0-or-later`（[LICENSE](LICENSE)）
- 纯 Python `dotanim/core/` 核心模块：`MIT OR GPL-3.0-or-later`（[LICENSE-MIT](LICENSE-MIT)）
- 品牌、商标与非关联声明：[NOTICE.md](NOTICE.md)

*DotAnim 为 Hysz Studio 独立开发项目，未获 Unity Technologies 或 Blender Foundation 的赞助、背书或关联。Unity 为 Unity Technologies 及其关联公司在美国及其他地区的商标或注册商标；Blender 为 Blender Foundation 的商标。*
