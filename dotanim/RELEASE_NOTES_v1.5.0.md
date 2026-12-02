# DotAnim v1.5.0

- Humanoid Auto-Map recognizes more bone names and hierarchies from VRChat, VRoid,
  PMX/MMD, Unreal Engine mannequins, MetaHuman, Rigify, Character Creator, and
  Daz Genesis. It better distinguishes deform bones from controls, twist bones,
  and accessory helpers.
- Import and export Unity Legacy, Generic, and Humanoid `.anim` clips directly
  from Blender. Humanoid mappings and calibration stay with the armature in
  the `.blend` file.
- The Blender Extensions package is self-contained and runs offline. It supports
  Blender 4.2 LTS and later.
- Import warns and skips populated Unity `m_CompressedRotationCurves` sections.
