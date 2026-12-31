# SPDX-License-Identifier: GPL-3.0-or-later
"""Stable .blend wire keys. Slot properties may also live on flat Actions."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class BlendPropertySpec:
    key: str
    owner: str
    schema_version: int
    category: str
    o1_safe: bool
    description: str
    replaced_by: str | None = None


SOURCE_PATH_KEY = "dotanim_source_path"
SYNC_STAMP_KEY = "dotanim_sync_stamp"
SKIPPED_SECTIONS_KEY = "dotanim_skipped_sections"
IS_BACKUP = "dotanim_is_backup"
IS_PREVIEW = "dotanim_is_preview"
BACKUP_SOURCE = "dotanim_backup_source"
LINKED_ACTION_NAME_KEY = "dotanim_linked_action_name"
LEGACY_OWNER = "dotanim_legacy_metadata_slot"
SLOT_BINDINGS = "dotanim_slot_bindings"
SLOT_METADATA = "dotanim_slot_clip_metadata"
LEGACY_OBJECT_ACTIONS = "dotanim_child_actions"
HIERARCHY_SLOTS = "dotanim_hierarchy_slots"
UNBOUND_HIPS_PARENT = "dotanim_unbound_hips_parent"
IMPORTED_TRANSFORM_BONES = "dotanim_imported_transform_bones"
NATIVE_ORIGIN = "dotanim_native_origin"
SIZE_KEY = "dotanim_source_fidelity_sizes"
HUD_STATUS_OWNER = "_dotanim_hud_status_owner"
HUD_ACTIVE_PACKAGES = "_dotanim_hud_active_packages"
COMPANION_BACKUP = "dotanim_studio_is_backup"
COMPANION_PREVIEW = "dotanim_studio_is_preview"
SOURCE_FIDELITY_KEY = "dotanim_source_fidelity"
LOSSY_ORIGINALS = "dotanim_lossy_originals"
CONFLICTING_BONE_PATHS = "dotanim_conflicting_bone_paths"
RIG_PROPERTY = "dotanim_settings"
PROFILE_KEY = "dotanim_rig_profile_v1"
LEGACY_PROFILE_KEY = "dotanim_rig_profile"
LEGACY_RIG = "dotanim_rig"
UNITY_RIG = "unity_anim_rig"
CLIP_TYPE_KEY = "unity_anim_clip_type"
CLIP_SAMPLE_RATE_KEY = "unity_anim_clip_fps"
CLIP_FRAME_START_KEY = "unity_anim_clip_frame_start"
SETTINGS = "unity_anim_clip_settings"
METADATA = "unity_anim_clip_metadata"
BLENDSHAPE_PATHS = "unity_anim_clip_blendshape_paths"
UNITY_NAME_KEY = "dotanim_unity_name"
UNITY_NAME_COUNT_KEY = "dotanim_unity_name_count"
UNITY_BIND_SCALE_KEY = "unity_bind_scale"
UNITY_BIND_SCALE_COUNT_KEY = "unity_bind_scale_count"
UNITY_BIND_ROT_OFFSET_KEY = "unity_bind_rot_offset"
BIND_SCALE_SNAPSHOT = "unity_anim_bind_scale_snapshot"
BIND_ROT_OFFSET_SNAPSHOT = "unity_anim_bind_rot_offset_snapshot"
EXTRA_MAPPED = "unity_anim_clip_extra_mapped"
TRANSLATED_BONES = "unity_anim_clip_translated_human_bones"
EVENTS = "unity_anim_clip_events"
PASSTHROUGH_FLOATS = "unity_anim_clip_passthrough_floats"
PASSTHROUGH_TRANSFORMS = "unity_anim_clip_passthrough_transforms"
PASSTHROUGH_OPAQUE = "dotanim_passthrough_opaque"
BINDING_METADATA = "unity_anim_clip_bindings"
LEGACY_SOURCE_PATH_KEY = "unity_anim_source_path"
LEGACY_SKIPPED_SECTIONS_KEY = "unity_anim_skipped_sections"
ROOT_PREVIEW_SOURCE = "unity_anim_root_preview_source"
LEGACY_KEY_ACTIONS = "unity_anim_legacy_key_actions"
LEGACY_SLOT_NAME = "unity_anim_legacy_slot_name"
LEGACY_COMPANION_FLAG = "_dotanim_companion_only"
KEY_OWNER = "_dotanim_key_owner"
KEY_OWNERS = "_dotanim_key_owners"
LOADED_PROFILE = "_dotanim_loaded_profile"
FOOT_LENGTHS_KEY = "unity_anim_clip_foot_lengths"
LEG_STRETCH_KEY = "unity_anim_leg_stretch"
ARM_STRETCH_KEY = "unity_anim_arm_stretch"
AVATAR_DESCRIPTION_KEY = "unity_anim_clip_avatar_description"
ACTIVATION_PROP = "_dotanim_unity_active"
ACTIVATION_PATHS = "unity_anim_clip_activation_paths"
MOTION_T = "unity_anim_MotionT"
MOTION_Q = "unity_anim_MotionQ"
MOTION_PROPERTIES = {"MotionT": MOTION_T, "MotionQ": MOTION_Q}

BLEND_PROPERTY_SPECS: tuple[BlendPropertySpec, ...] = (
    BlendPropertySpec(UNITY_NAME_KEY, "Object/Bone", 1, "scalar_flag", True, "Original Unity/FBX node name before Blender renaming"),
    BlendPropertySpec(UNITY_NAME_COUNT_KEY, "Armature", 1, "scalar_flag", True, "Cached count of bones with stored Unity name overrides"),
    BlendPropertySpec(UNITY_BIND_SCALE_KEY, "Bone", 1, "metadata_json", True, "Original Unity bind local scale"),
    BlendPropertySpec(UNITY_BIND_SCALE_COUNT_KEY, "Armature", 1, "scalar_flag", True, "Cached count of bones with stored bind scales"),
    BlendPropertySpec(UNITY_BIND_ROT_OFFSET_KEY, "Bone", 1, "metadata_json", True, "Mirrored bone rest rotation offset"),
    BlendPropertySpec(BIND_SCALE_SNAPSHOT, "Action/Slot", 1, "metadata_json", True, "Bind scales applied during scale import"),
    BlendPropertySpec(BIND_ROT_OFFSET_SNAPSHOT, "Action/Slot", 1, "metadata_json", True, "Applied rest rotation offsets"),
    BlendPropertySpec(SOURCE_PATH_KEY, "Action/Slot", 0, "scalar_flag", True, "Linked Unity clip path"),
    BlendPropertySpec(SYNC_STAMP_KEY, "Action/Slot", 0, "metadata_json", True, "Last synchronized file stamp"),
    BlendPropertySpec(SKIPPED_SECTIONS_KEY, "Action/Slot", 0, "scalar_flag", True, "Sections omitted during import"),
    BlendPropertySpec(IS_BACKUP, "Action", 0, "scalar_flag", True, "Backup Action marker"),
    BlendPropertySpec(IS_PREVIEW, "Action", 0, "scalar_flag", True, "Preview Action marker"),
    BlendPropertySpec(BACKUP_SOURCE, "Action", 0, "scalar_flag", True, "Backup origin"),
    BlendPropertySpec(LINKED_ACTION_NAME_KEY, "Action/Slot", 0, "scalar_flag", True, "Action name at last link"),
    BlendPropertySpec(LEGACY_OWNER, "Action", 0, "scalar_flag", True, "Binding that owns unscoped metadata"),
    BlendPropertySpec(SLOT_BINDINGS, "Action", 0, "metadata_json", True, "Binding properties by slot handle"),
    BlendPropertySpec(SLOT_METADATA, "Action", 1, "metadata_json", True, "Clip metadata by slot handle"),
    BlendPropertySpec(LEGACY_OBJECT_ACTIONS, "Action", 0, "metadata_json", True, "Child Actions for flat hierarchies"),
    BlendPropertySpec(HIERARCHY_SLOTS, "Action", 0, "metadata_json", True, "Original hierarchy paths by slot"),
    BlendPropertySpec(UNBOUND_HIPS_PARENT, "Action/Slot", 0, "scalar_flag", True, "Unanimated parent of connected hips"),
    BlendPropertySpec(IMPORTED_TRANSFORM_BONES, "Action/Slot", 1, "metadata_json", False, "Transform owners at Humanoid import"),
    BlendPropertySpec(NATIVE_ORIGIN, "Action/Slot", 1, "metadata_json", True, "Native Blender Action linked without import"),
    BlendPropertySpec(SIZE_KEY, "Action", 0, "metadata_json", True, "Encoded snapshot lengths by slot"),
    BlendPropertySpec(HUD_STATUS_OWNER, "WindowManager", 0, "scalar_flag", True, "Package owning the HUD status hint"),
    BlendPropertySpec(HUD_ACTIVE_PACKAGES, "WindowManager", 0, "scalar_flag", True, "Active HUD packages in display order"),
    BlendPropertySpec(COMPANION_BACKUP, "Action", 0, "scalar_flag", True, "Companion backup marker"),
    BlendPropertySpec(COMPANION_PREVIEW, "Action", 0, "scalar_flag", True, "Companion preview marker"),
    BlendPropertySpec(SOURCE_FIDELITY_KEY, "Action/Slot", 1, "payload_blob", False, "Exact source tracks and fingerprints"),
    BlendPropertySpec(LOSSY_ORIGINALS, "Action", 0, "payload_blob", False, "Protected original files and skipped sections"),
    BlendPropertySpec(CONFLICTING_BONE_PATHS, "Action/Slot", 0, "payload_blob", False, "Ambiguous source paths"),
    BlendPropertySpec(RIG_PROPERTY, "Object", 0, "pointer_group", True, "Object settings"),
    BlendPropertySpec(PROFILE_KEY, "Object", 1, "metadata_json", False, "Portable mapping and calibration"),
    BlendPropertySpec(LEGACY_PROFILE_KEY, "Object", 0, "legacy_compat", False, "Previous portable profile", PROFILE_KEY),
    BlendPropertySpec(LEGACY_RIG, "Object", 0, "legacy_compat", False, "Previous rig settings", PROFILE_KEY),
    BlendPropertySpec(UNITY_RIG, "Object", 0, "legacy_compat", False, "Original rig settings", PROFILE_KEY),
    BlendPropertySpec(CLIP_TYPE_KEY, "Action/Slot", 0, "legacy_compat", True, "Clip type"),
    BlendPropertySpec(CLIP_SAMPLE_RATE_KEY, "Action/Slot", 0, "legacy_compat", True, "Clip sample rate"),
    BlendPropertySpec(CLIP_FRAME_START_KEY, "Action/Slot", 0, "legacy_compat", True, "Imported frame origin"),
    BlendPropertySpec(SETTINGS, "Action/Slot", 0, "legacy_compat", True, "Unity clip settings"),
    BlendPropertySpec(METADATA, "Action/Slot", 1, "legacy_compat", True, "Clip fields and format version"),
    BlendPropertySpec(BLENDSHAPE_PATHS, "Action/Slot", 0, "legacy_compat", False, "Shape key paths"),
    BlendPropertySpec(EXTRA_MAPPED, "Action/Slot", 0, "legacy_compat", False, "Mapped bones with extra transforms"),
    BlendPropertySpec(TRANSLATED_BONES, "Action/Slot", 0, "legacy_compat", False, "Bones with translation channels"),
    BlendPropertySpec(EVENTS, "Action/Slot", 0, "legacy_compat", False, "Animation events"),
    BlendPropertySpec(PASSTHROUGH_FLOATS, "Action/Slot", 0, "legacy_compat", False, "Preserved float curves"),
    BlendPropertySpec(PASSTHROUGH_TRANSFORMS, "Action/Slot", 0, "legacy_compat", False, "Preserved transform curves"),
    BlendPropertySpec(PASSTHROUGH_OPAQUE, "Action/Slot", 1, "payload_blob", False, "Preserved Unity curve sections"),
    BlendPropertySpec(BINDING_METADATA, "Action/Slot", 0, "legacy_compat", False, "Original curve bindings"),
    BlendPropertySpec(LEGACY_SOURCE_PATH_KEY, "Action/Slot", 0, "legacy_compat", True, "Original linked clip path"),
    BlendPropertySpec(LEGACY_SKIPPED_SECTIONS_KEY, "Action/Slot", 0, "legacy_compat", True, "Original skipped sections"),
    BlendPropertySpec(ROOT_PREVIEW_SOURCE, "Action", 0, "legacy_compat", True, "Root preview origin"),
    BlendPropertySpec(LEGACY_KEY_ACTIONS, "Action", 0, "legacy_compat", True, "Shape key companion Actions"),
    BlendPropertySpec(LEGACY_SLOT_NAME, "Action", 0, "legacy_compat", True, "Flat Action slot name"),
    BlendPropertySpec(LEGACY_COMPANION_FLAG, "Action", 0, "legacy_compat", True, "Flat companion marker"),
    BlendPropertySpec(KEY_OWNER, "Action", 0, "metadata_json", True, "Shape key owner"),
    BlendPropertySpec(KEY_OWNERS, "Action", 0, "metadata_json", True, "Shape key owners by slot"),
    BlendPropertySpec(LOADED_PROFILE, "Object", 0, "metadata_json", False, "Last hydrated settings profile"),
    BlendPropertySpec(FOOT_LENGTHS_KEY, "Object", 0, "legacy_compat", False, "Avatar foot lengths"),
    BlendPropertySpec(LEG_STRETCH_KEY, "Object", 0, "legacy_compat", True, "Avatar leg stretch"),
    BlendPropertySpec(ARM_STRETCH_KEY, "Object", 0, "legacy_compat", True, "Avatar arm stretch"),
    BlendPropertySpec(AVATAR_DESCRIPTION_KEY, "Object", 0, "legacy_compat", False, "Imported avatar description"),
    BlendPropertySpec(ACTIVATION_PROP, "Object", 1, "scalar_flag", True, "Bridged Unity GameObject.m_IsActive state (timeline only)"),
    BlendPropertySpec(ACTIVATION_PATHS, "Action/Slot", 1, "metadata_json", False, "Imported GameObject.m_IsActive bridge bindings"),
    BlendPropertySpec(MOTION_T, "Object", 0, "legacy_compat", True, "Motion translation channels"),
    BlendPropertySpec(MOTION_Q, "Object", 0, "legacy_compat", True, "Motion rotation channels"),
)
BLEND_SCHEMA_BY_KEY: dict[str, BlendPropertySpec] = {spec.key: spec for spec in BLEND_PROPERTY_SPECS}


def schema_spec(key: str) -> BlendPropertySpec | None:
    return BLEND_SCHEMA_BY_KEY.get(key)


def o1_safe_keys() -> frozenset[str]:
    return frozenset(spec.key for spec in BLEND_PROPERTY_SPECS if spec.o1_safe)


def legacy_keys() -> frozenset[str]:
    return frozenset(spec.key for spec in BLEND_PROPERTY_SPECS if spec.category == "legacy_compat")


def normalize_schema_version(raw: object) -> int:
    return raw if type(raw) is int and raw >= 0 else 0
