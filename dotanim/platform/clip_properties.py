# SPDX-License-Identifier: GPL-3.0-or-later
"""Access clip IDProperties through their stable binding handles."""

import json
from collections.abc import Mapping
from hashlib import sha256

from idprop.types import IDPropertyArray, IDPropertyGroup

from .action_io import object_slot_count, slot_binding_key

CLIP_TYPE_KEY = "unity_anim_clip_type"
CLIP_SAMPLE_RATE_KEY = "unity_anim_clip_fps"
CLIP_FRAME_START_KEY = "unity_anim_clip_frame_start"
CONFLICTING_BONE_PATHS = "dotanim_conflicting_bone_paths"
SKIPPED_SECTIONS_KEY = "dotanim_skipped_sections"
LEGACY_SOURCE_PATH_KEY = "unity_anim_source_path"
LEGACY_SKIPPED_SECTIONS_KEY = "unity_anim_skipped_sections"
SETTINGS = "unity_anim_clip_settings"
METADATA = "unity_anim_clip_metadata"
BLENDSHAPE_PATHS = "unity_anim_clip_blendshape_paths"
EXTRA_MAPPED = "unity_anim_clip_extra_mapped"
TRANSLATED_BONES = "unity_anim_clip_translated_human_bones"
EVENTS = "unity_anim_clip_events"
PASSTHROUGH_FLOATS = "unity_anim_clip_passthrough_floats"
PASSTHROUGH_TRANSFORMS = "unity_anim_clip_passthrough_transforms"

SLOT_BINDINGS = "dotanim_slot_bindings"
SLOT_METADATA = "dotanim_slot_clip_metadata"
ACTION_WIDE_BINDING = "action"


_LEGACY_OWNER = "dotanim_legacy_metadata_slot"
BINDING_METADATA = "unity_anim_clip_bindings"
_CLIP_PROPERTIES = (
    CLIP_TYPE_KEY,
    CLIP_SAMPLE_RATE_KEY,
    CLIP_FRAME_START_KEY,
    SETTINGS,
    EVENTS,
    PASSTHROUGH_FLOATS,
    PASSTHROUGH_TRANSFORMS,
    CONFLICTING_BONE_PATHS,
    BINDING_METADATA,
    EXTRA_MAPPED,
    TRANSLATED_BONES,
    BLENDSHAPE_PATHS,
)


def as_mapping(value):
    return value if isinstance(value, (Mapping, IDPropertyGroup)) else {}


def ensure_group(owner, key):
    if not isinstance(owner.get(key), IDPropertyGroup):
        owner[key] = {}
    return owner[key]


def object_slot_handle(action, slot):
    if slot is None and hasattr(action, "slots") and object_slot_count(action) <= 1:
        slot = next((s for s in action.slots if s.target_id_type == "OBJECT"), None)
    if slot is not None and (
        slot.target_id_type == "OBJECT" or (slot.target_id_type == "KEY" and object_slot_count(action) == 0)
    ):
        return slot_binding_key(action, slot)
    return ""


def key_slot_count(action):
    return sum(slot.target_id_type == "KEY" for slot in getattr(action, "slots", ()))


def legacy_clip_properties_allowed(action, handle):
    count = object_slot_count(action)
    if count > 1 or action.get(_LEGACY_OWNER, handle) != handle:
        return False
    if count == 0 and key_slot_count(action) > 1:
        return not handle and not any(as_mapping(action.get(SLOT_BINDINGS)))
    return True


def metadata_write_handle(action, handle):
    """Store a combined facial export alongside existing per-slot metadata."""
    if (
        not handle
        and object_slot_count(action) == 0
        and (
            ACTION_WIDE_BINDING in as_mapping(action.get(SLOT_BINDINGS))
            or not legacy_clip_properties_allowed(action, handle)
        )
    ):
        return ACTION_WIDE_BINDING
    return handle


def get_binding_property(action, slot, key, *, allow_legacy=True, cached_only=False):
    handle = slot_binding_key(action, slot) if cached_only else object_slot_handle(action, slot)
    bindings = as_mapping(action.get(SLOT_BINDINGS))
    scoped = as_mapping(bindings.get(handle or ACTION_WIDE_BINDING))
    if key in scoped and (handle or not object_slot_count(action)):
        return scoped[key]
    if key == SKIPPED_SECTIONS_KEY and handle and object_slot_count(action) and action.get(_LEGACY_OWNER) == handle:
        return action.get(key)
    if allow_legacy and (not bindings or handle in bindings) and legacy_clip_properties_allowed(action, handle):
        return action.get(key)
    return None


def get_clip_property(action, slot, key, default=None):
    """Read a clip-owned IDProperty for the selected OBJECT binding."""
    handle = object_slot_handle(action, slot)
    scoped = as_mapping(as_mapping(action.get(SLOT_BINDINGS)).get(handle or ACTION_WIDE_BINDING))
    if key in scoped and (handle or not object_slot_count(action)):
        return scoped[key]
    if legacy_clip_properties_allowed(action, handle):
        return action.get(key, default)
    return default


def set_clip_property(action, slot, key, value, *, mirror=False):
    """Save the scoped value with a compatibility mirror for a single binding."""
    handle = object_slot_handle(action, slot)
    if not handle and object_slot_count(action) > 1:
        raise ValueError("Select an Action slot")
    if scoped_handle := metadata_write_handle(action, handle):
        bindings = ensure_group(action, SLOT_BINDINGS)
        owner = action.get(_LEGACY_OWNER)
        if (
            object_slot_count(action) > 1
            and isinstance(owner, str)
            and owner in bindings
            and (skipped := action.get(SKIPPED_SECTIONS_KEY)) is not None
        ):
            ensure_group(bindings, owner)[SKIPPED_SECTIONS_KEY] = skipped
            del action[SKIPPED_SECTIONS_KEY]
        scoped = ensure_group(bindings, scoped_handle)
        if value is None:
            scoped.pop(key, None)
        else:
            scoped[key] = value
    if handle and legacy_clip_properties_allowed(action, handle):
        action[_LEGACY_OWNER] = handle
    if legacy_clip_properties_allowed(action, handle) and (mirror or not handle or value is None):
        if value is None:
            action.pop(key, None)
        else:
            action[key] = value


def clip_metadata_record(action, slot):
    handle = object_slot_handle(action, slot)
    scoped = as_mapping(as_mapping(action.get(SLOT_METADATA)).get(handle or ACTION_WIDE_BINDING))
    if not handle and scoped:
        return scoped if object_slot_count(action) == 0 else {}
    return as_mapping(action.get(METADATA, scoped)) if legacy_clip_properties_allowed(action, handle) else scoped


def _plain_property(value):
    if isinstance(value, IDPropertyGroup):
        return value.to_dict()
    if isinstance(value, IDPropertyArray):
        return value.to_list()
    return value


def clip_metadata_digest(action, slot=None) -> bytes:
    """Fingerprint the metadata that can change the published clip."""
    try:
        values = [_plain_property(get_clip_property(action, slot, key)) for key in _CLIP_PROPERTIES]
        values.append(_plain_property(clip_metadata_record(action, slot)))
        payload = json.dumps(values, sort_keys=True, separators=(",", ":"), default=repr)
    except (ValueError, RecursionError):
        payload = "<malformed clip properties>"
    return sha256(payload.encode("utf-8", errors="surrogatepass")).digest()
