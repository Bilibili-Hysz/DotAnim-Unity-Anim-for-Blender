# SPDX-License-Identifier: GPL-3.0-or-later
"""Access clip IDProperties through their stable binding handles."""

import json
from collections.abc import Mapping
from hashlib import sha256

from idprop.types import IDPropertyArray, IDPropertyGroup

from . import blend_schema as schema
from .action_io import object_slot_count, slot_binding_key

CLIP_TYPE_KEY = schema.CLIP_TYPE_KEY
CLIP_SAMPLE_RATE_KEY = schema.CLIP_SAMPLE_RATE_KEY
CLIP_FRAME_START_KEY = schema.CLIP_FRAME_START_KEY
CONFLICTING_BONE_PATHS = schema.CONFLICTING_BONE_PATHS
IMPORTED_TRANSFORM_BONES = schema.IMPORTED_TRANSFORM_BONES
NATIVE_ORIGIN = schema.NATIVE_ORIGIN
SKIPPED_SECTIONS_KEY = schema.SKIPPED_SECTIONS_KEY
LEGACY_SOURCE_PATH_KEY = schema.LEGACY_SOURCE_PATH_KEY
LEGACY_SKIPPED_SECTIONS_KEY = schema.LEGACY_SKIPPED_SECTIONS_KEY
SETTINGS = schema.SETTINGS
METADATA = schema.METADATA
BLENDSHAPE_PATHS = schema.BLENDSHAPE_PATHS
BIND_SCALE_SNAPSHOT = schema.BIND_SCALE_SNAPSHOT
BIND_ROT_OFFSET_SNAPSHOT = schema.BIND_ROT_OFFSET_SNAPSHOT
EXTRA_MAPPED = schema.EXTRA_MAPPED
TRANSLATED_BONES = schema.TRANSLATED_BONES
EVENTS = schema.EVENTS
PASSTHROUGH_FLOATS = schema.PASSTHROUGH_FLOATS
PASSTHROUGH_TRANSFORMS = schema.PASSTHROUGH_TRANSFORMS
PASSTHROUGH_OPAQUE = schema.PASSTHROUGH_OPAQUE
ACTIVATION_PATHS = schema.ACTIVATION_PATHS

SLOT_BINDINGS = schema.SLOT_BINDINGS
SLOT_METADATA = schema.SLOT_METADATA
ACTION_WIDE_BINDING = "action"


_LEGACY_OWNER = schema.LEGACY_OWNER
BINDING_METADATA = schema.BINDING_METADATA
_CLIP_PROPERTIES = (
    CLIP_TYPE_KEY,
    CLIP_SAMPLE_RATE_KEY,
    CLIP_FRAME_START_KEY,
    SETTINGS,
    EVENTS,
    PASSTHROUGH_FLOATS,
    PASSTHROUGH_TRANSFORMS,
    PASSTHROUGH_OPAQUE,
    CONFLICTING_BONE_PATHS,
    IMPORTED_TRANSFORM_BONES,
    NATIVE_ORIGIN,
    BINDING_METADATA,
    EXTRA_MAPPED,
    TRANSLATED_BONES,
    BLENDSHAPE_PATHS,
    BIND_SCALE_SNAPSHOT,
    BIND_ROT_OFFSET_SNAPSHOT,
    ACTIVATION_PATHS,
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


def _snapshot_size(action, slot):
    """Zero means absent, -1 means a legacy capture without a recorded size."""
    if schema.SOURCE_FIDELITY_KEY not in action:
        return 0
    sizes = as_mapping(action.get(schema.SIZE_KEY))
    handle = slot_binding_key(action, slot)
    size = sizes.get(handle, sizes.get(ACTION_WIDE_BINDING, 0 if sizes else -1))
    return size if isinstance(size, int) else -1


def clip_metadata_digest(action, slot=None) -> bytes:
    """Fingerprint the metadata that can change the published clip."""
    try:
        values = [_plain_property(get_clip_property(action, slot, key)) for key in _CLIP_PROPERTIES]
        values.append(_plain_property(clip_metadata_record(action, slot)))
        payload = json.dumps(values, sort_keys=True, separators=(",", ":"), default=repr)
    except (ValueError, RecursionError):
        payload = "<malformed clip properties>"
    digest = sha256(payload.encode("utf-8", errors="surrogatepass"))
    digest.update(str(_snapshot_size(action, slot)).encode("ascii"))
    return digest.digest()
