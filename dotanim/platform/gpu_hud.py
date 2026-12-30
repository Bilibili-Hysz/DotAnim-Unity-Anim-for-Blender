# SPDX-License-Identifier: GPL-3.0-or-later
"""Draw the Humanoid map from an immutable, UI-provided snapshot."""

from collections import OrderedDict
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from math import cos, pi, sin, tau

import blf
import bpy
import gpu
from gpu_extras.batch import batch_for_shader

from ..core.humanoid import (
    HUD_ASPECT_RATIO,
    HUD_FOOTER_TOP,
    HUD_HEADER_BOTTOM,
    hud_header_controls,
    silhouette_contours,
    silhouette_edges,
    silhouette_nodes,
)
from .blend_schema import HUD_ACTIVE_PACKAGES, HUD_STATUS_OWNER
from .i18n_catalog import CONTEXT


@dataclass(frozen=True, slots=True)
class HudRenderSnapshot:
    rig_uid: int
    rig_name: str
    rig_mode: str
    tab: str
    corner: str
    scale: float
    opacity: float
    show_labels: bool
    mapping: tuple[tuple[str, str], ...]
    states: tuple[tuple[str, str], ...]
    selected_bones: tuple[str, ...]
    active_bone: str
    active_human_bone: str
    required_mapped: int
    required_total: int
    total_mapped: int
    total_bones: int


_Rect = tuple[float, float, float, float]
_Provider = Callable[[bpy.types.Context], HudRenderSnapshot | None]
_CIRCLE = tuple((cos(tau * i / 32), sin(tau * i / 32)) for i in range(32))
_CORNER_ARC = tuple((cos(pi * i / 64), sin(pi * i / 64)) for i in range(33))
_STATUS_COLORS = {
    "MAPPED": (0.24, 0.86, 0.60),
    "REQUIRED": (1.0, 0.35, 0.39),
    "INVALID": (1.0, 0.68, 0.28),
    "MISSING": (0.57, 0.65, 0.76),
}
_SIDE_COLORS = {"Left": (0.27, 0.66, 0.91), "Right": (0.79, 0.45, 0.72), "Center": (0.40, 0.48, 0.61)}
_EDGE_WIDTHS = {"TRUNK": 2.8, "LIMB": 1.9, "FINGER": 1.15, "FACE": 1.15}


class HumanoidHUDCache:
    """Retain GPU batches and measured text for the eight most recent views."""

    def __init__(self) -> None:
        self._entries = OrderedDict()

    def get(self, signature, build):
        if signature not in self._entries:
            self._entries[signature] = build()
            if len(self._entries) > 8:
                self._entries.popitem(last=False)
        self._entries.move_to_end(signature)
        return self._entries[signature]

    def clear(self) -> None:
        self._entries.clear()


_cache = HumanoidHUDCache()
_draw_handle = None
_rig_uid: int | None = None
_owner: tuple[int, int, int] | None = None
_hint_workspace = None
_hint = ""
_tab: str | None = None
_snapshot_provider: _Provider | None = None


def redraw_viewports() -> None:
    """Schedule a repaint of the 3D views and their sidebar controls."""
    manager = bpy.context.window_manager
    for window in manager.windows if manager else ():
        for area in window.screen.areas if window.screen else ():
            if area.type == "VIEW_3D":
                area.tag_redraw()


def _owner_key(window, area):
    if window is None or window.workspace is None or area is None or area.type != "VIEW_3D":
        return None
    return window.as_pointer(), window.workspace.as_pointer(), area.as_pointer()


def overlay_area(context):
    """Read the overlay's owning viewport and leave stale owners for lifecycle cleanup."""
    if _owner is None:
        return None
    manager = context.window_manager
    window = next((item for item in manager.windows if item.as_pointer() == _owner[0]), None) if manager else None
    screen = window.screen if window is not None else None
    return next((item for item in screen.areas if _owner_key(window, item) == _owner), None) if screen else None


def is_overlay_active(rig_uid: int | None = None, *, context=None) -> bool:
    """Check overlay activity read-only so cleanup stays in the modal lifecycle, load_post, and unregister."""
    if _draw_handle is None:
        return False
    context_to_check = bpy.context if context is None else context
    if overlay_area(context_to_check) is None:
        return False
    return (rig_uid is None or rig_uid == _rig_uid) and (
        context is None or _owner_key(context.window, context.area) == _owner
    )


def overlay_handle():
    return _draw_handle


def overlay_tab() -> str | None:
    return _tab


def set_overlay_tab(tab: str) -> None:
    global _tab
    _tab = tab
    redraw_viewports()


def _current_snapshot(context: bpy.types.Context) -> HudRenderSnapshot | None:
    snapshot = _snapshot_provider(context) if _snapshot_provider is not None else None
    return snapshot if snapshot is not None and snapshot.rig_uid == _rig_uid else None


def set_status_hint(workspace, hint):
    global _hint_workspace, _hint
    # The workspace or manager may already be gone during file replacement.
    with suppress(ReferenceError, RuntimeError):
        manager = bpy.context.window_manager
        if manager is not None:
            owner = manager.get(HUD_STATUS_OWNER)
            if _hint_workspace == workspace and _hint == hint and (owner or not hint):
                return
            if owner == __package__:
                del manager[HUD_STATUS_OWNER]
                if _hint_workspace is not None:
                    with suppress(ReferenceError):
                        _hint_workspace.status_text_set(None)
            if hint and workspace is not None:
                workspace.status_text_set(hint)
                manager[HUD_STATUS_OWNER] = __package__
    _hint_workspace, _hint = (workspace, hint) if hint else (None, "")


def _register_hud(active):
    """Keep the two package slots in activation order, compacting on close."""
    with suppress(ReferenceError, RuntimeError):
        manager = bpy.context.window_manager
        if manager is None:
            return
        first, _, second = manager.get(HUD_ACTIVE_PACKAGES, "").partition("|")
        if active and __package__ not in (first, second):
            manager[HUD_ACTIVE_PACKAGES] = f"{first}|{__package__}" if first else __package__
        elif not active and __package__ in (first, second):
            remaining = second if first == __package__ else first
            if remaining:
                manager[HUD_ACTIVE_PACKAGES] = remaining
            else:
                del manager[HUD_ACTIVE_PACKAGES]


def interactive_region(context):
    area, region = context.area, context.region
    if (
        bpy.app.background
        or not context.window_manager
        or _owner_key(context.window, area) is None
        or region is None
        or context.window.screen is None
        or area not in context.window.screen.areas[:]
    ):
        return None
    return next((item for item in area.regions if item.type == "WINDOW"), None)


def _start_modal(context, operator):
    # Isolate modal registration so headless tests can stub it.
    return context.window_manager.modal_handler_add(operator)


def enable_overlay(context, modal_owner, rig_uid: int, snapshot_provider: _Provider, *, tab: str):
    """Start the modal owner and install the draw handler in the same operation."""
    global _draw_handle, _rig_uid, _snapshot_provider, _owner, _tab
    region = interactive_region(context)
    if region is None:
        return None
    disable_overlay()
    with context.temp_override(region=region):
        if not _start_modal(context, modal_owner):
            return None
        handle = bpy.types.SpaceView3D.draw_handler_add(_draw_callback, (), "WINDOW", "POST_PIXEL")
    _draw_handle = handle
    _owner = _owner_key(context.window, context.area)
    _rig_uid, _snapshot_provider, _tab = rig_uid, snapshot_provider, tab
    _register_hud(True)
    redraw_viewports()
    return handle


def disable_overlay() -> None:
    """Release draw resources and the owner workspace's status hint."""
    global _draw_handle, _rig_uid, _snapshot_provider, _owner, _tab
    handle, _draw_handle = _draw_handle, None
    _rig_uid = _snapshot_provider = _owner = _tab = None
    try:
        if handle is not None:
            bpy.types.SpaceView3D.draw_handler_remove(handle, "WINDOW")
    finally:
        _cache.clear()
        set_status_hint(None, "")
        _register_hud(False)
        if handle is not None:
            with suppress(ReferenceError):
                redraw_viewports()


def viewport_inner_rect(region, area, *, overlap: bool) -> _Rect:
    """Return the unobscured WINDOW region bounds in region-local pixels."""
    left = bottom = 0
    right, top = region.width, region.height
    for item in area.regions if overlap and area is not None else ():
        x0, y0 = max(0, item.x - region.x), max(0, item.y - region.y)
        x1 = min(region.width, item.x - region.x + item.width)
        y1 = min(region.height, item.y - region.y + item.height)
        if x1 - x0 <= 1 or y1 - y0 <= 1:
            continue
        if item.type in {"UI", "TOOLS"}:
            if x0 + x1 < region.width:
                left = max(left, x1)
            else:
                right = min(right, x0)
        elif item.type in {"HEADER", "TOOL_HEADER"}:
            if y0 + y1 < region.height:
                bottom = max(bottom, y1)
            else:
                top = min(top, y0)
    return left, bottom, max(0, right - left), max(0, top - bottom)


def _hud_column(x, width, height, corner):
    """Use the same horizontal bounds for drawing and hit testing."""
    with suppress(ReferenceError):
        manager = bpy.context.window_manager
        if manager is not None:
            first, _, second = manager.get(HUD_ACTIVE_PACKAGES, "").partition("|")
            if second and __package__ in (first, second):
                # Leave both outer corners available to the first card if its dock changes.
                column = min(width / 3, height * HUD_ASPECT_RATIO + 24)
                if __package__ == second:
                    return x + column, width - 2 * column
                return (x + width - column if corner.endswith("RIGHT") else x), column
    return x, width


def hud_rect(region: bpy.types.Region, scale: float, corner: str, *, area=None, overlap=False) -> _Rect:
    """Fit a 4:5 card into the unobscured viewport at the chosen corner."""
    x, y, available_width, available_height = viewport_inner_rect(region, area, overlap=overlap)
    x, available_width = _hud_column(x, available_width, available_height, corner)
    margin = min(12.0, max(0.0, (min(available_width, available_height) - 1) / 2))
    height = min(300 * scale, available_height - 2 * margin, (available_width - 2 * margin) / HUD_ASPECT_RATIO)
    width = height * HUD_ASPECT_RATIO
    left = available_width - margin - width if corner.endswith("RIGHT") else margin
    bottom = available_height - margin - height if corner.startswith("TOP") else margin
    return x + left, y + bottom, width, height


def _rounded_rect(x0, y0, x1, y1, radius):
    """Return a counterclockwise outline with four 32-segment corner arcs."""
    corners = (
        (x1 - radius, y0 + radius, 1, -1, True),
        (x1 - radius, y1 - radius, 1, 1, False),
        (x0 + radius, y1 - radius, -1, 1, True),
        (x0 + radius, y0 + radius, -1, -1, False),
    )
    return [
        (x + sx * radius * u, y + sy * radius * v, 0.0)
        for x, y, sx, sy, reverse in corners
        for u, v in (_CORNER_ARC[::-1] if reverse else _CORNER_ARC)
    ]


def _fit_text(label: str, width: float) -> tuple[str, float, float]:
    measured, height = blf.dimensions(0, label)
    if measured <= width:
        return label, measured, height
    low, high = 0, len(label)
    while low < high:
        middle = (low + high + 1) // 2
        if blf.dimensions(0, label[:middle] + "…")[0] <= width:
            low = middle
        else:
            high = middle - 1
    label = label[:low].rstrip() + "…"
    return label, *blf.dimensions(0, label)


def _fan_triangles(points):
    return [vertex for i in range(1, len(points) - 1) for vertex in (points[0], points[i], points[i + 1])]


def _loop_segments(points):
    return [vertex for i, end in enumerate(points) for vertex in (points[i - 1], end)]


def _build_header(snapshot, ink, pill, add, outline, label):
    for control in hud_header_controls():
        active = snapshot.tab == control.control_id
        close = control.control_id == "CLOSE"
        shape = pill(control.x0, control.y0, control.x1, control.y1)
        add("TRI_FAN", shape, (0.18, 0.43, 0.76, 0.73 * ink) if active else (0.39, 0.51, 0.69, 0.15 * ink))
        outline(shape, (0.43, 0.72, 1.0, 0.94 * ink) if active else (0.60, 0.73, 0.89, 0.36 * ink))
        label(
            bpy.app.translations.pgettext_iface(control.label, CONTEXT),
            (control.x0 + control.x1) / 2,
            (control.y0 + control.y1) / 2,
            (control.x1 - control.x0) * 0.86,
            15 if close else 12,
            (0.96, 0.98, 1.0, ink) if active or close else (0.76, 0.83, 0.93, ink),
            align=0.5,
        )


def _build_silhouette(snapshot, pixel, width, unit, ink, opacity, add):
    backdrop = [
        pixel(*point) for polygon in silhouette_contours(snapshot.tab) for point in _fan_triangles(polygon[:-1])
    ]
    add("TRIS", backdrop, (0.34, 0.53, 0.74, 0.16 * opacity))

    links = {}
    for edge in silhouette_edges(snapshot.tab):
        links.setdefault(_EDGE_WIDTHS[edge.weight], []).extend(
            (pixel(edge.start.x, edge.start.y), pixel(edge.end.x, edge.end.y))
        )
    for stroke, vertices in links.items():
        add("LINES", vertices, (0.64, 0.75, 0.90, 0.74 * ink), stroke=stroke)

    mapping = dict(snapshot.mapping)
    states = dict(snapshot.states)
    selected = set(snapshot.selected_bones)
    fills, rings, halos = {}, {}, []
    for node in silhouette_nodes(snapshot.tab):
        name = node.human_bone
        rig_bone = mapping.get(name)
        highlighted = (
            name == snapshot.active_human_bone
            or name in selected
            or rig_bone in selected
            or bool(rig_bone and rig_bone == snapshot.active_bone)
        )
        if name.startswith("Left"):
            side = "Left"
        elif name.startswith("Right"):
            side = "Right"
        else:
            side = "Center"
        state = states.get(name, "MAPPED" if rig_bone else "MISSING")
        if state == "MISSING" and node.required:
            state = "REQUIRED"
        x, y, _ = pixel(node.x, node.y)
        radius = width * node.radius
        joint = [(x + radius * u, y + radius * v, 0.0) for u, v in _CIRCLE]
        color = (1.0, 0.75, 0.25) if highlighted else _SIDE_COLORS[side]
        fills.setdefault(color, []).extend(_fan_triangles(joint))
        rings.setdefault(state, []).extend(_loop_segments(joint))
        if highlighted:
            halo_radius = radius + 3 * unit
            halos.extend(_loop_segments([(x + halo_radius * u, y + halo_radius * v, 0.0) for u, v in _CIRCLE]))
    for color, vertices in fills.items():
        add("TRIS", vertices, (*color, ink))
    for state, vertices in rings.items():
        add("LINES", vertices, (*_STATUS_COLORS[state], ink), stroke=1.55)
    add("LINES", halos, (0.29, 0.68, 1.0, ink), stroke=1.55)


def _build_status(snapshot, ink, pill, add, label):
    mapping = dict(snapshot.mapping)
    if snapshot.show_labels:
        human = snapshot.active_human_bone
        unmapped = bpy.app.translations.pgettext_iface("Unmapped", CONTEXT)
        if human:
            binding = f"{bpy.app.translations.pgettext_iface(human, CONTEXT)} → {mapping.get(human) or unmapped}"
        elif snapshot.active_bone:
            binding = f"{snapshot.active_bone} · {unmapped}"
        else:
            binding = unmapped
        label(binding, 0.047, 0.099, 0.906, 12, (0.91, 0.95, 1.0, ink))

    readout = bpy.app.translations.pgettext_iface("{req}/{req_total} Req · {mapped}/{total}", CONTEXT).format(
        req=snapshot.required_mapped,
        req_total=snapshot.required_total,
        mapped=snapshot.total_mapped,
        total=snapshot.total_bones,
    )
    label(readout, 0.953, 0.044, 0.55, 10, (0.75, 0.83, 0.93, ink), align=1.0)
    add("TRI_FAN", pill(0.047, 0.037, 0.381, 0.051), (0.42, 0.54, 0.71, 0.42 * ink))
    if snapshot.total_mapped and snapshot.total_bones:
        progress = snapshot.total_mapped / snapshot.total_bones
        add("TRI_FAN", pill(0.047, 0.037, 0.047 + 0.334 * progress, 0.051), (0.33, 0.73, 1.0, ink))


def _build_hud(snapshot: HudRenderSnapshot, rect: _Rect):
    left, bottom, width, height = rect
    unit = height / 300
    opacity = snapshot.opacity
    ink = 0.72 + 0.28 * opacity
    solid = gpu.shader.from_builtin("UNIFORM_COLOR")
    line = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    batches, text = [], []

    def pixel(u, v):
        return left + u * width, bottom + v * height, 0.0

    def add(primitive, vertices, color, *, stroke=0.0):
        if vertices:
            shader = line if stroke else solid
            batch = batch_for_shader(shader, primitive, {"pos": vertices})
            batches.append((batch, color, max(0.65, stroke * unit) if stroke else 0.0))

    def outline(points, color, stroke=1.0):
        add("LINE_STRIP", [*points, points[0]], color, stroke=stroke)

    def pill(u0, v0, u1, v1):
        x0, y0, _ = pixel(u0, v0)
        x1, y1, _ = pixel(u1, v1)
        return _rounded_rect(x0, y0, x1, y1, min(x1 - x0, y1 - y0) / 2)

    def rule(y):
        add("LINES", [pixel(0.047, y), pixel(0.953, y)], (0.52, 0.65, 0.81, 0.26 * ink), stroke=1.0)

    def label(value, u, v, available_width, size, color, *, align=0.0):
        size = max(1, round(size * unit))
        blf.size(0, size)
        value, measured, glyph_height = _fit_text(value, available_width * width)
        x, y, _ = pixel(u, v)
        if measured <= available_width * width:
            text.append((value, round(x - align * measured), round(y - glyph_height / 2), size, color))

    card = _rounded_rect(left, bottom, left + width, bottom + height, 15 * unit)
    add("TRI_FAN", card, (0.046, 0.065, 0.102, opacity))
    _, header_y, _ = pixel(0, HUD_HEADER_BOTTOM)
    cap = [point for point in card if point[1] > header_y]
    add("TRI_FAN", [(left + width, header_y, 0.0), *cap, (left, header_y, 0.0)], (0.34, 0.45, 0.62, 0.19 * opacity))
    outline(card, (0.57, 0.70, 0.86, 0.58 * ink), 1.25)
    rule(HUD_HEADER_BOTTOM)
    rule(HUD_FOOTER_TOP)

    _build_header(snapshot, ink, pill, add, outline, label)
    _build_silhouette(snapshot, pixel, width, unit, ink, opacity, add)
    _build_status(snapshot, ink, pill, add, label)
    return solid, line, batches, text


def _draw_hud(geometry) -> None:
    solid, line, batches, text = geometry
    blend = gpu.state.blend_get()
    depth = gpu.state.depth_test_get()
    # Restore blend and depth state even on failure so Blender's next viewport pass inherits its own settings.
    try:
        gpu.state.blend_set("ALPHA")
        try:
            gpu.state.depth_test_set("NONE")
            line.bind()
            line.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
            for batch, color, stroke in batches:
                shader = line if stroke else solid
                shader.bind()
                if stroke:
                    shader.uniform_float("lineWidth", stroke)
                shader.uniform_float("color", color)
                batch.draw(shader)
            for value, x, y, size, color in text:
                blf.size(0, size)
                blf.position(0, x, y, 0)
                blf.color(0, *color)
                blf.draw(0, value)
        finally:
            gpu.state.depth_test_set(depth)
    finally:
        gpu.state.blend_set(blend)


def _draw_callback() -> None:
    """Render only in POST_PIXEL and leave Blender data, status-bar, and handler changes to the lifecycle."""
    context = bpy.context
    if not is_overlay_active(context=context) or context.region is None:
        return
    snapshot = _current_snapshot(context)
    if snapshot is None:
        return
    system = context.preferences.system
    rect = hud_rect(
        context.region,
        snapshot.scale * (system.ui_scale or 1.0),
        snapshot.corner,
        area=context.area,
        overlap=system.use_region_overlap,
    )
    if rect[2] <= 0 or rect[3] <= 0:
        return
    key = (snapshot, rect, system.dpi, bpy.app.translations.locale, context.preferences.view.use_translate_interface)
    _draw_hud(_cache.get(key, lambda: _build_hud(snapshot, rect)))
