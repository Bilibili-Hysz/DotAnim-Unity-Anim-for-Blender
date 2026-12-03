# SPDX-License-Identifier: GPL-3.0-or-later
"""Draw the Humanoid map from an immutable, UI-provided snapshot."""

from collections import OrderedDict
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from math import cos, pi, sin, tau

import blf
import bpy
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix

from ..core.humanoid import (
    HUD_ASPECT_RATIO, HUD_FOOTER_TOP, HUD_HEADER_BOTTOM, HUMAN_BONES, REQUIRED_HUMAN_BONES,
    hud_header_controls, silhouette_contours, silhouette_edges, silhouette_nodes,
)
from .i18n import current_locale, lookup_translation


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
    status_hint: str
    locale: str


_Rect = tuple[float, float, float, float]
_Provider = Callable[[bpy.types.Context], HudRenderSnapshot | None]
_CIRCLE = tuple((cos(tau * i / 32), sin(tau * i / 32)) for i in range(32))
_CORNER_ARC = tuple((cos(pi * i / 64), sin(pi * i / 64)) for i in range(33))
_STATUS_COLORS = {'MAPPED': (.24, .86, .60), 'REQUIRED': (1., .35, .39),
                  'INVALID': (1., .68, .28), 'MISSING': (.57, .65, .76)}
_SIDE_COLORS = {'Left': (.27, .66, .91), 'Right': (.79, .45, .72), 'Center': (.40, .48, .61)}
_EDGE_WIDTHS = {'TRUNK': 2.8, 'LIMB': 1.9, 'FINGER': 1.15, 'FACE': 1.15}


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
_snapshot_provider: _Provider | None = None
_hint_workspaces: dict[int, str] = {}


def redraw_viewports() -> None:
    """Schedule a repaint of the 3D views and their sidebar controls."""
    manager = bpy.context.window_manager
    for window in manager.windows if manager else ():
        for area in window.screen.areas if window.screen else ():
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def is_overlay_active(rig_uid: int | None = None) -> bool:
    return _draw_handle is not None and (rig_uid is None or rig_uid == _rig_uid)


def _current_snapshot(context: bpy.types.Context) -> HudRenderSnapshot | None:
    snapshot = _snapshot_provider(context) if _snapshot_provider is not None else None
    return snapshot if snapshot is not None and snapshot.rig_uid == _rig_uid else None


def _set_status_hint(workspace: bpy.types.WorkSpace | None, hint: str) -> None:
    if workspace is None:
        return
    uid = workspace.session_uid
    if _hint_workspaces.get(uid, '') == hint:
        return
    workspace.status_text_set(hint or None)
    if hint:
        _hint_workspaces[uid] = hint
    else:
        _hint_workspaces.pop(uid, None)


def update_status_hint(context: bpy.types.Context) -> None:
    """Refresh the active workspace's hint after a context change."""
    workspace = context.workspace
    if workspace is not None and (_snapshot_provider is not None or _hint_workspaces):
        snapshot = _current_snapshot(context)
        _set_status_hint(workspace, snapshot.status_hint if snapshot else '')


def enable_overlay(rig_uid: int, snapshot_provider: _Provider) -> None:
    """Show the map for the specified session rig and install one draw handler."""
    global _draw_handle, _rig_uid, _snapshot_provider
    if _rig_uid != rig_uid:
        disable_overlay()
    if _draw_handle is None:
        _draw_handle = bpy.types.SpaceView3D.draw_handler_add(_draw_callback, (), 'WINDOW', 'POST_PIXEL')
    _rig_uid, _snapshot_provider = rig_uid, snapshot_provider
    update_status_hint(bpy.context)
    redraw_viewports()


def disable_overlay() -> None:
    """Release draw resources and clear every workspace hint this HUD owns."""
    global _draw_handle, _rig_uid, _snapshot_provider
    handle, _draw_handle = _draw_handle, None
    _rig_uid = _snapshot_provider = None
    if handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(handle, 'WINDOW')
    _cache.clear()
    if _hint_workspaces:
        for workspace in bpy.data.workspaces:
            _set_status_hint(workspace, '')
        _hint_workspaces.clear()
    if handle is not None:
        redraw_viewports()


def hud_rect(region: bpy.types.Region, scale: float, corner: str) -> _Rect:
    """Fit a 4:5 card into the region and position it at the chosen corner."""
    margin = min(12., max(0., (min(region.width, region.height) - 1) / 2))
    height = max(1., min(300 * scale, region.height - 2 * margin, (region.width - 2 * margin) / HUD_ASPECT_RATIO))
    width = height * HUD_ASPECT_RATIO
    return (region.width - margin - width if corner.endswith('RIGHT') else margin,
            region.height - margin - height if corner.startswith('TOP') else margin, width, height)


def _rounded_rect(x0, y0, x1, y1, radius):
    """Return a counterclockwise outline with four 32-segment corner arcs."""
    corners = (
        (x1 - radius, y0 + radius, 1, -1, True), (x1 - radius, y1 - radius, 1, 1, False),
        (x0 + radius, y1 - radius, -1, 1, True), (x0 + radius, y0 + radius, -1, -1, False),
    )
    return [(x + sx * radius * u, y + sy * radius * v, 0.)
            for x, y, sx, sy, reverse in corners for u, v in (_CORNER_ARC[::-1] if reverse else _CORNER_ARC)]


def _fit_text(label: str, width: float) -> tuple[str, float, float]:
    measured, height = blf.dimensions(0, label)
    if measured <= width:
        return label, measured, height
    low, high = 0, len(label)
    while low < high:
        middle = (low + high + 1) // 2
        if blf.dimensions(0, label[:middle] + '…')[0] <= width:
            low = middle
        else:
            high = middle - 1
    label = label[:low].rstrip() + '…'
    return label, *blf.dimensions(0, label)


def _fan_triangles(points):
    return [vertex for i in range(1, len(points) - 1) for vertex in (points[0], points[i], points[i + 1])]


def _loop_segments(points):
    return [vertex for i, end in enumerate(points) for vertex in (points[i - 1], end)]


def _build_hud(snapshot: HudRenderSnapshot, rect: _Rect):
    left, bottom, width, height = rect
    unit = height / 300
    opacity = snapshot.opacity
    ink = .72 + .28 * opacity
    solid = gpu.shader.from_builtin('UNIFORM_COLOR')
    line = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
    batches, text = [], []

    def pixel(u, v):
        return left + u * width, bottom + v * height, 0.

    def add(primitive, vertices, color, *, stroke=0.):
        if vertices:
            shader = line if stroke else solid
            batch = batch_for_shader(shader, primitive, {'pos': vertices})
            batches.append((batch, color, max(.65, stroke * unit) if stroke else 0.))

    def outline(points, color, stroke=1.):
        add('LINE_STRIP', [*points, points[0]], color, stroke=stroke)

    def pill(u0, v0, u1, v1):
        x0, y0, _ = pixel(u0, v0)
        x1, y1, _ = pixel(u1, v1)
        return _rounded_rect(x0, y0, x1, y1, min(x1 - x0, y1 - y0) / 2)

    def rule(y):
        add('LINES', [pixel(.047, y), pixel(.953, y)], (.52, .65, .81, .26 * ink), stroke=1.)

    def label(value, u, v, available_width, size, color, *, align=0.):
        size = max(1, round(size * unit))
        blf.size(0, size)
        value, measured, glyph_height = _fit_text(value, available_width * width)
        x, y, _ = pixel(u, v)
        if measured <= available_width * width:
            text.append((value, round(x - align * measured), round(y - glyph_height / 2), size, color))

    def translated(message):
        return lookup_translation(snapshot.locale, message)

    card = _rounded_rect(left, bottom, left + width, bottom + height, 15 * unit)
    add('TRI_FAN', card, (.046, .065, .102, opacity))
    _, header_y, _ = pixel(0, HUD_HEADER_BOTTOM)
    cap = [point for point in card if point[1] > header_y]
    add('TRI_FAN', [(left + width, header_y, 0.), *cap, (left, header_y, 0.)], (.34, .45, .62, .19 * opacity))
    outline(card, (.57, .70, .86, .58 * ink), 1.25)
    rule(HUD_HEADER_BOTTOM)
    rule(HUD_FOOTER_TOP)

    for control in hud_header_controls():
        active = snapshot.tab == control.control_id
        close = control.control_id == 'CLOSE'
        shape = pill(control.x0, control.y0, control.x1, control.y1)
        add('TRI_FAN', shape, (.18, .43, .76, .73 * ink) if active else (.39, .51, .69, .15 * ink))
        outline(shape, (.43, .72, 1., .94 * ink) if active else (.60, .73, .89, .36 * ink))
        label(translated(control.label), (control.x0 + control.x1) / 2, (control.y0 + control.y1) / 2,
              (control.x1 - control.x0) * .86, 15 if close else 12,
              (.96, .98, 1., ink) if active or close else (.76, .83, .93, ink), align=.5)

    backdrop = [pixel(*point) for polygon in silhouette_contours(snapshot.tab)
                for point in _fan_triangles(polygon[:-1])]
    add('TRIS', backdrop, (.34, .53, .74, .16 * opacity))

    links = {}
    for edge in silhouette_edges(snapshot.tab):
        links.setdefault(_EDGE_WIDTHS[edge.weight], []).extend((pixel(edge.start.x, edge.start.y),
                                                                pixel(edge.end.x, edge.end.y)))
    for stroke, vertices in links.items():
        add('LINES', vertices, (.64, .75, .90, .74 * ink), stroke=stroke)

    mapping = dict(snapshot.mapping)
    states = dict(snapshot.states)
    selected = set(snapshot.selected_bones)
    fills, rings, halos = {}, {}, []
    for node in silhouette_nodes(snapshot.tab):
        name = node.human_bone
        rig_bone = mapping.get(name)
        highlighted = (name == snapshot.active_human_bone or name in selected or rig_bone in selected
                       or bool(rig_bone and rig_bone == snapshot.active_bone))
        side = 'Left' if name.startswith('Left') else 'Right' if name.startswith('Right') else 'Center'
        state = states.get(name, 'MAPPED' if rig_bone else 'MISSING')
        if state == 'MISSING' and node.required:
            state = 'REQUIRED'
        x, y, _ = pixel(node.x, node.y)
        radius = width * node.radius
        joint = [(x + radius * u, y + radius * v, 0.) for u, v in _CIRCLE]
        color = (1., .75, .25) if highlighted else _SIDE_COLORS[side]
        fills.setdefault(color, []).extend(_fan_triangles(joint))
        rings.setdefault(state, []).extend(_loop_segments(joint))
        if highlighted:
            halo_radius = radius + 3 * unit
            halos.extend(_loop_segments([(x + halo_radius * u, y + halo_radius * v, 0.) for u, v in _CIRCLE]))
    for color, vertices in fills.items():
        add('TRIS', vertices, (*color, ink))
    for state, vertices in rings.items():
        add('LINES', vertices, (*_STATUS_COLORS[state], ink), stroke=1.55)
    add('LINES', halos, (.29, .68, 1., ink), stroke=1.55)

    if snapshot.show_labels:
        human = snapshot.active_human_bone
        unmapped = translated('Unmapped')
        binding = (f'{translated(human)} → {mapping.get(human) or unmapped}' if human
                   else f'{snapshot.active_bone} · {unmapped}' if snapshot.active_bone else unmapped)
        label(binding, .047, .099, .906, 12, (.91, .95, 1., ink))

    readout = translated('{req}/{req_total} Req · {mapped}/{total}').format(
        req=snapshot.required_mapped, req_total=snapshot.required_total,
        mapped=snapshot.total_mapped, total=snapshot.total_bones,
    )
    label(readout, .953, .044, .55, 10, (.75, .83, .93, ink), align=1.)
    add('TRI_FAN', pill(.047, .037, .381, .051), (.42, .54, .71, .42 * ink))
    if snapshot.total_mapped and snapshot.total_bones:
        progress = snapshot.total_mapped / snapshot.total_bones
        add('TRI_FAN', pill(.047, .037, .047 + .334 * progress, .051), (.33, .73, 1., ink))
    return solid, line, batches, text


def _draw_hud(geometry) -> None:
    solid, line, batches, text = geometry
    blend = gpu.state.blend_get()
    depth = gpu.state.depth_test_get()
    gpu.state.blend_set('ALPHA')
    gpu.state.depth_test_set('NONE')
    try:
        line.bind()
        line.uniform_float('viewportSize', gpu.state.viewport_get()[2:])
        for batch, color, stroke in batches:
            shader = line if stroke else solid
            shader.bind()
            if stroke:
                shader.uniform_float('lineWidth', stroke)
            shader.uniform_float('color', color)
            batch.draw(shader)
        for value, x, y, size, color in text:
            blf.size(0, size)
            blf.position(0, x, y, 0)
            blf.color(0, *color)
            blf.draw(0, value)
    finally:
        gpu.state.depth_test_set(depth)
        gpu.state.blend_set(blend)


def _draw_callback() -> None:
    context = bpy.context
    if context.region is None or (snapshot := _current_snapshot(context)) is None:
        return
    system = context.preferences.system
    rect = hud_rect(context.region, snapshot.scale * (system.ui_scale or 1.), snapshot.corner)
    _draw_hud(_cache.get((snapshot, rect, system.dpi), lambda: _build_hud(snapshot, rect)))
    _set_status_hint(context.workspace, snapshot.status_hint)


def render_silhouette_offscreen(tab: str = 'BODY', width: int = 320, height: int = 400,
                                mapped_bones: Mapping[str, str] | None = None,
                                selected_bones: Collection[str] | None = None) -> tuple[int, int, bytes] | None:
    """Return bottom-up RGBA8 pixels, or None when Blender has no usable GPU context."""
    silhouette_nodes(tab)
    if min(width, height) <= 4:
        raise ValueError('HUD target must be larger than its border')
    mapping = tuple((human, bone) for human, bone in (mapped_bones or {}).items() if human in HUMAN_BONES and bone)
    snapshot = HudRenderSnapshot(
        rig_uid=0, rig_name='', rig_mode='OBJECT', tab=tab, corner='BOTTOM_LEFT', scale=1., opacity=.86,
        show_labels=True, mapping=mapping, states=(), selected_bones=tuple(selected_bones or ()), active_bone='',
        active_human_bone='', required_mapped=sum(human in REQUIRED_HUMAN_BONES for human, _ in mapping),
        required_total=len(REQUIRED_HUMAN_BONES), total_mapped=len(mapping), total_bones=len(HUMAN_BONES),
        status_hint='', locale=current_locale(),
    )
    card_height = min(height - 4, (width - 4) / HUD_ASPECT_RATIO)
    card_width = card_height * HUD_ASPECT_RATIO
    rect = ((width - card_width) / 2, (height - card_height) / 2, card_width, card_height)
    try:
        if bpy.app.background:
            if not hasattr(gpu, 'init'):
                return None
            gpu.init()
        viewport = gpu.state.viewport_get()
        surface = gpu.types.GPUOffScreen(width, height)
    except (RuntimeError, SystemError):
        return None
    try:
        with surface.bind(), gpu.matrix.push_pop(), gpu.matrix.push_pop_projection():
            gpu.state.viewport_set(0, 0, width, height)
            gpu.matrix.load_identity()
            gpu.matrix.load_projection_matrix(Matrix(((2 / width, 0, 0, -1), (0, 2 / height, 0, -1),
                                                      (0, 0, 1, 0), (0, 0, 0, 1))))
            framebuffer = gpu.state.active_framebuffer_get()
            framebuffer.clear(color=(0., 0., 0., 0.))
            _draw_hud(_build_hud(snapshot, rect))
            pixels = framebuffer.read_color(0, 0, width, height, 4, 0, 'UBYTE')
            pixels.dimensions = width * height * 4
            return width, height, bytes(pixels)
    finally:
        gpu.state.viewport_set(*viewport)
        surface.free()
