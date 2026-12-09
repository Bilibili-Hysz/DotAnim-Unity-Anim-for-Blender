# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Normalized, bottom-left-origin geometry for the Humanoid map HUD."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import atan2, cos, pi, sin, tau

from .human_trait import FINGER_BONES, HUMAN_BONE_PARENTS, REQUIRED_HUMAN_BONES

HUD_ASPECT_RATIO = 4 / 5
HUD_HEADER_BOTTOM = 0.87
HUD_FOOTER_TOP = 0.14

_Point = tuple[float, float]
_Contour = tuple[_Point, ...]


@dataclass(frozen=True, slots=True)
class SilhouetteNode:
    human_bone: str
    tab: str
    x: float
    y: float
    required: bool
    radius: float = 0.026
    parent_bone: str | None = None
    group: str = "LIMB"


@dataclass(frozen=True, slots=True)
class SilhouetteEdge:
    start: SilhouetteNode
    end: SilhouetteNode
    weight: str


@dataclass(frozen=True, slots=True)
class HudControlRect:
    control_id: str
    label: str
    x0: float
    y0: float
    x1: float
    y1: float


_HEADER = (
    HudControlRect("BODY", "Body", 0.047, 0.903, 0.273, 0.965),
    HudControlRect("HANDS", "Hands", 0.289, 0.903, 0.515, 0.965),
    HudControlRect("FACE", "Face", 0.531, 0.903, 0.757, 0.965),
    HudControlRect("CLOSE", "×", 0.859, 0.903, 0.953, 0.965),
)
_TRUNK = {
    "Hips": (0.50, 0.475),
    "Spine": (0.50, 0.552),
    "Chest": (0.50, 0.624),
    "UpperChest": (0.50, 0.690),
    "Neck": (0.50, 0.751),
    "Head": (0.50, 0.822),
}
_LIMBS = {
    "Shoulder": (0.595, 0.690),
    "UpperArm": (0.699, 0.654),
    "LowerArm": (0.798, 0.548),
    "Hand": (0.876, 0.438),
    "UpperLeg": (0.594, 0.432),
    "LowerLeg": (0.625, 0.320),
    "Foot": (0.646, 0.213),
    "Toes": (0.725, 0.187),
}
_WRIST = (0.735, 0.248)
_DIGITS = (
    ((0.628, 0.401), (0.578, 0.462), (0.535, 0.519)),
    ((0.652, 0.541), (0.632, 0.647), (0.620, 0.743)),
    ((0.721, 0.563), (0.717, 0.694), (0.715, 0.811)),
    ((0.789, 0.552), (0.798, 0.677), (0.803, 0.775)),
    ((0.851, 0.512), (0.881, 0.600), (0.898, 0.678)),
)
_FACE = {
    "Neck": (0.50, 0.266),
    "Head": (0.50, 0.767),
    "Jaw": (0.50, 0.406),
    "RightEye": (0.391, 0.597),
    "LeftEye": (0.609, 0.597),
}


def _side_point(side: str, point: _Point) -> _Point:
    x, y = point
    return (1 - x, y) if side == "Right" else point


def _node(tab: str, name: str, point: _Point, group: str) -> SilhouetteNode:
    required = name in REQUIRED_HUMAN_BONES
    return SilhouetteNode(name, tab, *point, required, 0.027 if required else 0.022, HUMAN_BONE_PARENTS[name], group)


def _layouts() -> dict[str, tuple[SilhouetteNode, ...]]:
    body = [_node("BODY", name, point, "TRUNK") for name, point in _TRUNK.items()]
    hands = []
    for side in ("Left", "Right"):
        body.extend(_node("BODY", side + name, _side_point(side, point), "LIMB") for name, point in _LIMBS.items())
        hands.append(_node("HANDS", side + "Hand", _side_point(side, _WRIST), "LIMB"))
        fingers = (name for name in FINGER_BONES if name.startswith(side))
        hands.extend(
            _node("HANDS", name, _side_point(side, point), "FINGER")
            for name, point in zip(fingers, (point for digit in _DIGITS for point in digit), strict=True)
        )
    face = tuple(_node("FACE", name, point, "FACE") for name, point in _FACE.items())
    return {"BODY": tuple(body), "HANDS": tuple(hands), "FACE": face}


def _closed(*points: _Point) -> _Contour:
    return (*points, points[0])


def _oval(center: _Point, rx: float, ry: float) -> _Contour:
    x, y = center
    return _closed(*((x + rx * cos(tau * i / 32), y + ry * sin(tau * i / 32)) for i in range(32)))


def _taper(start: _Point, end: _Point, start_radius: float, end_radius: float) -> _Contour:
    """Make a rounded, tapered convex piece between two joints."""
    angle = atan2((end[1] - start[1]) / HUD_ASPECT_RATIO, end[0] - start[0])
    points = []
    for (x, y), radius, offset in ((end, end_radius, -pi / 2), (start, start_radius, pi / 2)):
        for i in range(9):
            theta = angle + offset + pi * i / 8
            points.append((x + radius * cos(theta), y + HUD_ASPECT_RATIO * radius * sin(theta)))
    return _closed(*points)


def _backdrops() -> dict[str, tuple[_Contour, ...]]:
    # Convex pieces let a renderer fill each contour with a triangle fan.
    body = [
        _oval((0.50, 0.807), 0.071, 0.055),
        _taper((0.50, 0.700), (0.50, 0.780), 0.047, 0.039),
        _closed(
            (0.348, 0.696),
            (0.412, 0.722),
            (0.588, 0.722),
            (0.652, 0.696),
            (0.612, 0.449),
            (0.563, 0.414),
            (0.437, 0.414),
            (0.388, 0.449),
        ),
    ]
    arms_and_legs = (
        _taper(_LIMBS["Shoulder"], _LIMBS["LowerArm"], 0.065, 0.041),
        _taper(_LIMBS["LowerArm"], _LIMBS["Hand"], 0.043, 0.033),
        _taper(_LIMBS["UpperLeg"], _LIMBS["LowerLeg"], 0.073, 0.050),
        _taper(_LIMBS["LowerLeg"], _LIMBS["Foot"], 0.050, 0.034),
        _taper(_LIMBS["Foot"], _LIMBS["Toes"], 0.042, 0.034),
    )
    hand = (
        _closed(
            (0.673, 0.214),
            (0.797, 0.214),
            (0.866, 0.378),
            (0.884, 0.509),
            (0.864, 0.553),
            (0.802, 0.587),
            (0.718, 0.595),
            (0.642, 0.566),
            (0.601, 0.513),
            (0.591, 0.422),
            (0.624, 0.334),
        ),
        *(_taper(start, end, 0.035, 0.029) for start, _, end in _DIGITS),
    )
    face = (
        _taper((0.50, 0.267), (0.50, 0.427), 0.113, 0.120),
        _closed(
            (0.50, 0.851),
            (0.606, 0.832),
            (0.686, 0.778),
            (0.731, 0.694),
            (0.737, 0.601),
            (0.714, 0.519),
            (0.667, 0.439),
            (0.582, 0.368),
            (0.50, 0.350),
            (0.418, 0.368),
            (0.333, 0.439),
            (0.286, 0.519),
            (0.263, 0.601),
            (0.269, 0.694),
            (0.314, 0.778),
            (0.394, 0.832),
        ),
    )
    return {
        "BODY": (
            *body,
            *(
                tuple(_side_point(side, point) for point in shape)
                for side in ("Left", "Right")
                for shape in arms_and_legs
            ),
        ),
        "HANDS": tuple(
            tuple(_side_point(side, point) for point in shape) for side in ("Left", "Right") for shape in hand
        ),
        "FACE": face,
    }


_NODES = _layouts()
_CONTOURS = _backdrops()
_EDGES = {}
for _tab, _nodes in _NODES.items():
    _by_name = {node.human_bone: node for node in _nodes}
    _EDGES[_tab] = tuple(
        SilhouetteEdge(_by_name[node.parent_bone], node, node.group) for node in _nodes if node.parent_bone in _by_name
    )


def hud_header_controls() -> tuple[HudControlRect, ...]:
    """Return the shared tab and close hit regions."""
    return _HEADER


def hit_test_header_control(u: float, v: float) -> str | None:
    return next(
        (control.control_id for control in _HEADER if control.x0 <= u <= control.x1 and control.y0 <= v <= control.y1),
        None,
    )


def silhouette_contours(tab: str) -> tuple[_Contour, ...]:
    """Return closed backdrop contours in the HUD's normalized coordinates."""
    return _CONTOURS[tab]


def silhouette_nodes(tab: str) -> tuple[SilhouetteNode, ...]:
    return _NODES[tab]


def silhouette_edges(tab: str) -> tuple[SilhouetteEdge, ...]:
    """Return parent-child links with both ends on this tab."""
    return _EDGES[tab]


def hit_test_silhouette_node(
    tab: str, u: float, v: float, mapped_bones: Mapping[str, str] | None = None
) -> SilhouetteNode | None:
    """Pick the nearest joint, optionally restricting hits to mapped slots."""
    hits = []
    for node in silhouette_nodes(tab):
        if mapped_bones is not None and not mapped_bones.get(node.human_bone):
            continue
        distance = (u - node.x) ** 2 + ((v - node.y) / HUD_ASPECT_RATIO) ** 2
        if distance <= node.radius**2:
            hits.append((distance, node))
    return min(hits, key=lambda hit: hit[0], default=(0.0, None))[1]


def mirror_human_bone_name(human_bone: str) -> str:
    """Swap the canonical side prefix of a Unity bone name."""
    if human_bone.startswith("Left"):
        return "Right" + human_bone[4:]
    if human_bone.startswith("Right"):
        return "Left" + human_bone[5:]
    return human_bone
