# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Normalized, bottom-left-origin geometry for the Humanoid map HUD."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import atan2, cos, pi, sin, tau

from .human_trait import FINGER_BONES, HUMAN_BONE_PARENTS, REQUIRED_HUMAN_BONES

HUD_ASPECT_RATIO = 4 / 5
HUD_HEADER_BOTTOM = .87
HUD_FOOTER_TOP = .14

_Point = tuple[float, float]
_Contour = tuple[_Point, ...]


@dataclass(frozen=True, slots=True)
class SilhouetteNode:
    human_bone: str
    tab: str
    x: float
    y: float
    required: bool
    radius: float = .026
    parent_bone: str | None = None
    group: str = 'LIMB'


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
    HudControlRect('BODY', 'Body', .047, .903, .273, .965),
    HudControlRect('HANDS', 'Hands', .289, .903, .515, .965),
    HudControlRect('FACE', 'Face', .531, .903, .757, .965),
    HudControlRect('CLOSE', '×', .859, .903, .953, .965),
)
_TRUNK = {'Hips': (.50, .475), 'Spine': (.50, .552), 'Chest': (.50, .624),
          'UpperChest': (.50, .690), 'Neck': (.50, .751), 'Head': (.50, .822)}
_LIMBS = {'Shoulder': (.595, .690), 'UpperArm': (.699, .654), 'LowerArm': (.798, .548),
          'Hand': (.876, .438), 'UpperLeg': (.594, .432), 'LowerLeg': (.625, .320),
          'Foot': (.646, .213), 'Toes': (.725, .187)}
_WRIST = (.735, .248)
_DIGITS = (
    ((.628, .401), (.578, .462), (.535, .519)),
    ((.652, .541), (.632, .647), (.620, .743)),
    ((.721, .563), (.717, .694), (.715, .811)),
    ((.789, .552), (.798, .677), (.803, .775)),
    ((.851, .512), (.881, .600), (.898, .678)),
)
_FACE = {'Neck': (.50, .266), 'Head': (.50, .767), 'Jaw': (.50, .406),
         'RightEye': (.391, .597), 'LeftEye': (.609, .597)}


def _side_point(side: str, point: _Point) -> _Point:
    x, y = point
    return (1 - x, y) if side == 'Right' else point


def _node(tab: str, name: str, point: _Point, group: str) -> SilhouetteNode:
    required = name in REQUIRED_HUMAN_BONES
    return SilhouetteNode(name, tab, *point, required, .027 if required else .022, HUMAN_BONE_PARENTS[name], group)


def _layouts() -> dict[str, tuple[SilhouetteNode, ...]]:
    body = [_node('BODY', name, point, 'TRUNK') for name, point in _TRUNK.items()]
    hands = []
    for side in ('Left', 'Right'):
        body.extend(_node('BODY', side + name, _side_point(side, point), 'LIMB') for name, point in _LIMBS.items())
        hands.append(_node('HANDS', side + 'Hand', _side_point(side, _WRIST), 'LIMB'))
        fingers = (name for name in FINGER_BONES if name.startswith(side))
        hands.extend(_node('HANDS', name, _side_point(side, point), 'FINGER')
                     for name, point in zip(fingers, (point for digit in _DIGITS for point in digit), strict=True))
    face = tuple(_node('FACE', name, point, 'FACE') for name, point in _FACE.items())
    return {'BODY': tuple(body), 'HANDS': tuple(hands), 'FACE': face}


def _closed(*points: _Point) -> _Contour:
    return (*points, points[0])


def _oval(center: _Point, rx: float, ry: float) -> _Contour:
    x, y = center
    return _closed(*((x + rx * cos(tau * i / 32), y + ry * sin(tau * i / 32)) for i in range(32)))


def _taper(start: _Point, end: _Point, start_radius: float, end_radius: float) -> _Contour:
    """Make a rounded, tapered convex piece between two joints."""
    angle = atan2((end[1] - start[1]) / HUD_ASPECT_RATIO, end[0] - start[0])
    return _closed(*(
        (x + radius * cos(theta), y + HUD_ASPECT_RATIO * radius * sin(theta))
        for (x, y), radius, offset in ((end, end_radius, -pi / 2), (start, start_radius, pi / 2))
        for i in range(9)
        for theta in (angle + offset + pi * i / 8,)
    ))


def _backdrops() -> dict[str, tuple[_Contour, ...]]:
    # Convex pieces let a renderer fill each contour with a triangle fan.
    body = [
        _oval((.50, .807), .071, .055),
        _taper((.50, .700), (.50, .780), .047, .039),
        _closed((.348, .696), (.412, .722), (.588, .722), (.652, .696),
                (.612, .449), (.563, .414), (.437, .414), (.388, .449)),
    ]
    arms_and_legs = (
        _taper(_LIMBS['Shoulder'], _LIMBS['LowerArm'], .065, .041),
        _taper(_LIMBS['LowerArm'], _LIMBS['Hand'], .043, .033),
        _taper(_LIMBS['UpperLeg'], _LIMBS['LowerLeg'], .073, .050),
        _taper(_LIMBS['LowerLeg'], _LIMBS['Foot'], .050, .034),
        _taper(_LIMBS['Foot'], _LIMBS['Toes'], .042, .034),
    )
    hand = (
        _closed((.673, .214), (.797, .214), (.866, .378), (.884, .509), (.864, .553), (.802, .587),
                (.718, .595), (.642, .566), (.601, .513), (.591, .422), (.624, .334)),
        *(_taper(start, end, .035, .029) for start, _, end in _DIGITS),
    )
    face = (
        _taper((.50, .267), (.50, .427), .113, .120),
        _closed((.50, .851), (.606, .832), (.686, .778), (.731, .694), (.737, .601), (.714, .519),
                (.667, .439), (.582, .368), (.50, .350), (.418, .368), (.333, .439), (.286, .519),
                (.263, .601), (.269, .694), (.314, .778), (.394, .832)),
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
    _EDGES[_tab] = tuple(SilhouetteEdge(_by_name[node.parent_bone], node, node.group)
                         for node in _nodes if node.parent_bone in _by_name)


def hud_header_controls() -> tuple[HudControlRect, ...]:
    """Return the shared tab and close hit regions."""
    return _HEADER


def hit_test_header_control(u: float, v: float) -> str | None:
    return next((control.control_id for control in _HEADER
                 if control.x0 <= u <= control.x1 and control.y0 <= v <= control.y1), None)


def silhouette_contours(tab: str) -> tuple[_Contour, ...]:
    """Return closed backdrop contours in the HUD's normalized coordinates."""
    return _CONTOURS[tab]


def silhouette_nodes(tab: str) -> tuple[SilhouetteNode, ...]:
    return _NODES[tab]


def silhouette_edges(tab: str) -> tuple[SilhouetteEdge, ...]:
    """Return parent-child links with both ends on this tab."""
    return _EDGES[tab]


def hit_test_silhouette_node(tab: str, u: float, v: float,
                             mapped_bones: Mapping[str, str] | None = None) -> SilhouetteNode | None:
    """Pick the nearest joint, optionally restricting hits to mapped slots."""
    hits = ((distance, node) for node in silhouette_nodes(tab)
            if mapped_bones is None or mapped_bones.get(node.human_bone)
            if (distance := (u - node.x)**2 + ((v - node.y) / HUD_ASPECT_RATIO)**2) <= node.radius**2)
    return min(hits, key=lambda hit: hit[0], default=(0., None))[1]


def mirror_human_bone_name(human_bone: str) -> str:
    """Swap the canonical side prefix of a Unity bone name."""
    if human_bone.startswith('Left'):
        return 'Right' + human_bone[4:]
    if human_bone.startswith('Right'):
        return 'Left' + human_bone[5:]
    return human_bone
