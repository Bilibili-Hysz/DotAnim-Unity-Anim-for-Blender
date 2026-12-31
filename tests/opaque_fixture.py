# SPDX-License-Identifier: GPL-3.0-or-later
"""Mixed Unity block fixtures shared by the codec and Blender tests."""

from dotanim.core.codec import write_anim_text
from dotanim.core.codec.yaml_bindings import binding_hash
from dotanim.core.ir import AnimClipIR, FloatTrack, Keyframe, TransformTrack

REF = '{fileID: 43001, guid: abcd0123456789abcdef0123456789ab, type: 3}'
MAPPING = f'    - {REF}\n    - {{fileID: 0}}\n    - {REF}\n'
PPTR = '''  - curve:
    - time: 0
      value: {fileID: 0}
    - time: 3.25
      value: {type: 3, fileID: 43001, guid: abcd0123456789abcdef0123456789ab}
    attribute: m_Materials.Array.data[0]
    path: Face
    classID: 137
    script: {fileID: 0}
    flags: 2
'''
INTEGER = '''  - serializedVersion: 2
    curve:
      serializedVersion: 2
      m_Curve:
      - serializedVersion: 3
        time: 0.5
        value: 4
        inSlope: Infinity
        outSlope: 0
        inWeight: 0.25
        outWeight: 0.5
      m_PreInfinity: 2
    path: Face
    attribute: mode
    classID: 114
    script: {fileID: 80}
'''


def binding(version, pptr):
    attribute = 'm_Materials.Array.data[0]' if pptr else 'mode'
    raw = f'''    - serializedVersion: 2
      path: {binding_hash('Face')}
      attribute: {binding_hash(attribute)}
      typeID: {137 if pptr else 114}
      script: {{fileID: {0 if pptr else 80}}}
      customType: {0 if pptr else 24}
      isPPtrCurve: {int(pptr)}
'''
    if version >= 7:
        raw += f'      isIntCurve: {int(not pptr)}\n      isSerializeReferenceCurve: 0\n'
    if version == 8:
        raw += '      metaData: 71\n'
    return raw


def mixed(version=7, *, pptr_only=False):
    include_integer = version >= 7 and not pptr_only
    bone = TransformTrack('Hips', position=tuple([Keyframe(0, 0), Keyframe(1, i)] for i in range(3)))
    tracks = [FloatTrack('Face', 'blendShape.Smile', 137, [Keyframe(0, 10), Keyframe(1, 60)])]
    if include_integer:
        tracks.append(FloatTrack('Item', 'toggle', 114, [Keyframe(0, 1)], is_int_curve=True))
    source = write_anim_text(AnimClipIR('Mixed', sample_rate=24, transform_tracks=[bone], float_tracks=tracks,
                                        yaml_version=version))
    curves = '  m_PPtrCurves:\n' + PPTR
    rows = binding(version, True)
    if include_integer:
        curves += '  m_IntCurves:\n' + INTEGER
        rows = binding(version, False) + rows
    return source.replace('  m_PPtrCurves: []\n', curves).replace(
        '    pptrCurveMapping: []\n', rows + '    pptrCurveMapping:\n' + MAPPING,
    )


def reference_pptr():
    row = binding(7, True)
    return mixed(pptr_only=True).replace(row, row.replace('isSerializeReferenceCurve: 0', 'isSerializeReferenceCurve: 1'))
