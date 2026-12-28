# SPDX-License-Identifier: GPL-3.0-or-later
# The reload branch uses module bindings from the previous import.
# ruff: noqa: F401, F821
"""Import and export Unity clips as Blender animation."""

if "options" in locals():
    import importlib

    options = importlib.reload(options)
    curve_infinity = importlib.reload(curve_infinity)
    visual_binding = importlib.reload(visual_binding)
    passthrough_codec = importlib.reload(passthrough_codec)
    clip_metadata = importlib.reload(clip_metadata)
    bind_scale_io = importlib.reload(bind_scale_io)
    curve_import = importlib.reload(curve_import)
    curve_export = importlib.reload(curve_export)
    track_codec = importlib.reload(track_codec)
    activation_tracks = importlib.reload(activation_tracks)
    source_fidelity = importlib.reload(source_fidelity)
    clip_inspector = importlib.reload(clip_inspector)
    clip_switcher = importlib.reload(clip_switcher)
    humanoid_calibration = importlib.reload(humanoid_calibration)
    humanoid_samples = importlib.reload(humanoid_samples)
    object_hierarchy = importlib.reload(object_hierarchy)
    visual_math = importlib.reload(visual_math)
    generic_pipeline = importlib.reload(generic_pipeline)
    humanoid_import = importlib.reload(humanoid_import)
    humanoid_pipeline = importlib.reload(humanoid_pipeline)
    export_planner = importlib.reload(export_planner)
    service = importlib.reload(service)
else:
    from . import (
        options,
        curve_infinity,
        visual_binding,
        passthrough_codec,
        clip_metadata,
        bind_scale_io,
        curve_import,
        curve_export,
        track_codec,
        activation_tracks,
        source_fidelity,
        clip_inspector,
        clip_switcher,
        humanoid_calibration,
        humanoid_samples,
        object_hierarchy,
        visual_math,
        generic_pipeline,
        humanoid_import,
        humanoid_pipeline,
        export_planner,
        service,
    )
