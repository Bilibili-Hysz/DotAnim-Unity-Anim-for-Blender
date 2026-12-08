# SPDX-License-Identifier: GPL-3.0-or-later
"""Import and export Unity clips as Blender animation."""

_needs_reload = "options" in locals()
from . import (  # noqa: E402
    options,
    curve_infinity,
    visual_binding,
    clip_metadata,
    curve_import,
    curve_export,
    track_codec,
    source_fidelity,
    clip_inspector,
    clip_switcher,
    humanoid_calibration,
    humanoid_samples,
    generic_pipeline,
    humanoid_pipeline,
    service,
)

if _needs_reload:
    import importlib

    options = importlib.reload(options)
    curve_infinity = importlib.reload(curve_infinity)
    visual_binding = importlib.reload(visual_binding)
    clip_metadata = importlib.reload(clip_metadata)
    curve_import = importlib.reload(curve_import)
    curve_export = importlib.reload(curve_export)
    track_codec = importlib.reload(track_codec)
    source_fidelity = importlib.reload(source_fidelity)
    clip_inspector = importlib.reload(clip_inspector)
    clip_switcher = importlib.reload(clip_switcher)
    humanoid_calibration = importlib.reload(humanoid_calibration)
    humanoid_samples = importlib.reload(humanoid_samples)
    generic_pipeline = importlib.reload(generic_pipeline)
    humanoid_pipeline = importlib.reload(humanoid_pipeline)
    service = importlib.reload(service)
