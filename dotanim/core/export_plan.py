# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Immutable decisions about source reuse and overwrite safety."""

from dataclasses import dataclass

from .ir import ClipType

INT_CURVE_DOWNGRADE_WARNING = "Unity YAML v6 drops integer curve flags (isIntCurve)."
OPAQUE_COPY_WARNING = "The copy omits Unity curves ({sections})."


@dataclass(frozen=True, slots=True)
class ExportBlocker:
    code: str
    sections: tuple[str, ...]
    reason: str
    suggested_actions: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class GroupPlanEntry:
    group: str
    status: str
    reason: str


@dataclass(frozen=True, slots=True)
class ExportPlanInputs:
    clip_type: ClipType
    overwriting_source: bool = False
    evaluation_mode: str = "FCURVE"
    skipped_sections: tuple[str, ...] = ()
    removed_humanoid_mappings: tuple[str, ...] = ()
    missing_hierarchy_paths: tuple[str, ...] = ()
    protected_components: tuple[str, ...] = ()
    unsupported_sections: tuple[str, ...] = ()
    has_source_snapshot: bool = False
    snapshot_valid: bool = False
    snapshot_rate_matches: bool = True
    snapshot_start_matches: bool = True
    group_statuses: tuple[GroupPlanEntry, ...] = ()
    integer_curve_downgrade: bool = False
    schema_newer: bool = False
    external_conflict: bool = False
    copied_or_renamed: bool = False
    extra_warnings: tuple[str, ...] = ()
    opaque_omissions: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ExportPlan:
    clip_type: ClipType
    overwriting_source: bool
    evaluation_mode: str
    blockers: tuple[ExportBlocker, ...]
    warnings: tuple[str, ...]
    groups: tuple[GroupPlanEntry, ...]

    @property
    def can_overwrite(self) -> bool:
        return not self.blockers

    @property
    def reused_groups(self) -> tuple[GroupPlanEntry, ...]:
        return tuple(entry for entry in self.groups if entry.status == "REUSE_SOURCE")

    @property
    def resolved_groups(self) -> tuple[GroupPlanEntry, ...]:
        return tuple(entry for entry in self.groups if entry.status == "RESOLVE_CURVES")

    @property
    def visual_bypass_groups(self) -> tuple[GroupPlanEntry, ...]:
        return tuple(entry for entry in self.groups if entry.status == "VISUAL_BYPASS")

    @property
    def suggested_actions(self) -> tuple[str, ...]:
        if not self.blockers:
            return ()
        clearable = ["CLEAR_SNAPSHOT" in blocker.suggested_actions for blocker in self.blockers]
        if all(clearable):
            return ("CLEAR_SNAPSHOT", "SAVE_AS_COPY")
        if any(clearable):
            return ("SAVE_AS_COPY", "CLEAR_SNAPSHOT")
        return ("SAVE_AS_COPY",)

    @property
    def all_blocked_sections(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(section for blocker in self.blockers for section in blocker.sections))


def build_export_plan(inputs: ExportPlanInputs, *, opaque_warning_template: str = OPAQUE_COPY_WARNING) -> ExportPlan:
    """Describe what an overwrite would lose, even when previewing without a destination."""
    blockers = []
    covered = set()

    def block(code, sections, reason, actions=("SAVE_AS_COPY",)):
        if sections:
            unique = tuple(dict.fromkeys(sections))
            blockers.append(ExportBlocker(code, unique, reason, actions))
            covered.update(unique)

    block(
        "SKIPPED_SECTIONS", inputs.skipped_sections,
        "Overwriting would discard unsupported Unity sections skipped during import.",
    )
    block(
        "REMOVED_HUMANOID_MAPPINGS", inputs.removed_humanoid_mappings,
        "Humanoid bone mappings used by the source snapshot were removed.",
        ("CLEAR_SNAPSHOT", "SAVE_AS_COPY"),
    )
    block(
        "MISSING_HIERARCHY_OBJECTS", inputs.missing_hierarchy_paths,
        "Animated objects from the original hierarchy are missing.",
    )
    if "m_ClipBindingConstant" in inputs.opaque_omissions:
        reason = "The copy omits Unity curves because their bindings conflict with exported curves."
    else:
        reason = "The copy omits Unity curves because the time range, frame timing or YAML version changed."
    block("OPAQUE_OMISSIONS", inputs.opaque_omissions, reason)
    block(
        "PROTECTED_COMPONENTS", tuple(s for s in inputs.protected_components if s not in inputs.opaque_omissions),
        "Overwriting would discard Unity component curves in the destination file.",
    )
    block(
        "UNSUPPORTED_CLIP_SECTIONS", tuple(s for s in inputs.unsupported_sections if s not in covered),
        "The export cannot preserve these clip sections.",
    )
    warnings = []
    warnings.extend(inputs.extra_warnings)
    if inputs.opaque_omissions:
        warnings.append(opaque_warning_template.format(sections=", ".join(inputs.opaque_omissions)))
    if inputs.integer_curve_downgrade:
        warnings.append(INT_CURVE_DOWNGRADE_WARNING)
        if inputs.overwriting_source:
            block("INTEGER_CURVE_DOWNGRADE", ("isIntCurve",), INT_CURVE_DOWNGRADE_WARNING)
    if inputs.schema_newer:
        warnings.append("This Action uses a newer clip metadata version")
    if inputs.external_conflict:
        warnings.append("The linked file has changed or has no verified baseline")
    if inputs.copied_or_renamed:
        warnings.append("This Action appears to be a copy or was renamed")
    if inputs.has_source_snapshot and not inputs.snapshot_valid:
        warnings.append("Invalid source snapshot. Export to a new file or explicitly clear the snapshot.")
    if inputs.snapshot_valid and not (inputs.snapshot_rate_matches and inputs.snapshot_start_matches):
        warnings.append("Snapshot rate or start frame differs. Source curves will be re-solved.")
    return ExportPlan(
        inputs.clip_type, inputs.overwriting_source, inputs.evaluation_mode,
        tuple(blockers), tuple(warnings), inputs.group_statuses,
    )
