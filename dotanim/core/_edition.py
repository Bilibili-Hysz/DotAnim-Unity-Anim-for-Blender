# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Build-time edition selector ('pro' in full source, rewritten to 'lite' during Lite builds)."""

EDITION: str = "lite"
IS_PRO: bool = EDITION == "pro"
IS_LITE: bool = EDITION == "lite"
