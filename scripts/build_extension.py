# SPDX-License-Identifier: GPL-3.0-or-later

"""Build and validate the standalone DotAnim Blender extension archive."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "dotanim"
MANIFEST_PATH = SOURCE_DIR / "blender_manifest.toml"
DEFAULT_BLENDER = Path(r"G:\Blender\Software\blender-5.3.0-windows-x64\blender.exe")


def read_manifest() -> dict[str, object]:
    with MANIFEST_PATH.open("rb") as handle:
        return tomllib.load(handle)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_blender(blender: Path, args: list[str]) -> None:
    cmd = [str(blender), "--factory-startup", *args]
    result = subprocess.run(cmd, cwd=str(ROOT), check=False)
    if result.returncode != 0:
        raise SystemExit(f"Command failed ({result.returncode}): {' '.join(cmd)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build and validate the DotAnim extension zip.")
    blender = os.environ.get("DOTANIM_BLENDER") or shutil.which("blender") or DEFAULT_BLENDER
    parser.add_argument("--blender", type=Path, default=Path(blender), help="Blender executable used to build.")
    parser.add_argument(
        "--validate-blender",
        type=Path,
        action="append",
        default=[],
        help="Additional Blender executables to validate the built zip.",
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT / "dist", help="Output directory for the zip archive.")
    args = parser.parse_args()

    manifest = read_manifest()
    ext_id = str(manifest["id"])
    version = str(manifest["version"])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    archive_path = args.out_dir / f"{ext_id}-{version}.zip"
    if archive_path.exists():
        archive_path.unlink()

    run_blender(
        args.blender,
        [
            "--command",
            "extension",
            "build",
            "--source-dir",
            str(SOURCE_DIR),
            "--output-filepath",
            str(archive_path),
        ],
    )

    validators = list(dict.fromkeys([args.blender, *args.validate_blender]))
    for validator in validators:
        run_blender(validator, ["--command", "extension", "validate", str(archive_path)])

    print(f"Built:   {archive_path}")
    print(f"Size:    {archive_path.stat().st_size:,} bytes")
    print(f"SHA-256: {sha256_file(archive_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
