"""Build independent Cliste library wheels from the same source as the application.

Each wheel owns a disjoint part of the cliste namespace. The full application's
initializer, CLI, viewers, old sensor lives and compatibility modules stay out.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import tomllib

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "cliste"
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
VERSION = PROJECT["version"]

REQUIRES = {
    "core": ["torch>=2.7.1,<2.9", "numpy>=1.26.4,<3"],
    "codecs": [f"cliste-core=={VERSION}"],
}


def stage(library: str, directory: Path) -> None:
    """Use ordinary Poetry projects in a temporary directory, with no source edits."""
    dest = directory / "cliste"
    (dest / library).mkdir(parents=True)
    for path in (SOURCE / library).glob("*.py"):
        shutil.copyfile(path, dest / library / path.name)
    if library == "core":
        for module in ("regions.py", "boundary.py"):
            shutil.copyfile(SOURCE / module, dest / module)
    metadata = f"""
[project]
name = "cliste-{library}"
version = "{VERSION}"
requires-python = "{PROJECT['requires-python']}"
dependencies = {json.dumps(REQUIRES[library])}

[tool.poetry]
packages = [{{include = "cliste"}}]

[build-system]
requires = ["poetry-core>=2.0"]
build-backend = "poetry.core.masonry.api"
"""
    if library == "codecs":
        metadata += '\n[project.optional-dependencies]\nvideo = ["av>=15.1,<16"]\n'
    license_file = ROOT / "LICENSE"
    if license_file.is_file() and PROJECT.get("license"):
        shutil.copyfile(license_file, directory / "LICENSE")
        metadata = metadata.replace(
            "[project]\n", '[project]\nlicense = "MIT"\nlicense-files = ["LICENSE"]\n', 1
        )
    (directory / "pyproject.toml").write_text(metadata)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output", type=Path, default=ROOT / "dist" / "libraries")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    for library in REQUIRES:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            stage(library, directory)
            subprocess.run(
                ["poetry", "--no-plugins", "build", "-f", "wheel", "-o", str(output)],
                cwd=directory,
                check=True,
            )


if __name__ == "__main__":
    main()
