# SPDX-License-Identifier: LGPL-3.0-or-later
"""Produce one immutable distribution from the checkout or its verified sdist."""

import argparse
import json
import os
import subprocess
import sys
import tarfile
import tomllib
from pathlib import (
    Path,
)
from tempfile import (
    TemporaryDirectory,
)

from tools.release.check_batch import (
    sha256,
)


def unpack_source(directory: Path, revision: str) -> Path:
    """Extract the checked sdist outside the checkout and its build caches."""
    record = json.loads(Path("source/artifact.json").read_bytes())
    filename = f"deepmd_kit-{Path('VERSION').read_text().strip()}.tar.gz"
    archive = Path("source") / filename
    if (
        record["target"] != "sdist"
        or record["revision"] != revision
        or record["filename"] != filename
        or sha256(archive) != record["sha256"]
    ):
        raise ValueError("The downloaded sdist differs from the selected source")
    with tarfile.open(archive) as stream:
        stream.extractall(directory, filter="data")
    return directory / filename.removesuffix(".tar.gz")


def build(target: str, revision: str, torch_reference: str | None) -> None:
    """Build the portable wheel from the archive and NVIDIA wheels directly."""
    from tools.ci.testing.verify_suite import (
        job_identity,
    )
    from tools.release.check_artifacts import (
        check,
    )

    destination = Path("dist").resolve()
    destination.mkdir()
    development = target in ("native-cpu", "cuda-wide")
    flags = ["--sdist" if target == "sdist" else "--wheel"]
    with TemporaryDirectory() as temporary:
        source = Path.cwd()
        if target == "portable":
            source = unpack_source(Path(temporary), revision)
        elif development:
            native = "nv" if target == "cuda-wide" else "cpu"
            flags.extend(
                [
                    f"-Cdeepmd.native={native}",
                    "-Cbuild-dir=build/native",
                ]
            )
            flags.append("-Ccmake.define.BUILD_TESTING=ON")
            if native == "nv":
                flags.extend(
                    [
                        "-Ccmake.define.DEEPMD_ENABLE_DPA4_ALL_SHAPES=ON",
                        "-Ccmake.define.DEEPMD_ENABLE_DPA4_FP64=ON",
                    ]
                )
        elif target != "sdist":
            flags.extend([f"-Cdeepmd.release={target}", "-Cbuild-dir=build/native"])
        subprocess.run(
            [
                sys.executable,
                "-m",
                "build",
                "--no-isolation",
                *flags,
                "--outdir",
                destination,
            ],
            cwd=source,
            check=True,
        )
    (candidate,) = destination.iterdir()
    if development:
        record = {
            "revision": revision,
            "target": target,
            "filename": candidate.name,
            "sha256": sha256(candidate),
        }
    else:
        record = check(candidate, target, revision)
    if torch_reference is not None:
        record["torch"] = torch_reference
    record["job"] = job_identity()
    (destination / "artifact.json").write_text(json.dumps(record, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target")
    args = parser.parse_args()
    config = tomllib.loads(Path("pyproject.toml").read_text())
    dependencies = ["build", *config["build-system"]["requires"]]
    reference = None
    if args.target not in ("sdist", "portable"):
        from tools.ci.packages.install import (
            torch_requirement,
        )

        torch = torch_requirement(args.target)
        if args.target in {"cu126", "cu130"}:
            # The index can omit the wheel digest. Retain the actual download
            # and use it for both the build and every installed consumer.
            directory = Path("torch-wheel")
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "download",
                    "--no-deps",
                    "--only-binary=:all:",
                    "--dest",
                    directory,
                    torch,
                ],
                check=True,
            )
            (wheel,) = directory.glob("torch-*.whl")
            url = torch.removeprefix("torch @ ").partition("#")[0]
            reference = f"{url}#sha256={sha256(wheel)}"
            torch = str(wheel)
        dependencies.extend(["ninja", "cmake>=3.25.2", torch])
    subprocess.run([sys.executable, "-m", "pip", "install", *dependencies], check=True)
    build(args.target, os.environ["GITHUB_SHA"], reference)


if __name__ == "__main__":
    main()
