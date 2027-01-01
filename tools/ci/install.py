# SPDX-License-Identifier: LGPL-3.0-or-later
"""Install the exact candidate, with a separate offline check for default users."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tomllib
import venv
from email.parser import (
    BytesParser,
)
from importlib import (
    metadata,
)
from pathlib import (
    Path,
)
from tempfile import (
    TemporaryDirectory,
)
from zipfile import (
    ZipFile,
)

from tools.ci.plan import (
    WINDOWS_CASES,
)
from tools.ci.release import (
    sha256,
    verify_torch_url,
)


def torch_requirement(target: str) -> str:
    """Select one PyTorch build without mixing package indexes."""
    targets = tomllib.loads(Path("tools/release/targets.toml").read_text())
    config = (
        targets["cu130" if target == "cuda-wide" else target]
        if target != "native-cpu"
        else {
            "torch": targets["cu130"]["torch"].split("+")[0] + "+cpu",
            "torch_index": "https://download.pytorch.org/whl/cpu",
        }
    )
    with TemporaryDirectory() as directory:
        report = Path(directory) / "torch.json"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--dry-run",
                "--ignore-installed",
                "--no-deps",
                "--only-binary=:all:",
                "--index-url",
                config["torch_index"],
                "--report",
                report,
                f"torch=={config['torch']}",
            ],
            check=True,
        )
        (resolved,) = json.loads(report.read_bytes())["install"]
    info = resolved["download_info"]
    url = info["url"]
    verify_torch_url(url, config["torch"])
    # Some indexes advertise only the metadata hash. The actual download
    # supplies the wheel digest used for offline installation and publishing.
    digest = info["archive_info"].get("hashes", {}).get("sha256")
    return f"torch @ {url}" + (f"#sha256={digest}" if digest else "")


def _requirement(wheel: Path) -> str:
    with ZipFile(wheel) as archive:
        (name,) = [
            path
            for path in archive.namelist()
            if path.count("/") == 1 and path.endswith(".dist-info/METADATA")
        ]
        package = BytesParser().parsebytes(archive.read(name))
    return f"{package['Name']}=={package['Version']} --hash=sha256:{sha256(wheel)}"


def _default(wheel: Path, inputs: list[str], work: Path) -> None:
    """Resolve the default install, then replay the exact files offline."""
    wheels = work / "wheels"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "download",
            "--only-binary=:all:",
            "--dest",
            wheels,
            *inputs,
        ],
        check=True,
    )
    files = sorted(wheels.glob("*.whl"))
    if sha256(wheels / wheel.name) != sha256(wheel):
        raise ValueError("The package resolver replaced the selected wheel")
    requirements = work / "requirements.txt"
    requirements.write_text("".join(f"{_requirement(file)}\n" for file in files))
    example = Path("tests/integration/packaging/check_water.py").resolve()
    runtime = Path("tools/ci/verify_runtime.py").resolve()
    result = Path("evidence")
    result.mkdir()
    shutil.copyfile(requirements, result / "requirements.txt")
    if os.environ["TARGET"] != "portable":
        reference = inputs[0].removeprefix("torch @ ")
        (torch_file,) = wheels.glob("torch-*.whl")
        url, _, advertised = reference.partition("#sha256=")
        actual = sha256(torch_file)
        if advertised and advertised != actual:
            raise ValueError(
                "The resolved PyTorch file differs from the requested wheel"
            )
        (result / "torch.txt").write_text(f"{url}#sha256={actual}")
    for name, options in (
        (
            "default",
            ["--no-index", "--find-links", str(wheels), str(wheels / wheel.name)],
        ),
        (
            "offline",
            [
                "--no-index",
                "--find-links",
                str(wheels),
                "--only-binary=:all:",
                "--require-hashes",
                "-r",
                str(requirements),
            ],
        ),
    ):
        prefix = work / name
        venv.create(prefix, with_pip=True)
        binary = prefix / ("Scripts" if os.name == "nt" else "bin")
        env = {**os.environ, "PATH": f"{binary}{os.pathsep}{os.environ['PATH']}"}
        cmd = [binary / Path(sys.executable).name, "-I"]
        subprocess.run(
            [*cmd, "-m", "pip", "install", *options], cwd=work, env=env, check=True
        )
        subprocess.run([*cmd, "-m", "pip", "check"], cwd=work, env=env, check=True)
        subprocess.run(
            [*cmd, "-m", "deepmd", "--version"], cwd=work, env=env, check=True
        )
        subprocess.run(
            [*cmd, runtime, os.environ["TARGET"], (result / f"{name}.json").resolve()],
            cwd=work,
            env=env,
            check=True,
        )
        if name == "default" and sys.platform == "linux":
            examples = work / "examples"
            subprocess.run(
                [*cmd, example, "--work-dir", examples], cwd=work, env=env, check=True
            )
            shutil.copyfile(
                examples / "dpa4c/water/model.ckpt-2.pt", result / "model.ckpt-2.pt"
            )
        else:
            subprocess.run([*cmd, example], cwd=work, env=env, check=True)
        if name == "default" and os.name == "nt":
            subprocess.run(
                [*cmd, "-m", "pip", "install", "pytest", "pytest-timeout"],
                env=env,
                check=True,
            )
            subprocess.run(
                [
                    *cmd,
                    "-m",
                    "pytest",
                    "-q",
                    "-m",
                    "windows_ci",
                    *WINDOWS_CASES,
                    "--junitxml=evidence/windows.xml",
                ],
                env=env,
                check=True,
            )
            subprocess.run(
                [
                    *cmd,
                    "tools/ci/check_reports.py",
                    "--strict",
                    "--count",
                    str(len(WINDOWS_CASES)),
                    "evidence/windows.xml",
                ],
                env=env,
                check=True,
            )
        shutil.rmtree(prefix)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target")
    parser.add_argument("consumer")
    args = parser.parse_args()
    record = json.loads(Path("dist/artifact.json").read_bytes())
    wheel = Path("dist", record["filename"]).resolve()
    if (
        record["revision"] != os.environ["GITHUB_SHA"]
        or record["target"] != args.target
        or sha256(wheel) != record["sha256"]
    ):
        raise ValueError(f"Expected the checked {args.target} wheel at {wheel}")
    dependencies = []
    if args.target != "portable":
        dependencies.append(torch_requirement(args.target))
    elif args.consumer == "compiled":
        dependencies.append(torch_requirement("cu130"))
    elif args.consumer != "default":
        dependencies.append(torch_requirement("native-cpu"))
    if args.consumer == "default":
        with TemporaryDirectory() as temporary:
            _default(wheel, [*dependencies, str(wheel)], Path(temporary))
        return

    extras = ["test", "ase", "tensorboard"]
    if args.consumer == "applications" or (
        args.consumer == "scientific" and args.target == "portable"
    ):
        extras.append("rdkit")
    if args.consumer == "applications":
        extras.extend(["dpa-adapt", "xlsx"])
    if args.consumer == "ipi":
        extras.append("ipi")
    if os.environ["DEVICE"] == "cuda" or args.target == "native-cpu":
        extras.append("nvalchemi")
    if args.consumer in ("mpi", "mpi-client", "lammps"):
        dependencies.extend(["--group", "mpi", "mpich"])
    if args.consumer in (
        "c",
        "cpu-api",
        "cuda-api",
        "ipi",
        "mpi-client",
        "lammps",
        "water",
    ):
        dependencies.append("cmake>=3.25.2")
    dependencies.append(f"deepmd-kit[{','.join(extras)}] @ {wheel.as_uri()}")
    Path("build").mkdir(exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--report",
            "build/install-report.json",
            *dependencies,
        ],
        check=True,
    )
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
    subprocess.run(
        [sys.executable, "-I", "tools/ci/verify_runtime.py", args.target], check=True
    )
    with Path(os.environ["GITHUB_ENV"]).open("a") as stream:
        stream.write(f"WHEEL={wheel}\n")
        stream.write(f"MPI_HOME={sys.prefix}\n")
        torch_root = metadata.distribution("torch").locate_file("torch").resolve()
        stream.write(f"TORCH_ROOT={torch_root}\n")


if __name__ == "__main__":
    main()
