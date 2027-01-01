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

from tools.ci.scheduling.plan import (
    WINDOWS_CASES,
)
from tools.release.check_batch import (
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


def checked_torch(record: dict, directory: Path) -> Path:
    """Require the original wheel selected by the release builder."""
    url, _, checksum = record["torch"].partition("#sha256=")
    verify_torch_url(url, record["native"]["torch_version"])
    (wheel,) = directory.glob("torch-*.whl")
    if sha256(wheel) != checksum:
        raise ValueError(f"{record['target']}: PyTorch differs from the build")
    return wheel.resolve()


def _requirement(wheel: Path) -> str:
    with ZipFile(wheel) as archive:
        (name,) = [
            path
            for path in archive.namelist()
            if path.count("/") == 1 and path.endswith(".dist-info/METADATA")
        ]
        package = BytesParser().parsebytes(archive.read(name))
    return f"{package['Name']}=={package['Version']} --hash=sha256:{sha256(wheel)}"


def _mismatch(wheel: Path, target: str, script: Path, work: Path, result: Path) -> None:
    """Probe incompatible registration in an isolated, disposable installation."""
    other = {"cu126": "cu130", "cu130": "cu126"}[target]
    prefix = work / "mismatch"
    venv.create(prefix, with_pip=True)
    cmd = [prefix / "bin" / "python", "-I"]
    subprocess.run(
        [*cmd, "-m", "pip", "install", torch_requirement(other)],
        cwd=work,
        check=True,
    )
    subprocess.run(
        [*cmd, "-m", "pip", "install", "--no-deps", wheel],
        cwd=work,
        check=True,
    )
    subprocess.run([*cmd, script, "--mismatch"], cwd=work, check=True)
    (result / "mismatch.json").write_text(json.dumps({"rejected": other}))


def _default(wheel: Path, inputs: list[str], work: Path, record: dict) -> None:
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
    checks = Path("tests/integration/packaging/wheel").resolve()
    workloads = ["water"]
    if record["target"] != "portable":
        workloads.append("cuda")
    runtime = Path("tools/ci/packages/verify_runtime.py").resolve()
    result = Path("evidence")
    result.mkdir()
    shutil.copyfile(requirements, result / "requirements.txt")
    if record["target"] != "portable":
        checked_torch(record, wheels)
        (result / "torch.txt").write_text(record["torch"])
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
            [*cmd, runtime, os.environ["TARGET"], (result / f"{name}.json").resolve()],
            cwd=work,
            env=env,
            check=True,
        )
        for workload in workloads:
            directory = work / workload
            arguments = ["--work-dir", directory]
            if name == "offline":
                arguments.append("--offline")
            subprocess.run(
                [*cmd, checks / f"check_{workload}.py", *arguments],
                cwd=work,
                env=env,
                check=True,
            )
            shutil.copyfile(
                directory / f"{name}.json", result / f"{workload}-{name}.json"
            )
        if name == "default" and sys.platform == "linux":
            shutil.copyfile(
                work / "water/dpa4c/water/model.ckpt-2.pt", result / "model.ckpt-2.pt"
            )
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
                    "tools/ci/testing/check_reports.py",
                    "--strict",
                    "--count",
                    str(len(WINDOWS_CASES)),
                    "evidence/windows.xml",
                ],
                env=env,
                check=True,
            )
        shutil.rmtree(prefix)
    if record["target"] != "portable":
        _mismatch(wheel, record["target"], checks / "check_cuda.py", work, result)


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
    if args.target in {"cu126", "cu130"}:
        dependencies.append(str(checked_torch(record, Path("torch-wheel"))))
    elif args.target != "portable":
        dependencies.append(torch_requirement(args.target))
    elif args.consumer == "compiled":
        dependencies.append(torch_requirement("cu130"))
    elif args.consumer != "default":
        dependencies.append(torch_requirement("native-cpu"))
    if args.consumer == "default":
        with TemporaryDirectory() as temporary:
            _default(wheel, [*dependencies, str(wheel)], Path(temporary), record)
        return

    consumer = args.consumer
    extras = []
    if consumer not in {"c", "cpu-api", "mpi-client", "water", "freeze"}:
        extras.append("test")
    if consumer in {"scientific", "distributed", "neighbors", "ipi"}:
        extras.append("ase")
    if consumer in {"scientific", "distributed"}:
        extras.append("tensorboard")
    if consumer == "applications" or (
        consumer == "scientific" and args.target == "portable"
    ):
        extras.append("rdkit")
    if consumer == "applications":
        extras.extend(["dpa-adapt", "xlsx"])
    if consumer == "ipi":
        extras.append("ipi")
    if (
        consumer == "neighbors"
        or (consumer == "scientific" and args.target == "native-cpu")
        or (consumer == "distributed" and os.environ["DEVICE"] == "cuda")
    ):
        extras.append("nvalchemi")
    if consumer in ("mpi", "lammps"):
        dependencies.extend(["--group", "mpi"])
    if consumer in ("mpi", "mpi-client", "lammps"):
        dependencies.append("mpich")
    if args.target == "cuda-wide" or consumer in (
        "c",
        "cpu-api",
        "cuda-api",
        "ipi",
        "mpi-client",
        "lammps",
        "water",
    ):
        dependencies.append("cmake>=3.25.2")
    groups = f"[{','.join(extras)}]" if extras else ""
    dependencies.append(f"deepmd-kit{groups} @ {wheel.as_uri()}")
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
        [sys.executable, "-I", "tools/ci/packages/verify_runtime.py", args.target],
        check=True,
    )
    with Path(os.environ["GITHUB_ENV"]).open("a") as stream:
        stream.write(f"WHEEL={wheel}\n")
        stream.write(f"MPI_HOME={sys.prefix}\n")
        torch_root = metadata.distribution("torch").locate_file("torch").resolve()
        stream.write(f"TORCH_ROOT={torch_root}\n")


if __name__ == "__main__":
    main()
