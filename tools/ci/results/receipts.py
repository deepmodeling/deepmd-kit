# SPDX-License-Identifier: LGPL-3.0-or-later
"""Record and check installed artifacts used by independent consumers."""

import argparse
import hashlib
import json
import os
import re
from collections import (
    Counter,
)
from pathlib import (
    Path,
)

from tools.ci.clients.loader import (
    required_clients,
)
from tools.ci.clients.programs import (
    manifest,
)
from tools.ci.scheduling.plan import (
    program_groups,
)
from tools.ci.testing.verify_suite import (
    digest,
    verify_suite,
)
from tools.release.check_batch import (
    sha256,
)

_PLATFORMS = {
    "install-ubuntu-22.04": ("linux", "x86_64"),
    "install-windows-2022": ("win32", "amd64"),
    "install-macos-15": ("darwin", "arm64"),
    "source-arm64": ("linux", "aarch64"),
}


def _source_distribution(target: str, name: str) -> bool:
    return target == "portable" and name in ("sdk", "source-arm64")


def _sdk_identity() -> dict[str, str]:
    """Check both the linked image and the complete installed SDK contents."""
    sdk = Path("sdk")
    native = json.loads((sdk / "share/deepmd/native.json").read_bytes())
    files = {
        path.relative_to(sdk).as_posix(): sha256(path)
        for path in sdk.rglob("*")
        if path.is_file()
    }
    return {
        "library": files["lib/libdeepmd.so"],
        "build_id": native["build_id"],
        "sdk": digest(files),
    }


def record_consumer(plan: dict, name: str) -> None:
    """Bind successful independent installation and host jobs to their inputs."""
    target = os.environ["TARGET"]
    if name not in plan["targets"][target]["consumers"]:
        raise ValueError(f"Unplanned consumer {target}/{name}")
    path = Path("evidence")
    path.mkdir(exist_ok=True)
    # The standalone SDK starts from the sdist in parallel with the portable
    # wheel. An NVIDIA SDK and its wheel come from the same native build.
    root = Path("source" if _source_distribution(target, name) else "dist")
    candidate = json.loads((root / "artifact.json").read_bytes())
    record = {
        "consumer": name,
        "target": target,
        "plan": digest(plan),
        "sha256": sha256(root / candidate["filename"]),
    }
    if name == "sdk" or name in plan["targets"][target]["clients"]:
        record.update(_sdk_identity())
        if name != "sdk":
            record["loaded"] = json.loads((path / "loaded.json").read_bytes())
    if name == "water":
        record["checkpoint"] = sha256(Path("water/model.ckpt-2.pt"))
        record["program"] = sha256(Path("water/model.pt2"))
    if name == "install-ubuntu-22.04":
        record["checkpoint"] = sha256(path / "model.ckpt-2.pt")
    if name.startswith("freeze-"):
        group = name.removeprefix("freeze-")
        record["models"] = sha256(Path("models", f"{group}.sha256"))
    elif groups := program_groups(name, target):
        record["models"] = {
            group: sha256(Path("models", f"{group}.sha256")) for group in groups
        }
    if name in _PLATFORMS:
        label = "source" if name == "source-arm64" else "default"
        record["runtime"] = json.loads((path / f"{label}.json").read_bytes())
    if name.startswith("install-"):
        if target != "portable":
            record["torch"] = (path / "torch.txt").read_text()
        record["dependencies"] = sha256(path / "requirements.txt")
    (path / "receipt.json").write_text(json.dumps(record))


def _verify_mpi(plan: dict, artifact: dict, directory: Path) -> None:
    """Require one successful selection and execution on every rank."""
    ranks = [directory / f"rank-{rank}" for rank in range(1, 4)]
    if set(directory.glob("rank-*")) != set(ranks):
        raise ValueError("Expected MPI ranks 0 to 3")
    selections = set()
    collections = set()
    for rank in (directory, *ranks):
        assignment = json.loads((rank / "assignment.json").read_bytes())
        (path,) = rank.glob("report-*.json")
        report = json.loads(path.read_bytes())
        if assignment["suite"] != "mpi":
            raise ValueError(f"{rank}: missing MPI suite")
        verify_suite(plan, artifact, assignment, [report])
        selections.add(tuple(report["selected"]))
        collections.add(assignment["collection"])
    if len(selections) != 1 or len(collections) != 4:
        raise ValueError("MPI ranks have different selections or duplicate reports")


def check_replay(directory: Path, receipt: dict, targets: dict) -> None:
    """Require the original weights and matching default and offline results."""
    name = receipt["target"]

    def replay(workload: str) -> dict:
        first = json.loads((directory / f"{workload}-default.json").read_bytes())
        repeat = json.loads((directory / f"{workload}-offline.json").read_bytes())
        if not first or first != repeat:
            raise ValueError(f"{name}: inconsistent {workload} replay")
        return first

    water = replay("water")["checkpoints"]
    if set(water) != {"dpa4c", "dpa4.5"} or any(
        not re.fullmatch("[0-9a-f]{64}", value) for value in water.values()
    ):
        raise ValueError(f"{name}: incomplete water checkpoints")
    if receipt["consumer"] == "install-ubuntu-22.04" and (
        water["dpa4c"] != receipt["checkpoint"]
        or water["dpa4c"] != sha256(directory / "model.ckpt-2.pt")
    ):
        raise ValueError(f"{name}: water replay used a different checkpoint")
    if name == "portable":
        return
    target = targets[name]["build"]
    cuda = replay("cuda")
    major, minor = cuda["capability"]
    if (
        cuda["torch"] != target["torch"]
        or not cuda["device"]
        or not cuda["warp"]
        or cuda["driver"] <= 0
        or 10 * major + minor not in target["architectures"]
        or not re.fullmatch("[0-9a-f]{64}", cuda["checkpoint"])
        or not cuda["kernels"]
        or set(cuda["search"]) != {"vesin", "nv"}
    ):
        raise ValueError(f"{name}: incomplete accelerator replay")
    mismatch = json.loads((directory / "mismatch.json").read_bytes())
    other = {"cu126": "cu130", "cu130": "cu126"}[name]
    alternate = targets[other]["build"]
    rejection = (
        f"requires PyTorch {target['torch']} (CUDA {target['cuda']}), "
        f"found {alternate['torch']} (CUDA {alternate['cuda']})."
    )
    if (
        mismatch.get("rejected") != other
        or mismatch.get("required") != target["torch"]
        or mismatch.get("actual") != alternate["torch"]
        or mismatch.get("abi") != receipt["runtime"]["abi"]
        or mismatch.get("registered") != []
        or not mismatch.get("error", "").endswith(rejection)
    ):
        raise ValueError(f"{name}: missing incompatible PyTorch check")


def read_receipts(directory: Path, artifacts: dict, plan: dict) -> list[dict]:
    receipts = []
    owners = set()
    for path in sorted(directory.glob("*/receipt.json")):
        receipt = json.loads(path.read_bytes())
        target = receipt["target"]
        if receipt["consumer"].startswith("freeze-"):
            files = json.loads(path.with_name("programs.json").read_bytes())["files"]
            if (
                not files
                or hashlib.sha256(manifest(files)).hexdigest() != receipt["models"]
            ):
                raise ValueError(f"{target}: incorrect deployment file manifest")
            for name in files:
                if (target, name) in owners:
                    raise ValueError(f"{target}: duplicate producer for {name}")
                owners.add((target, name))
        if receipt["consumer"] == "mpi":
            _verify_mpi(plan, artifacts[target], path.parent)
        if receipt["consumer"].startswith("install-"):
            check_replay(path.parent, receipt, plan["targets"])
            requirements = path.with_name("requirements.txt")
            if sha256(requirements) != receipt["dependencies"]:
                raise ValueError(f"{target}: changed installation requirements")
            lines = requirements.read_text().splitlines()
            runtime = receipt.get("runtime")
            if not runtime or runtime != json.loads(
                path.with_name("offline.json").read_bytes()
            ):
                raise ValueError(f"{target}: default and offline environments differ")
            torch = f"torch=={runtime['torch']} --hash=sha256:"
            if not any(line.startswith(torch) for line in lines):
                raise ValueError(f"{target}: unexpected installed Torch version")
            record = artifacts[target]
            required = (
                f"deepmd-kit=={record['version']} --hash=sha256:{record['sha256']}"
            )
            if lines.count(required) != 1:
                raise ValueError(
                    f"{target}: offline installation used a different wheel"
                )
            if target != "portable":
                if runtime["abi"] != record["native"]["abi"]:
                    raise ValueError(f"{target}: installed ABI differs from the build")
                if record["torch"] != receipt["torch"]:
                    raise ValueError(f"{target}: PyTorch differs from the wheel build")
                checksum = receipt["torch"].partition("#sha256=")[2]
                torch = f"torch=={record['native']['torch_version']} --hash=sha256:{checksum}"
                if lines.count(torch) != 1:
                    raise ValueError(f"{target}: unexpected PyTorch wheel")
        receipts.append(receipt)
    return receipts


def check_consumers(
    plan: dict, artifacts: dict, receipts: list[dict], assignments: list[dict]
) -> None:
    expected = {
        (target, consumer)
        for target, spec in plan["targets"].items()
        for consumer in spec["consumers"]
    }
    if Counter((r["target"], r["consumer"]) for r in receipts) != Counter(expected):
        raise ValueError(
            f"Missing or duplicate consumer evidence, expected {sorted(expected)}"
        )
    index = {(r["target"], r["consumer"]): r for r in receipts}
    for assignment in assignments:
        target = assignment["target"]
        if "cuda" not in plan["targets"][target].get("build", {}):
            continue
        install = index[target, "install-ubuntu-22.04"]
        version = artifacts[target]["native"]["torch_version"]
        checksum = install["torch"].partition("#sha256=")[2]
        environment = assignment["environment"]
        if (
            environment["dependencies"].get("torch") != version
            or environment["dependency_hashes"].get("torch") != checksum
        ):
            raise ValueError(
                f"{target}/{assignment['suite']}: PyTorch differs from the installed distribution"
            )
    for (target, name), receipt in index.items():
        source = "sdist" if _source_distribution(target, name) else target
        if (
            receipt["plan"] != digest(plan)
            or receipt["sha256"] != artifacts[source]["sha256"]
        ):
            raise ValueError(f"{target}/{name}: different plan or distribution")
        if name in _PLATFORMS:
            runtime = receipt.get("runtime", {})
            actual = (runtime.get("system"), runtime.get("machine"))
            if (
                actual != _PLATFORMS[name]
                or runtime.get("version") != artifacts[source]["version"]
            ):
                raise ValueError(
                    f"{target}/{name}: incorrect installed environment {runtime}"
                )
        if name == "sdk" and target != "portable":
            if receipt["build_id"] != artifacts[target]["native"]["build_id"]:
                raise ValueError(f"{target}: SDK differs from the wheel build")
        if name in plan["targets"][target]["clients"]:
            sdk = index[target, "sdk"]
            if any(receipt[key] != sdk[key] for key in ("sdk", "library", "build_id")):
                raise ValueError(f"{target}/{name}: different installed SDK")
            loaded = receipt["loaded"]
            missing = required_clients(name, target) - Counter(loaded["clients"])
            if missing or loaded["sha256"] != sdk["library"]:
                raise ValueError(f"{target}/{name}: wrong SDK library loaded")
            if name == "water":
                if not re.fullmatch("[0-9a-f]{64}", receipt.get("program") or ""):
                    raise ValueError(f"{target}: missing water program digest")
                if (
                    receipt["checkpoint"]
                    != index[target, "install-ubuntu-22.04"]["checkpoint"]
                ):
                    raise ValueError(
                        f"{target}: water checkpoint differs from the installed example"
                    )
            if groups := program_groups(name, target):
                expected_models = {
                    group: index[target, f"freeze-{group}"]["models"]
                    for group in groups
                }
                if receipt["models"] != expected_models:
                    raise ValueError(f"{target}/{name}: different deployed models")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("consumer")
    args = parser.parse_args()
    record_consumer(json.loads(Path("plan.json").read_bytes()), args.consumer)
