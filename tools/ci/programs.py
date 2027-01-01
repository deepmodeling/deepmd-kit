# SPDX-License-Identifier: LGPL-3.0-or-later
"""Build and verify the deployment programs used by installed clients."""

import json
import os
import subprocess
import sys
from pathlib import (
    Path,
)

from tools.ci.release import (
    sha256,
)

# Keep one writer for each family shared by the standalone SDK and LAMMPS.
# DPA2's three-body compilation runs separately from the cheaper descriptors.
API_GROUPS = {
    "se-tensor": (("sea",), ("tensor",), ("fparam_aparam",), ("chg_spin",)),
    "dpa1": (
        ("dpa1",),
        ("dpa1_pairexcl",),
        ("spin", "--task", "base"),
        ("spin", "--task", "deviation"),
    ),
    "dpa2": (("dpa2",),),
    "dpa3-dpa4": (("dpa3",), ("dpa4",), ("dpa4_zbl",)),
    "native-spin": (("dpa4_spin",), ("dpa4_spin_zbl",), ("dpa4_spin_chgspin",)),
    "long-range": (("dpa4c_long_range", "--task", "graph"),),
}


def _generate(module: str, *options: str) -> None:
    subprocess.run(
        [
            sys.executable,
            "-m",
            f"tests.cases.deployment.generators.gen_{module}",
            *options,
        ],
        check=True,
    )


def _api_group(group: str) -> None:
    for arguments in API_GROUPS[group]:
        _generate(*arguments)


def _domain(path: Path, device: str) -> None:
    subprocess.run(
        [
            sys.executable,
            "tests/integration/packaging/mpi_consumer/make_program.py",
            path,
            "--device",
            device,
        ],
        check=True,
    )


def build(group: str) -> None:
    """Generate the selected programs in isolated processes under a fresh root."""
    models = Path("models")
    models.mkdir()
    os.environ["DEEPMD_TEST_MODEL_DIR"] = str(models.resolve())
    if group == "trained":
        reference = Path("tests/cases/reference/pt_expt/trained.pt")
        program = models / "trained.pt2"
        subprocess.run(["dp", "freeze", "-c", reference, "-o", program], check=True)
        subprocess.run(["dp", "show", program, "deployment"], check=True)
    elif group == "domain":
        _domain(models / "domain.pt2", "cpu")
    elif group == "lammps":
        if os.environ["DEVICE"] == "cuda":
            _domain(models / "domain_cuda.pt2", "cuda")
            for family in API_GROUPS:
                _api_group(family)
            _generate("dpa4c_long_range", "--task", "compressed")
            _generate("dpa4c_canonical")
            _generate("dpa4c_spin")
            _generate("dpa4c_spin_lmp_kokkos")
        _generate("model_devi")
        _generate("dpa4c_spin_lmp")
        _generate("dpa3", "--domain")
        _generate("spin", "--task", "dpa3")
    else:
        _api_group(group)
    record(group)


def manifest(files: dict[str, str]) -> bytes:
    """Encode sorted program and sidecar hashes for sha256sum verification."""
    return "".join(f"{files[name]}  {name}\n" for name in sorted(files)).encode()


def describe(program: Path, device: str) -> dict:
    """Read the program's actual entries without loading its execution runtime."""
    from deepmd.deploy import (
        package,
    )

    info = package.inspect(program)
    if not info.entries or any(entry.device != device for entry in info.entries):
        raise ValueError(f"{program}: expected deployment entries for {device}")
    if program.name in {"domain.pt2", "domain_cuda.pt2"}:
        (entry,) = info.entries
        if entry.layout != "domain" or entry.exchange != {
            "force": "add_to_owners",
            "virial": "frame_sum",
        }:
            raise ValueError(f"{program}: missing domain exchange")
    return {
        "task": info.task,
        "entries": [
            {
                "device": entry.device,
                "layout": entry.layout,
                "boundary": entry.boundary,
                "outputs": [slot.name for slot in entry.outputs],
            }
            for entry in info.entries
        ],
    }


def record(group: str) -> None:
    device = os.environ["DEVICE"]
    models = Path("models")
    files = {
        path.name: sha256(path) for path in sorted(models.iterdir()) if path.is_file()
    }
    programs = {
        name: describe(models / name, device) for name in files if name.endswith(".pt2")
    }
    if not programs:
        raise ValueError(f"{group}: expected at least one deployment program")
    if group == "domain" and "domain.pt2" not in programs:
        raise ValueError("Missing CPU domain program for MPI")
    if group == "lammps" and device == "cuda" and "domain_cuda.pt2" not in programs:
        raise ValueError("Missing CUDA domain program for Kokkos")
    (models / f"{group}.sha256").write_bytes(manifest(files))
    evidence = Path("evidence")
    evidence.mkdir()
    (evidence / "programs.json").write_text(
        json.dumps({"files": files, "programs": programs}, indent=2)
    )


if __name__ == "__main__":
    build(sys.argv[1])
