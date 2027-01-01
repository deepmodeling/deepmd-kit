# SPDX-License-Identifier: LGPL-3.0-or-later
"""Build and verify the deployment programs used by installed clients."""

import json
import os
import subprocess
import sys
from pathlib import (
    Path,
)

from tools.release.check_batch import (
    sha256,
)

# Keep one writer for each family shared by the standalone SDK and LAMMPS.
# DPA2's three-body compilation runs separately from the cheaper descriptors.
API_GROUPS = {
    "se-tensor": (
        ("fixed_weights.se_a",),
        ("fixed_weights.tensor",),
        ("fixed_weights.density",),
        ("fixed_weights.fparam_aparam",),
        ("energy.dpa3_charge_spin",),
    ),
    "dpa1": (
        ("energy.dpa1",),
        ("energy.dpa1_exclusions",),
        ("spin.virtual_spin", "--task", "base"),
        ("spin.virtual_spin", "--task", "deviation"),
    ),
    "dpa2": (("energy.dpa2",),),
    "dpa3-dpa4": (("energy.dpa3",), ("energy.dpa4",), ("energy.dpa4_zbl",)),
    "native-spin": (
        ("spin.dpa4_spin",),
        ("spin.dpa4_spin_zbl",),
        ("spin.dpa4_spin_charge",),
    ),
    "long-range": (("energy.long_range", "--task", "graph"),),
}


def _generate(module: str, *options: str) -> None:
    subprocess.run([sys.executable, "-m", module, *options], check=True)


def build(group: str) -> None:
    """Generate the selected programs in isolated processes under a fresh root."""
    models = Path("models")
    models.mkdir()
    os.environ["DEEPMD_TEST_MODEL_DIR"] = str(models.resolve())
    source = "tests.support.deployment"
    host = "tests.integration.lammps.programs"
    if group == "trained":
        reference = Path("tests/cases/reference/pt_expt/trained.pt")
        program = models / "trained.pt2"
        subprocess.run(["dp", "freeze", "-c", reference, "-o", program], check=True)
        subprocess.run(["dp", "show", program, "deployment"], check=True)
    elif group == "domain":
        _generate(f"{source}.energy.domain", "models/domain.pt2", "--device", "cpu")
    elif group == "lammps" and os.environ["DEVICE"] == "cuda":
        _generate(
            f"{source}.energy.domain", "models/domain_cuda.pt2", "--device", "cuda"
        )
        _generate(f"{source}.energy.dpa4")
        _generate(f"{source}.fixed_weights.tensor")
        _generate(f"{source}.energy.long_range", "--task", "compressed")
        _generate(f"{host}.dpa4c_lattice")
        _generate(f"{host}.dpa4c_spin", "--kokkos")
    elif group == "lammps":
        _generate(f"{host}.deviation")
        _generate(f"{host}.dpa4c_spin")
        _generate(f"{source}.energy.dpa3", "--domain")
        _generate(f"{source}.spin.virtual_spin", "--task", "dpa3")
    else:
        for module, *options in API_GROUPS[group]:
            _generate(f"{source}.{module}", *options)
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
