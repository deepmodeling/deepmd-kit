# SPDX-License-Identifier: LGPL-3.0-or-later
"""Verify the relocated SDK loaded by each native Linux client."""

import json
import os
import sys
from collections import (
    Counter,
)
from pathlib import (
    Path,
)

from tools.ci.testing.check_reports import (
    native_cases,
)
from tools.release.check_batch import (
    sha256,
)


def required_clients(client: str, target: str) -> Counter[str]:
    """Return the minimum number of processes loading the SDK per executable."""
    if client in {"cpu-api", "cuda-api"}:
        cases = native_cases(cuda=client == "cuda-api", programs=client == "cpu-api")
        return Counter(case.replace("api.", "test_") for case in cases)
    if client == "water" and target != "portable":
        return Counter(deepmd_cuda_consumer=1)
    if client == "lammps" and target == "portable":
        return Counter({"dpplugin.so": 1, "test_submission": 2})
    return Counter(
        {
            "water": {"infer_water_c": 1, "infer_water_hpp": 1, "infer_water_nlist": 1},
            "mpi-client": {"deepmd_mpi_consumer": 4},
            "lammps": {"dpplugin.so": 1},
            "c": {"deepmd_c_consumer": 1},
            "ipi": {"dp_ipi": 1},
        }[client]
    )


def verify_loads(
    traces: Path,
    library: Path,
    executables: Counter[str],
) -> Counter[str]:
    """Check the loader's actual initialization records for each client process.

    The Linux loader writes one trace per PID. Python reference calculations
    can load a wheel in a separate process. Inspect the named executables or,
    for LAMMPS, every process initializing the external pair plugin.
    """
    clients = Counter()
    for trace in traces.glob("loaded.*"):
        program = None
        libraries = set()
        for line in trace.read_text().splitlines():
            event = line.partition(":")[2].strip()
            if event.startswith("initialize program: "):
                program = Path(event.removeprefix("initialize program: ")).name
            elif event.startswith("calling init: "):
                libraries.add(Path(event.removeprefix("calling init: ")))
        plugins = {
            p.resolve()
            for p in libraries
            if p.name in {"dpplugin.so", "libdeepmd_lmp.so"}
        }
        if plugins:
            plugin = Path(os.environ["LAMMPS_PLUGIN_PATH"], "dpplugin.so")
            if plugins != {plugin.resolve()}:
                raise ValueError(f"Expected {plugin}, loaded {plugins}")
            program = "dpplugin.so"
        if program not in executables:
            continue
        loaded = {p.resolve() for p in libraries if p.name == "libdeepmd.so"}
        if loaded != {library.resolve()}:
            raise ValueError(f"{program}: expected {library}, loaded {loaded}")
        clients[program] += 1
    if missing := executables - clients:
        raise ValueError(f"Missing SDK loader records for {missing}")
    return clients


def main() -> None:
    traces, name = sys.argv[1:]
    library = Path("sdk/lib/libdeepmd.so")
    required = required_clients(name, os.environ["TARGET"])
    clients = verify_loads(Path(traces), library, required)
    path = Path("evidence")
    path.mkdir(exist_ok=True)
    (path / "loaded.json").write_text(
        json.dumps({"sha256": sha256(library), "clients": clients})
    )


if __name__ == "__main__":
    main()
