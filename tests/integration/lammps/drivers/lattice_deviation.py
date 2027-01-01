# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare single-model observables with an ensemble in metal units.

The single point records the driving observables and the extent of every domain.
Trajectory runs measure deviation every step or every second step through
migration, neighbor rebuilds and a timestep reset. Rank zero writes the
deviations and, for the every-step run, the atomic ownership counts.
"""

from __future__ import (
    annotations,
)

import argparse
import json
from contextlib import (
    contextmanager,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
)

import numpy as np
from mpi4py import (
    MPI,
)

from tests.integration.lammps.drivers.session import (
    LammpsRuntime,
)
from tests.integration.lammps.fixtures.constants import (
    HBAR_METAL,
)
from tests.integration.lammps.fixtures.pair import (
    centroid_virials,
    gather,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    from lammps import (
        lammps,
    )


class _Session:
    """LAMMPS instances of one pair style, which share one Kokkos runtime."""

    def __init__(self, args: argparse.Namespace, runtime: LammpsRuntime) -> None:
        self.args = args
        self.kokkos = runtime.devices is not None
        self.magnetic = args.style in ("dpa4spin", "dpa4spin/kk")
        self.runtime = runtime

    @contextmanager
    def open(self, pair_style: str, data: Path) -> Iterator[lammps]:
        """Open an instance whose pair style evaluates ``pair_style``."""
        with self.runtime.open() as lmp:
            self._setup(lmp, pair_style, data)
            yield lmp

    def _setup(self, lmp: lammps, pair_style: str, data: Path) -> None:
        """Read the system and define the pair style of an instance."""
        suffix = "/kk" if self.kokkos else ""
        atom_style = "spin" if self.magnetic else "atomic"
        masses = ("58.6934", "15.9994") if self.magnetic else ("16", "2")
        for command in (
            "units metal",
            f"processors {MPI.COMM_WORLD.size} 1 1",
            f"atom_style {atom_style}{suffix}",
            "atom_modify map yes",
            f"read_data {data.resolve()}",
            f"run_style verlet{suffix}",
            f"mass 1 {masses[0]}",
            f"mass 2 {masses[1]}",
            f"pair_style {self.args.style} {pair_style}",
            "pair_coeff * *",
            "neighbor 1.0 bin",
            "neigh_modify every 3 delay 0 check no",
            "timestep 0.0005",
        ):
            lmp.command(command)
        assert lmp.extract_global("pair_style") == self.args.style
        if self.magnetic:
            lmp.command("compute fmprop all property/atom fmx fmy fmz")
            lmp.command("compute moment all property/atom sp")

    def _outputs(self, lmp: lammps) -> dict:
        result = {"energy": lmp.get_thermo("pe"), "force": gather(lmp, "f", 3).tolist()}
        if self.magnetic:
            # The pair style stores |m|/hbar times -dE/dS, whereas the
            # deviation is that of -dE/dS, the output of the models.
            moment = gather(lmp, "c_moment", 1)[:, 0]
            assert np.all(moment > 0), "the fixture supplies nonzero moments"
            magnetic = gather(lmp, "c_fmprop", 3)
            gradient = magnetic * (HBAR_METAL / moment)[:, None]
            result["magnetic_force"] = gradient.tolist()
            result["magnetic_sites"] = (
                np.asarray(lmp.gather_atoms("type", 0, 1)) == 1
            ).tolist()
        return result

    def single(self, model: Path, data: Path) -> dict:
        """Evaluate one model in a fresh instance at the given coordinates."""
        with self.open(str(model.resolve()), data) as lmp:
            lmp.command("compute vatom all centroid/stress/atom NULL pair")
            lmp.command("run 0")
            return {
                **self._outputs(lmp),
                "virial": centroid_virials(lmp, "c_vatom").sum(axis=0).tolist(),
            }

    def ensemble(self, out_file: Path, out_freq: int, nsteps: int) -> dict:
        """Run the ensemble of both models and read its deviation file."""
        models = " ".join(str(model.resolve()) for model in self.args.models)
        comm = MPI.COMM_WORLD
        pair_style = f"{models} out_file {out_file} out_freq {out_freq} atomic"
        final_frame = (
            out_file.with_suffix(".lmp")
            if nsteps and out_freq == 1 and comm.size == 2
            else None
        )
        with self.open(pair_style, self.args.data) as lmp:
            if nsteps > 0:
                # The generic host fix marks every atom array as modified on
                # the host, including magnetic forces. Kokkos NVE
                # modifies only the positions and the velocities.
                suffix = "/kk" if self.kokkos else ""
                lmp.command(f"fix integrate all nve{suffix}")
            else:
                lmp.command("compute p all pressure NULL pair")
                lmp.command("thermo_style custom step pe c_p[*]")
            result = {}
            if nsteps and out_freq == 1:
                result["local_counts"] = [comm.allgather(lmp.extract_setting("nlocal"))]
            lmp.command(f"run {nsteps}")
            if not nsteps:
                atoms = lmp.extract_setting("nlocal") + lmp.extract_setting("nghost")
                result["atom_counts"] = comm.allgather(atoms)
                result.update(self._outputs(lmp))
                pressure = lmp.numpy.extract_compute("p", 0, 1)[:6]
                result["virial"] = (
                    pressure * lmp.get_thermo("vol") / lmp.extract_global("nktv2p")
                ).tolist()
            else:
                if out_freq == 1:
                    result["local_counts"].append(
                        comm.allgather(lmp.extract_setting("nlocal"))
                    )
                lmp.command("run 1")
                lmp.command("reset_timestep 1")
                # Both step and neighbor build count can repeat after a reset.
                # Cross the cutoff to expose stale lists in the secondary models.
                lmp.command("group moved id 1")
                lmp.command("displace_atoms moved move -1.0 2.0 -2.0 units box")
                lmp.command("run 1")
                if final_frame is not None:
                    lmp.command(f"write_data {final_frame} nocoeff")
        if final_frame is not None:
            result["after_reset"] = [
                self.single(model, final_frame) for model in self.args.models
            ]
        # The pair style closes the deviation file with its instance.
        if comm.rank == 0:
            result["rows"] = np.atleast_2d(np.loadtxt(out_file)).tolist()
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--style", required=True)
    parser.add_argument("--models", type=Path, nargs=2, required=True)
    parser.add_argument(
        "--point", action="store_true", help="Run the single point only."
    )
    args = parser.parse_args()
    work = args.output.parent
    with LammpsRuntime(1 if args.style.endswith("/kk") else None) as runtime:
        session = _Session(args, runtime)
        # Every run writes a deviation row at step zero and needs a separate file.
        results = {
            "single": [session.single(model, args.data) for model in args.models],
            "ensemble": session.ensemble(work / "md_single_point.out", 1, 0),
        }
        if not args.point:
            results["every_step"] = session.ensemble(work / "md_every_step.out", 1, 6)
            results["every_second_step"] = session.ensemble(
                work / "md_every_second.out", 2, 6
            )
        if MPI.COMM_WORLD.rank == 0:
            args.output.write_text(json.dumps(results, allow_nan=False))


if __name__ == "__main__":
    main()
