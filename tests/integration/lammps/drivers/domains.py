# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check Kokkos model extents and ghost recovery on two domains."""

from __future__ import (
    annotations,
)

import argparse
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

from tests.integration.lammps.drivers.graph import (
    graph_instance,
)
from tests.integration.lammps.drivers.session import (
    snapshot,
)
from tests.integration.lammps.fixtures import (
    constants,
)
from tests.integration.lammps.fixtures.pair import (
    CENTROID_ORDER,
    atomic_lammps_commands,
)
from tests.support.deployment.artifacts.expected import (
    read_expected_ref,
)

if TYPE_CHECKING:
    from lammps import (
        lammps,
    )

comm = MPI.COMM_WORLD


def check_domain_rows(lmp: lammps, model: Path, reusable: bool) -> None:
    """Check the force return and the associated node extent on this rank."""
    import torch

    ref = read_expected_ref(model.with_suffix(".expected"))["default_state"]
    lmp.command("unfix 1")  # Keep the reference coordinates through the rebuild.
    lmp.command("compute p all pressure NULL pair")
    lmp.command("thermo_style custom step pe c_p[1] c_p[2] c_p[3] c_p[4] c_p[5] c_p[6]")
    lmp.command("thermo 1")
    for step, command in enumerate(("run 0", "run 1 pre no post no")):
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True
        ) as prof:
            lmp.command(command)
        assert lmp.extract_setting("neigh_ago") == (step if reusable else 0)
        if step == 1:
            assert lmp.get_thermo("nbuild") == int(not reusable)
        nodes = lmp.extract_setting("nlocal") + lmp.extract_setting("nghost")
        padded = (nodes + 255) // 256 * 256
        assert padded > nodes and lmp.extract_setting("nghost") > 0
        expected = nodes if reusable else padded
        if step == 0:
            folded = any(e.name == "deepmd::border_accumulate_" for e in prof.events())
            assert folded == reusable
        # The atype tensor has one entry for each model row supplied by deepmd/kk.
        rows = [
            event.input_shapes[7][0]
            for event in prof.events()
            if event.name == "deepmd::dpa4c_canonical_compress_energy_force"
        ]
        assert rows == [expected], (rows, expected, nodes)
        np.testing.assert_allclose(
            lmp.get_thermo("pe"), ref["expected_e"].sum(), rtol=1e-5, atol=1e-5
        )
        forces = np.array(lmp.gather_atoms("f", 1, 3)).reshape(-1, 3)
        np.testing.assert_allclose(
            forces, ref["expected_f"].reshape(-1, 3), rtol=1e-4, atol=1e-5
        )
        virial = (
            lmp.numpy.extract_compute("p", 0, 1)[:6]
            * lmp.get_thermo("vol")
            / constants.nktv2p
        )
        np.testing.assert_allclose(
            virial,
            ref["expected_tot_v"][list(CENTROID_ORDER[:6])],
            rtol=1e-4,
            atol=1e-5,
        )


def check_ghost_regrowth(lmp: lammps, shift: float) -> None:
    """Compare an interacting pair before and after one ghost leaves and returns."""

    # Each rank owns one atom. Reinitialize with no ghost on the left rank,
    # then restore the pair during a rebuild without another initialization.
    def counts() -> list[tuple[int, int]]:
        return comm.allgather(
            (lmp.extract_setting("nlocal"), lmp.extract_setting("nghost"))
        )

    lmp.command("run 0")
    assert counts() == [(1, 1), (1, 1)]
    coord = np.array(lmp.gather_atoms("x", 1, 3))
    initial = snapshot(lmp, virial=False)
    assert np.max(np.abs(initial["forces"])) > 1e-5
    lmp.command("group right type 2")
    lmp.command(f"displace_atoms right move {shift} 0 0 units box")
    lmp.command(f"velocity right set {-shift / lmp.get_thermo('dt')} 0 0 units box")
    lmp.command("run 0")
    assert counts() == [(1, 0), (1, 1)]
    lmp.command("run 1 pre no post no")
    assert counts() == [(1, 1), (1, 1)]
    np.testing.assert_allclose(lmp.gather_atoms("x", 1, 3), coord, rtol=0, atol=1e-12)
    final = snapshot(lmp, virial=False)
    np.testing.assert_allclose(final["forces"], initial["forces"], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(final["pe"], initial["pe"], rtol=1e-5, atol=1e-5)


def check_collective_reuse(lmp: lammps, retry_at: int | None) -> None:
    """Compare a reused or retried step with a rebuild at the same positions."""
    lmp.command("unfix 1")
    if retry_at is not None:
        lmp.commands_list(
            [
                "neighbor 1.0 bin",
                "group left id 1:64",
                "group right id 65:128",
                # Hold both sheets still before and after the selected step.
                "variable zero equal 0.0",
                f"variable dl equal 0.3*(step>={retry_at})",
                "variable dr equal -v_dl",
                "fix l left move variable v_dl v_zero v_zero NULL NULL NULL units box",
                "fix r right move variable v_dr v_zero v_zero NULL NULL NULL units box",
            ]
        )
    else:
        lmp.command("neighbor 5.0 bin")
    lmp.commands_list(
        [
            "neigh_modify every 128 delay 0 check no",
            "compute p all pressure NULL pair",
            "thermo_style custom step pe c_p[*]",
            "run 0",
        ]
    )

    def evaluate(command: str, age: int) -> dict[str, np.ndarray]:
        lmp.command(command)
        assert lmp.extract_setting("neigh_ago") == age
        fields = snapshot(lmp, virial=False)
        pressure = lmp.numpy.extract_compute("p", 0, 1)[:6]
        fields["virial"] = pressure * lmp.get_thermo("vol") / constants.nktv2p
        assert np.isfinite(fields["virial"]).all()
        return fields

    steps = retry_at or 1
    reused = [evaluate(f"run {steps} pre no post no", steps)]
    if retry_at is not None:
        reused.append(evaluate("run 12 pre no post no", steps + 12))
    rebuilt = evaluate("run 0", 0)
    for frame in reused:
        for field in rebuilt:
            np.testing.assert_allclose(
                frame[field], rebuilt[field], rtol=1e-5, atol=1e-5
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("model", type=Path)
    scenario = parser.add_mutually_exclusive_group(required=True)
    scenario.add_argument("--domain-rows", type=int, choices=(1, 2), metavar="EVERY")
    scenario.add_argument("--ghost-regrowth", type=float, metavar="SHIFT")
    scenario.add_argument("--mixed", action="store_true")
    scenario.add_argument("--retry-at", type=int, choices=(1, 12))
    args = parser.parse_args()
    assert comm.size == 2
    with graph_instance(kokkos=True) as lmp:
        lmp.command("processors 2 1 1")
        lmp.commands_list(
            atomic_lammps_commands(
                args.data,
                boundary="p p p" if args.domain_rows else "f f f",
                atom_map="yes",
                neigh_every=args.domain_rows or 1,
            )
        )
        lmp.command(f"pair_style deepmd/kk {args.model}")
        lmp.command("pair_coeff * *")
        if args.domain_rows:
            check_domain_rows(lmp, args.model, args.domain_rows > 1)
        elif args.mixed or args.retry_at:
            check_collective_reuse(lmp, args.retry_at)
        else:
            check_ghost_regrowth(lmp, args.ghost_regrowth)
    MPI.Finalize()


if __name__ == "__main__":
    main()
