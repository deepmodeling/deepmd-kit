#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Export DPA1 native fixtures with dense and graph neighbor inputs.

The dense model has two attention layers. The graph model has none.
A separate dense export of the graph model supplies atomic energies,
forces and virials for the native graph tests at non-binding selection.
"""

import copy
import os

import numpy as np
from gen_common import (
    model_record,
    prepare_runtime,
    six_atom_inputs,
    write_dpa_reference,
    write_expected_ref,
)


def dpa1_config(*, attn_layer: int) -> dict:
    """Return the shared native DPA1 configuration for a given attention depth."""
    return {
        "type_map": ["O", "H"],
        "descriptor": {
            "type": "se_atten",
            "sel": 30,
            "rcut_smth": 2.0,
            "rcut": 6.0,
            "neuron": [2, 4, 8],
            "axis_neuron": 4,
            "attn": 5,
            "attn_layer": attn_layer,
            "attn_dotr": True,
            "attn_mask": False,
            "activation_function": "tanh",
            "scaling_factor": 1.0,
            "normalize": True,
            "temperature": 1.0,
            "type_one_side": True,
            "seed": 1,
        },
        "fitting_net": {
            "neuron": [5, 5, 5],
            "resnet_dt": True,
            "seed": 1,
        },
    }


def main() -> None:
    prepare_runtime()

    from deepmd.pt_expt.export.serialization import (
        deserialize_to_file,
    )

    base_dir = os.path.dirname(__file__)
    config = dpa1_config(attn_layer=2)

    pt2_path = os.path.join(base_dir, "deeppot_dpa1.pt2")
    print(f"Exporting to {pt2_path} ...")  # noqa: T201
    deserialize_to_file(
        pt2_path, model_record(config), do_atomic_virial=True, lower_kind="nlist"
    )

    from deepmd.infer import (
        DeepPot,
    )

    write_dpa_reference(pt2_path, "dpa1")
    coord, box, atype = six_atom_inputs()

    # ============================================================
    # Section B: graph-eligible DPA1 (attn_layer=0) model
    # ============================================================
    # Dense smooth attention includes the vacant slots in its normalization.
    # With attention disabled, both paths sum exactly the same physical pairs.
    graph_config = dpa1_config(attn_layer=0)

    print("\n---- Building graph-eligible DPA1 (attn_layer=0) ----")  # noqa: T201

    data_g = model_record(graph_config)

    # ---- B.2  Compute reference via nlist .pt2 (independent of graph path) ----
    # The reference for deeppot_dpa1_graph.expected comes from the NLIST .pt2
    # (dense-quartet forward), NOT the graph .pt2.  This ensures the C++ gtest
    # (B2.5) independently validates the graph AOTI path against a known-good
    # nlist evaluation.
    #
    # The nlist .pt2 is also PERSISTED (deeppot_dpa1_graph_nlist_ref.pt2): the
    # C++ gtest loads it alongside the graph .pt2 to cross-check graph≈dense at
    # 1e-9 on arbitrary system sizes (dynamic-edge-axis cases) without baking a
    # second reference block into the .expected sidecar.  Same weights as the
    # graph model, so at non-binding sel the two paths must agree.
    nlist_ref_pt2 = os.path.join(base_dir, "deeppot_dpa1_graph_nlist_ref.pt2")
    print(f"Exporting reference nlist .pt2 to {nlist_ref_pt2} ...")  # noqa: T201
    deserialize_to_file(
        nlist_ref_pt2,
        copy.deepcopy(data_g),
        do_atomic_virial=True,
        lower_kind="nlist",  # independent: dense nlist, NOT graph
    )
    dp_nlist_ref = DeepPot(nlist_ref_pt2)

    # PBC reference from nlist path
    e_r1, f_r1, v_r1, ae_r1, av_r1 = dp_nlist_ref.eval(coord, box, atype, atomic=True)
    # NoPBC reference from nlist path
    e_rnp, f_rnp, v_rnp, ae_rnp, av_rnp = dp_nlist_ref.eval(
        coord, None, atype, atomic=True
    )

    print(f"Nlist ref PBC energy: {e_r1[0, 0]:.18e}")  # noqa: T201
    print(f"Nlist ref NoPBC energy: {e_rnp[0, 0]:.18e}")  # noqa: T201
    max_ref_force_pbc = float(np.max(np.abs(f_r1)))
    max_ref_force_nopbc = float(np.max(np.abs(f_rnp)))
    print(f"Nlist ref PBC max |force|: {max_ref_force_pbc:.6e}")  # noqa: T201
    print(f"Nlist ref NoPBC max |force|: {max_ref_force_nopbc:.6e}")  # noqa: T201
    if max_ref_force_pbc < 1e-10:
        raise RuntimeError(
            f"Graph model nlist-ref forces are degenerate "
            f"(max={max_ref_force_pbc:.2e}); weights may need perturbation."
        )

    # ---- B.3  Write sidecar reference file ----
    graph_ref_path = os.path.join(base_dir, "deeppot_dpa1_graph.expected")
    write_expected_ref(
        graph_ref_path,
        sections={
            "pbc": {
                "expected_e": ae_r1[0, :, 0],
                "expected_f": f_r1[0],
                "expected_v": av_r1[0],
            },
            "nopbc": {
                "expected_e": ae_rnp[0, :, 0],
                "expected_f": f_rnp[0],
                "expected_v": av_rnp[0],
            },
        },
        source_script="source/tests/infer/gen_dpa1.py",
    )
    print(f"Wrote {graph_ref_path}")  # noqa: T201

    # ---- B.4  Export graph-form .pt2 ----
    graph_pt2_path = os.path.join(base_dir, "deeppot_dpa1_graph.pt2")
    print(f"Exporting to {graph_pt2_path} (lower_kind='graph') ...")  # noqa: T201
    deserialize_to_file(
        graph_pt2_path,
        copy.deepcopy(data_g),
        do_atomic_virial=True,
        lower_kind="graph",
    )
    print("Graph .pt2 export done.")  # noqa: T201

    # ---- B.5  Sanity-check: graph .pt2 vs nlist reference ----
    # Both use the SAME weights; at non-binding sel the math is equivalent.
    # Verifies that the traced graph and its edge derivatives match
    # the nlist forward for this concrete system.
    dp_graph = DeepPot(graph_pt2_path)

    # PBC sanity check
    e_g1, f_g1, v_g1, ae_g1, av_g1 = dp_graph.eval(coord, box, atype, atomic=True)
    force_diff_pbc = float(np.max(np.abs(f_g1[0] - f_r1[0])))
    print(  # noqa: T201
        f"Graph .pt2 vs nlist ref PBC force max diff: {force_diff_pbc:.2e}"
    )
    if force_diff_pbc > 1e-5:
        raise RuntimeError(
            f"BLOCKED: graph .pt2 PBC force differs from nlist reference by "
            f"{force_diff_pbc:.2e} (threshold 1e-5)."
        )

    # NoPBC sanity check
    e_gnp, f_gnp, v_gnp, ae_gnp, av_gnp = dp_graph.eval(coord, None, atype, atomic=True)
    force_diff_nopbc = float(np.max(np.abs(f_gnp[0] - f_rnp[0])))
    print(  # noqa: T201
        f"Graph .pt2 vs nlist ref NoPBC force max diff: {force_diff_nopbc:.2e}"
    )
    if force_diff_nopbc > 1e-5:
        raise RuntimeError(
            f"BLOCKED: graph .pt2 NoPBC force differs from nlist reference by "
            f"{force_diff_nopbc:.2e} (threshold 1e-5)."
        )

    print("\nAll graph sanity checks passed.")  # noqa: T201

    # ============================================================
    # Section C: graph-eligible DPA1 with numb_aparam=2
    # ============================================================
    # Distinct per-COMPONENT aparam values: the C++ graph route once
    # under-sized the selected aparam buffer (select_real_atoms_coord
    # missing the daparam factor) and the broadcasting ``copy_`` then
    # smeared column 0 over all columns -- silent result corruption that a
    # numb_aparam=1 fixture can never expose.  The C++ gtest
    # (test_deeppot_dpa1_graph_aparam_ptexpt.cc) feeds the same aparam
    # values and compares against the independent nlist reference below.
    aparam_config = copy.deepcopy(graph_config)
    aparam_config["fitting_net"] = {
        **graph_config["fitting_net"],
        "numb_aparam": 2,
    }

    print(  # noqa: T201
        "\n---- Building graph-eligible DPA1 (attn_layer=0, numb_aparam=2) ----"
    )
    data_a = model_record(aparam_config)

    # Distinct per-atom, per-component values -- MUST match the C++ gtest.
    aparam_vals = (np.arange(1, 13, dtype=np.float64) * 0.1).reshape(1, 6, 2)

    # ---- C.1  Independent nlist reference (same weights, dense path) ----
    # This oracle is consumed only here, never by a C++/LAMMPS loader. Keep
    # the full exported dense forward/derivatives without compiling an AOTI
    # package; the graph aparam artifact below still exercises native AOTI.
    aparam_nlist_ref_pt2 = os.path.join(
        base_dir, "deeppot_dpa1_graph_aparam_nlist_ref.pte"
    )
    print(f"Exporting reference nlist .pte to {aparam_nlist_ref_pt2} ...")  # noqa: T201
    deserialize_to_file(
        aparam_nlist_ref_pt2,
        copy.deepcopy(data_a),
        do_atomic_virial=True,
        lower_kind="nlist",
    )
    dp_ar = DeepPot(aparam_nlist_ref_pt2)
    e_a1, f_a1, v_a1, ae_a1, av_a1 = dp_ar.eval(
        coord, box, atype, atomic=True, aparam=aparam_vals
    )
    e_anp, f_anp, v_anp, ae_anp, av_anp = dp_ar.eval(
        coord, None, atype, atomic=True, aparam=aparam_vals
    )
    print(f"Aparam nlist ref PBC energy: {e_a1[0, 0]:.18e}")  # noqa: T201

    # Anti-vacuity: swapping the two aparam COLUMNS must change the energy,
    # otherwise this fixture cannot catch column-broadcast corruption.
    aparam_swapped = aparam_vals[..., ::-1].copy()
    e_sw = dp_ar.eval(coord, box, atype, atomic=False, aparam=aparam_swapped)[0]
    col_sensitivity = abs(float(e_sw[0, 0]) - float(e_a1[0, 0]))
    print(f"Aparam column-swap energy shift: {col_sensitivity:.6e}")  # noqa: T201
    if col_sensitivity < 1e-10:
        raise RuntimeError(
            "aparam columns are degenerate (swap shift "
            f"{col_sensitivity:.2e}); the fixture cannot expose "
            "column-broadcast bugs."
        )

    # ---- C.2  Sidecar reference file ----
    aparam_ref_path = os.path.join(base_dir, "deeppot_dpa1_graph_aparam.expected")
    write_expected_ref(
        aparam_ref_path,
        sections={
            "pbc": {
                "expected_e": ae_a1[0, :, 0],
                "expected_f": f_a1[0],
                "expected_v": av_a1[0],
            },
            "nopbc": {
                "expected_e": ae_anp[0, :, 0],
                "expected_f": f_anp[0],
                "expected_v": av_anp[0],
            },
        },
        source_script="source/tests/infer/gen_dpa1.py",
    )
    print(f"Wrote {aparam_ref_path}")  # noqa: T201

    # ---- C.3  Export graph-form .pt2 and sanity-check vs nlist ref ----
    aparam_graph_pt2 = os.path.join(base_dir, "deeppot_dpa1_graph_aparam.pt2")
    print(f"Exporting to {aparam_graph_pt2} (lower_kind='graph') ...")  # noqa: T201
    deserialize_to_file(
        aparam_graph_pt2,
        copy.deepcopy(data_a),
        do_atomic_virial=True,
        lower_kind="graph",
    )
    dp_ag = DeepPot(aparam_graph_pt2)
    e_ag, f_ag, v_ag = dp_ag.eval(coord, box, atype, atomic=False, aparam=aparam_vals)[
        :3
    ]
    aparam_force_diff = float(np.max(np.abs(f_ag[0] - f_a1[0])))
    print(  # noqa: T201
        f"Aparam graph .pt2 vs nlist ref PBC force max diff: {aparam_force_diff:.2e}"
    )
    if aparam_force_diff > 1e-5:
        raise RuntimeError(
            f"BLOCKED: aparam graph .pt2 PBC force differs from nlist "
            f"reference by {aparam_force_diff:.2e} (threshold 1e-5)."
        )

    print("\nDone!")  # noqa: T201


if __name__ == "__main__":
    main()
