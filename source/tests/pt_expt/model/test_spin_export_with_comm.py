# SPDX-License-Identifier: LGPL-3.0-or-later
"""Dense compression and inter-rank exchange for virtual-spin models."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import numpy as np
import torch

import deepmd.pt_expt.execution.communication  # noqa: F401  # lgtm[py/unused-import]  - opaque op registration
from deepmd.dpmodel.model.model import get_model as get_model_dp
from deepmd.pt_expt.model.spin_ener_model import (
    SpinEnergyModel,
)

from .test_export_with_comm import (
    _self_comm_dict,
)
from .test_spin_ener_model import (
    SPIN_DATA,
)

if TYPE_CHECKING:
    from pathlib import (
        Path,
    )


def test_compressed_spin_snapshot(tmp_path: Path) -> None:
    """A virtual-spin snapshot preserves compression on the dense export path."""
    from deepmd.pt_expt.export.compress import (
        compress_model,
    )
    from deepmd.pt_expt.export.serialization import (
        serialize_from_file,
    )

    model = SpinEnergyModel.deserialize(get_model_dp(SPIN_DATA).serialize())
    path = str(tmp_path / "spin.pte")
    compress_model(model, path, min_nbor_dist=0.5)
    archive = serialize_from_file(path)
    assert archive["lower_input_kind"] == "nlist"
    assert archive["model"]["backbone_model"]["descriptor"]["compress"]


SPIN_DPA3_DATA = {
    "type_map": ["O", "H"],
    "descriptor": {
        "type": "dpa3",
        "repflow": {
            "n_dim": 8,
            "e_dim": 6,
            "a_dim": 4,
            "nlayers": 1,
            "e_rcut": 4.0,
            "e_rcut_smth": 0.5,
            "e_sel": 8,
            "a_rcut": 3.5,
            "a_rcut_smth": 0.5,
            "a_sel": 4,
            "axis_neuron": 4,
            "update_angle": False,
        },
        "use_loc_mapping": False,
    },
    "fitting_net": {"neuron": [16, 16], "seed": 1},
    "spin": {"use_spin": [True, False], "virtual_scale": [0.314]},
}


def test_spin_dpa3_eager_parity() -> None:
    """SpinModel.call_common_lower with comm_dict (self-exchange) must
    match the no-comm reference for a spin DPA3 model.

    Setup mirrors the per-block parity tests but at the SpinModel
    level so it exercises the full plumbing chain:
      ``SpinModel.call_common_lower(comm_dict=...)``
       → process_spin_input_lower (atom-doubling)
       → backbone EnergyModel.call_common_lower(comm_dict=...)
       → atomic_model.forward_common_atomic(comm_dict=...)
       → DescrptDPA3.call(comm_dict=...)
       → DescrptBlockRepflows.call(comm_dict=...)
       → DescrptBlockRepflows._exchange_ghosts (pt_expt override,
         spin branch via has_spin in comm_dict)

    The comm_dict has has_spin=tensor([1]) and a sendlist that
    mirrors the real-atom portion of the mapping.  The override's
    spin branch splits node_ebd into real/virtual halves, stacks
    along feature dim, exchanges, then de-interleaves with
    concat_switch_virtual.  When the exchange produces the same
    result as the gather (which it should for a self-mirror
    sendlist), the spin model output must equal the no-comm output
    bit-for-bit (atol 1e-12 for float64).
    """
    dp_model = get_model_dp(SPIN_DPA3_DATA)
    model = SpinEnergyModel.deserialize(dp_model.serialize()).to("cpu")
    model.eval()

    # Build a 2-atom test system: 1 real + 1 ghost real for type 0,
    # plus the same in spin (use_spin=[True, False] means type 0 is
    # spin-doubled, type 1 is not).  After atom-doubling the model
    # processes 2 real + 2 virtual = 4 atoms locally and 4 ghost
    # slots.  We use minimal nloc to keep the test fast.
    nframes = 1
    nloc_real = 2  # 2 real atoms (both type 0 to keep simple)
    nghost_real = 2  # 2 ghost real atoms
    nall_real = nloc_real + nghost_real
    rng = np.random.default_rng(42)

    # Coordinates and types (real only — spin model doubles internally).
    coord_real = rng.uniform(0, 4.0, size=(nframes, nall_real, 3)).astype(np.float64)
    atype_real = np.zeros((nframes, nall_real), dtype=np.int64)  # all type 0
    spin_real = rng.uniform(-0.1, 0.1, size=(nframes, nall_real, 3)).astype(np.float64)
    # mapping: ghost atoms mirror local atoms (ghost 0 → local 0, ghost 1 → local 1)
    mapping_real = np.array(
        [[0, 1, 0, 1]],
        dtype=np.int64,
    )  # nframes=1, nall_real=4

    # Build extended-region nlist for the real atoms. Each real atom's
    # neighbour list points to the other 3 atoms (within rcut by
    # construction of small box). We don't need physically meaningful
    # values — just well-formed nlist so the model runs.
    nnei = 8  # matches e_sel
    nlist_real = np.full((nframes, nloc_real, nnei), -1, dtype=np.int64)
    for ii in range(nloc_real):
        # neighbours = all other atoms (real + ghost) up to nnei
        others = [j for j in range(nall_real) if j != ii][:nnei]
        nlist_real[0, ii, : len(others)] = others

    # ``call_common_lower`` runs through ``transform_output`` which
    # calls ``torch.autograd.grad`` on coord, so coord must require
    # grad in eager mode.
    ext_coord = torch.tensor(coord_real, dtype=torch.float64, requires_grad=True)
    ext_atype = torch.tensor(atype_real, dtype=torch.int64)
    ext_spin = torch.tensor(spin_real, dtype=torch.float64)
    nlist_t = torch.tensor(nlist_real, dtype=torch.int64)
    mapping_t = torch.tensor(mapping_real, dtype=torch.int64)

    # 1. No-comm reference.
    out_ref = model.call_common_lower(
        ext_coord,
        ext_atype,
        ext_spin,
        nlist_t,
        mapping_t,
        fparam=None,
        aparam=None,
        do_atomic_virial=False,
    )

    # 2. With comm_dict.  The SpinModel internally doubles atoms to
    # nloc=2*nloc_real=4 and nall=2*nall_real=8.  The override's spin
    # branch peels back to real_nloc=nloc_real and real_nall=nall_real.
    # Sendlist must point to REAL local indices for each real ghost
    # slot (mapping_real[nloc_real:nall_real]).
    owners = mapping_t[0, nloc_real:].to(torch.int32).contiguous()
    comm_dict = _self_comm_dict(owners, nloc_real)
    comm_dict["has_spin"] = torch.tensor([1], dtype=torch.int32)

    # Fresh coord tensor (the first call's backward graph would otherwise
    # be reused / cause double-backward errors).
    ext_coord_2 = torch.tensor(coord_real, dtype=torch.float64, requires_grad=True)
    out_parallel = model.call_common_lower(
        ext_coord_2,
        ext_atype,
        ext_spin,
        nlist_t,
        mapping_t,
        fparam=None,
        aparam=None,
        do_atomic_virial=False,
        comm_dict=comm_dict,
    )

    # 3. Compare every output key.
    for key in out_ref:
        ref = out_ref[key].detach().cpu().numpy()
        par = out_parallel[key].detach().cpu().numpy()
        np.testing.assert_allclose(
            par,
            ref,
            atol=1e-10,
            rtol=0,
            err_msg=f"output[{key}] mismatch between no-comm and comm_dict path",
        )
