# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exercise parameter shorthand through the pt_expt DeepEval adapter."""

from types import (
    SimpleNamespace,
)
from unittest.mock import (
    MagicMock,
)

import numpy as np
import pytest
import torch

from deepmd.pt.utils.auto_batch_size import (
    AutoBatchSize,
)
from deepmd.pt_expt.infer.deep_eval import (
    DeepEval,
)


def test_eval_standardizes_parameter_shorthand_before_dispatch() -> None:
    """The pt_expt adapter must normalize parameters before auto batching."""
    abstract_methods = getattr(DeepEval, "__abstractmethods__", frozenset())
    try:
        DeepEval.__abstractmethods__ = frozenset()
        backend = object.__new__(DeepEval)
    finally:
        DeepEval.__abstractmethods__ = abstract_methods

    nframes = 2
    natoms = 3
    fparam = np.array([0.25, -0.5])
    aparam = np.arange(natoms, dtype=np.float64)[:, None]
    backend._is_spin = False
    backend.model_path = "model.pt2"
    backend.metadata = {"lower_input_kind": "nlist"}
    backend.get_dim_fparam = lambda: 2
    backend.get_dim_aparam = lambda: 1
    backend._get_request_defs = lambda atomic: [SimpleNamespace(name="energy")]
    backend._eval_func = lambda inner, numb_test, numb_atoms: inner
    backend._eval_model = MagicMock(return_value=(np.zeros((nframes, 1)),))

    result = backend.eval(
        np.zeros((nframes, natoms, 3)),
        None,
        np.zeros(natoms, dtype=np.int32),
        fparam=fparam,
        aparam=aparam,
    )

    np.testing.assert_array_equal(
        backend._eval_model.call_args.args[3], np.tile(fparam, (nframes, 1))
    )
    np.testing.assert_array_equal(
        backend._eval_model.call_args.args[4], np.tile(aparam, (nframes, 1, 1))
    )
    assert result.keys() == {"energy"}


def _new_backend() -> DeepEval:
    """Build an uninitialized pt_expt DeepEval for adapter mocking."""
    abstract_methods = getattr(DeepEval, "__abstractmethods__", frozenset())
    try:
        DeepEval.__abstractmethods__ = frozenset()
        backend = object.__new__(DeepEval)
    finally:
        DeepEval.__abstractmethods__ = abstract_methods
    backend.get_dim_fparam = lambda: 2
    backend.get_dim_aparam = lambda: 1
    # Introspection now distinguishes the archive's folded condition from the
    # deserialized model's explicit input; this fixture has neither condition.
    backend._charge_state_fold = None
    backend.get_dim_chg_spin = lambda: 0
    backend._require_dpmodel = lambda name: None
    backend._is_spin_model = lambda: False
    return backend


def test_eval_descriptor_standardizes_parameter_shorthand() -> None:
    """The descriptor route must normalize parameters before reshaping."""
    nframes = 2
    natoms = 3
    fparam = np.array([0.25, -0.5])
    aparam = np.arange(natoms, dtype=np.float64)[:, None]
    backend = _new_backend()
    dp_am = MagicMock()
    dp_am.has_chg_spin_ebd.return_value = False
    backend._dpmodel = MagicMock()
    backend._dpmodel.get_dp_atomic_model.return_value = dp_am
    backend._dpmodel.get_dim_chg_spin.return_value = 0
    descriptor = MagicMock()
    descriptor.detach.return_value = descriptor
    descriptor.cpu.return_value = descriptor
    descriptor.numpy.return_value = np.zeros((nframes, natoms, 4))
    dp_am.descriptor.return_value = (descriptor,)
    backend._prepare_nlist_inputs = MagicMock(
        return_value=((None,) * 7, None, nframes, natoms)
    )

    backend.eval_descriptor(
        np.zeros((nframes, natoms, 3)),
        None,
        np.zeros(natoms, dtype=np.int32),
        fparam=fparam,
        aparam=aparam,
    )

    np.testing.assert_array_equal(
        backend._prepare_nlist_inputs.call_args.args[3],
        np.tile(fparam, (nframes, 1)),
    )
    np.testing.assert_array_equal(
        backend._prepare_nlist_inputs.call_args.args[4],
        np.tile(aparam, (nframes, 1, 1)),
    )


def test_eval_fitting_last_layer_standardizes_parameter_shorthand() -> None:
    """The fitting-last-layer route must normalize parameters before reshaping."""
    nframes = 2
    natoms = 3
    fparam = np.array([0.25, -0.5])
    aparam = np.arange(natoms, dtype=np.float64)[:, None]
    backend = _new_backend()
    dp_am = MagicMock()
    dp_am.has_chg_spin_ebd.return_value = False
    backend._dpmodel = MagicMock()
    backend._dpmodel.get_dp_atomic_model.return_value = dp_am
    backend._dpmodel.get_dim_chg_spin.return_value = 0
    dp_am.descriptor.return_value = (
        np.zeros((nframes, natoms, 4)),
        np.zeros((nframes, natoms, 3, 3)),
        np.zeros((nframes, natoms, 3, 3)),
        np.zeros((nframes, natoms, 3, 3)),
        np.zeros((nframes, natoms, 3)),
    )
    out = MagicMock()
    out.detach.return_value = out
    out.cpu.return_value = out
    out.numpy.return_value = np.zeros((nframes, natoms, 4))
    dp_am.fitting_net = MagicMock(return_value={"middle_output": out})
    ext_atype_t = np.zeros((nframes, natoms), dtype=np.int64)
    backend._prepare_nlist_inputs = MagicMock(
        return_value=(
            (None, ext_atype_t, None, None, None, None, None),
            None,
            nframes,
            natoms,
        )
    )

    backend.eval_fitting_last_layer(
        np.zeros((nframes, natoms, 3)),
        None,
        np.zeros(natoms, dtype=np.int32),
        fparam=fparam,
        aparam=aparam,
    )

    np.testing.assert_array_equal(
        backend._prepare_nlist_inputs.call_args.args[3],
        np.tile(fparam, (nframes, 1)),
    )
    np.testing.assert_array_equal(
        backend._prepare_nlist_inputs.call_args.args[4],
        np.tile(aparam, (nframes, 1, 1)),
    )


@pytest.mark.parametrize("use_forced_batch", [False, True])
def test_eval_embedding_standardizes_parameter_shorthand(
    use_forced_batch: bool,
) -> None:
    """The embedding route must normalize shorthand before batching and lowering."""
    nframes = 2
    natoms = 3
    dim_fparam = 2
    dim_aparam = 1
    coords = np.arange(nframes * natoms * 3, dtype=np.float64).reshape(
        nframes, natoms, 3
    )
    atom_types = np.array([0, 1, 0], dtype=np.int32)
    fparam_shared = np.array([0.25, -0.5], dtype=np.float64)
    aparam_per_atom = np.array([[0.1], [0.2], [0.3]], dtype=np.float64)
    aparam_shared_all = np.array([0.7], dtype=np.float64)

    fparam_full = np.tile(fparam_shared, (nframes, 1))
    aparam_per_atom_full = np.tile(aparam_per_atom, (nframes, 1, 1))
    aparam_shared_all_full = np.broadcast_to(
        aparam_shared_all, (nframes, natoms, dim_aparam)
    ).copy()

    def _make_embedding_backend() -> tuple[DeepEval, list[int]]:
        backend = _new_backend()
        backend._device = torch.device("cpu")
        backend.auto_batch_size = AutoBatchSize(natoms) if use_forced_batch else None
        backend._dpmodel = MagicMock()
        backend._dpmodel.mixed_types.return_value = True
        backend._dpmodel.get_dim_chg_spin.return_value = 0
        backend._dpmodel.atomic_model.uses_graph_lower.return_value = True

        batch_sizes: list[int] = []

        def _fake_build_device_graph(
            batch_coords: np.ndarray,
            batch_cells: np.ndarray | None,
            batch_atom_types: np.ndarray,
            *,
            canonical: bool = False,
        ) -> tuple[torch.Tensor, torch.Tensor, int, int]:
            batch_nframes = batch_coords.shape[0]
            batch_natoms = (
                len(batch_atom_types)
                if batch_atom_types.ndim == 1
                else batch_atom_types.shape[1]
            )
            batch_sizes.append(batch_nframes)
            coords_t = torch.tensor(
                batch_coords.reshape(batch_nframes, batch_natoms, 3),
                dtype=torch.float64,
            )
            atype_t = torch.zeros((batch_nframes * batch_natoms,), dtype=torch.long)
            return coords_t, atype_t, batch_nframes, batch_natoms

        def _fake_forward_embedding_graph(
            graph: torch.Tensor,
            atype_t: torch.Tensor,
            *,
            fparam: torch.Tensor | None = None,
            aparam: torch.Tensor | None = None,
            charge_spin: torch.Tensor | None = None,
        ) -> dict[str, torch.Tensor]:
            assert fparam is not None
            assert aparam is not None
            assert charge_spin is None
            batch_nframes, batch_natoms, _ = graph.shape
            fparam_nodes = fparam.unsqueeze(1).expand(
                batch_nframes, batch_natoms, dim_fparam
            )
            aparam_nodes = aparam.reshape(batch_nframes, batch_natoms, dim_aparam)
            descriptor = torch.cat([graph, fparam_nodes, aparam_nodes], dim=-1).reshape(
                batch_nframes * batch_natoms, 3 + dim_fparam + dim_aparam
            )
            atomic_feature = (fparam_nodes + aparam_nodes).reshape(
                batch_nframes * batch_natoms, dim_fparam
            )
            structural_feature = atomic_feature.reshape(
                batch_nframes, batch_natoms, dim_fparam
            ).sum(dim=1)
            return {
                "descriptor": descriptor,
                "atomic_feature": atomic_feature,
                "structural_feature": structural_feature,
            }

        backend._build_device_graph = _fake_build_device_graph
        backend._dpmodel.atomic_model.forward_common_embedding_graph.side_effect = (
            _fake_forward_embedding_graph
        )
        return backend, batch_sizes

    ref_backend, ref_batches = _make_embedding_backend()
    ref_out = ref_backend.eval_embedding(
        coords,
        None,
        atom_types,
        fparam=fparam_full,
        aparam=aparam_per_atom_full,
        dtype="fp64",
    )

    shorthand_backend, shorthand_batches = _make_embedding_backend()
    shorthand_out = shorthand_backend.eval_embedding(
        coords,
        None,
        atom_types,
        fparam=fparam_shared,
        aparam=aparam_per_atom,
        dtype="fp64",
    )

    expected_batches = [1, 1] if use_forced_batch else [nframes]
    assert ref_batches == expected_batches
    assert shorthand_batches == expected_batches
    for actual, expected in zip(shorthand_out, ref_out, strict=True):
        np.testing.assert_allclose(actual, expected)
    # Distinct frames and atoms must remain distinguishable after normalization.
    assert not np.allclose(shorthand_out[0][0], shorthand_out[0][1])
    assert not np.allclose(shorthand_out[1][0, 0], shorthand_out[1][0, 1])

    all_ref_backend, _ = _make_embedding_backend()
    all_ref_out = all_ref_backend.eval_embedding(
        coords,
        None,
        atom_types,
        fparam=fparam_full,
        aparam=aparam_shared_all_full,
        dtype="fp64",
    )
    all_shorthand_backend, all_shorthand_batches = _make_embedding_backend()
    all_shorthand_out = all_shorthand_backend.eval_embedding(
        coords,
        None,
        atom_types,
        fparam=fparam_shared,
        aparam=aparam_shared_all,
        dtype="fp64",
    )
    assert all_shorthand_batches == expected_batches
    for actual, expected in zip(all_shorthand_out, all_ref_out, strict=True):
        np.testing.assert_allclose(actual, expected)

    bad_backend, _ = _make_embedding_backend()
    with pytest.raises(RuntimeError, match="got wrong size of frame param"):
        bad_backend.eval_embedding(
            coords,
            None,
            atom_types,
            fparam=np.array([0.25], dtype=np.float64),
            aparam=aparam_per_atom,
            dtype="fp64",
        )
