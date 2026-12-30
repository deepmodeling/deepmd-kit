# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 graph routing, derivative parity, persistence and dynamic export."""

from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.neighbor.default import (
    DefaultNeighborList,
)
from deepmd.pt_expt.descriptor.dpa4 import (
    DescrptDPA4,
)
from deepmd.pt_expt.export.graph import (
    trace_graph,
)
from deepmd.pt_expt.model import (
    EnergyModel,
)
from deepmd.pt_expt.model.get_model import (
    get_model,
)
from deepmd.pt_expt.model.graph_lower import (
    model_uses_graph_lower,
)
from deepmd.pt_expt.runtime import (
    env,
)

from ...dpa4_fixtures import (
    dpa4_model_config,
    jitter_zero_arrays,
)
from ...seed import (
    GLOBAL_SEED,
)
from ..export_helpers import (
    graph_example,
)
from .test_export_with_comm import (
    _self_comm_dict,
)


def _make_model(device: torch.device) -> EnergyModel:
    return get_model(dpa4_model_config()).to(device)


def _make_message_sensitive_model(device: torch.device, seed: int = 99) -> EnergyModel:
    """Activate zero-initialized residuals so that energies depend on edges."""
    model = _make_model(device)
    ds = model.atomic_model.descriptor
    data = ds.serialize()
    data = jitter_zero_arrays(data, np.random.default_rng(seed))
    jittered = DescrptDPA4.deserialize(data).to(device)
    model.atomic_model.descriptor = jittered
    return model


def _small_graph_inputs(
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Six atoms in a periodic cell with more than one neighbor per atom."""
    generator = torch.Generator(device=device).manual_seed(GLOBAL_SEED)
    cell = torch.rand([3, 3], dtype=torch.float64, device=device, generator=generator)
    cell = (cell + cell.T) + 5.0 * torch.eye(3, device=device)
    coord = torch.rand([6, 3], dtype=torch.float64, device=device, generator=generator)
    coord = torch.matmul(coord, cell).unsqueeze(0)  # [1, 6, 3]
    atype = torch.tensor([[0, 0, 0, 1, 1, 1]], dtype=torch.int64, device=device)
    box = cell.reshape(1, 9)
    return coord, atype, box


def _graph_from(
    coord: torch.Tensor, atype: torch.Tensor, box: torch.Tensor, rcut: float
):
    """Build a carry-all ``NeighborGraph`` for the small fixture."""
    from deepmd.dpmodel.neighbor.graph import (
        build_neighbor_graph,
    )

    return build_neighbor_graph(coord, atype, box, rcut)


def test_dpa4_exchange_border_op_self_communication() -> None:
    """Real ``border_op`` through the self-send branch: owned rows must be
    untouched; ghost rows must be overwritten with the sendlist-named owner
    rows. Exercises the actual custom op end-to-end, no MPI runtime needed.
    """
    from deepmd.pt_expt.descriptor.dpa4_nn.block import (
        exchange_ghost_features,
    )
    from deepmd.pt_expt.execution.communication import (
        ensure_comm_registered,
    )

    ensure_comm_registered()
    nlocal, nghost = 4, 3
    n, d, c = nlocal + nghost, 4, 5
    owners = torch.tensor([1, 0, 2], dtype=torch.int32, device="cpu")
    comm = _self_comm_dict(owners, nlocal)
    x = torch.arange(n * d * c, dtype=torch.float64).reshape(n, d, 1, c)
    x_in = x.clone()
    out = exchange_ghost_features(x, comm)
    assert out.shape == (n, d, 1, c)
    torch.testing.assert_close(out[:nlocal], x_in[:nlocal])  # owned untouched
    for gi, owner in enumerate(owners):
        torch.testing.assert_close(out[nlocal + gi], x_in[int(owner)])


def test_dpa4_exchange_rejects_spin_comm() -> None:
    """Graph exchange rejects communication metadata for virtual spin atoms."""
    from deepmd.pt_expt.descriptor.dpa4_nn.block import (
        exchange_ghost_features,
    )

    x = torch.zeros(3, 2, 1, 4, dtype=torch.float64)
    with pytest.raises(NotImplementedError, match="spin"):
        exchange_ghost_features(x, {"has_spin": torch.ones(1)})


class TestDpa4GraphLower:
    def setup_method(self) -> None:
        self.device = env.DEVICE
        self.coord, self.atype, self.box = _small_graph_inputs(self.device)

    def test_requires_graph_lower(self) -> None:
        """Reject all bounded neighbor-list inputs before evaluating the model."""
        model = _make_model(self.device).eval()
        descriptor = model.atomic_model.descriptor
        with pytest.raises(NotImplementedError, match="full neighbor list"):
            descriptor.disable_graph_lower()
        assert model_uses_graph_lower(model)
        with pytest.raises(NotImplementedError, match="legacy"):
            model.forward_common(
                self.coord, self.atype, self.box, neighbor_graph_method="legacy"
            )
        with pytest.raises(NotImplementedError, match="neighbor_list"):
            model(self.coord, self.atype, self.box, neighbor_list=DefaultNeighborList())
        bounded = DefaultNeighborList().build(
            self.coord, self.atype, self.box, model.get_rcut(), [1]
        )
        with pytest.raises(NotImplementedError, match="nlist"):
            model.forward_lower(*bounded)

    @pytest.mark.parametrize("disabled", [None, False, True])
    def test_checkpoint_keeps_all_neighbors(
        self, tmp_path: Path, disabled: bool | None
    ) -> None:
        """A checkpoint's selection count and legacy flag cannot truncate edges."""
        from deepmd.pt_expt.checkpoint import (
            CheckpointPath,
        )
        from deepmd.pt_expt.model.checkpoint import (
            restore_checkpoint,
        )
        from deepmd.pt_expt.model.state import (
            ModelState,
        )

        model = _make_message_sensitive_model(self.device).eval()
        reference = model.forward_common(
            self.coord, self.atype, self.box, neighbor_graph_method="dense"
        )
        config = dpa4_model_config()
        config["descriptor"]["sel"] = 1
        state = ModelState(model, model_params=config).state_dict()
        key = "model.Default.atomic_model.descriptor.graph_lower_disabled"
        assert key not in state
        if disabled is not None:
            state[key] = torch.tensor(disabled)
        path = tmp_path / "model.pt"
        torch.save({"model": state}, path)
        selected = restore_checkpoint(CheckpointPath.load(str(path)))
        restored = selected.model.to(self.device).eval()
        assert model_uses_graph_lower(restored)
        assert restored.get_sel() == [1]
        neighbors = _graph_from(self.coord, self.atype, self.box, model.get_rcut())
        degree = torch.bincount(neighbors.edge_index[1, neighbors.edge_mask])
        assert 1 < degree.max() <= model.get_nsel()
        actual = restored.forward_common(self.coord, self.atype, self.box)
        assert actual["energy_derv_r"].abs().max() > 1e-6
        torch.testing.assert_close(
            actual["energy_redu"], reference["energy_redu"], rtol=1e-10, atol=1e-12
        )
        for key in ("energy_derv_r", "energy_derv_c_redu"):
            torch.testing.assert_close(
                actual[key], reference[key], rtol=1e-8, atol=1e-10
            )

        perturbed_coord = self.coord.clone()
        perturbed_coord[0, 0, 0] += 0.1
        perturbed = restored.forward_common(perturbed_coord, self.atype, self.box)
        assert (perturbed["energy_redu"] - actual["energy_redu"]).abs().max() > 1e-6

    def test_graph_lower_torch_export(self) -> None:
        """Export dynamic edge, node and frame axes and replay a smaller system."""
        model = _make_message_sensitive_model(self.device).to("cpu")
        model.eval()
        sample = graph_example(
            model,
            capacity=175,
            nframes=2,
            nloc=7,
            dtype=torch.float64,
            device=torch.device("cpu"),
        )
        traced = trace_graph(model, sample, do_atomic_virial=True)
        out = traced(*sample.args)
        ref = model.forward_common_lower_graph(
            **sample.named(), destination_sorted=True, do_atomic_virial=True
        )
        for key in ("energy", "force", "virial"):
            assert torch.isfinite(out[key]).all(), f"non-finite traced {key}"
        tol = {"rtol": 1e-12, "atol": 1e-12}
        torch.testing.assert_close(out["energy"], ref["energy_redu"], **tol)
        torch.testing.assert_close(
            out["force"], ref["energy_derv_r"].reshape(out["force"].shape), **tol
        )
        torch.testing.assert_close(
            out["virial"], ref["energy_derv_c_redu"].reshape(out["virial"].shape), **tol
        )

        exported = torch.export.export(
            traced,
            sample.args,
            dynamic_shapes=sample.dynamic_shapes,
            strict=False,
            prefer_deferred_runtime_asserts_over_guards=True,
        )
        loaded = exported.module()

        small = graph_example(
            model,
            nframes=1,
            nloc=3,
            dtype=torch.float64,
            device=torch.device("cpu"),
        )
        out = loaded(*small.args)
        ref = model.forward_common_lower_graph(
            **small.named(), destination_sorted=True, do_atomic_virial=True
        )
        for key in ("energy", "force", "virial"):
            assert torch.isfinite(out[key]).all(), f"non-finite exported {key}"
        tol = {"rtol": 1e-10, "atol": 1e-10}
        torch.testing.assert_close(out["energy"], ref["energy_redu"], **tol)
        torch.testing.assert_close(
            out["force"], ref["energy_derv_r"].reshape(out["force"].shape), **tol
        )
        torch.testing.assert_close(
            out["virial"], ref["energy_derv_c_redu"].reshape(out["virial"].shape), **tol
        )

    def test_graph_lower_do_atomic_virial_filtering(self) -> None:
        """Filtering atomic virials leaves every other graph output unchanged."""
        from deepmd.dpmodel.output_def import (
            translate_output,
        )

        model = _make_message_sensitive_model(self.device).to("cpu")
        model.eval()
        sample = graph_example(
            model,
            capacity=175,
            nframes=2,
            nloc=7,
            dtype=torch.float64,
            device=torch.device("cpu"),
        )

        def _run(do_atomic_virial: bool) -> dict[str, torch.Tensor]:
            model_ret = model.forward_common_lower_graph(
                **sample.named(),
                destination_sorted=True,
                do_atomic_virial=do_atomic_virial,
            )
            return translate_output(
                model.model_output_def(),
                model_ret,
                model.output_kind,
                do_atomic_virial=do_atomic_virial,
            )

        out_true = _run(True)
        out_false = _run(False)

        assert "atom_virial" in out_true, "requesting the flag must produce the key"
        assert "atom_virial" not in out_false, (
            "not requesting the flag must drop the key"
        )
        # Sanity: atom_virial is the ONLY asymmetry between the two outputs.
        assert set(out_true) - {"atom_virial"} == set(out_false)
        for key in out_false:
            assert torch.equal(out_true[key], out_false[key]), (
                f"do_atomic_virial must be a pure output filter; {key} differs "
                f"between the True/False calls"
            )
