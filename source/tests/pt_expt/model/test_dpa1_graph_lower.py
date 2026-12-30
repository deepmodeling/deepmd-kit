# SPDX-License-Identifier: LGPL-3.0-or-later
"""Full and bounded DPA1 attention, exclusions and compression."""

import pytest
import torch

from deepmd.dpmodel.model.base_model import (
    model_uses_bounded_neighbors,
)
from deepmd.dpmodel.model.ener_model import EnergyModel as DPEnergyModel
from deepmd.pt_expt.descriptor import (
    DescrptDPA1,
    DescrptSeAttenV2,
)
from deepmd.pt_expt.execution.graph import (
    GraphInputs,
    forward_graph,
)
from deepmd.pt_expt.execution.model import (
    ModelExecutor,
)
from deepmd.pt_expt.export.graph import (
    trace_graph,
)
from deepmd.pt_expt.fitting import (
    InvarFitting,
)
from deepmd.pt_expt.model import (
    EnergyModel,
)
from deepmd.pt_expt.runtime import (
    env,
)
from deepmd.pt_expt.runtime.cxx_op import (
    ENABLE_CUSTOMIZED_OP,
)

from ...seed import (
    GLOBAL_SEED,
)
from ..compile_utils import (
    REQUIRES_SUPPORTED_COMPILE,
)
from ..export_helpers import (
    graph_example,
)
from .test_bounded_graph_lower import (
    _assert_bounded_physics,
    _energy_model,
    _slot_prediction,
)


class TestDpa1GraphLower:
    def setup_method(self) -> None:
        self.device = env.DEVICE
        self.natoms = 5
        self.rcut = 4.0
        self.rcut_smth = 0.5
        self.sel = 20  # mixed-type single int sel
        self.nt = 2
        self.type_map = ["foo", "bar"]

        generator = torch.Generator(device=self.device).manual_seed(GLOBAL_SEED)
        cell = torch.rand(
            [3, 3], dtype=torch.float64, device=self.device, generator=generator
        )
        cell = (cell + cell.T) + 5.0 * torch.eye(3, device=self.device)
        self.cell = cell.unsqueeze(0)  # [1, 3, 3]
        coord = torch.rand(
            [self.natoms, 3],
            dtype=torch.float64,
            device=self.device,
            generator=generator,
        )
        coord = torch.matmul(coord, cell)
        self.coord = coord.unsqueeze(0).to(self.device)  # [1, natoms, 3]
        self.atype = torch.tensor(
            [[0, 0, 0, 1, 1]], dtype=torch.int64, device=self.device
        )

    def _make_model(
        self,
        attn_layer: int = 0,
        smooth: bool = False,
        precision: str = "float64",
    ) -> EnergyModel:
        ds = DescrptDPA1(
            self.rcut,
            self.rcut_smth,
            self.sel,
            self.nt,
            neuron=[3, 6],
            axis_neuron=2,
            attn=4,
            attn_layer=attn_layer,
            attn_dotr=True,
            attn_mask=False,
            smooth_type_embedding=smooth,
            activation_function="tanh",
            set_davg_zero=False,
            type_one_side=True,
            precision=precision,
            seed=GLOBAL_SEED,
        ).to(self.device)
        ft = InvarFitting(
            "energy",
            self.nt,
            ds.get_dim_out(),
            1,
            mixed_types=ds.mixed_types(),
            precision=precision,
            seed=GLOBAL_SEED,
        ).to(self.device)
        return EnergyModel(ds, ft, type_map=self.type_map).to(self.device)

    @pytest.mark.parametrize(
        ("attn_layer", "periodic", "exclusion"),
        [
            (0, True, None),
            (0, False, "model"),
            (0, True, "model"),
            (2, True, "model"),
            (2, False, None),
            (0, True, "descriptor"),
            (2, True, "descriptor"),
        ],
    )
    def test_full_neighbors(
        self, attn_layer: int, periodic: bool, exclusion: str | None
    ) -> None:
        """Full and selected images agree when vacancies carry no weight."""
        model = self._make_model(attn_layer=attn_layer).eval()
        box = self.cell if periodic else None
        if exclusion is not None:
            baseline = model(self.coord, self.atype, box=box)
            record = model.serialize()
            if exclusion == "model":
                record["pair_exclude_types"] = [[0, 1]]
            else:
                record["descriptor"]["exclude_types"] = [[0, 1]]
            model = EnergyModel.deserialize(record).to(self.device).eval()

        assert not model_uses_bounded_neighbors(model)
        actual = model(self.coord, self.atype, box=box, do_atomic_virial=True)
        expected = _slot_prediction(model, self.coord, self.atype, box)
        tol = 1e-12 if self.device.type == "cpu" else 1e-10
        for key, target in expected.items():
            torch.testing.assert_close(actual[key], target, rtol=tol, atol=tol)
        torch.testing.assert_close(actual["mask"].bool(), self.atype >= 0)
        if exclusion is not None:
            assert (actual["energy"] - baseline["energy"]).abs().max() > 1e-10

    @pytest.mark.parametrize("attn_layer", [0, 2])
    def test_float32_descriptor(self, attn_layer: int) -> None:
        """The descriptor accepts double-precision geometry at single precision."""
        model = self._make_model(attn_layer=attn_layer, precision="float32").eval()
        actual = model(self.coord, self.atype, box=self.cell)
        expected = _slot_prediction(model, self.coord, self.atype, self.cell)
        assert actual["energy"].dtype == expected["energy"].dtype
        for key in ("atom_energy", "energy", "force", "virial"):
            torch.testing.assert_close(
                actual[key], expected[key], rtol=1e-5, atol=1e-6, check_dtype=False
            )

    @pytest.mark.parametrize("attn_layer", [0, 2])
    def test_graph_lower_symbolic_trace(self, attn_layer: int) -> None:
        """Trace the factorizable and attention paths on the CPU.

        Attention enumerates compact edge pairs whose count depends on
        tensor values and remains symbolic under export.
        """
        model = self._make_model(attn_layer=attn_layer).to("cpu")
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
        ref = GraphInputs(**sample.named()).evaluate(
            model, {}, destination_sorted=True, do_atomic_virial=True
        )
        torch.testing.assert_close(out, ref, rtol=1e-12, atol=1e-12)

    @REQUIRES_SUPPORTED_COMPILE
    def test_compiled_attention_hessian(self) -> None:
        """Reuse a Cartesian pullback as the number of attention pairs changes."""
        model = self._make_model(attn_layer=1).cpu().eval()
        runner = ModelExecutor(model, compile_eval=True)
        atype = self.atype[:, -3:].cpu()
        # The end atoms cross the cutoff while both remain near the middle one.
        coord = torch.tensor(
            [[[0.0, 0.0, 0.0], [1.5, 0.2, 0.0], [3.4, -0.1, 0.05]]],
            dtype=torch.float64,
            device=atype.device,
        )
        for positions in (coord, coord * 1.3):
            expected = forward_graph(model, positions, atype, compute_hessian=True)[
                "hessian"
            ]
            with torch.inference_mode():
                actual = runner(positions, atype, compute_hessian=True)["hessian"]
            assert len(runner._graphs) == 1
            torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)

    def test_smooth_attention_vacant_keys(self) -> None:
        """Only bounded neighborhoods include vacant keys in the softmax."""
        model = self._make_model(attn_layer=2, smooth=True).eval()
        assert not model_uses_bounded_neighbors(model)
        full = model(self.coord, self.atype, box=self.cell)
        model.get_descriptor().disable_graph_lower()
        bounded = model(self.coord, self.atype, box=self.cell)
        assert 1e-10 < (full["energy"] - bounded["energy"]).abs().max() < 1e-3
        assert (full["force"] - bounded["force"]).abs().max() < 1e-3
        _assert_bounded_physics(model.train(), self.coord, self.atype, self.cell)

    @pytest.mark.parametrize(
        ("descriptor_cls", "options"),
        [
            pytest.param(
                DescrptDPA1,
                {
                    "tebd_input_mode": "strip",
                    "attn_layer": 2,
                    "smooth_type_embedding": False,
                },
                id="type-only",
            ),
            pytest.param(
                DescrptSeAttenV2,
                {"attn_layer": 0},
                id="geometric",
                marks=pytest.mark.skipif(
                    not ENABLE_CUSTOMIZED_OP, reason="Custom OP library not built"
                ),
            ),
        ],
    )
    def test_compressed_bounded_attention(
        self, descriptor_cls: type[torch.nn.Module], options: dict
    ) -> None:
        """Check type-only attention and geometric tables with vacant slots."""
        descriptor = descriptor_cls(
            self.rcut,
            self.rcut_smth,
            6,
            self.nt,
            neuron=[4, 8],
            axis_neuron=2,
            attn=4,
            exclude_types=[(1, 1)] if options["attn_layer"] else [],
            precision="float64",
            seed=GLOBAL_SEED,
            **options,
        ).to(self.device)
        descriptor.disable_graph_lower()
        if options["attn_layer"]:
            # Type-only attention reads distinct normalized vacancies.
            template, _ = descriptor.get_stat_mean_and_stddev()
            mean = torch.linspace(
                0.05, 0.2, template.numel(), dtype=template.dtype, device=self.device
            ).reshape_as(template)
            descriptor.set_stat_mean_and_stddev(mean, 1 + mean)
        model = _energy_model(descriptor, self.type_map, [[0, 0]])
        # The excluded A-A pair precedes a real A-B edge in distance order.
        coord = self.coord.new_tensor(
            [[[0, 0, 0], [0.9, 0, 0], [0, 0.8, 0.1], [1, 0.9, 0], [1.8, 1.1, 0.2]]]
        )
        uncompressed = model(coord, self.atype)
        descriptor.enable_compression(0.5)
        assert descriptor.compress
        assert descriptor.geo_compress == (options["attn_layer"] == 0)
        _assert_bounded_physics(model, coord, self.atype)
        actual = model(coord, self.atype)
        for key in ("atom_energy", "force", "virial"):
            torch.testing.assert_close(actual[key], uncompressed[key])
        if descriptor.geo_compress:
            return

        # At center 3, replacing both vacancies with atoms at the cutoff
        # preserves their normalized rows but creates two real attention keys.
        reference = DPEnergyModel.deserialize(model.serialize())
        extra = coord[:, 3:4] + coord.new_tensor([[4, 0, 0], [-4, 0, 0]])
        filled = torch.cat((coord, extra), dim=1).cpu().numpy()
        types = torch.cat((self.atype, self.atype[:, :2]), dim=1).cpu().numpy()
        occupied = reference(filled, types)["atom_energy"][:, 3]
        assert not torch.allclose(
            actual["atom_energy"][:, 3].cpu(),
            torch.from_numpy(occupied),
            rtol=1e-12,
            atol=1e-12,
        )
