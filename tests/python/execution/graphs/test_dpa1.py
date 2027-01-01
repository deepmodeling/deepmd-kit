# SPDX-License-Identifier: LGPL-3.0-or-later
import copy

import pytest
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.composition.evaluation.model import (
    model_uses_bounded_neighbors,
)
from deepmd.dpmodel.composition.evaluation.selection import (
    EnergyModel,
)
from deepmd.dpmodel.descriptor.dpa1.descriptor import (
    DescrptDPA1,
    DescrptSeAttenV2,
)
from deepmd.dpmodel.fitting.projection.invariant import (
    InvarFitting,
)
from deepmd.execution.binding.executor import (
    ModelExecutor,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.cases.data.periodic import (
    periodic_geometry,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)
from tests.cases.model_inputs.dpa1 import (
    DPA1_CONFIG,
)
from tests.python.execution.graph_inputs.dpa1 import (
    dpa1_graph_model,
)
from tests.python.execution.graph_inputs.slots import (
    _assert_bounded_physics,
    _assert_compressed_physics,
    _assert_full_neighbors,
    _energy_model,
    _slot_prediction,
)
from tests.support.execution.tracing import (
    graph_example,
    trace_graph,
)


class TestDpa1GraphLower:
    def setup_method(self) -> None:
        self.device = default_device()
        self.rcut = 4.0
        self.rcut_smth = 0.5
        self.nt = 2
        self.type_map = ["foo", "bar"]

        self.coord, self.atype, self.cell = periodic_geometry(
            [0, 0, 0, 1, 1], self.device
        )

    def _make_model(
        self,
        attn_layer: int = 0,
        smooth: bool = False,
        precision: str = "float64",
        descriptor_cls: type[torch.nn.Module] = DescrptDPA1,
    ) -> EnergyModel:
        options = (
            {"smooth_type_embedding": smooth} if descriptor_cls is DescrptDPA1 else {}
        )
        ds = descriptor_cls(
            self.rcut,
            self.rcut_smth,
            20,
            self.nt,
            neuron=[3, 6],
            axis_neuron=2,
            attn=4,
            attn_layer=attn_layer,
            attn_dotr=True,
            attn_mask=False,
            activation_function="tanh",
            set_davg_zero=False,
            type_one_side=True,
            precision=precision,
            seed=GLOBAL_SEED,
            **options,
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
            baseline = forward_graph(model, self.coord, self.atype, box=box)
            record = model.serialize()
            if exclusion == "model":
                record["pair_exclude_types"] = [[0, 1]]
            else:
                record["descriptor"]["exclude_types"] = [[0, 1]]
            model = EnergyModel.deserialize(record).to(self.device).eval()

        assert not model_uses_bounded_neighbors(model)
        actual = forward_graph(
            model, self.coord, self.atype, box=box, do_atomic_virial=True
        )
        expected, _ = _slot_prediction(model, self.coord, self.atype, box)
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
        actual = forward_graph(model, self.coord, self.atype, box=self.cell)
        expected, _ = _slot_prediction(model, self.coord, self.atype, self.cell)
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
        out = traced(*sample.tensor_args(magnetic=False))
        ref = sample.evaluate(model, {}, do_atomic_virial=True)
        torch.testing.assert_close(out, ref, rtol=1e-12, atol=1e-12)

    def test_compiled_attention_hessian(self) -> None:
        """Reuse a Cartesian pullback as the number of attention pairs changes."""
        model = self._make_model(attn_layer=1).cpu().eval()
        runner = ModelExecutor(model)
        atype = self.atype[:, -3:].cpu()
        # The end atoms cross the cutoff while both remain near the middle one.
        coord = torch.tensor(
            [[[0.0, 0.0, 0.0], [1.5, 0.2, 0.0], [3.4, -0.1, 0.05]]],
            dtype=torch.float64,
            device=atype.device,
        )
        # The second frame places its final real atom across the direction
        # block boundary. Vacancies must contribute zero rows and columns.
        positions = coord.new_zeros((2, 12, 3))
        types = atype.new_full((2, 12), -1)
        positions[0, :3], positions[1, -3:] = coord[0], coord[0]
        types[0, :3], types[1, -3:] = atype[0], atype[0]
        coord, atype = positions, types
        for positions, labels in (
            (coord, atype),
            (coord[:, :0], atype[:, :0]),
            (coord, atype.new_full(atype.shape, -1)),
            (coord * 1.3, atype),
        ):
            expected = forward_graph(model, positions, labels, compute_hessian=True)[
                "hessian"
            ]
            with torch.inference_mode():
                actual = forward_graph(
                    model, positions, labels, compute_hessian=True, executor=runner
                )["hessian"]
            assert len(runner._graphs) == 1
            torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)

    @pytest.mark.parametrize("descriptor_cls", [DescrptDPA1, DescrptSeAttenV2])
    def test_smooth_attention_vacant_keys(
        self, descriptor_cls: type[torch.nn.Module]
    ) -> None:
        """Only bounded neighborhoods include vacant keys in the softmax."""
        model = self._make_model(
            attn_layer=2, smooth=True, descriptor_cls=descriptor_cls
        ).eval()
        assert not model_uses_bounded_neighbors(model)
        attention = model.get_descriptor().se_atten.dpa1_attention
        vacancies = []

        def capture(module: torch.nn.Module, args: tuple) -> None:
            vacancies.append(args[1].vacant_count)

        with attention.register_forward_pre_hook(capture):
            full = forward_graph(model, self.coord, self.atype, box=self.cell)
        assert vacancies == [None]
        _assert_full_neighbors(model, self.coord, self.atype, self.cell, full)
        model.get_descriptor().select_ranked_neighbors()
        with attention.register_forward_pre_hook(capture):
            bounded = forward_graph(model, self.coord, self.atype, box=self.cell)
        assert len(vacancies) == 2 and (vacancies[1] > 0).any()
        assert (full["energy"] - bounded["energy"]).abs().max() > 1e-10
        assert not torch.equal(full["force"], bounded["force"])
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
        descriptor.select_ranked_neighbors()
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
        uncompressed = forward_graph(model, coord, self.atype)
        descriptor.enable_compression(0.5)
        assert descriptor.compress
        assert descriptor.geo_compress == (options["attn_layer"] == 0)
        _assert_compressed_physics(model, coord, self.atype)
        actual = forward_graph(model, coord, self.atype)
        for key in ("atom_energy", "force", "virial"):
            torch.testing.assert_close(actual[key], uncompressed[key])
        if descriptor.geo_compress:
            return

        # At center 3, replacing both vacancies with atoms at the cutoff
        # preserves their normalized rows but creates two real attention keys.
        extra = coord[:, 3:4] + coord.new_tensor([[4, 0, 0], [-4, 0, 0]])
        filled = torch.cat((coord, extra), dim=1)
        types = torch.cat((self.atype, self.atype[:, :2]), dim=1)
        occupied, _ = _slot_prediction(model, filled, types)
        assert not torch.allclose(
            actual["atom_energy"][:, 3],
            occupied["atom_energy"][:, 3],
            rtol=1e-12,
            atol=1e-12,
        )


@pytest.mark.parametrize("training", [False, True])
def test_graph_forward_aparam_flattened_frames(training: bool) -> None:
    """Flattened training aparam must match the canonical per-atom layout."""
    model = dpa1_graph_model(default_device(), numb_aparam=2).train(training)
    model.neighbor_graph_method = "dense"
    nframes, nloc, nda = 2, 3, 2
    rng = torch.Generator(device=default_device()).manual_seed(GLOBAL_SEED)
    coord = (
        torch.rand(
            nframes,
            nloc,
            3,
            dtype=torch.float64,
            device=default_device(),
            generator=rng,
        )
        * 3.0
    )
    atype = torch.tensor([[0, 1, 0], [1, 0, 1]], device=default_device())
    box = torch.eye(3, dtype=torch.float64, device=default_device()).reshape(1, 9)
    box = box.repeat(nframes, 1) * 20.0
    # Distinct values across frames, atoms and components expose indexing errors.
    aparam = torch.linspace(
        0.1, 1.2, nframes * nloc * nda, dtype=torch.float64, device=default_device()
    ).reshape(nframes, nloc, nda)
    kwargs = {"box": box, "do_atomic_virial": True}
    ref = forward_graph(model, coord, atype, aparam=aparam, **kwargs)
    with pytest.raises(ValueError, match="aparam"):
        forward_graph(model, coord, atype, aparam=aparam.transpose(0, 1), **kwargs)
    out = forward_graph(
        model, coord, atype, aparam=aparam.reshape(nframes, nloc * nda), **kwargs
    )
    for key in ("atom_energy", "energy", "force", "virial", "atom_virial"):
        assert torch.isfinite(out[key]).all()
        torch.testing.assert_close(out[key], ref[key], rtol=1e-10, atol=1e-10)
    bumped = forward_graph(model, coord, atype, aparam=aparam + 1.5, **kwargs)
    assert not torch.allclose(out["energy"], bumped["energy"])


@pytest.mark.parametrize(
    ("descriptor", "precision"),
    [("se_atten", "float32"), ("se_atten_v2", "float32"), ("se_atten_v2", "float64")],
)
def test_compressed_graph_uses_compute_precision_edge_geometry(
    descriptor: str, precision: str
) -> None:
    """Compressed full neighborhoods retain the descriptor's geometry precision."""
    config = copy.deepcopy(DPA1_CONFIG)
    config["descriptor"].update(type=descriptor, precision=precision)
    if descriptor == "se_atten":
        config["descriptor"]["tebd_input_mode"] = "strip"
    model = build(config).eval()
    model.get_descriptor().enable_compression(0.5)
    assert model.atomic_model.graph_edge_dtype() == precision
    assert not model_uses_bounded_neighbors(model)
