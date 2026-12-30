# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 physical symmetries, native spin, serialization and training contracts.

The graph backbone and native wrapper are checked through their public
interfaces, including backend parity, export and magnetic-force training.
"""

import copy
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd.config.compat import (
    update_deepmd_input,
)
from deepmd.config.input import (
    normalize,
)
from deepmd.dpmodel.model import BaseModel as ReferenceModel
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.bindings.models import (
    BaseModel,
    EnergyModel,
    NativeSpinEnergyModel,
)
from deepmd.execution.descriptors.dpa4 import (
    DescrptDPA4,
)
from deepmd.execution.runtime import env as _env
from deepmd.export.graph import (
    trace_graph,
)
from deepmd.export.inputs import (
    TraceInputs,
)
from deepmd.export.metadata import (
    archive_metadata,
)
from deepmd.train.tasks import (
    DEFAULT_TASK_KEY,
)
from deepmd.train.update.hybrid_muon import (
    parameter_roles,
)
from deepmd.train.workflow import (
    get_trainer,
)

from ....cases.models.dpa4 import (
    four_atom_spin_inputs,
    jitter_zero_arrays,
    nio_model_config,
    tetrahedral_spin_configurations,
)
from ....cases.models.native_spin import (
    COMBINED_CHG_SPIN_CONFIG,
    NATIVE_SPIN_CONFIG,
    _build_native_spin_model_cpu,
)
from ....cases.paths import (
    NIO_SINGLE,
)
from ....cases.seed import (
    GLOBAL_SEED,
)
from ...export.export_helpers import (
    graph_example,
    graph_from_sample,
)


def _spin_model(config: dict, seed: int) -> EnergyModel:
    """Set nonzero residual projections for a spin-sensitive energy surface."""
    model = get_model(config)
    descriptor = model.atomic_model.descriptor
    data = jitter_zero_arrays(descriptor.serialize(), np.random.default_rng(seed))
    model.atomic_model.descriptor = DescrptDPA4.deserialize(data)
    return model.to(_env.DEVICE).eval()


def test_spin_backbone_input_projections() -> None:
    """Descriptor-level spin inputs use AdamW even without a magnetic output head."""
    config = nio_model_config()
    config["descriptor"]["use_spin"] = [True, False]
    model = get_model(config)
    descriptor = model.atomic_model.descriptor
    roles = zip(model.parameters(), parameter_roles(model), strict=True)
    assert {p for p, role in roles if p.ndim == 2 and role == "adamw"} == {
        descriptor.env_seed_embedding.rbf_proj_layer1.w,
        descriptor.env_seed_embedding.spin_output_proj.w,
        descriptor.radial_embedding.net[0].w,
        descriptor.spin_embedding.mag_layer2.w,
        descriptor.spin_embedding.pair_layer.w,
    }


def _spin_frame() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate a periodic cluster with nonzero input spin on both species."""
    device = _env.DEVICE
    generator = torch.Generator(device=device).manual_seed(GLOBAL_SEED)
    cell = torch.rand((3, 3), dtype=torch.float64, device=device, generator=generator)
    cell = cell + cell.T + 5.0 * torch.eye(3, device=device)
    coord = torch.rand(
        (1, 6, 3), dtype=torch.float64, device=device, generator=generator
    )
    atype = torch.tensor([[0, 0, 0, 1, 1, 1]], dtype=torch.int64, device=device)
    spin = torch.rand(
        coord.shape, dtype=torch.float64, device=device, generator=generator
    )
    return coord @ cell, atype, spin, cell.reshape(1, 9)


def test_graph_magnetic_force_and_hessian() -> None:
    """Magnetic forces are negative spin derivatives on a spin-dependent surface."""
    # Descriptor-level moments condition a plain energy model without a spin wrapper.
    config = nio_model_config()
    config["descriptor"]["use_spin"] = [True, False]
    model = _spin_model(config, 99)
    coord, atype, spin, box = _spin_frame()
    spin = spin * (atype == 0)[..., None]
    out = model.call_common(coord, atype, box, spin=spin, neighbor_graph_method="dense")
    scaled = model.call_common(coord, atype, box, spin=2.0 * spin)
    assert (out["energy_redu"] - scaled["energy_redu"]).abs().max() > 1e-6

    # Each pair of frames changes just one component of the same site.
    eps = 1e-4
    shifts = eps * torch.eye(spin.numel(), dtype=spin.dtype, device=spin.device)
    offsets = shifts.reshape(-1, *spin.shape[1:])
    moments = torch.cat((spin + offsets, spin - offsets))
    count = len(moments)
    energy = model.call_common(
        coord.expand(count, -1, -1),
        atype.expand(count, -1),
        box.expand(count, -1),
        spin=moments,
    )["energy_redu"]
    upper, lower = energy.chunk(2)
    expected = ((lower - upper) / (2 * eps)).reshape_as(spin)
    torch.testing.assert_close(
        out["energy_derv_r_mag"].reshape_as(spin), expected, rtol=1e-7, atol=1e-6
    )

    # Omitting moments after a magnetic evaluation must clear magnetic outputs.
    plain = model.call_common(coord, atype, box)
    repeated = model.call_common(coord, atype, box)
    assert "energy_derv_r_mag" not in plain and "energy_derv_r_mag" not in repeated
    # Atomic reductions may reorder additions on CUDA.
    rtol, atol = (0.0, 0.0) if coord.device.type == "cpu" else (1e-10, 1e-12)
    for key in ("energy_redu", "energy_derv_r"):
        torch.testing.assert_close(plain[key], repeated[key], rtol=rtol, atol=atol)

    model.enable_hessian()
    hessians = [
        model.call_common(coord.clone().requires_grad_(True), atype, box, spin=moment)[
            "energy_derv_r_derv_r"
        ]
        for moment in (spin, 2.0 * spin)
    ]
    assert (hessians[0] - hessians[1]).abs().max() > 1e-6


def test_native_spin_predictions_and_reload() -> None:
    """Only magnetic sites respond to the unmasked input moments."""
    from deepmd.execution.programs.contract import (
        model_exports_graph_lower,
    )

    coord, atype, spin, box = _spin_frame()
    model = _spin_model(NATIVE_SPIN_CONFIG, 11)
    out = model(coord, atype, spin, box=box, do_atomic_virial=True)
    assert out["force_mag"].shape == out["force"].shape == (1, 6, 3)
    assert out["atom_virial"].shape == (1, 6, 9)
    torch.testing.assert_close(
        out["mask_mag"], (atype == 0).unsqueeze(-1), rtol=0, atol=0
    )
    assert torch.all(out["force_mag"][atype == 1] == 0)
    assert out["force_mag"][atype == 0].abs().max() > 1e-6

    restored = BaseModel.deserialize(model.serialize()).to(_env.DEVICE).eval()
    assert isinstance(restored, NativeSpinEnergyModel)
    assert model_exports_graph_lower(restored)
    actual = restored(coord, atype, spin, box=box, do_atomic_virial=True)
    for key in ("energy", "force", "force_mag", "atom_virial"):
        torch.testing.assert_close(actual[key], out[key], rtol=1e-12, atol=1e-12)


def test_padding_is_not_magnetic_when_last_type_is() -> None:
    """An absent atom never aliases the last magnetic type."""
    config = copy.deepcopy(NATIVE_SPIN_CONFIG)
    config["spin"]["use_spin"] = [False, True]
    model = get_model(config).to(_env.DEVICE)
    coord, atype, spin, box = _spin_frame()
    atype[:, -1] = -1
    out = model(coord, atype, spin, box=box)
    torch.testing.assert_close(out["mask_mag"], (atype == 1).unsqueeze(-1))
    assert torch.all(out["force_mag"][atype != 1] == 0)


def _build_spin_graph_sample(
    model: NativeSpinEnergyModel,
    *,
    nframes: int = 2,
    nloc: int = 7,
    capacity: int | None = 175,
) -> TraceInputs:
    """Supply nonzero moments to exercise the equivariant spin embedding."""
    generator = torch.Generator(device="cpu").manual_seed(GLOBAL_SEED)
    spin = 0.1 + torch.rand(nframes * nloc, 3, dtype=torch.float64, generator=generator)
    return graph_example(
        model,
        capacity=capacity,
        nframes=nframes,
        nloc=nloc,
        dtype=torch.float64,
        device=torch.device("cpu"),
        spin=spin,
    )


def test_spin_graph_dynamic_export() -> None:
    """Trace magnetic forces and replay a smaller graph with dynamic axes."""
    model = _build_native_spin_model_cpu()
    sample = _build_spin_graph_sample(model)
    assert sample.args[10] is sample.named()["spin"]
    traced = trace_graph(model, sample, do_atomic_virial=True)
    exported = torch.export.export(
        traced,
        sample.args,
        dynamic_shapes=sample.dynamic_shapes,
        strict=False,
        prefer_deferred_runtime_asserts_over_guards=True,
    )
    # The three-site sample owns only oxygen atoms. With four sites a nickel
    # atom also becomes local, so both zero and nonzero responses are required.
    deployed = exported.module()
    for graph, inputs, tolerance, magnetic in (
        (traced, sample, 1e-12, True),
        (
            deployed,
            _build_spin_graph_sample(model, nframes=1, nloc=3, capacity=None),
            1e-10,
            False,
        ),
        (
            deployed,
            _build_spin_graph_sample(model, nframes=1, nloc=4, capacity=None),
            1e-10,
            True,
        ),
    ):
        out = graph(*inputs.args)
        ref = graph_from_sample(inputs).evaluate(
            model, {}, internal=True, do_atomic_virial=True
        )
        if magnetic:
            assert out["force_mag"].abs().max() > 1e-6
        else:
            assert torch.all(out["force_mag"] == 0)
        for key, internal in (
            ("atom_energy", "energy"),
            ("energy", "energy_redu"),
            ("force", "energy_derv_r"),
            ("force_mag", "energy_derv_r_mag"),
            ("virial", "energy_derv_c_redu"),
            ("atom_virial", "energy_derv_c"),
        ):
            assert torch.isfinite(out[key]).all()
            torch.testing.assert_close(
                out[key],
                ref[internal].reshape_as(out[key]),
                rtol=tolerance,
                atol=tolerance,
            )


def test_traced_magnetic_force_backward(monkeypatch: pytest.MonkeyPatch) -> None:
    """Eager evaluation and the training trace preserve both node layouts."""
    from deepmd.execution.programs.executor import (
        ModelExecutor,
    )

    # ``make_fx`` and the rebuilt graph exercise the compile boundary. The
    # identity backend keeps this regression independent of platform
    # toolchains while preserving the traced forward and double backward.
    monkeypatch.setattr(torch, "compile", lambda model, **_: model)

    model = _build_native_spin_model_cpu()
    compiled = ModelExecutor(model)
    coord = torch.tensor(
        [
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 1.0, 0.0],
                [1.0, 0.0, 1.0],
            ]
        ],
        dtype=torch.float64,
    ).repeat(2, 1, 1)
    atype = torch.tensor([[0, 0, 0, 1, 1, 1]], dtype=torch.int64).repeat(2, 1)
    spin = (torch.arange(18, dtype=torch.float64).reshape(1, 6, 3) / 20.0 + 0.1).repeat(
        2, 1, 1
    )
    box = (8.0 * torch.eye(3, dtype=torch.float64)).reshape(1, 9).repeat(2, 1)
    atype[1, -2:] = -1
    coord[1, -2:] = 0.0
    spin[1, -2:] = 0.0

    real_atom = atype >= 0
    n_node = real_atom.sum(dim=1)
    for training in (False, True):
        model.train(training)
        result = compiled(coord, atype, box=box, spin=spin)
        ragged = compiled(
            coord[real_atom],
            atype[real_atom],
            n_node=n_node,
            box=box,
            spin=spin[real_atom],
        )
        assert len(compiled._graphs) == int(training)
        assert result["force"].shape == result["force_mag"].shape == (2, 6, 3)
        assert result["mask_mag"].shape == (2, 6, 1)
        assert torch.all(result["force"][~real_atom] == 0.0)
        assert torch.all(result["force_mag"][~real_atom] == 0.0)
        assert torch.all(~result["mask_mag"][~real_atom])
        torch.testing.assert_close(result["mask"].bool(), real_atom)
        torch.testing.assert_close(ragged["n_node"], n_node)
        for key in ("energy", "virial"):
            torch.testing.assert_close(ragged[key], result[key])
        for key in ("atom_energy", "force", "force_mag", "mask", "mask_mag"):
            torch.testing.assert_close(ragged[key], result[key][real_atom])

    ragged["force_mag"].square().sum().backward()
    assert any(
        parameter.grad is not None and torch.any(parameter.grad != 0)
        for name, parameter in model.named_parameters()
        if "spin_embedding" in name
    )


_TRAIN_MODEL_CONFIG = {
    "type": "dpa4",
    "type_map": ["Ni", "O"],
    "descriptor": {
        "type": "dpa4",
        "rcut": 4.0,
        "sel": 40,
        "channels": 8,
        "n_radial": 4,
        "lmax": 1,
        "mmax": 1,
        "n_blocks": 1,
        "precision": "float64",
        "seed": 1,
    },
    "fitting_net": {
        "type": "dpa4_ener",
        "neuron": [8],
        "precision": "float64",
        "seed": 1,
    },
    "spin": {"use_spin": [True, False], "scheme": "native"},
}


def _make_train_config(data_dir: str, numb_steps: int = 2) -> dict:
    """Build a minimal native-spin DPA4 training config pointing at *data_dir*.

    Both real-force (``fr``) and magnetic-force (``fm``) terms contribute to
    ``ener_spin`` so magnetic force errors reach the spin-embedding parameters.
    """
    return {
        "model": copy.deepcopy(_TRAIN_MODEL_CONFIG),
        "learning_rate": {
            "type": "exp",
            "decay_steps": 500,
            "start_lr": 0.001,
            "stop_lr": 3.51e-8,
        },
        "loss": {
            "type": "ener_spin",
            "start_pref_e": 0.02,
            "limit_pref_e": 1,
            "start_pref_fr": 1000,
            "limit_pref_fr": 1,
            "start_pref_fm": 1000,
            "limit_pref_fm": 1,
        },
        "training": {
            "training_data": {"systems": [data_dir], "batch_size": 1},
            "validation_data": {
                "systems": [data_dir],
                "batch_size": 1,
                "numb_btch": 1,
            },
            "numb_steps": numb_steps,
            "seed": 10,
            "disp_file": "lcurve.out",
            "disp_freq": 1,
            "save_freq": numb_steps,
        },
    }


def _normalized(config: dict) -> dict:
    return normalize(update_deepmd_input(config, warning=False))


@pytest.mark.parametrize("conditioned", [False, True])
def test_magnetic_force_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, conditioned: bool
) -> None:
    """The NiO data omit charge_spin and use the configured default when required."""
    monkeypatch.chdir(tmp_path)
    config = _make_train_config(NIO_SINGLE)
    if conditioned:
        config["model"]["descriptor"].update(
            add_chg_spin_ebd=True, default_chg_spin=[0.0, 2.0]
        )
    trainer = get_trainer(_normalized(config))
    task = trainer.tasks[DEFAULT_TASK_KEY]
    model = task.model
    assert isinstance(model, NativeSpinEnergyModel)
    assert model.has_chg_spin_ebd() is conditioned
    if conditioned:
        assert model.get_default_chg_spin() == [0.0, 2.0]
    for step in range(2):
        result = trainer.train_step(task, step)
        assert result.step_applied
        rmse = result.display_metrics()["rmse"]
        assert torch.isfinite(rmse) and rmse > 0
    assert any(
        parameter.grad is not None and torch.any(parameter.grad != 0)
        for name, parameter in model.named_parameters()
        if "spin_embedding" in name
    )


def test_magnetic_force_is_live_after_finetune(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fine-tuning must rebuild the magnetic mask after nonmagnetic pretraining."""
    from deepmd.train.prepare.finetune import (
        get_finetune_rules,
    )
    from deepmd.train.progress.checkpoint import (
        TrainingSource,
    )

    monkeypatch.chdir(tmp_path)
    # Phase 1: pretrain with no type declared magnetic, then checkpoint.
    pretrain_config = _make_train_config(NIO_SINGLE, numb_steps=1)
    pretrain_config["model"]["spin"]["use_spin"] = [False, False]
    get_trainer(_normalized(pretrain_config)).run()
    checkpoint = tmp_path / "model.ckpt.pt"
    assert checkpoint.is_file(), "pretraining wrote no checkpoint"
    # Phase 2: fine-tune with Ni magnetic, through the production rules.
    finetune_config = _normalized(_make_train_config(NIO_SINGLE, numb_steps=1))
    source = TrainingSource.load(finetune_model=str(checkpoint))
    finetune_config["model"], finetune_links = get_finetune_rules(
        source, finetune_config["model"]
    )
    trainer = get_trainer(
        finetune_config,
        source=source,
        finetune_links=finetune_links,
    )
    task = trainer.tasks[DEFAULT_TASK_KEY]
    descriptor = task.model.atomic_model.descriptor
    assert torch.all(descriptor.spin_embedding.mag_layer2.w == 0.0)
    assert torch.all(descriptor.spin_embedding.pair_layer.w == 0.0)
    assert torch.all(descriptor.env_seed_embedding.spin_output_proj.w == 0.0)

    result = trainer.train_step(task, 0)
    assert result.step_applied
    magnetic_error = result.display_metrics()["rmse_fm"]
    assert torch.isfinite(magnetic_error)
    assert magnetic_error > 0.0, (
        "the magnetic force error is exactly zero after fine-tuning: the "
        "per-type spin gate was inherited from the spin-free pretraining "
        "instead of being rebuilt from `use_spin`"
    )


@pytest.mark.parametrize("allow_missing", [True, False])
def test_spin_data_requirement(allow_missing: bool) -> None:
    """Index and symbol selections reach both the descriptor and the input reader."""
    from deepmd.train.tasks import (
        get_additional_data_requirement,
    )

    config = copy.deepcopy(NATIVE_SPIN_CONFIG)
    config["spin"]["use_spin"] = [0] if allow_missing else ["Ni"]
    if allow_missing:
        config["spin"]["allow_missing_label"] = True
    model = get_model(config)
    assert model.spin.use_spin.tolist() == [True, False]
    assert list(model.atomic_model.descriptor.use_spin) == [True, False]
    assert model.spin.allow_missing_label is allow_missing
    reqs = get_additional_data_requirement(model)
    spin_req = next(rr for rr in reqs if rr.key == "spin")
    assert spin_req.must is not allow_missing
    assert spin_req.default == 0.0
    assert spin_req.source_policy == ("default" if allow_missing else "tracked")


def test_charge_and_moments() -> None:
    """Both categorical frame conditions and local moments change the same energy."""
    model = _spin_model(COMBINED_CHG_SPIN_CONFIG, 3).cpu()
    assert model.has_chg_spin_ebd() and model.has_spin()
    record = model.serialize()
    tensor = BaseModel.deserialize(record).cpu().eval()
    reference = ReferenceModel.deserialize(record)
    coord, atype, spin, _ = four_atom_spin_inputs()
    conditions = np.array([[0.0, 0.0], [1.0, 2.0], [0.0, 0.0]])
    coord = np.repeat(coord, 3, axis=0)
    atype = np.repeat(atype, 3, axis=0)
    spin = np.concatenate([spin, spin, 2 * spin])
    expected = reference(coord, atype, spin, charge_spin=conditions)
    args = tuple(torch.from_numpy(x) for x in (coord, atype, spin))
    states = torch.from_numpy(conditions)
    out = model(*args, charge_spin=states)
    reloaded = tensor(*args, charge_spin=states)
    for key in ("energy", "force", "force_mag"):
        torch.testing.assert_close(reloaded[key], out[key], rtol=1e-12, atol=1e-12)
    assert out["force_mag"][0].abs().max() > 1e-6
    np.testing.assert_allclose(
        out["energy"].detach().numpy(), expected["energy"], rtol=1e-12, atol=1e-12
    )
    for i in (1, 2):
        assert not np.allclose(expected["energy"][0], expected["energy"][i])
        assert (out["energy"][0] - out["energy"][i]).abs().max() > 1e-10

    sample = _build_spin_graph_sample(model)
    charge_spin = sample.named()["charge_spin"]
    assert sample.args[13] is charge_spin
    charge_spin.copy_(charge_spin.new_tensor([1.0, 2.0]))
    traced = trace_graph(model, sample)
    result = traced(*sample.args)
    ref = graph_from_sample(sample).evaluate(model, {}, internal=True)
    torch.testing.assert_close(
        result["energy"], ref["energy_redu"], rtol=1e-12, atol=1e-12
    )
    torch.testing.assert_close(
        result["force_mag"],
        ref["energy_derv_r_mag"].squeeze(-2),
        rtol=1e-12,
        atol=1e-12,
    )
    other = traced(*sample.args[:-1], torch.zeros_like(charge_spin))
    assert (result["energy"] - other["energy"]).abs().max() > 1e-10


def test_spin_pair_exclusions() -> None:
    """Model exclusions affect the physical graph and are preserved for the host."""
    config = {**NATIVE_SPIN_CONFIG, "pair_exclude_types": [[0, 1]]}
    excluded = _spin_model(config, 11)
    assert [list(pair) for pair in excluded.atomic_model.pair_exclude_types] == [[0, 1]]
    record = excluded.serialize()
    record["pair_exclude_types"] = []
    baseline = BaseModel.deserialize(record).to(_env.DEVICE).eval()
    coord, atype, spin, box = _spin_frame()
    for model, pairs in ((excluded, [[0, 1]]), (baseline, [])):
        assert not model.atomic_model.descriptor.exclude_types
        meta = archive_metadata(model, lower_kind="graph")
        assert meta["spin_scheme"] == "native"
        assert "virtual_scale" not in meta
        assert meta["pair_exclude_types"] == pairs
    e_excl = excluded(coord, atype, spin, box=box)["energy"]
    e_base = baseline(coord, atype, spin, box=box)["energy"]
    assert (e_excl - e_base).abs().max() > 1e-6


@pytest.mark.parametrize("spin_mode", ["exchange", "orbit"])
def test_native_spin_resolves_zero_total_neighbor_correlations(
    spin_mode: str,
) -> None:
    """Equal first spin moments retain distinct second-order correlations."""
    config = copy.deepcopy(NATIVE_SPIN_CONFIG)
    config["spin"]["scheme"] = f"native:{spin_mode}"
    model = get_model(config)
    model = model.to(device="cpu", dtype=torch.float64).eval()
    generator = torch.Generator().manual_seed(37)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(
                0.1
                * torch.randn(
                    parameter.shape, generator=generator, dtype=parameter.dtype
                )
            )
    coord, atype, spin_a, spin_b = (
        torch.from_numpy(value) for value in tetrahedral_spin_configurations()
    )
    first = model(coord, atype, spin_a)
    second = model(coord, atype, spin_b)
    zero = model(coord, atype, torch.zeros_like(spin_a))
    assert (first["energy"] - zero["energy"]).abs().max() > 1e-8
    assert (first["energy"] - second["energy"]).abs().max() > 1e-8


def test_native_spin_requires_environment_seed() -> None:
    """The native model retains its neighbor spin-correlation path."""
    config = copy.deepcopy(NATIVE_SPIN_CONFIG)
    config["descriptor"]["use_env_seed"] = False
    with pytest.raises(ValueError, match=r"Native spin requires.*use_env_seed=True"):
        get_model(config)


@pytest.mark.parametrize(
    ("spin_mode", "variant"),
    [
        ("exchange", "none"),
        ("orbit", "none"),
        ("orbit", "edge"),
        ("orbit", "node"),
        ("exchange", "node_so3"),
        ("orbit", "message_so3"),
        ("orbit", "ffn_so3"),
        ("exchange", "readout_glu"),
        ("orbit", "readout_mlp"),
    ],
)
def test_native_spin_physical_symmetries(spin_mode: str, variant: str) -> None:
    """Energy and its gradients obey time reversal and axial O(3) transformations."""
    config = copy.deepcopy(NATIVE_SPIN_CONFIG)
    config["spin"]["scheme"] = f"native:{spin_mode}"
    config["descriptor"].update(
        edge_cartesian=variant == "edge",
        node_cartesian="default:1" if variant == "node" else "none",
    )
    grid_option = {
        "node_so3": "node_wise_so3",
        "message_so3": "message_node_so3",
        "ffn_so3": "ffn_so3_grid",
    }.get(variant)
    if grid_option is not None:
        config["descriptor"][grid_option] = True
    if variant.startswith("readout_"):
        config["descriptor"].update(
            n_blocks=1,
            so3_readout=variant.removeprefix("readout_"),
            readout_layers=2,
        )
    model = get_model(config)
    descriptor = model.atomic_model.descriptor
    state = jitter_zero_arrays(descriptor.serialize(), np.random.default_rng(517))
    model.atomic_model.descriptor = type(descriptor).deserialize(state)
    model = model.to(device="cpu", dtype=torch.float64).eval()
    coord, atype, spin, _ = (
        torch.from_numpy(value) for value in four_atom_spin_inputs()
    )
    original = model(coord, atype, spin)
    flipped = model(coord, atype, -spin)
    for key in ("energy", "force", "virial"):
        torch.testing.assert_close(flipped[key], original[key], atol=0.0, rtol=0.0)
    torch.testing.assert_close(
        flipped["force_mag"], -original["force_mag"], atol=0.0, rtol=0.0
    )
    zero = model(coord, atype, torch.zeros_like(spin))
    torch.testing.assert_close(
        zero["force_mag"], torch.zeros_like(spin), atol=0.0, rtol=0.0
    )
    assert original["force_mag"].abs().max() > 1e-8
    assert (original["energy"] - zero["energy"]).abs().max() > 1e-8
    torch.testing.assert_close(
        original["force_mag"][:, 2],
        torch.zeros_like(spin[:, 2]),
        atol=0.0,
        rtol=0.0,
    )

    generator = torch.Generator().manual_seed(19)
    rotation, _ = torch.linalg.qr(
        torch.randn(3, 3, generator=generator, dtype=torch.float64)
    )
    rotation = rotation * torch.linalg.det(rotation)
    for transform in (rotation, -rotation, -torch.eye(3, dtype=torch.float64)):
        axial = torch.linalg.det(transform) * transform
        transformed = model(coord @ transform.T, atype, spin @ axial.T)
        torch.testing.assert_close(
            transformed["energy"], original["energy"], atol=2e-10, rtol=2e-10
        )
        torch.testing.assert_close(
            transformed["force"],
            original["force"] @ transform.T,
            atol=2e-9,
            rtol=2e-9,
        )
        torch.testing.assert_close(
            transformed["force_mag"],
            original["force_mag"] @ axial.T,
            atol=2e-9,
            rtol=2e-9,
        )
    if spin_mode == "exchange":
        rotated = model(coord, atype, spin @ rotation.T)
        torch.testing.assert_close(
            rotated["energy"], original["energy"], atol=2e-12, rtol=2e-12
        )
        torch.testing.assert_close(
            rotated["force_mag"],
            original["force_mag"] @ rotation.T,
            atol=2e-11,
            rtol=2e-11,
        )
    else:
        rotated = model(coord, atype, spin @ rotation.T)
        assert (rotated["energy"] - original["energy"]).abs().max() > 1e-8


@pytest.mark.parametrize(
    "options",
    [
        {},
        {
            "use_env_seed": False,
            "s2_activation": [False, False],
            "glu_activation": False,
        },
        {"s2_activation": [True, True], "lebedev_quadrature": False},
        {"s2_activation": [True, True], "grid_mlp": True},
        {"s2_activation": [True, True], "grid_branch": [2, 2, 2]},
        {"node_wise_s2": True, "message_node_s2": True},
        {
            "node_wise_so3": True,
            "message_node_so3": True,
            "grid_mlp": True,
            "grid_branch": [0, 2, 0],
        },
        {"ffn_so3_grid": True, "kmax": 1, "grid_mlp": True},
        {"ffn_so3_grid": True, "kmax": 2, "grid_branch": [0, 0, 2]},
        {"so3_readout": "glu", "readout_layers": 2, "readout_norm": True},
        {"so3_readout": "mlp", "readout_layers": 2, "kmax": 2},
        {"edge_cartesian": True, "node_cartesian": "default:2"},
        {
            "n_focus": 2,
            "atten_f_mix": True,
            "atten_v_proj": True,
            "atten_o_proj": True,
            "n_atten_head": 2,
        },
        {"radial_so2_mode": "degree", "radial_so2_rank": 0},
        {
            "radial_so2_mode": "degree_channel",
            "radial_so2_rank": 0,
            "so2_attn_res": "dependent",
            "mixing_layers": 2,
        },
        {
            "full_attn_res": "dependent",
            "extra_node_l": 1,
            "l_schedule": [2, 1],
            "so3_readout": "mlp",
        },
        {"extra_node_l": 1, "l_schedule": [1, 2], "so3_readout": "mlp"},
        {"block_attn_res": "independent", "l_schedule": [2, 1]},
        {"n_blocks": 0, "extra_node_l": 1, "so3_readout": "mlp"},
    ],
)
def test_o3_spin_free_physical_symmetries(options: dict) -> None:
    """Every descriptor branch preserves inversion for nonzero trained weights."""
    config = copy.deepcopy(NATIVE_SPIN_CONFIG)
    config.pop("spin")
    config["descriptor"].update(parity=True, channels=8, **options)
    model = get_model(config)
    model = model.to(device="cpu", dtype=torch.float64).eval()
    generator = torch.Generator().manual_seed(517)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(
                0.05
                * torch.randn(
                    parameter.shape, generator=generator, dtype=parameter.dtype
                )
            )
    coord, atype, _, _ = (torch.from_numpy(value) for value in four_atom_spin_inputs())
    original = model(coord, atype)
    inverted = model(-coord, atype)
    assert original["force"].abs().max() > 1e-8
    torch.testing.assert_close(
        inverted["energy"], original["energy"], atol=2e-10, rtol=2e-10
    )
    torch.testing.assert_close(
        inverted["force"], -original["force"], atol=2e-9, rtol=2e-9
    )
    torch.testing.assert_close(
        inverted["virial"], original["virial"], atol=2e-9, rtol=2e-9
    )


@pytest.mark.parametrize("native", [False, True])
def test_o3_energy_force_with_bridging(native: bool) -> None:
    """Analytical bridging preserves inversion symmetry and total torque."""
    config = copy.deepcopy(NATIVE_SPIN_CONFIG)
    if not native:
        config.pop("spin")
    config["bridging_method"] = "zbl"
    config["descriptor"].update(
        parity=True,
        channels=8,
        l_schedule=[1, 2],
        ffn_so3_grid=True,
        so3_readout="mlp",
    )
    model = get_model(config).to(device="cpu", dtype=torch.float64).eval()
    generator = torch.Generator().manual_seed(541)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(
                0.05
                * torch.randn(
                    parameter.shape, generator=generator, dtype=parameter.dtype
                )
            )
    coord, atype, spin, _ = (
        torch.from_numpy(value) for value in four_atom_spin_inputs()
    )
    args = (atype, spin) if native else (atype,)
    original = model(coord, *args)
    inverted = model(-coord, *args)
    assert original["force"].abs().max() > 1e-8
    for key, sign in (("energy", 1), ("force", -1), ("virial", 1)):
        torch.testing.assert_close(
            inverted[key], sign * original[key], atol=2e-9, rtol=2e-9
        )
    if native:
        # Spin-orbit coupling exchanges torque between positions and spins.
        orbital = torch.linalg.cross(coord, original["force"]).sum(dim=1)
        magnetic = torch.linalg.cross(spin, original["force_mag"]).sum(dim=1)
        assert magnetic.abs().max() > 1e-8
        torch.testing.assert_close(orbital, -magnetic, atol=2e-8, rtol=0)
        assert original["force_mag"].abs().max() > 1e-8
        torch.testing.assert_close(
            inverted["force_mag"], original["force_mag"], atol=2e-9, rtol=2e-9
        )
        reversed_spin = model(coord, atype, -spin)
        torch.testing.assert_close(
            reversed_spin["energy"], original["energy"], atol=0.0, rtol=0.0
        )
        torch.testing.assert_close(
            reversed_spin["force_mag"], -original["force_mag"], atol=0.0, rtol=0.0
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.usefixtures("tf32_disabled", "calibrated_so2_device")
@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize(
    "gate,binding,training",
    [
        ("DP_CUDA_INFER", "_cuda_conv_fn", False),
        ("DP_TRITON_INFER", "_triton_value_path", False),
        ("DP_CUDA_TRAIN", "_cuda_value_train", True),
        ("DP_TRITON_TRAIN", "_flash_atten_train_fn", True),
    ],
)
def test_o3_accelerated_model_matches_dense(
    monkeypatch: pytest.MonkeyPatch,
    native: bool,
    gate: str,
    binding: str,
    training: bool,
) -> None:
    """Fused value paths preserve parity and force-loss parameter gradients."""
    config = copy.deepcopy(NATIVE_SPIN_CONFIG)
    if not native:
        config.pop("spin")
    config["enable_tf32"] = False
    config["descriptor"].update(
        parity=True,
        channels=48,
        focus_dim=32,
        l_schedule=[1, 2],
        mixing_layers=[2, 3],
        precision="float32",
        use_amp=False,
        message_node_so3=True,
        ffn_so3_grid=True,
        grid_branch=[0, 0, 1],
        so3_readout="mlp",
    )
    config["fitting_net"]["precision"] = "float32"
    for name in (
        "DP_CUDA_INFER",
        "DP_TRITON_INFER",
        "DP_CUDA_TRAIN",
        "DP_TRITON_TRAIN",
    ):
        monkeypatch.setenv(name, "0")
    dense = get_model(config).to("cuda")
    generator = torch.Generator(device="cuda").manual_seed(541)
    with torch.no_grad():
        for parameter in dense.parameters():
            parameter.add_(
                0.05
                * torch.randn(
                    parameter.shape,
                    generator=generator,
                    device="cuda",
                    dtype=parameter.dtype,
                )
            )
    monkeypatch.setenv(gate, "1" if training else "2")
    fused = get_model(config).to("cuda")
    fused.load_state_dict(dense.state_dict())
    assert all(
        getattr(block.so2_conv, binding) is not None
        for block in fused.atomic_model.descriptor.blocks
    )
    dense.train(training)
    fused.train(training)
    coord, atype, spin, _ = (
        torch.from_numpy(value).to("cuda") for value in four_atom_spin_inputs()
    )
    args = (atype, spin.float()) if native else (atype,)
    expected = dense(coord.float(), *args)
    actual = fused(coord.float(), *args)
    inverted = fused(-coord.float(), *args)
    for key, sign in (("energy", 1), ("force", -1), ("virial", 1)):
        torch.testing.assert_close(actual[key], expected[key], atol=2e-5, rtol=2e-4)
        torch.testing.assert_close(
            inverted[key], sign * actual[key], atol=2e-5, rtol=2e-4
        )
    if native:
        assert expected["force_mag"].abs().max() > 1e-8
        torch.testing.assert_close(
            actual["force_mag"], expected["force_mag"], atol=2e-5, rtol=2e-4
        )
        torch.testing.assert_close(
            inverted["force_mag"], actual["force_mag"], atol=2e-5, rtol=2e-4
        )
    if training:
        from ...execution.kernels.conditioning import (
            assert_conditioned,
            deviations,
        )

        monkeypatch.setenv(gate, "0")
        gold_config = copy.deepcopy(config)
        gold_config["descriptor"]["precision"] = "float64"
        gold_config["fitting_net"]["precision"] = "float64"
        gold = get_model(gold_config).to("cuda").train()
        gold.load_state_dict(dense.state_dict())
        gold_args = (atype, spin) if native else (atype,)
        gold_out = gold(coord, *gold_args)
        (gold_out["energy"].sum() + gold_out["force"].square().sum()).backward()
        for out in (expected, actual):
            (out["energy"].sum() + out["force"].square().sum()).backward()
        truth, reference, result = [], [], []
        for (name, p), q, g in zip(
            dense.named_parameters(), fused.parameters(), gold.parameters(), strict=True
        ):
            if p.grad is None:
                assert q.grad is None and g.grad is None, name
            else:
                # Normalize each parameter tensor independently before the joint
                # model-level comparison, retaining small gradient tensors while
                # sharing the observed roundoff budget of the complete chain.
                scale = g.grad.abs().max().clamp_min(1.0)
                truth.append((g.grad / scale).flatten())
                reference.append((p.grad / scale).flatten())
                result.append((q.grad / scale).flatten())
        assert_conditioned(
            deviations(
                ["force-loss parameter gradients"],
                [torch.cat(truth)],
                [torch.cat(reference)],
                [torch.cat(result)],
                factor=4.0,
                working_dtype=torch.float32,
            )
        )


@pytest.mark.parametrize(
    ("backend", "descriptor", "scheme", "expected"),
    [
        ("dpmodel", "dpa4", "native:orbit", "orbit"),
        ("dpmodel", "dpa4c", "native:exchange", "exchange"),
        ("torch", "dpa4", "native:nonsoc", "exchange"),
        ("torch", "dpa4c", "native:soc", "orbit"),
    ],
)
def test_native_scheme_builds_and_serializes_mode(
    backend: str, descriptor: str, scheme: str, expected: str
) -> None:
    """Spin mode and magnetic species survive a reordered subset and reload."""
    if backend == "torch":
        from deepmd.execution.bindings.factory import (
            get_model,
        )
    else:
        from deepmd.config.factory import (
            get_model,
        )

    config = {
        "type": "standard",
        "type_map": ["Fe", "C", "O"],
        "descriptor": {
            "type": descriptor,
            "rcut": 3.0,
            "channels": 8,
            "n_radial": 4,
            "lmax": 2,
            "precision": "float64",
            "seed": 7,
        },
        "fitting_net": {
            "type": "dpa4_ener" if descriptor == "dpa4" else "ener",
            "neuron": [4],
        },
        "spin": {"scheme": scheme, "use_spin": [True, False, False]},
    }
    if descriptor == "dpa4":
        config["descriptor"].update(sel=8, n_blocks=1, mmax=1, random_gamma=False)
    model = get_model(config)
    assert model.atomic_model.descriptor.spin_mode == expected
    model.change_type_map(["C", "Fe"])
    restored = type(model).deserialize(model.serialize())
    assert restored.atomic_model.descriptor.spin_mode == expected
    coord, atype, spin, _ = four_atom_spin_inputs()
    if backend == "torch":
        coord, atype, spin = (
            torch.as_tensor(value, device=_env.DEVICE) for value in (coord, atype, spin)
        )
    for current in (model, restored):
        assert current.ntypes_real == 2
        output = current(coord, 1 - atype, spin)
        assert output["mask_mag"].tolist() == (atype == 0)[..., None].tolist()
