# SPDX-License-Identifier: LGPL-3.0-or-later
"""Element coverage for descriptor statistics and composite models."""

from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd.data.paths import (
    DPPath,
)
from deepmd.data.stat_file import (
    load_observed_types,
)
from deepmd.dpmodel.atomic_model import (
    DPAtomicModel,
)
from deepmd.dpmodel.atomic_model.linear_atomic_model import (
    DPZBLLinearEnergyAtomicModel,
)
from deepmd.dpmodel.atomic_model.pairtab_atomic_model import (
    PairTabAtomicModel,
)
from deepmd.dpmodel.descriptor import (
    DescrptDPA1,
)
from deepmd.dpmodel.fitting.invar_fitting import (
    InvarFitting,
)
from deepmd.dpmodel.stats.bias import (
    collect_observed_types,
)


def test_only_physical_sources_contribute_to_coverage() -> None:
    samples = [
        {"atype": np.array([[0, -1, 2], [0, 5, 2]]), "n_sources": 2},
        {"atype": np.array([[1, 1]])},
    ]
    assert collect_observed_types(samples, ["O", "H", "Au"]) == ["H", "O"]


def test_linear_model_propagates_observed_elements(tmp_path: Path) -> None:
    """Real atoms set the parent and child metadata even without a bias fit."""
    types = ["H", "O", "Au"]
    table = tmp_path / "pairs.txt"
    # Three types give six independent pair columns at each tabulated radius.
    radii = np.arange(1, 5) * 0.005
    np.savetxt(
        table, np.column_stack((radii, (0.02 - radii[:, None]) * np.arange(1, 7)))
    )
    pair = PairTabAtomicModel(tab_file=str(table), rcut=0.02, sel=2, type_map=types)
    sample = [
        {
            "atype": np.array([[0, 1]]),
            "coord": np.array([[0.0, 0.0, 0.0, 0.35, 0.0, 0.0]]),
            "box": None,
        }
    ]
    cache = tmp_path / "pair"
    (cache / "H O Au").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="observed_type"):
        load_observed_types(DPPath(str(cache / "H O Au"), mode="r"))
    pair.compute_or_load_stat(
        lambda: sample,
        stat_file_path=DPPath(str(cache), mode="a"),
        compute_or_load_out_stat=False,
    )
    assert load_observed_types(DPPath(str(cache / "H O Au"), mode="r")) == ["H", "O"]
    pair.compute_or_load_stat(
        lambda: sample,
        preset_observed_type=types,
        compute_or_load_out_stat=False,
    )
    assert pair.observed_type == types

    descriptor = DescrptDPA1(rcut_smth=0.3, rcut=0.4, sel=[3], ntypes=len(types))
    fitting = InvarFitting(
        "energy",
        len(types),
        descriptor.get_dim_out(),
        1,
        mixed_types=descriptor.mixed_types(),
    )
    learned = DPAtomicModel(descriptor, fitting, type_map=types)
    model = DPZBLLinearEnergyAtomicModel(
        learned, pair, sw_rmin=0.1, sw_rmax=0.25, type_map=types
    )
    model.compute_or_load_stat(lambda: sample, compute_or_load_out_stat=False)
    assert (
        model.observed_type == learned.observed_type == pair.observed_type == ["H", "O"]
    )


def test_init_and_finetune_observed_type_semantics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Init and resumed heads preserve saved coverage; calibrated fine-tuning re-measures."""
    torch = pytest.importorskip("torch")
    from copy import (
        deepcopy,
    )

    from deepmd.infer import (
        DeepPot,
    )
    from deepmd.train.progress.checkpoint import (
        TrainingSource,
    )
    from deepmd.train.workflow import (
        get_trainer,
        resolve_training,
    )

    from ....cases.data.columns import (
        write_system,
    )
    from ....cases.training.config import (
        _make_config,
    )
    from ....cases.training.multitask import (
        _make_multitask_config,
    )

    def make_system(name: str, type_map: list[str], atypes: list[int]) -> str:
        coords = np.array(
            [
                [[a * 1.1 + 0.05 * f, (a % 2) * 0.8, 0.0] for a in range(len(atypes))]
                for f in range(2)
            ],
            dtype=np.float64,
        )
        system = write_system(
            tmp_path / name,
            np.asarray(atypes, dtype=np.int32),
            [{"coord": coords.reshape(2, -1), "energy": np.array([-1.0, -1.1])}],
            type_map=type_map,
        )
        (Path(system) / "nopbc").touch()
        return system

    descriptor = {
        "type": "dpa1",
        "sel": 12,
        "rcut_smth": 0.5,
        "rcut": 3.0,
        "neuron": [4, 8],
        "axis_neuron": 2,
        "attn": 4,
        "attn_layer": 1,
        "seed": 1,
    }

    def single_config(
        system: str,
        type_map: list[str],
        *,
        preset: dict | None = None,
        observed: list[str] | None = None,
        change_bias_after: bool = False,
    ) -> dict:
        config = _make_config(system, system, numb_steps=1)
        config["training"].pop("validation_data")
        config["training"]["change_bias_after_training"] = change_bias_after
        config["loss"].update(
            start_pref_e=1.0, limit_pref_e=1.0, start_pref_f=0.0, limit_pref_f=0.0
        )
        config["model"].update(
            type_map=list(type_map),
            descriptor=deepcopy(descriptor),
            fitting_net={"neuron": [8], "seed": 1},
            data_stat_nbatch=2,
        )
        if preset is not None:
            config["model"]["preset_out_bias"] = preset
        if observed is not None:
            config["model"]["info"] = {"observed_type": list(observed)}
        return config

    def run_case(
        name: str, config: dict, source: TrainingSource | None = None, **kwargs: object
    ) -> tuple[Path, dict]:
        workdir = tmp_path / name
        workdir.mkdir()
        monkeypatch.chdir(workdir)
        resolved, bindings = resolve_training(deepcopy(config), source, **kwargs)
        trainer = get_trainer(resolved, bindings, compute_neighbor_stats=False)
        trainer.run()
        return workdir / "model.ckpt.pt", trainer.wrapper.state_dict()["_extra_state"][
            "model_params"
        ]

    water = make_system("water", ["O", "H", "Au"], [0, 1, 1])
    gold_oxide = make_system("gold_oxide", ["O", "H", "Au"], [0, 2])
    water_two = make_system("water_two", ["O", "H"], [0, 1, 1])
    water_bias = {"energy": {"O": -1.0, "H": 0.0}}
    gold_bias = {"energy": {"O": -1.0, "Au": 0.0}}
    o_bias = {"energy": {"O": -1.0}}

    src_ckpt, _ = run_case(
        "src", single_config(water, ["O", "H", "Au"], preset=water_bias)
    )
    declared_ckpt, _ = run_case(
        "src_declared",
        single_config(water, ["O", "H", "Au"], preset=water_bias, observed=["O", "Au"]),
    )
    two_ckpt, _ = run_case(
        "src_two", single_config(water_two, ["O", "H"], preset=water_bias)
    )

    # Init preserves saved metadata (including zero-bias H), honors explicit overrides, and never fabricates missing records.
    init_ckpt, init_params = run_case(
        "init_preserved",
        single_config(gold_oxide, ["O", "H", "Au"]),
        TrainingSource.load(init_model=str(src_ckpt)),
    )
    assert init_params["info"]["observed_type"] == ["H", "O"]
    with DeepPot(str(init_ckpt)) as model:
        assert model.get_observed_types() == {
            "type_num": 2,
            "observed_type": ["H", "O"],
        }
        assert model.get_model_def_script()["info"]["observed_type"] == ["H", "O"]

    _, override_params = run_case(
        "init_override",
        single_config(water, ["O", "H", "Au"], observed=["O", "Au"]),
        TrainingSource.load(init_model=str(src_ckpt)),
    )
    assert override_params["info"]["observed_type"] == ["O", "Au"]

    with pytest.raises(ValueError, match=r"preset_out_bias.*elements \['H'\]"):
        run_case(
            "init_bias_after_missing",
            single_config(
                water,
                ["O", "H", "Au"],
                preset=o_bias,
                observed=["O"],
                change_bias_after=True,
            ),
            TrainingSource.load(init_model=str(src_ckpt)),
        )

    legacy_ckpt = tmp_path / "legacy.pt"
    raw = torch.load(src_ckpt, map_location="cpu", weights_only=True)
    raw["model"]["_extra_state"]["model_params"]["info"].pop("observed_type")
    torch.save(raw, legacy_ckpt)
    _, legacy_params = run_case(
        "init_legacy",
        single_config(water, ["O", "H", "Au"]),
        TrainingSource.load(init_model=str(legacy_ckpt)),
    )
    assert "observed_type" not in legacy_params.get("info", {})

    # Calibrated fine-tuning re-measures target data for transferred, RANDOM and new-type heads.
    ft_ckpt, ft_params = run_case(
        "ft_target",
        single_config(gold_oxide, ["O", "H", "Au"], preset=gold_bias),
        TrainingSource.load(finetune_model=str(src_ckpt)),
    )
    assert ft_params["info"]["observed_type"] == ["O", "Au"]
    with DeepPot(str(ft_ckpt)) as model:
        assert model.get_observed_types() == {
            "type_num": 2,
            "observed_type": ["O", "Au"],
        }

    _, random_params = run_case(
        "ft_random",
        single_config(water, ["O", "H", "Au"], preset=water_bias),
        TrainingSource.load(finetune_model=str(declared_ckpt)),
        model_branch="RANDOM",
    )
    assert random_params["info"]["observed_type"] == ["H", "O"]

    _, ft_user_params = run_case(
        "ft_user",
        single_config(water, ["O", "H", "Au"], preset=water_bias, observed=["O", "Au"]),
        TrainingSource.load(finetune_model=str(src_ckpt)),
    )
    assert ft_user_params["info"]["observed_type"] == ["O", "Au"]

    with pytest.raises(ValueError, match=r"preset_out_bias.*elements \['H'\]"):
        run_case(
            "ft_missing_bias",
            single_config(water, ["O", "H", "Au"], preset=o_bias, observed=["O"]),
            TrainingSource.load(finetune_model=str(src_ckpt)),
        )

    _, new_params = run_case(
        "ft_new_type",
        single_config(gold_oxide, ["O", "H", "Au"], preset=gold_bias),
        TrainingSource.load(finetune_model=str(two_ckpt)),
    )
    assert new_params["info"]["observed_type"] == ["O", "Au"]
    with pytest.raises(ValueError, match=r"preset_out_bias.*elements \['Au'\]"):
        run_case(
            "ft_new_type_missing_bias",
            single_config(
                gold_oxide, ["O", "H", "Au"], preset=water_bias, observed=["H", "O"]
            ),
            TrainingSource.load(finetune_model=str(two_ckpt)),
        )

    # Multi-task fine-tuning retains resumed branches (filtered to target types) and re-measures calibrated heads.
    mt_source = _make_multitask_config(descriptor, data_dir=water, numb_steps=1)
    mt_source["model"]["shared_dict"]["my_type_map"] = ["O", "H", "Au"]
    for key in ("model_1", "model_2"):
        mt_source["loss_dict"][key].update(
            start_pref_e=1.0, limit_pref_e=1.0, start_pref_f=0.0, limit_pref_f=0.0
        )
        mt_source["training"]["data_dict"][key].pop("validation_data")
        mt_source["training"]["data_dict"][key].pop("stat_file")
        mt_source["model"]["model_dict"][key]["preset_out_bias"] = deepcopy(water_bias)
    mt_source["model"]["model_dict"]["model_2"]["info"] = {"observed_type": ["O", "Au"]}
    mt_ckpt, _ = run_case("mt_src", mt_source)

    mt_ft = deepcopy(mt_source)
    for key in ("model_1", "model_2"):
        mt_ft["model"]["model_dict"][key].pop("preset_out_bias")
        mt_ft["model"]["model_dict"][key].pop("info", None)
    mt_ft["model"]["model_dict"]["model_3"] = {
        **deepcopy(mt_ft["model"]["model_dict"]["model_1"]),
        "finetune_head": "model_2",
        "preset_out_bias": deepcopy(water_bias),
    }
    mt_ft["model"]["model_dict"]["model_4"] = {
        **deepcopy(mt_ft["model"]["model_dict"]["model_1"]),
        "finetune_head": "RANDOM",
        "preset_out_bias": deepcopy(gold_bias),
    }
    for key, system in (("model_3", water), ("model_4", gold_oxide)):
        mt_ft["loss_dict"][key] = deepcopy(mt_ft["loss_dict"]["model_1"])
        mt_ft["training"]["data_dict"][key] = {
            "training_data": {"systems": [system], "batch_size": 1}
        }
    mt_ft["training"]["model_prob"] = dict.fromkeys(mt_ft["model"]["model_dict"], 0.25)
    _, mt_params = run_case(
        "mt_ft", mt_ft, TrainingSource.load(finetune_model=str(mt_ckpt))
    )
    assert {
        k: b["info"]["observed_type"] for k, b in mt_params["model_dict"].items()
    } == {
        "model_1": ["H", "O"],
        "model_2": ["O", "Au"],
        "model_3": ["H", "O"],
        "model_4": ["O", "Au"],
    }

    mt_subset = deepcopy(mt_source)
    mt_subset["model"]["shared_dict"]["my_type_map"] = ["O", "H"]
    for key in ("model_1", "model_2"):
        mt_subset["model"]["model_dict"][key].pop("preset_out_bias")
        mt_subset["model"]["model_dict"][key].pop("info", None)
        mt_subset["training"]["data_dict"][key] = {
            "training_data": {"systems": [water_two], "batch_size": 1}
        }
    mt_sub_ckpt, mt_sub_params = run_case(
        "mt_subset", mt_subset, TrainingSource.load(finetune_model=str(mt_ckpt))
    )
    assert {
        k: b["info"]["observed_type"] for k, b in mt_sub_params["model_dict"].items()
    } == {
        "model_1": ["H", "O"],
        "model_2": ["O"],
    }
    with DeepPot(str(mt_sub_ckpt), head="model_2") as model:
        assert model.get_observed_types() == {"type_num": 1, "observed_type": ["O"]}
