# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 model construction and checkpoint evaluation with analytical bridging."""

import copy

import pytest

from deepmd.dpmodel.atomic_model.linear_atomic_model import (
    LinearEnergyAtomicModel,
)
from deepmd.pt_expt.model.get_model import (
    get_model,
)

from .test_zbl_bridging import (
    ZBL_CONFIG,
)


def _dpa4_standard_config() -> dict:
    config = copy.deepcopy(ZBL_CONFIG)
    del config["type"]
    return config


@pytest.mark.parametrize("model_type", [None, "dpa4"])
def test_get_model_expands_bridging(model_type: str | None) -> None:
    """Both implicit standard and explicit DPA4 models include the pair potential."""
    config = _dpa4_standard_config()
    if model_type is not None:
        config["type"] = model_type
    model = get_model(config)
    assert isinstance(model.atomic_model, LinearEnergyAtomicModel)
    assert len(model.atomic_model.models) == 2
    assert model.atomic_model.models[0].descriptor.contact_clamp.inner == 0.7
    assert model.atomic_model.models[1].potential.truncation == 1.05


def test_bridged_dpa4_forwards_preset() -> None:
    """The composition built from a bridged DPA4 config carries the preset."""
    data = _dpa4_standard_config()
    data["preset_out_bias"] = {"energy": {"Ni": 2.0}}
    model = get_model(data)
    assert model.atomic_model.preset_out_bias == {"energy": [[2.0], None]}


def test_pt_checkpoint_eval_works_for_composition(tmp_path) -> None:
    """``DeepEval`` on a ``.pt`` checkpoint of a bridging composition.

    ``LinearEnergyAtomicModel`` has no single ``.descriptor``, so the
    metadata block of ``_load_pt`` reads ``ntypes`` from the model API.
    """
    import numpy as np
    import torch

    from deepmd.infer import (
        DeepPot,
    )
    from deepmd.pt_expt.model.state import (
        ModelState,
    )

    config = _dpa4_standard_config()
    config["type"] = "dpa4"
    model = get_model(copy.deepcopy(config)).to(torch.float64).eval()
    ckpt = str(tmp_path / "dpa4_zbl.pt")
    wrapper = ModelState(model, model_params=copy.deepcopy(config))
    torch.save({"model": wrapper.state_dict()}, ckpt)

    dp = DeepPot(ckpt)
    assert dp.get_ntypes() == 2
    rng = np.random.default_rng(5)
    coord = rng.uniform(1.5, 5.5, size=(1, 6, 3))
    coord[0, 1] = coord[0, 0] + np.array([0.9, 0.0, 0.0])
    atype = np.array([[0, 0, 1, 0, 1, 1]], dtype=np.int64)
    box = 8.0 * np.eye(3, dtype=np.float64).reshape(1, 9)
    e, f, v = dp.eval(coord.reshape(1, -1), box, atype[0].tolist())
    assert np.all(np.isfinite(e))
    assert np.all(np.isfinite(f))


def test_fine_tune_locates_the_learned_part_by_structure() -> None:
    """Fine-tuning finds the learned child of a composition by its descriptor.

    A child-specific pair exclusion prevents fusion.
    """
    from deepmd.pt_expt.train.spin_finetune import (
        _learned_part_path,
    )

    plain = _dpa4_standard_config()
    plain["bridging_method"] = "none"
    del plain["bridging_clamp"], plain["bridging_truncation"]
    plain["type"] = "dpa4"
    bridged = _canonical_config()
    bridged["models"][0]["pair_exclude_types"] = [[0, 1]]
    bridged_model = get_model(bridged)
    assert bridged_model.atomic_model.fused_decomposition() is None
    assert _learned_part_path(get_model(plain)) == "atomic_model."
    assert _learned_part_path(bridged_model) == "atomic_model.models.0."


def _canonical_config() -> dict:
    """The bridged config spelled canonically (issue #5948)."""
    base = _dpa4_standard_config()
    return {
        "type": "linear_ener",
        "weights": "sum",
        "type_map": base["type_map"],
        "models": [
            {
                "type": "dpa4",
                "descriptor": base["descriptor"],
                "fitting_net": base["fitting_net"],
            },
            {
                "type": "inner_potential",
                "mode": "ZBL",
                "truncation": 1.05,
                "clamp": 0.7,
            },
        ],
    }


def test_canonical_matches_sugar_serialize() -> None:
    """Both spellings serialize to the same wire dict."""
    import numpy as np

    data = _dpa4_standard_config()
    data["type"] = "dpa4"
    d_sugar = get_model(data).serialize()
    d_canon = get_model(_canonical_config()).serialize()

    def _strip_arrays(obj):
        if isinstance(obj, dict):
            return {k: _strip_arrays(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_strip_arrays(v) for v in obj]
        if isinstance(obj, np.ndarray):
            return ("ndarray", obj.shape)
        return obj

    assert _strip_arrays(d_canon) == _strip_arrays(d_sugar)


@pytest.mark.parametrize("scheme", ["native:orbit", "native:exchange"])
def test_canonical_native_spin_composition(scheme: str) -> None:
    """A top-level native-spin section wraps the canonical composition."""
    from deepmd.pt_expt.model.native_spin_model import (
        NativeSpinEnergyModel,
    )

    cfg = _canonical_config()
    cfg["spin"] = {"scheme": scheme, "use_spin": [True, False]}
    model = get_model(cfg)
    assert isinstance(model, NativeSpinEnergyModel)
    assert isinstance(model.atomic_model, LinearEnergyAtomicModel)
    assert model.atomic_model.models[0].descriptor.spin_mode == scheme.split(":")[1]


@pytest.mark.parametrize(
    ("child_type", "option", "value"),
    [
        ("dpa4", "lora", {"rank": 2}),
        ("standard", "lora", {"rank": 2}),
        ("dpa4", "spin", {"scheme": "native", "use_spin": [True, False]}),
    ],
)
def test_rejects_composition_options_on_child(
    child_type: str, option: str, value: dict
) -> None:
    """The composition owns spin and low-rank adaptation settings."""
    cfg = _canonical_config()
    cfg["models"][0]["type"] = child_type
    cfg["models"][0][option] = value
    with pytest.raises(NotImplementedError, match=option):
        get_model(cfg)


def test_canonical_child_gets_dpa4_defaults() -> None:
    """A dpa4-family child may omit the descriptor/fitting `type` keys; the
    family builder fills them like a standalone `type: "dpa4"` model.
    """
    cfg = _canonical_config()
    del cfg["models"][0]["descriptor"]["type"]
    del cfg["models"][0]["fitting_net"]["type"]
    model = get_model(cfg)
    assert isinstance(model.atomic_model, LinearEnergyAtomicModel)
    assert model.atomic_model.models[0].descriptor.contact_clamp is not None


def test_update_sel_skips_inner_potential_child(monkeypatch) -> None:
    """Neighbor-stat selection must skip the analytical child instead of
    crashing on its missing descriptor.
    """
    from deepmd.pt_expt.model import (
        BaseModel,
    )
    from deepmd.pt_expt.neighbor.selection import (
        UpdateSel,
    )

    monkeypatch.setattr(UpdateSel, "get_nbor_stat", lambda *a, **kw: (0.9, [9]))
    cfg = _canonical_config()
    cfg["models"][0]["descriptor"]["sel"] = "auto"
    updated, min_dist = BaseModel.update_sel(None, cfg["type_map"], cfg)
    assert min_dist == 0.9
    assert updated["models"][0]["descriptor"]["sel"] == 12
    assert updated["models"][1] == cfg["models"][1]


def test_expanded_sugar_with_lora_raises() -> None:
    """The expansion keeps trainer-owned `lora` at the composition top
    level; pt_expt has no LoRA support and must reject it instead of
    silently training a plain full model (covers the normalized path,
    where absent `lora` normalizes to None and must NOT trigger).
    """
    from deepmd.utils.argcheck import (
        model_args,
    )

    cfg = _dpa4_standard_config()
    cfg["type"] = "dpa4"
    cfg = model_args().normalize_value(cfg, trim_pattern="_*")
    assert cfg.get("lora") is None  # normalization default stays buildable
    get_model(copy.deepcopy(cfg))
    cfg["lora"] = {"rank": 2}
    with pytest.raises(NotImplementedError, match="lora"):
        get_model(cfg)
