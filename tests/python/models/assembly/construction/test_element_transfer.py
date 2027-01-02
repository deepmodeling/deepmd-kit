# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import numpy as np
import pytest
import torch

from deepmd import (
    checkpoint,
)
from deepmd.checkpoint.definition import (
    restore_definition,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.assembly.tasks import (
    TaskModels,
)
from deepmd.dpmodel.elements.prior import (
    element_prior,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from tests.cases.data.cluster import (
    descriptor_cluster,
)

if TYPE_CHECKING:
    from pathlib import (
        Path,
    )


pytestmark = pytest.mark.usefixtures("portable_baseline")


@pytest.mark.parametrize(
    ("preset", "pair_prior"),
    [("dpa4.5-nano", False), ("dpa4c-mini", False), ("dpa4c-mini", True)],
)
def test_pretrained_element_subset(
    preset: str, pair_prior: bool, tmp_path: Path
) -> None:
    """Reordering a subset preserves learned priors, pair tables and derivatives."""
    options = {
        "precision": "float64",
        "contact_clamp": 0.75,
        "seed": 17,
    }
    if preset == "dpa4.5-nano":
        options.update(sel=12, random_gamma=False, use_element_prior=True)
    symbols = ["La", "O", "Ac", "H"]
    state = {}
    if pair_prior:
        # The checkpoint determines the input width of the ordered-pair network.
        table = element_prior(symbols, padding=True)[0]
        # Distinguish checkpoint rows from a regenerated periodic table.
        table[:-1] += np.arange(1, len(symbols) + 1)[:, None] / 8.0
        state["atomic_model.descriptor.pair_film.periodic_prior"] = torch.as_tensor(
            table
        )
    params = {
        "preset": f"{preset}-v20261111",
        "type_map": symbols,
        "descriptor": options,
        "fitting_net": {"precision": "float64", "seed": 17},
        "preset_out_bias": {"energy": [-1.0, 2.0, 3.0, 0.0]},
        "pair_exclude_types": [[0, 3], [1, 2]],
    }
    model = build(restore_definition(params, state, prefix="")).cpu().eval()
    source = model.get_descriptor()
    source.reinit_exclude([(0, 3), (1, 2)])
    rows = [2, 3, 0]
    padded = [*rows, 4]
    # A checkpoint can contain different constants from the installed tables.
    expected = {}
    for name, value in source.state_dict().items():
        if name.endswith("prior_features"):
            value.add_(0.25)
            expected[name] = value[rows]
        elif name.endswith(("prior_mean", "prior_scale")):
            value.add_(0.5)
            expected[name] = value.clone()
        elif name.endswith(("adamw_element_prior", "env_seed_embedding.output_proj.w")):
            value.fill_(0.01)
    if preset == "dpa4.5-nano":
        assert expected.keys() == {
            f"{stream}.element_prior.{field}"
            for stream in ("type_embedding", "env_seed_embedding.env_type_embed")
            for field in ("prior_features", "prior_mean", "prior_scale")
        }
        expected["env_seed_embedding.env_type_embed.adam_type_embedding"] = (
            source.env_seed_embedding.env_type_embed.adam_type_embedding[padded]
        )
    elif pair_prior:
        torch.testing.assert_close(
            source.pair_film.periodic_prior, torch.as_tensor(table), rtol=0, atol=0
        )
        expected["pair_film.periodic_prior"] = torch.as_tensor(table[padded])
    else:
        assert source.pair_film.periodic_prior is None
    expected["type_embedding.adam_type_embedding"] = (
        source.type_embedding.adam_type_embedding[padded]
    )
    clamp = source.contact_clamp
    clamp.edges[:-1, :-1].mul_(0.9)
    clamp.contacts[:-1, :-1, 0].copy_(clamp.edges[:-1, :-1])
    expected["contact_clamp.edges"] = clamp.edges[padded][:, padded]
    expected["contact_clamp.contacts"] = clamp.contacts[padded][:, padded]

    restored = type(model).deserialize(model.serialize()).cpu().eval()
    # The selected task must recover the recorded prior before binding its weights.
    path = tmp_path / "elements.pt"
    checkpoint.write(
        path, TaskModels({"elements": restored}, {"model_dict": {"elements": params}})
    )
    saved = checkpoint.read(path).restore("elements").state_dict()
    # A loaded mask determines both type selection and the next portable record.
    restored.atomic_model.reinit_pair_exclude([(1, 2)])
    restored.get_descriptor().reinit_exclude([])
    restored.load_state_dict(saved)
    restored.change_type_map(["Ac", "H", "La"])
    assert restored.atomic_model.pair_exclude_types == [(2, 1)]
    target = restored.get_descriptor()
    assert target.exclude_types == [(2, 1)]
    state = target.state_dict()
    for name, value in expected.items():
        torch.testing.assert_close(state[name], value, rtol=0, atol=0)
    assert not target.type_embedding(None)[-1].count_nonzero()

    coord = torch.tensor(descriptor_cluster(41, 5, 8, 6.0)[0].reshape(1, 5, 3))
    types = torch.tensor([[2, 1, 0, 1, 0]])
    reference = forward_graph(
        model, coord, torch.tensor(rows)[types], do_atomic_virial=True
    )
    actual = forward_graph(restored, coord, types, do_atomic_virial=True)
    for key in ("atom_energy", "energy", "force", "virial", "atom_virial"):
        torch.testing.assert_close(actual[key], reference[key], rtol=1e-12, atol=1e-12)
    restored.train()
    forward_graph(restored, coord, types)["force"].square().sum().backward()
    assert target.type_embedding.adam_type_embedding.grad.abs().max() > 0
    if preset == "dpa4.5-nano":
        env = target.env_seed_embedding.env_type_embed
        assert env.adam_type_embedding.grad.abs().max() > 0
    with pytest.raises(ValueError, match="new elements"):
        target.change_type_map(["Ac", "H", "La", "Fe"])
