# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import numpy as np

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    import torch

    from deepmd.dpmodel.descriptor.dpa4c.network.attention import (
        BlockAttention,
    )
    from deepmd.dpmodel.descriptor.dpa4c.network.descriptor import (
        DescrptDPA4C,
    )
    from deepmd.tensors.array_api import (
        Array,
    )


def attention_weights(block: BlockAttention) -> Iterator[Array]:
    """Yield the zero-initialized projections in layer order, then the field gain."""
    yield block.state_encoder.layers[-1].w
    yield block.hidden_output.w
    for layer in block.transport_outputs:
        yield layer.w
    yield block.null_mass.w
    yield block.adam_field_gain


def activate_blocks(descriptor: DescrptDPA4C, seed: int = 17) -> None:
    """Open the residual paths of the additional attention blocks."""
    import torch

    rng = np.random.default_rng(seed)
    with torch.no_grad():
        for block in descriptor.attentions:
            for weight in attention_weights(block):
                weight.copy_(weight.new_tensor(rng.normal(size=tuple(weight.shape))))


def water_model(*, precision: str = "float32") -> dict:
    """Return a fresh compact preset with a short cutoff for the water cells."""
    from deepmd.dpmodel.definition.presets import (
        expand_model_preset,
    )

    return expand_model_preset(
        {
            "preset": "dpa4c-nano-v20261111",
            "type_map": ["O", "H"],
            "descriptor": {"rcut": 3.0, "precision": precision, "seed": 1},
            "fitting_net": {"precision": precision, "seed": 1},
            "data_stat_nbatch": 1,
        }
    )


def _config() -> dict:
    return {
        "type_map": ["A", "B"],
        "descriptor": {
            "type": "dpa4c",
            "rcut": 3.0,
            "channels": 16,
            "lmax": 4,
            "n_radial": 4,
            "precision": "float64",
            "seed": 17,
        },
        "fitting_net": {
            "type": "ener",
            "neuron": [16, 16],
            "precision": "float64",
            "seed": 19,
        },
    }


def _compressed_config(channels: int = 8) -> dict:
    config = _config()
    descriptor = config["descriptor"]
    descriptor["channels"] = channels
    descriptor["lmax"] = 3 if channels == 128 else 2
    descriptor["n_radial"] = 8
    descriptor["precision"] = "float32"
    fitting = config["fitting_net"]
    fitting["neuron"] = [32, 32]
    fitting["activation_function"] = "silu"
    fitting["precision"] = "float32"
    # The fused fitting operator requires layers without learned timesteps.
    fitting["resnet_dt"] = False
    return config


def native_spin_config() -> dict:
    """Return the NiO model shared by the graph and Kokkos clients."""
    return {
        "type_map": ["Ni", "O"],
        "descriptor": {
            "type": "dpa4c",
            "rcut": 4.0,
            "channels": 8,
            "lmax": 2,
            "n_radial": 4,
            "precision": "float64",
            "seed": 7,
        },
        "fitting_net": {"neuron": [8, 8], "precision": "float64", "seed": 7},
        "spin": {"use_spin": [True, False], "scheme": "native"},
    }


def native_spin_weights(config: dict) -> dict:
    """Activate magnetic coupling and the optional charge-state projection."""
    import torch

    from deepmd.dpmodel import (
        build,
    )

    model = build(config)
    descriptor = model.get_descriptor()
    with torch.no_grad():
        descriptor.spin.spin_gate.fill_(1.0)
        if descriptor.charge_spin_embedding is not None:
            weight = descriptor.charge_spin_embedding.network.layers[-1].w
            rng = np.random.default_rng(20260817)
            values = rng.normal(scale=weight.shape[0] ** -0.5, size=weight.shape)
            weight.copy_(weight.new_tensor(values))
    return model.serialize()


def activate_charge_projection(model: torch.nn.Module) -> None:
    """Expose frame conditions through the zero-initialized output projection."""
    import torch

    descriptor = model.get_descriptor()
    assert descriptor.supports_charge_spin()
    weight = descriptor.charge_spin_embedding.network.layers[-1].w
    generator = torch.Generator(device=weight.device).manual_seed(5)
    with torch.no_grad():
        weight.normal_(std=0.5, generator=generator)
