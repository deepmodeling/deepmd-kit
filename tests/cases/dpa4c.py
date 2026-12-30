# SPDX-License-Identifier: LGPL-3.0-or-later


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


def _compressed_config(channels: int = 8, lmax: int | None = None) -> dict:
    config = _config()
    descriptor = config["descriptor"]
    descriptor["channels"] = channels
    descriptor["lmax"] = (3 if channels == 128 else 2) if lmax is None else lmax
    descriptor["n_radial"] = 8
    descriptor["precision"] = "float32"
    fitting = config["fitting_net"]
    fitting["neuron"] = [32, 32]
    fitting["activation_function"] = "silu"
    fitting["precision"] = "float32"
    # The fused fitting operator has no per-layer timestep, and the shipped
    # DPA4C grades do not use one either, so the compact canonical path is
    # only reachable without it.
    fitting["resnet_dt"] = False
    return config
