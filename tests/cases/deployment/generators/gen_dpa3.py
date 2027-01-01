#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Export DPA3 fixtures for single-rank and multi-rank inference."""

import argparse
import copy

from ...models.dpa3 import (
    deployment_config,
)
from ...paths import (
    model_dir,
)
from .gen_common import (
    require_domain,
    write_dpa_reference,
)


def main(*, domain: bool = False) -> None:
    from deepmd.deploy import (
        freeze,
    )
    from deepmd.execution.bindings.factory import (
        get_model,
    )

    directory = model_dir(create=True)
    config = deployment_config()
    if not domain:
        path = directory / "deeppot_dpa3.pt2"
        freeze(get_model(config), path)
        write_dpa_reference(path, "dpa3", __file__)
        return

    config["descriptor"]["use_loc_mapping"] = False
    excluded = {**config, "pair_exclude_types": [[0, 1]]}
    single = copy.deepcopy(config)
    single["descriptor"]["precision"] = "float32"
    single["fitting_net"]["precision"] = "float32"
    for stem, definition in (
        ("dpa3_mpi", config),
        ("dpa3_pairexcl_mpi", excluded),
        ("dpa3_mpi_fp32", single),
    ):
        freeze(
            get_model(definition),
            directory / f"deeppot_{stem}.pt2",
            accept=require_domain,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", action="store_true")
    main(domain=parser.parse_args().domain)
