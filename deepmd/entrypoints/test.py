# SPDX-License-Identifier: LGPL-3.0-or-later
"""Command-line entry point of ``dp test``.

System discovery and the run-level report live here; evaluating a system is
the business of :mod:`deepmd.infer.model_test`.
"""

import logging
from pathlib import (
    Path,
)
from typing import (
    Any,
)

from deepmd.common import (
    j_loader,
)
from deepmd.dpmodel.utils.lmdb_data import (
    LmdbTestData,
    LmdbTestDataNlocView,
    is_lmdb,
)
from deepmd.infer.deep_eval import (
    DeepEval,
)
from deepmd.infer.model_test import (
    build_tester,
)
from deepmd.utils import random as dp_random
from deepmd.utils.compat import (
    update_deepmd_input,
)
from deepmd.utils.data import (
    DataRequirementItem,
    DeepmdData,
)
from deepmd.utils.data_config import (
    data_group_configs,
)
from deepmd.utils.data_path import (
    process_systems,
)
from deepmd.utils.weight_avg import (
    merge_weighted_errors,
)

__all__ = ["test"]

log = logging.getLogger(__name__)


def test(
    *,
    model: str,
    system: str | None,
    datafile: str | None,
    train_json: str | None = None,
    valid_json: str | None = None,
    numb_test: int,
    rand_seed: int | None,
    shuffle_test: bool,
    detail_file: str,
    atomic: bool,
    head: str | None = None,
    symm_virial: bool = False,
    **kwargs: Any,
) -> None:
    """Test model predictions.

    Parameters
    ----------
    model : str
        path where model is stored
    system : str, optional
        system directory
    datafile : str, optional
        the path to the list of systems to test
    train_json : Optional[str]
        Path to the input.json file provided via ``--train-data``. Training systems will be used for testing.
    valid_json : Optional[str]
        Path to the input.json file provided via ``--valid-data``. Validation systems will be used for testing.
    numb_test : int
        number of tests to do. 0 means all data.
    rand_seed : Optional[int]
        seed for random generator
    shuffle_test : bool
        whether to shuffle tests
    detail_file : Optional[str]
        file where test details will be output
    atomic : bool
        whether per atom quantities should be computed
    head : Optional[str], optional
        (Supported backend: PyTorch) Task head to test if in multi-task mode.
    symm_virial : bool
        Compare symmetric virials and stresses, including detail outputs.
    **kwargs
        additional arguments

    Raises
    ------
    RuntimeError
        if no valid system was found
    """
    if numb_test == 0:
        # only float has inf, but should work for min
        numb_test = float("inf")
    if train_json is not None or valid_json is not None:
        input_json = train_json if train_json is not None else valid_json
        data_kind = "training" if train_json is not None else "validation"
        jdata = j_loader(input_json)
        jdata = update_deepmd_input(jdata)
        data_params = jdata.get("training", {}).get(f"{data_kind}_data")
        if not data_params:
            raise RuntimeError(f"No {data_kind} data found in input json")
        all_sys = []
        for group in data_group_configs(data_params):
            if not group.get("systems"):
                raise RuntimeError(f"No {data_kind} data found in input json")
            all_sys.extend(
                process_systems(
                    group["systems"],
                    patterns=group.get("rglob_patterns"),
                    root_dir=Path(input_json).parent,
                    fmt=group.get("format"),
                    out_fmt=group.get("out_format", group.get("output_format")),
                    labeled=group.get("labeled", True),
                )
            )
    elif datafile is not None:
        with open(datafile) as datalist:
            all_sys = datalist.read().splitlines()
    elif system is not None:
        all_sys = process_systems(system)
    else:
        raise RuntimeError("No data source specified for testing")

    if len(all_sys) == 0:
        raise RuntimeError("Did not find valid system")
    err_coll = []

    # init random seed
    if rand_seed is not None:
        dp_random.seed(rand_seed % (2**32))

    # init model
    dp = DeepEval(model, head=head)
    tester = build_tester(dp, atomic=atomic, symm_virial=symm_virial)
    if symm_virial:
        log.info("# symm_v=1")

    for cc, system in enumerate(all_sys):
        log.info("# ---------------output of dp test--------------- ")
        log.info(f"# testing system : {system}")

        # create data class
        tmap = dp.get_type_map()
        lmdb_data: LmdbTestData | None = None
        try:
            if is_lmdb(system):
                lmdb_data = LmdbTestData(
                    system,
                    type_map=tmap,
                    shuffle_test=shuffle_test,
                    max_frames=numb_test,
                )
                # A single PBC flag controls each inference call. Equal atom
                # counts do not imply equal boundary conditions in an LMDB.
                lmdb_data.add_data_requirement(
                    [DataRequirementItem("box", 9, atomic=False, must=False)]
                )
                # For mixed-nloc LMDB, test each nloc group separately
                nloc_keys = sorted(lmdb_data.nloc_groups.keys())
                if len(nloc_keys) > 1:
                    group_summary = {
                        k: len(v) for k, v in sorted(lmdb_data.nloc_groups.items())
                    }
                    log.info(
                        f"# mixed-nloc LMDB: testing {len(nloc_keys)} groups: "
                        f"{group_summary}"
                    )
                data_items: list[tuple[Any, str]] = []
                for nloc_val in nloc_keys:
                    label = (
                        f"{system} [nloc={nloc_val}]" if len(nloc_keys) > 1 else system
                    )
                    groups = lmdb_data.availability_groups(
                        lmdb_data.nloc_groups[nloc_val]
                    )
                    for indices in groups:
                        view = LmdbTestDataNlocView(
                            lmdb_data, nloc_val, frame_indices=indices
                        )
                        group_label = (
                            f"{label} [pbc={view.pbc}]" if len(groups) > 1 else label
                        )
                        data_items.append((view, group_label))
            else:
                data = DeepmdData(
                    system,
                    set_prefix="set",
                    shuffle_test=shuffle_test,
                    type_map=tmap,
                    sort_atoms=False,
                )
                data_items = [(data, system)]

            for data, sys_label in data_items:
                if sys_label != system:
                    log.info(f"# testing sub-group : {sys_label}")
                # Only the very first tested group writes a fresh detail file; a
                # system split into sub-groups extends it like any later system.
                detail_group = len(err_coll)
                append_detail = bool(detail_group)

                err = tester.run(
                    data,
                    sys_label,
                    numb_test,
                    detail_file,
                    append_detail=append_detail,
                    detail_group=detail_group,
                )
                log.info("# ----------------------------------------------- ")
                err_coll.append(err)
        finally:
            if lmdb_data is not None:
                lmdb_data.close()

    # For mixed-nloc LMDB, err_coll may have more entries than all_sys
    # (one per nloc group per system). Only warn if fewer.
    if len(err_coll) < len(all_sys):
        log.warning("Not all systems are tested! Check if the systems are valid")

    log.info("# ----------weighted average of errors----------- ")
    log.info(f"# number of systems : {len(all_sys)}")
    tester.log_errors(merge_weighted_errors(err_coll))
    log.info("# ----------------------------------------------- ")
