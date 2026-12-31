# SPDX-License-Identifier: LGPL-3.0-or-later
"""Deployment records for inference tests."""

import json
import zipfile
from pathlib import (
    Path,
)
from unittest import (
    mock,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.serialization import (
    model_to_array_records,
)
from deepmd.execution.programs.archive import (
    ArchiveRecords,
)
from deepmd.execution.programs.contract import (
    CanonicalRoute,
)
from deepmd.execution.programs.metadata import (
    program_metadata,
)
from deepmd.infer import (
    DeepPot,
)
from deepmd.infer.session import (
    loader,
)


def strip_extra(src: Path, dst: Path, name: str = "model.json") -> None:
    """Drop one extra file, preserving the archive's own path prefix."""
    suffix = f"extra/{name}"
    with zipfile.ZipFile(src) as source, zipfile.ZipFile(dst, "w") as target:
        removed = [path for path in source.namelist() if path.endswith(suffix)]
        assert len(removed) == 1
        for info in source.infolist():
            if info.filename != removed[0]:
                target.writestr(info, source.read(info.filename))
    with zipfile.ZipFile(dst) as archive:
        assert removed[0] not in archive.namelist()
        if name != "metadata.json":
            assert any(
                path.endswith("extra/metadata.json") for path in archive.namelist()
            )


def check_metadata_only(
    original: Path,
    stripped: Path,
    model: torch.nn.Module,
    inputs: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """Inspect and evaluate the same program with and without its model record."""
    with DeepPot(original) as full, DeepPot(stripped) as meta:
        np.testing.assert_equal(full.serialize(), model.serialize())
        assert full.get_model_size()["total"] == sum(
            p.numel() for p in model.parameters()
        )
        assert full.get_observed_types() == {"type_num": 0, "observed_type": []}
        for dp in (full, meta):
            assert dp.session.get_numb_dos() == 0
            assert not dp.supports_hessian
            with pytest.raises(NotImplementedError, match="Hessian"):
                dp.eval(*inputs, hessian=True)
        for method in (
            "get_rcut",
            "get_ntypes",
            "get_type_map",
            "get_dim_fparam",
            "get_dim_aparam",
            "has_default_fparam",
            "get_sel_type",
        ):
            assert getattr(full.session, method)() == getattr(meta.session, method)()
        assert full.session.has_spin == meta.session.has_spin
        assert full.session.use_spin == meta.session.use_spin
        assert full.output_kind == meta.output_kind
        for atomic in (False, True):
            expected = full.eval(*inputs, atomic=atomic)
            actual = meta.eval(*inputs, atomic=atomic)
            for value, reference in zip(actual, expected, strict=True):
                np.testing.assert_array_equal(value, reference)
        for method in (
            meta.get_model_size,
            meta.get_observed_types,
            meta.serialize,
            meta.eval_typeebd,
        ):
            with pytest.raises(NotImplementedError, match="original model weights"):
                method()
        for evaluate in (
            meta.eval_descriptor,
            meta.eval_fitting_last_layer,
            meta.eval_embedding,
        ):
            with pytest.raises(NotImplementedError, match="original model weights"):
                evaluate(*inputs)


def canonical_evaluator(
    model: torch.nn.Module, config: dict, route: CanonicalRoute, *, method: str
) -> DeepPot:
    """Bind a compact archive's interface and weights with a recording lower."""
    metadata = program_metadata(model, canonical_route=route)
    metadata["do_atomic_virial"] = True
    encoded = json.dumps(model_to_array_records({"model": model.serialize()}))
    records = ArchiveRecords(metadata, encoded, config)
    program = mock.Mock(state_dict={})
    program.module.return_value = mock.Mock(return_value={})
    with mock.patch.object(loader, "load_pte", return_value=(program, records)):
        return DeepPot(
            "model.pte",
            auto_batch_size=False,
            neighbor_graph_method=method,
            device="cpu",
        )
