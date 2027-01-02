# SPDX-License-Identifier: LGPL-3.0-or-later
"""Element and slot invariants of local descriptors."""

from collections.abc import (
    Callable,
)
from copy import (
    deepcopy,
)
from typing import (
    Any,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.dpa1.descriptor import (
    DescrptDPA1,
)
from deepmd.dpmodel.descriptor.dpa2.descriptor import (
    DescrptDPA2,
)
from deepmd.dpmodel.descriptor.dpa3.descriptor import (
    DescrptDPA3,
)
from deepmd.dpmodel.descriptor.representation.hybrid import (
    DescrptHybrid,
)
from deepmd.dpmodel.descriptor.se.se_a import (
    DescrptSeA,
)
from deepmd.dpmodel.descriptor.se.se_r import (
    DescrptSeR,
)
from deepmd.dpmodel.descriptor.se.se_t import (
    DescrptSeT,
)
from deepmd.dpmodel.descriptor.se.se_t_tebd import (
    DescrptSeTTebd,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)
from tests.python.models.assembly.construction import descriptor_inputs as cases
from tests.python.models.descriptors.invariants.descriptor_checks import (
    DescriptorFrame,
    set_statistics,
)


def _descriptor_options(config: dict, **options: Any) -> dict:
    """Assign the same element table or pair rule to each hybrid child."""
    inputs = deepcopy(config)
    for child in inputs.get("list", [inputs]):
        child.update(options)
    return inputs


def _assert_type_rows(actual: Any, original: Any, donor: Any) -> None:
    if isinstance(actual, (tuple, list)):
        for arrays in zip(actual, original, donor, strict=True):
            _assert_type_rows(*arrays)
        return
    # [O, H] becomes [H, C, N, O]. Only C and N come from the donor.
    expected = donor.clone()
    expected[[0, 3]] = original[[1, 0]]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "config,cls",
    [
        (cases.se_pair, DescrptSeA),
        (cases.se_pair, DescrptSeR),
        (cases.se_slots, DescrptSeT),
        (cases.se_triplet_tebd, DescrptSeTTebd),
        (cases.dpa1, DescrptDPA1),
        (cases.dpa2, DescrptDPA2),
        (cases.dpa3, DescrptDPA3),
        (cases.hybrid, DescrptHybrid),
        (cases.hybrid_attention, DescrptHybrid),
        (cases.hybrid_triplet, DescrptHybrid),
    ],
)
class TestDescriptor(DescriptorFrame):
    def setup_method(self) -> None:
        # The first atom supplies the type of a vacant mixed slot.
        self.setUp(permutation=(1, 2, 0, 3))

    def test_statistics_round_trip(
        self, config: Callable[..., dict], cls: type
    ) -> None:
        """Restore the complete prediction and keep statistics keyed by element."""
        inputs = config(self.rcut, self.rcut_smth, self.sel, ["O", "H"])
        module = cls(**inputs)
        rng = np.random.default_rng(GLOBAL_SEED)
        set_statistics(module, rng)
        original = deepcopy(module.get_stat_mean_and_stddev())
        args = self.coord_ext, self.atype_ext, self.nlist, self.mapping
        outputs = module(*args)
        restored = cls.deserialize(module.serialize())
        torch.testing.assert_close(restored(*args), outputs, atol=0, rtol=1e-7)
        for features in outputs[:2]:
            if features is not None:
                torch.testing.assert_close(
                    features[0, self.perm[: self.nloc]], features[1], atol=0, rtol=1e-7
                )
        if (
            not module.mixed_types()
            or getattr(module, "sel_no_mixed_types", None) is not None
        ):
            return
        elements = ["H", "C", "N", "O"]
        donor = cls(
            **_descriptor_options(inputs, type_map=elements, ntypes=len(elements))
        )
        set_statistics(donor, rng)
        rows = deepcopy(donor.get_stat_mean_and_stddev())
        module.change_type_map(elements, model_with_new_type_stat=donor)
        _assert_type_rows(module.get_stat_mean_and_stddev(), original, rows)

        for econf, exclude in ((False, [[0, 1]]), (True, [[0, 0]])):
            options = _descriptor_options(
                inputs, use_econf_tebd=econf, exclude_types=exclude
            )
            module = cls(**options)
            expected = module(*args)[:2]
            for elements in (["H", "O"], ["C", "O", "N", "H"], ["O", "H"]):
                module.change_type_map(elements)
                indices = self.atype_ext.new_tensor(
                    [elements.index("O"), elements.index("H")]
                )
                actual = module(
                    self.coord_ext, indices[self.atype_ext], self.nlist, self.mapping
                )
                torch.testing.assert_close(actual[:2], expected, atol=0, rtol=1e-7)

    def test_pair_exclusions(self, config: Callable[..., dict], cls: type) -> None:
        """Deleting both directions of a pair reproduces the configured mask."""
        inputs = config(self.rcut, self.rcut_smth, self.sel, ["O", "H"])
        module = cls(**inputs)
        centers = self.atype_ext[:, : self.nloc, None]
        frames = torch.arange(self.nf, device=self.nlist.device)
        neighbors = self.atype_ext[frames[:, None, None], self.nlist]
        for left, right in ((0, 1), (0, 0)):
            excluded = ((centers == left) & (neighbors == right)) | (
                (centers == right) & (neighbors == left)
            )
            assert torch.any(excluded & (self.nlist >= 0))
            expected = module(
                self.coord_ext,
                self.atype_ext,
                self.nlist.masked_fill(excluded, -1),
                self.mapping,
            )[:2]
            filtered = _descriptor_options(
                module.serialize(), exclude_types=[[left, right]]
            )
            configured = cls.deserialize(filtered)
            actual = configured(
                self.coord_ext, self.atype_ext, self.nlist, self.mapping
            )[:2]
            torch.testing.assert_close(actual, expected, atol=0, rtol=1e-7)


@pytest.mark.parametrize("use_loc_mapping", [True, False])
def test_dpa3_compact_matches_dense(use_loc_mapping: bool) -> None:
    """Packed edges retain every valid entry of the dense neighbor list."""
    frame = DescriptorFrame()
    frame.setUp()

    def evaluate(dynamic: bool) -> tuple[torch.Tensor, ...]:
        descriptor = DescrptDPA3(
            **cases.dpa3(
                frame.rcut,
                frame.rcut_smth,
                frame.sel,
                ["O", "H"],
                use_dynamic_sel=dynamic,
                use_loc_mapping=use_loc_mapping,
            )
        )
        return descriptor(frame.coord_ext, frame.atype_ext, frame.nlist, frame.mapping)

    for index, (dense, packed) in enumerate(
        zip(evaluate(False), evaluate(True), strict=True)
    ):
        if index >= 2:
            assert dense.shape[:3] == frame.nlist.shape
            dense = dense[frame.nlist != -1]
        torch.testing.assert_close(packed, dense, atol=frame.atol, rtol=1e-7)
