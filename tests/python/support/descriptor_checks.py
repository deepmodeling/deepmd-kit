# SPDX-License-Identifier: LGPL-3.0-or-later
"""Descriptor invariants for typed slots and nested normalization blocks."""

from copy import (
    deepcopy,
)
from typing import (
    Any,
)

import numpy as np

from ...cases.data.neighbor_lists import (
    TestCaseSingleFrameWithNlist,
)
from ...cases.seed import (
    GLOBAL_SEED,
)


def _descriptor_options(config: dict, **options: Any) -> dict:
    """Assign the same element table or pair rule to each hybrid child."""
    inputs = deepcopy(config)
    for child in inputs.get("list", [inputs]):
        child.update(options)
    return inputs


class DescriptorTestCase(TestCaseSingleFrameWithNlist):
    def setUp(self) -> None:
        # OOH and OHO permute every center while preserving the type used
        # by mixed slot embeddings for vacant rows with nonzero statistics.
        super().setUp(permutation=(1, 2, 0, 3))
        params, self.module_class = self.param
        self.input_dict = params(self.rcut, self.rcut_smth, self.sel, ["O", "H"])
        self.module = self.module_class(**self.input_dict)

    def _randomize_statistics(
        self, module: Any, rng: np.random.Generator
    ) -> tuple[Any, Any]:
        """Give every type and slot a distinct row, including nested blocks."""

        def draw(value: Any, *, positive: bool) -> Any:
            if isinstance(value, list):
                return [draw(item, positive=positive) for item in value]
            data = rng.normal(size=value.shape)
            return self.convert_from_numpy(0.1 + np.abs(data) if positive else data)

        offset, scale = module.get_stat_mean_and_stddev()
        mean, std = draw(offset, positive=False), draw(scale, positive=True)
        module.set_stat_mean_and_stddev(mean, std)
        return deepcopy((mean, std))

    def _assert_type_rows(self, actual: Any, original: Any, donor: Any) -> None:
        if isinstance(actual, (tuple, list)):
            for arrays in zip(actual, original, donor, strict=True):
                self._assert_type_rows(*arrays)
            return
        # [O, H] becomes [H, C, N, O]. Only C and N come from the donor.
        expected = self.convert_to_numpy(donor).copy()
        expected[[0, 3]] = self.convert_to_numpy(original)[[1, 0]]
        np.testing.assert_allclose(self.convert_to_numpy(actual), expected)

    def test_statistics_round_trip(self) -> None:
        """Restore the complete prediction and keep statistics keyed by element."""
        rng = np.random.default_rng(GLOBAL_SEED)
        original = self._randomize_statistics(self.module, rng)
        outputs = self.assert_round_trip(
            self.coord_ext, self.atype_ext, self.nlist, mapping=self.mapping
        )
        # Scalar features and rotation matrices both follow the center atom.
        for features in outputs[:2]:
            if features is not None:
                np.testing.assert_allclose(
                    features[0, self.perm[: self.nloc]], features[1]
                )
        if self._can_change_types():
            elements = ["H", "C", "N", "O"]
            donor = self.module_class(
                **_descriptor_options(
                    self.input_dict, type_map=elements, ntypes=len(elements)
                )
            )
            rows = self._randomize_statistics(donor, rng)
            self.module.change_type_map(elements, model_with_new_type_stat=donor)
            self._assert_type_rows(
                self.module.get_stat_mean_and_stddev(), original, rows
            )
            self._check_type_map()

    def _can_change_types(self) -> bool:
        return (
            self.module.mixed_types()
            and getattr(self.module, "sel_no_mixed_types", None) is None
        )

    def test_pair_exclusions(self) -> None:
        """Deleting both directions of a pair reproduces the configured mask."""
        predict = self.forward_wrapper(self.module)
        centers = self.atype_ext[:, : self.nloc, None]
        neighbors = self.atype_ext[np.arange(self.nf)[:, None, None], self.nlist]
        for left, right in ((0, 1), (0, 0)):
            excluded = ((centers == left) & (neighbors == right)) | (
                (centers == right) & (neighbors == left)
            )
            assert np.any(excluded & (self.nlist >= 0))
            expected = predict(
                self.coord_ext,
                self.atype_ext,
                np.where(excluded, -1, self.nlist),
                mapping=self.mapping,
            )[:2]
            filtered = _descriptor_options(
                self.module.serialize(), exclude_types=[[left, right]]
            )
            configured = self.forward_wrapper(self.module.deserialize(filtered))
            actual = configured(
                self.coord_ext, self.atype_ext, self.nlist, mapping=self.mapping
            )[:2]
            self._assert_predictions(expected, actual)

    def _check_type_map(self) -> None:
        """Vary the element table only for descriptors without fixed type slots."""
        for econf, exclude in ((False, [[0, 1]]), (True, [[0, 0]])):
            options = _descriptor_options(
                self.input_dict, use_econf_tebd=econf, exclude_types=exclude
            )
            module = self.module_class(**options)
            predict = self.forward_wrapper(module)
            expected = predict(
                self.coord_ext, self.atype_ext, self.nlist, mapping=self.mapping
            )[:2]
            for elements in (["H", "O"], ["C", "O", "N", "H"], ["O", "H"]):
                module.change_type_map(elements)
                indices = np.array([elements.index("O"), elements.index("H")])
                actual = predict(
                    self.coord_ext,
                    indices[self.atype_ext],
                    self.nlist,
                    mapping=self.mapping,
                )[:2]
                self._assert_predictions(expected, actual)
