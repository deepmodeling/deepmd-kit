# SPDX-License-Identifier: LGPL-3.0-or-later
"""Partition independent study groups before arranging frames for computation."""

import json
from collections.abc import (
    Sequence,
)
from pathlib import (
    Path,
)

import numpy as np

from dpa_adapt.data.samples import (
    Source,
    open_sources,
)


def shuffled_groups(groups: Sequence[str], seed: int) -> list[str]:
    """Shuffle unique group identities independently of frame and input order."""
    if any(not isinstance(name, str) or not name.strip() for name in groups):
        raise ValueError("Each study group needs a nonempty string identifier.")
    names = sorted(set(groups))
    np.random.default_rng(seed).shuffle(names)
    return names


def partition(
    groups: Sequence[str], *, test_size: float, valid_size: float, seed: int
) -> tuple[set[str], set[str], set[str]]:
    """Hold out test groups, then split the remainder into train and validation."""
    if not 0 <= test_size < 1 or not 0 < valid_size < 1:
        raise ValueError("Expected 0 <= test_size < 1 and 0 < valid_size < 1.")
    names = shuffled_groups(groups, seed)
    test_end = int(np.ceil(len(names) * test_size))
    valid_end = len(names) - int((len(names) - test_end) * (1 - valid_size))
    if valid_end >= len(names):
        raise ValueError("The requested split leaves no training groups.")
    return set(names[valid_end:]), set(names[test_end:valid_end]), set(names[:test_end])


def source_groups(
    sources: list[Source], group_by: Sequence[str] | None
) -> dict[int, np.ndarray]:
    """Identify molecules across sources and repeated references to original rows."""
    if group_by is not None and (
        isinstance(group_by, str) or len(group_by) != len(sources)
    ):
        raise ValueError("Supply one study group name per source occurrence.")
    groups = {}
    assignments = {}
    source_names = {}
    molecular = {}
    for source in sources:
        blocks = tuple(source.frame_blocks())
        original = source.info.get("groups")
        if original is not None and source.info.get("group_scope") == "source":
            # Row numbers generated from a direct coordinate array have no
            # meaning outside the conversion that produced them.
            files = tuple(identity for identity, _ in blocks)
            prefix = source_names.setdefault(files, str(source.path.resolve()))
            original = [f"{prefix}#{row}" for row in original]
        if original is not None and len(original) != source.count:
            raise ValueError(f"Missing frame group assignments for {source.path}.")
        if group_by is not None:
            name = group_by[source.index]
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Expected a nonempty group name.")
            names = np.full(source.count, name, dtype=object)
        elif original is not None:
            names = np.asarray(original, dtype=object)
        elif source.path:
            files = tuple(identity for identity, _ in blocks)
            name = source_names.setdefault(files, str(source.path.resolve()))
            names = np.full(source.count, name, dtype=object)
        else:
            raise ValueError(
                "Supply explicit groups for in-memory systems without a source."
            )
        if original is not None:
            for identity, name in zip(original, names, strict=True):
                if molecular.setdefault(identity, name) != name:
                    raise ValueError(
                        f"Molecule {identity!r} belongs to conflicting groups."
                    )
        # A set may reappear at a different offset in another system.
        for identity, span in blocks:
            rows = names[span]
            prior = assignments.setdefault(identity, rows)
            if not np.array_equal(prior, rows):
                raise ValueError(
                    f"Source {source.path or source.index} belongs to conflicting groups."
                )
        groups[source.index] = names
    return groups


def manifest_groups(
    path: str | Path, available: set[str]
) -> tuple[list[set[str]], set[str]]:
    """Require a complete partition into nonempty folds and optional test groups."""
    spec = json.loads(Path(path).read_text())
    folds = spec["parts"]
    test = spec.get("test", [])
    if not isinstance(folds, list) or len(folds) < 2 or not all(folds):
        raise ValueError(
            "Expected at least two nonempty training and validation folds."
        )
    assigned = set()
    for part in [test, *folds]:
        if not isinstance(part, list) or not all(
            isinstance(name, str) and name for name in part
        ):
            raise ValueError("A split must be a list of nonempty group names.")
        intersection = assigned.intersection(part)
        if intersection or len(set(part)) != len(part):
            raise ValueError(
                f"Groups assigned to multiple splits: {sorted(intersection)}"
            )
        assigned.update(part)
    if assigned != available:
        raise ValueError(
            f"Group coverage differs from input: {sorted(assigned ^ available)}."
        )
    return [set(part) for part in folds], set(test)


def train_test_split(
    systems: list,
    manifest: str | Path | None = None,
    group_by: Sequence[str] | None = None,
    test_size: float = 0.1,
    valid_size: float = 0.1,
    seed: int = 42,
) -> tuple[list, list, list]:
    """Partition whole systems, preserving input order and repeated occurrences."""
    if not systems:
        raise ValueError("At least one system is required.")
    with open_sources(systems) as (sources, _):
        groups = source_groups(sources, group_by)
    if len(groups) != len(systems) or any(
        len(set(values)) != 1 for values in groups.values()
    ):
        raise ValueError("Supply one whole study group per system for a system split.")
    names = [values[0] for values in groups.values()]
    if manifest is None:
        train, valid, test = partition(
            names, test_size=test_size, valid_size=valid_size, seed=seed
        )
    else:
        folds, test = manifest_groups(manifest, set(names))
        valid = folds.pop()
        train = set.union(*folds)

    def choose(selected: set[str]) -> list:
        return [
            system
            for system, name in zip(systems, names, strict=True)
            if name in selected
        ]

    return choose(train), choose(valid), choose(test)
