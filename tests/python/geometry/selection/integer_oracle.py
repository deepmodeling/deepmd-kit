# SPDX-License-Identifier: LGPL-3.0-or-later
"""Independent integer oracle for bounded neighbor statistics.

Coordinates, cells and cutoffs have a common power-of-two denominator. Image
bounds and squared distances below are obtained with Python integer arithmetic,
without using the production geometry helpers or neighbor-statistics kernel.
"""

import itertools
import math
from functools import (
    cache,
)
from types import (
    SimpleNamespace,
)

import numpy as np

from deepmd.data.reading.geometry import (
    GeometryWindow,
)

SCALE = 256
NTYPES = 3

Records = list[tuple[bool, dict[str, np.ndarray]]]
Stat = tuple[float, np.ndarray]


def _cross(a: list[int], b: list[int]) -> tuple[int, int, int]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _image_bounds(cell: list[list[int]], cutoff: int) -> list[int]:
    """Cover both the counting radius and a nearest self-image.

    The shortest basis vector bounds the nearest pair distance from above.
    Compute ceil(radius / face height) using only integer inequalities.
    """
    shortest_sq = min(sum(v * v for v in row) for row in cell)
    radius_sq = max(shortest_sq, cutoff**2)
    cross = _cross(cell[1], cell[2])
    determinant = sum(a * b for a, b in zip(cell[0], cross, strict=True))
    assert determinant > 0
    bounds = []
    for axis in range(3):
        face = _cross(cell[(axis + 1) % 3], cell[(axis + 2) % 3])
        numerator = radius_sq * sum(v * v for v in face)
        bound = math.isqrt(numerator) // determinant
        if (bound * determinant) ** 2 < numerator:
            bound += 1
        bounds.append(bound)
    return bounds


def integer_reference(records: Records, cutoff: int) -> tuple[Stat, Stat]:
    """Enumerate lattice images of integer coordinates inside the primary cell."""
    minimum = 100 * SCALE**2  # The reported distance is capped at 10 Å.
    maximum = [0] * NTYPES
    mixed_maximum = 0
    for periodic, arrays in records:
        cells = arrays["cell"]
        for frame, (coords, types) in enumerate(
            zip(arrays["coord"], arrays["type"], strict=True)
        ):
            coords = [[int(v) for v in row] for row in coords]
            cell = [[int(v) for v in row] for row in cells[frame]]
            bounds = _image_bounds(cell, cutoff) if periodic else [0, 0, 0]
            images = list(itertools.product(*(range(-n, n + 1) for n in bounds)))
            shifts = [
                tuple(sum(image[k] * cell[k][d] for k in range(3)) for d in range(3))
                for image in images
            ]
            for center, center_type in enumerate(types):
                if center_type < 0:
                    continue
                counts = [0] * NTYPES
                for neighbor, neighbor_type in enumerate(types):
                    if neighbor_type < 0:
                        continue
                    for image, shift in zip(images, shifts, strict=True):
                        if center == neighbor and image == (0, 0, 0):
                            continue
                        distance = sum(
                            (coords[neighbor][d] + shift[d] - coords[center][d]) ** 2
                            for d in range(3)
                        )
                        minimum = min(minimum, distance)
                        if distance < cutoff**2:
                            counts[int(neighbor_type)] += 1
                maximum = [max(a, b) for a, b in zip(maximum, counts, strict=True)]
                mixed_maximum = max(mixed_maximum, sum(counts))
    assert minimum > 0, "Generated real atoms overlap"
    distance = math.sqrt(minimum) / SCALE
    return (distance, np.asarray(maximum)), (distance, np.asarray([mixed_maximum]))


def as_data(records: Records) -> SimpleNamespace:
    """Keep each physical input available to check for mutation after evaluation."""
    systems = []
    for index, (periodic, arrays) in enumerate(records):
        nf = len(arrays["coord"])
        coord = arrays["coord"].reshape(nf, -1).astype(np.float64) / SCALE
        atype = arrays["type"].copy()
        box = (
            arrays["cell"].reshape(nf, 9).astype(np.float64) / SCALE
            if periodic
            else None
        )
        systems.append(
            GeometryWindow(coord, atype, box, f"system_{index}/set.000", np.arange(nf))
        )
    return SimpleNamespace(iter_neighbor_sets=lambda: iter(systems))


@cache
def integer_case(seed: int) -> tuple[Records, int, tuple[Stat, Stat]]:
    rng = np.random.default_rng(91763 + seed)
    nf = (1, 7, 8, 9, 17, 23)[seed % 6]
    na = (2, 3, 5)[(seed // 6) % 3]
    periodic = seed % 4 != 0
    cutoff = (64, 128, 256, 384)[seed % 4]
    cells, coords = [], []
    for frame in range(nf):
        matrix = np.diag(rng.integers(32, 49, size=3))
        matrix[1, 0] = rng.integers(-24, 25)
        matrix[2, :2] = rng.integers(-16, 17, size=2)
        if frame == nf - 1 and periodic:
            matrix[0, 0] = 13
        points = rng.integers(0, 16, size=(na, 3))
        while np.unique(points, axis=0).shape[0] != na:
            points = rng.integers(0, 16, size=(na, 3))
        cells.append(matrix * 16)
        coords.append(points @ matrix)
    arrays = {
        "cell": np.asarray(cells),
        "coord": np.asarray(coords),
        "type": rng.integers(0, NTYPES, size=(nf, na), dtype=np.int32),
    }
    if na >= 3:
        arrays["type"][:, -1] = -1
        arrays["coord"][:, -1] = arrays["coord"][:, 0]
    parts = [slice(None)] if nf <= 8 or seed % 2 else [slice(0, 5), slice(5, None)]
    records = [
        (periodic, {name: values[part].copy() for name, values in arrays.items()})
        for part in parts
    ]
    if seed % 6 == 4:
        # A nonperiodic system follows a periodic one (or vice versa).
        records.append(
            (not periodic, {name: values[:2].copy() for name, values in arrays.items()})
        )
    reference = integer_reference(records, cutoff)
    if seed % 5 == 1:
        for periodic, frames in records:
            if periodic:
                frames["coord"][:, 1] += 2 * frames["cell"][:, 0]
    return records, cutoff, reference
