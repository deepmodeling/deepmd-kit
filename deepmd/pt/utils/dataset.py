# SPDX-License-Identifier: LGPL-3.0-or-later


from collections.abc import (
    Callable,
    Mapping,
)
from typing import (
    Any,
)

import numpy as np
import torch
from torch.utils.data import (
    Dataset,
)
from torch.utils.data._utils.collate import (
    collate_tensor_fn,
)

from deepmd.pt.modifier import (
    BaseModifier,
)
from deepmd.pt.utils.env import (
    NUM_WORKERS,
)
from deepmd.utils.data import (
    DataRequirementItem,
    DeepmdData,
)
from deepmd.utils.model_stat import (
    partition_frames_by_label_availability,
)


def collate_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate per-frame dataset dictionaries into one PyTorch batch."""
    example = batch[0]
    result = {}
    for key in example.keys():
        if "find_" in key:
            result[key] = batch[0][key]
        else:
            if batch[0][key] is None:
                result[key] = None
            elif key == "fid":
                result[key] = [d[key] for d in batch]
            elif key == "type":
                continue
            else:
                result[key] = collate_tensor_fn(
                    [torch.as_tensor(d[key]) for d in batch]
                )
    return result


def collate_stat_batches(
    batch: list[dict[str, Any]],
    collate_fn: Callable[[list[dict[str, Any]]], dict[str, Any]] = collate_batch,
) -> list[dict[str, Any]]:
    """Partition raw frames by label availability before collating for statistics.

    Normal training batches use :func:`collate_batch`, which copies scalar
    ``find_*`` flags from ``batch[0]``. During statistics collection, frames
    drawn together from different sets of one system may disagree on label
    availability; partitioning them via
    :func:`deepmd.utils.model_stat.partition_frames_by_label_availability`
    before calling ``collate_fn`` keeps each collated sub-batch homogeneous
    without changing normal training batches.
    """
    if not batch:
        return []
    if not all(isinstance(frame, Mapping) for frame in batch):
        return [collate_fn(batch)]
    return [
        collate_fn(group) for group in partition_frames_by_label_availability(batch)
    ]


class DeepmdDataSetForLoader(Dataset):
    def __init__(
        self,
        system: str,
        type_map: list[str] | None = None,
        modifier: BaseModifier | None = None,
    ) -> None:
        """Construct DeePMD-style dataset containing frames cross different systems.

        Args:
        - systems: Paths to systems.
        - type_map: Atom types.
        - modifier: Data modifier.
        """
        self.system = system
        self._type_map = type_map
        self.modifier = modifier
        self._data_system = DeepmdData(
            sys_path=system, type_map=self._type_map, modifier=self.modifier
        )
        self.mixed_type = self._data_system.mixed_type
        self._ntypes = self._data_system.get_ntypes()
        self._natoms = self._data_system.get_natoms()
        self._natoms_vec = self._data_system.get_natoms_vec(self._ntypes)

    def __len__(self) -> int:
        return self._data_system.nframes

    @property
    def data_system(self) -> DeepmdData:
        """Expose the underlying DeePMD data system."""
        return self._data_system

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Get a frame from the selected system."""
        b_data = self._data_system.get_item_torch(index, max(1, NUM_WORKERS))
        b_data["natoms"] = self._natoms_vec
        return b_data

    def add_data_requirement(self, data_requirement: list[DataRequirementItem]) -> None:
        """Add data requirement for this data system."""
        for data_item in data_requirement:
            self._data_system.add(
                data_item["key"],
                data_item["ndof"],
                atomic=data_item["atomic"],
                must=data_item["must"],
                high_prec=data_item["high_prec"],
                type_sel=data_item["type_sel"],
                repeat=data_item["repeat"],
                default=data_item["default"],
                dtype=data_item["dtype"],
                output_natoms_for_type_sel=data_item["output_natoms_for_type_sel"],
                special_shape=getattr(data_item, "special_shape", None),
            )

    def preload_and_modify_all_data_torch(self) -> None:
        self._data_system.preload_and_modify_all_data_torch(max(1, NUM_WORKERS))

    def has_stat_label(self, key: str, dataloader: Any = None) -> bool:
        """Return whether any set in this dataset may provide labels for ``key``."""
        del dataloader
        return self._data_system.has_stat_label(key)

    def get_stat_possible_types(self, dataloader: Any = None) -> np.ndarray | None:
        """Return model type indices that can occur in this dataset."""
        del dataloader
        return self._data_system.get_mixed_type_possible_types()

    def get_stat_type_coverage(
        self, dataloader: Any = None
    ) -> tuple[np.ndarray | None, list[list[int]] | None]:
        """Return full-system type counts and candidate frame indices."""
        del dataloader
        return self._data_system.get_mixed_type_coverage()

    def get_stat_frame_batch(
        self, token: int, dataloader: Any = None
    ) -> dict[str, Any]:
        """Load and collate one candidate frame through the dataset's loader path."""
        collate_fn = getattr(dataloader, "collate_fn", None) or collate_batch
        with torch.device("cpu"):
            return collate_fn([self[int(token)]])
