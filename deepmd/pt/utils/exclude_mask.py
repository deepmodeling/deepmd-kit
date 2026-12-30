# SPDX-License-Identifier: LGPL-3.0-or-later

from typing import (
    Any,
)

import numpy as np
import torch

from deepmd.pt_expt.runtime.tensor import (
    to_torch_tensor,
)


class _ExcludeMask(torch.nn.Module):
    def _load_from_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        prefix: str,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        # TorchScript archives include nonpersistent buffers. The lookup table
        # is derived from this model's exclusion list, not checkpoint state.
        state_dict.pop(prefix + "type_mask", None)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


class AtomExcludeMask(_ExcludeMask):
    """Computes the type exclusion mask for atoms."""

    def __init__(
        self,
        ntypes: int,
        exclude_types: list[int] = [],
    ) -> None:
        super().__init__()
        self.reinit(ntypes, exclude_types)

    def reinit(
        self,
        ntypes: int,
        exclude_types: list[int] = [],
    ) -> None:
        self.ntypes = ntypes
        self.exclude_types = exclude_types
        type_mask = np.array(
            [1 if tt_i not in self.exclude_types else 0 for tt_i in range(ntypes)],
            dtype=np.int32,
        )
        # A buffer derived from the configuration: it moves with the module
        # and stays out of the state dict.
        self.register_buffer(
            "type_mask", to_torch_tensor(type_mask).view([-1]), persistent=False
        )

    def get_exclude_types(self) -> list[int]:
        return self.exclude_types

    def get_type_mask(self) -> torch.Tensor:
        return self.type_mask

    def forward(
        self,
        atype: torch.Tensor,
    ) -> torch.Tensor:
        """Compute type exclusion mask for atoms.

        Parameters
        ----------
        atype
            The extended atom types. shape: nf x natom

        Returns
        -------
        mask
            The type exclusion mask for atoms. shape: nf x natom
            Element [ff,ii] being 0 if type(ii) is excluded,
            otherwise being 1.

        """
        nf, natom = atype.shape
        return self.type_mask[atype].view(nf, natom).to(atype.device)


class PairExcludeMask(_ExcludeMask):
    """Computes the type exclusion mask for atom pairs."""

    def __init__(
        self,
        ntypes: int,
        exclude_types: list[tuple[int, int]] = [],
    ) -> None:
        super().__init__()
        self.reinit(ntypes, exclude_types)

    def reinit(
        self,
        ntypes: int,
        exclude_types: list[tuple[int, int]] = [],
    ) -> None:
        self.ntypes = ntypes
        self._exclude_types: set[tuple[int, int]] = set()
        for tt in exclude_types:
            assert len(tt) == 2
            self._exclude_types.add((tt[0], tt[1]))
            self._exclude_types.add((tt[1], tt[0]))
        # ntypes + 1 for nlist masks
        type_mask = np.array(
            [
                [
                    1 if (tt_i, tt_j) not in self._exclude_types else 0
                    for tt_i in range(ntypes + 1)
                ]
                for tt_j in range(ntypes + 1)
            ],
            dtype=np.int32,
        )
        # (ntypes+1 x ntypes+1), a buffer derived from the configuration: it
        # moves with the module and stays out of the state dict.
        self.register_buffer(
            "type_mask", to_torch_tensor(type_mask).view([-1]), persistent=False
        )
        self.no_exclusion = len(self._exclude_types) == 0

    def edge_mask(
        self, atype_flat: torch.Tensor, src: torch.Tensor, dst: torch.Tensor
    ) -> torch.Tensor:
        """Return the active type pairs for a flat edge list."""
        if self.no_exclusion:
            return torch.ones_like(src, dtype=torch.bool, device=src.device)
        type_i = atype_flat.index_select(0, dst)
        type_j = atype_flat.index_select(0, src)
        type_i = torch.where(type_i >= 0, type_i, self.ntypes)
        type_j = torch.where(type_j >= 0, type_j, self.ntypes)
        type_ij = type_i * (self.ntypes + 1) + type_j
        type_mask = self.type_mask.to(device=atype_flat.device)
        keep = type_mask.index_select(0, type_ij.to(dtype=torch.long))
        return keep.to(dtype=torch.bool)

    def get_exclude_types(self) -> set[tuple[int, int]]:
        return self._exclude_types

    # may have a better place for this method...
    def forward(
        self,
        nlist: torch.Tensor,
        atype_ext: torch.Tensor,
    ) -> torch.Tensor:
        """Compute type exclusion mask.

        Parameters
        ----------
        nlist
            The neighbor list. shape: nf x nloc x nnei
        atype_ext
            The extended aotm types. shape: nf x nall

        Returns
        -------
        mask
            The type exclusion mask of shape: nf x nloc x nnei.
            Element [ff,ii,jj] being 0 if type(ii), type(nlist[ff,ii,jj]) is excluded,
            otherwise being 1.

        """
        if self.no_exclusion:
            # safely return 1 if nothing is excluded.
            return torch.ones_like(nlist, dtype=torch.int32, device=nlist.device)
        nf, nloc, nnei = nlist.shape
        nall = atype_ext.shape[1]
        # add virtual atom of type ntypes. nf x nall+1
        ae = torch.cat(
            [
                atype_ext,
                self.ntypes
                * torch.ones([nf, 1], dtype=atype_ext.dtype, device=atype_ext.device),
            ],
            dim=-1,
        )
        type_i = atype_ext[:, :nloc].view(nf, nloc) * (self.ntypes + 1)
        # nf x nloc x nnei
        index = torch.where(nlist == -1, nall, nlist).view(nf, nloc * nnei)
        type_j = torch.gather(ae, 1, index).view(nf, nloc, nnei)
        type_ij = type_i[:, :, None] + type_j
        # nf x (nloc x nnei)
        type_ij = type_ij.view(nf, nloc * nnei)
        mask = self.type_mask[type_ij].view(nf, nloc, nnei).to(atype_ext.device)
        return mask

    build_type_exclude_mask = forward
