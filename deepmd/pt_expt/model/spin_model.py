# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
)

import torch
from torch.fx.experimental.proxy_tensor import (
    make_fx,
)

from deepmd.dpmodel.descriptor.dpa4 import (
    DescrptDPA4,
)
from deepmd.dpmodel.model.spin_model import SpinModel as SpinModelDP
from deepmd.dpmodel.neighbor.nlist import (
    build_neighbor_list,
    extend_coord_with_ghosts,
)
from deepmd.dpmodel.neighbor.region import (
    normalize_coord,
    to_face_distance,
)
from deepmd.dpmodel.spin import (
    Spin,
)
from deepmd.pt_expt.common import (
    torch_module,
)
from deepmd.pt_expt.neighbor.virtual import (
    concat_switch_virtual,
    split_virtual,
)

from .model import (
    BaseModel,
)


def build_spin_neighbors(
    coord: torch.Tensor,
    atype: torch.Tensor,
    spin: torch.Tensor,
    box: torch.Tensor | None,
    rcut: float,
    nnei: int,
    virtual_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collect real images for the neighborhoods of both sites of each atom.

    Search the displaced sites before imposing the backbone's neighbor limit.
    The lower consumes real indices and recreates both sites for each index,
    so its candidates are the union of the two centers' selected images.
    Repeated images of an owner in different cells remain distinct.
    """
    nframes, nloc = atype.shape
    offset = SpinModelDP.virtual_displacement(spin.detach(), atype, virtual_scale)
    bounds = None
    if box is not None:
        box = box.reshape(nframes, 3, 3)
        coord = normalize_coord(coord, box)
        # Each virtual site shares its owner's cell shift. Both endpoints
        # can move, so their owners can be farther apart than the cutoff.
        radius = rcut + 2 * torch.linalg.vector_norm(offset, dim=-1).amax(1)
        bounds = torch.ceil(radius[:, None] / to_face_distance(box).abs())
        bounds = bounds.amax(0).to(torch.int64)

    extended, types, mapping = extend_coord_with_ghosts(
        coord, atype, box, rcut, nbuff=bounds
    )
    images = extended.reshape(nframes, -1, nloc, 3)
    sites = torch.stack((images, images + offset[:, None]), dim=2)
    site_types = types.reshape(nframes, -1, nloc).repeat_interleave(2, dim=1)
    nearest = build_neighbor_list(
        sites.flatten(1),
        site_types.flatten(1),
        2 * nloc,
        rcut,
        nnei,
        distinguish_types=False,
    )
    # Each image stores its real block followed by its virtual block.
    # Removing the virtual block also maps the padding index -1 to -1.
    owners = nearest // (2 * nloc) * nloc + nearest % nloc
    candidates = torch.cat(owners.chunk(2, dim=1), dim=-1).sort(dim=-1).values
    centers = torch.arange(nloc, device=atype.device, dtype=owners.dtype)[None, :, None]
    previous = torch.nn.functional.pad(candidates[..., :-1], (1, 0), value=-1)
    neighbors = torch.where(
        (candidates != previous) & (candidates != centers), candidates, -1
    )
    return extended.reshape(nframes, -1, 3), types, neighbors, mapping


@torch_module
class SpinModel(SpinModelDP):
    concat_switch_virtual = staticmethod(concat_switch_virtual)
    split_virtual = staticmethod(split_virtual)

    def __init__(self, backbone_model: torch.nn.Module, spin: Spin) -> None:
        """Initialize a spin wrapper around a compatible backbone."""
        if any(isinstance(module, DescrptDPA4) for module in backbone_model.modules()):
            raise ValueError("DPA4/SeZM spin models require a native spin model.")
        super().__init__(backbone_model=backbone_model, spin=spin)

    def __getattr__(self, name: str) -> Any:
        """Get attribute from the wrapped model.

        In torch.nn.Module, submodules are stored in _modules, not __dict__.
        Override the dpmodel version to use torch.nn.Module's __getattr__
        first (which checks _parameters, _buffers, _modules), then fall
        back to backbone_model delegation for arbitrary attributes.
        """
        try:
            return torch.nn.Module.__getattr__(self, name)
        except AttributeError:
            pass
        # backbone_model is in _modules, access via _modules directly
        # to avoid re-entering __getattr__
        modules = self.__dict__.get("_modules", {})
        backbone = modules.get("backbone_model")
        if backbone is not None:
            return getattr(backbone, name)
        raise AttributeError(name)

    @property
    def min_nbor_dist(self) -> float | None:
        """Minimal neighbor distance, stored on the backbone model.

        ``__getattr__`` only delegates reads, so without this property an
        assignment would land on the wrapper while ``get_min_nbor_dist`` and
        ``enable_compression`` keep reading the backbone.
        """
        return self.backbone_model.min_nbor_dist

    @min_nbor_dist.setter
    def min_nbor_dist(self, value: float | None) -> None:
        self.backbone_model.min_nbor_dist = value

    def forward_common_lower_exportable(
        self,
        extended_coord: torch.Tensor,
        extended_atype: torch.Tensor,
        extended_spin: torch.Tensor,
        nlist: torch.Tensor,
        mapping: torch.Tensor | None = None,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        do_atomic_virial: bool = False,
        charge_spin: torch.Tensor | None = None,
        **make_fx_kwargs: Any,
    ) -> torch.nn.Module:
        """Trace ``call_common_lower`` into an exportable module.

        Uses ``make_fx`` to trace through ``torch.autograd.grad``,
        decomposing the backward pass into primitive ops.  The returned
        module can be passed directly to ``torch.export.export``.

        The output uses internal key names (e.g. ``energy``,
        ``energy_redu``, ``energy_derv_r``) so that subclasses can
        apply their own key translation on top.

        Parameters
        ----------
        extended_coord, extended_atype, extended_spin, nlist, mapping, fparam, aparam, do_atomic_virial
            Sample inputs with representative shapes (used for tracing).
        **make_fx_kwargs
            Extra keyword arguments forwarded to ``make_fx``
            (e.g. ``tracing_mode="symbolic"``).

        Returns
        -------
        torch.nn.Module
            A traced module whose ``forward`` accepts
            ``(extended_coord, extended_atype, extended_spin, nlist,
            mapping, fparam, aparam)`` and returns a dict with the same
            keys as ``call_common_lower``.
        """
        model = self

        def fn(
            extended_coord: torch.Tensor,
            extended_atype: torch.Tensor,
            extended_spin: torch.Tensor,
            nlist: torch.Tensor,
            mapping: torch.Tensor | None,
            fparam: torch.Tensor | None,
            aparam: torch.Tensor | None,
            charge_spin: torch.Tensor | None,
        ) -> dict[str, torch.Tensor]:
            extended_coord = extended_coord.detach().requires_grad_(True)
            return model.forward_common_lower(
                extended_coord,
                extended_atype,
                extended_spin,
                nlist,
                mapping,
                fparam=fparam,
                aparam=aparam,
                charge_spin=charge_spin,
                do_atomic_virial=do_atomic_virial,
            )

        return make_fx(fn, **make_fx_kwargs)(
            extended_coord,
            extended_atype,
            extended_spin,
            nlist,
            mapping,
            fparam,
            aparam,
            charge_spin,
        )

    def forward_common_lower_exportable_with_comm(
        self,
        extended_coord: torch.Tensor,
        extended_atype: torch.Tensor,
        extended_spin: torch.Tensor,
        nlist: torch.Tensor,
        mapping: torch.Tensor | None,
        fparam: torch.Tensor | None,
        aparam: torch.Tensor | None,
        charge_spin: torch.Tensor | None,
        send_list: torch.Tensor,
        send_proc: torch.Tensor,
        recv_proc: torch.Tensor,
        send_num: torch.Tensor,
        recv_num: torch.Tensor,
        communicator: torch.Tensor,
        nlocal: torch.Tensor,
        nghost: torch.Tensor,
        do_atomic_virial: bool = False,
        **make_fx_kwargs: Any,
    ) -> torch.nn.Module:
        """Spin variant of ``forward_common_lower_exportable_with_comm``.

        Mirrors the non-spin version (see ``make_model.py``) but threads
        ``extended_spin`` through and injects ``has_spin`` into
        ``comm_dict`` so the pt_expt Repflow/Repformer override takes
        the spin branch (split real/virtual + concat_switch_virtual).
        """
        model = self

        def fn(
            extended_coord: torch.Tensor,
            extended_atype: torch.Tensor,
            extended_spin: torch.Tensor,
            nlist: torch.Tensor,
            mapping: torch.Tensor | None,
            fparam: torch.Tensor | None,
            aparam: torch.Tensor | None,
            charge_spin: torch.Tensor | None,
            send_list: torch.Tensor,
            send_proc: torch.Tensor,
            recv_proc: torch.Tensor,
            send_num: torch.Tensor,
            recv_num: torch.Tensor,
            communicator: torch.Tensor,
            nlocal: torch.Tensor,
            nghost: torch.Tensor,
        ) -> dict[str, torch.Tensor]:
            extended_coord = extended_coord.detach().requires_grad_(True)
            comm_dict = {
                "send_list": send_list,
                "send_proc": send_proc,
                "recv_proc": recv_proc,
                "send_num": send_num,
                "recv_num": recv_num,
                "communicator": communicator,
                "nlocal": nlocal,
                "nghost": nghost,
                # Trace-time marker so the override takes the spin path.
                # Value is irrelevant — only key presence matters.
                "has_spin": torch.tensor(
                    [1],
                    dtype=torch.int32,
                    device=extended_coord.device,
                ),
            }
            return model.forward_common_lower(
                extended_coord,
                extended_atype,
                extended_spin,
                nlist,
                mapping,
                fparam=fparam,
                aparam=aparam,
                do_atomic_virial=do_atomic_virial,
                comm_dict=comm_dict,
                charge_spin=charge_spin,
            )

        return make_fx(fn, **make_fx_kwargs)(
            extended_coord,
            extended_atype,
            extended_spin,
            nlist,
            mapping,
            fparam,
            aparam,
            charge_spin,
            send_list,
            send_proc,
            recv_proc,
            send_num,
            recv_num,
            communicator,
            nlocal,
            nghost,
        )

    def forward_common_lower(
        self, *args: Any, **kwargs: Any
    ) -> dict[str, torch.Tensor]:
        """Forward common lower delegates to call_common_lower()."""
        return self.call_common_lower(*args, **kwargs)

    @classmethod
    def deserialize(cls, data: dict) -> "SpinModel":
        backbone_model_obj = BaseModel.deserialize(data["backbone_model"])
        spin = Spin.deserialize(data["spin"])
        return cls(
            backbone_model=backbone_model_obj,
            spin=spin,
        )
