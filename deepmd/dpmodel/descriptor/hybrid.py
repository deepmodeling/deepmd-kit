# SPDX-License-Identifier: LGPL-3.0-or-later
import math
from collections.abc import (
    Iterator,
)
from contextlib import (
    nullcontext,
)
from typing import (
    Any,
    NoReturn,
)

import array_api_compat
import numpy as np

from deepmd.data.system import (
    DeepmdDataSystem,
)
from deepmd.dpmodel.array_api import (
    Array,
)
from deepmd.dpmodel.common import (
    NativeOP,
)
from deepmd.dpmodel.descriptor.base_descriptor import (
    BaseDescriptor,
)
from deepmd.dpmodel.descriptor.make_base_descriptor import (
    GraphFeatures,
)
from deepmd.dpmodel.neighbor.nlist import (
    nlist_distinguish_types,
)
from deepmd.utils.path import (
    DPPath,
)
from deepmd.utils.version import (
    check_version_compatibility,
)


def _combine_features(features: list[GraphFeatures]) -> GraphFeatures:
    """Concatenate invariants and rotation bases in descriptor order."""
    xp = array_api_compat.array_namespace(features[0].invariant)
    rotations = [child.rot_mat for child in features if child.rot_mat is not None]
    site_energy = None
    for child in features:
        if child.site_energy is not None:
            site_energy = (
                child.site_energy
                if site_energy is None
                else site_energy + xp.astype(child.site_energy, site_energy.dtype)
            )
    return GraphFeatures(
        xp.concat([child.invariant for child in features], axis=-1),
        xp.concat(rotations, axis=-2) if rotations else None,
        site_energy,
    )


@BaseDescriptor.register("hybrid")
class DescrptHybrid(BaseDescriptor, NativeOP):
    r"""Concatenate a list of descriptors to form a new descriptor.

    The hybrid descriptor combines multiple descriptors by concatenation:

    .. math::
        \mathcal{D}^i = [\mathcal{D}^i_1, \mathcal{D}^i_2, ..., \mathcal{D}^i_n],

    where :math:`\mathcal{D}^i_k` is the descriptor computed by the :math:`k`-th
    sub-descriptor for atom :math:`i`.

    The output dimension is the sum of all sub-descriptor dimensions:

    .. math::
        \dim(\mathcal{D}^i) = \sum_{k=1}^{n} \dim(\mathcal{D}^i_k).

    Parameters
    ----------
    list : list : list[Union[BaseDescriptor, dict[str, Any]]]
        Build a descriptor from the concatenation of the list of descriptors.
        The descriptor can be either an object or a dictionary.
    """

    _descriptor_base = BaseDescriptor
    _descriptor_amp_context = staticmethod(nullcontext)

    def __init__(
        self,
        list: list[BaseDescriptor | dict[str, Any]],
        type_map: list[str] | None = None,
        ntypes: int | None = None,  # to be compat with input
    ) -> None:
        super().__init__()
        # warning: list is conflict with built-in list
        descrpt_list = list
        if descrpt_list == [] or descrpt_list is None:
            raise RuntimeError(
                "cannot build descriptor from an empty list of descriptors."
            )
        formatted_descript_list = []
        for ii in descrpt_list:
            if isinstance(ii, BaseDescriptor):
                formatted_descript_list.append(ii)
            elif isinstance(ii, dict):
                ii = ii.copy()
                # only pass if not already set
                ii.setdefault("type_map", type_map)
                ii.setdefault("ntypes", ntypes)
                formatted_descript_list.append(BaseDescriptor(**ii))
            else:
                raise NotImplementedError
        self.descrpt_list = formatted_descript_list
        if any(
            getattr(child, "contact_clamp", None) is not None
            for child in self.descrpt_list
        ):
            raise ValueError(
                "A hybrid descriptor cannot update the contact clamp of a child."
            )
        self.numb_descrpt = len(self.descrpt_list)
        for ii in range(1, self.numb_descrpt):
            assert (
                self.descrpt_list[ii].get_ntypes() == self.descrpt_list[0].get_ntypes()
            ), (
                f"number of atom types in {ii}th descriptor {self.descrpt_list[0].__class__.__name__} does not match others"
            )
        # A full-neighbor child has no finite selection width. Its parameters
        # can be serialized without materializing any per-type slice indices.
        if self.requires_full_neighbor_list():
            self.nlist_cut_idx = None
            self.sel_no_mixed_types = None
            return
        # If the hybrid selection is larger, slice each type for each child.
        nlist_cut_idx: list[Array] = []
        if self.mixed_types() and not all(
            descrpt.mixed_types() for descrpt in self.descrpt_list
        ):
            self.sel_no_mixed_types = np.max(
                [
                    descrpt.get_sel()
                    for descrpt in self.descrpt_list
                    if not descrpt.mixed_types()
                ],
                axis=0,
            ).tolist()
        else:
            self.sel_no_mixed_types = None
        for ii in range(self.numb_descrpt):
            if self.mixed_types() == self.descrpt_list[ii].mixed_types():
                hybrid_sel = self.get_sel()
            else:
                assert self.sel_no_mixed_types is not None
                hybrid_sel = self.sel_no_mixed_types
            sub_sel = self.descrpt_list[ii].get_sel()
            start_idx = np.cumsum(np.pad(hybrid_sel, (1, 0), "constant"))[:-1]
            end_idx = start_idx + np.array(sub_sel)
            cut_idx = np.concatenate(
                [
                    np.arange(ss, ee, dtype=np.int64)
                    for ss, ee in zip(start_idx, end_idx, strict=True)
                ]
            )
            nlist_cut_idx.append(cut_idx)
        self.nlist_cut_idx = nlist_cut_idx

    def requires_full_neighbor_list(self) -> bool:
        """Retain every neighbor required by any component descriptor."""
        return any(
            descriptor.requires_full_neighbor_list() for descriptor in self.descrpt_list
        )

    def min_frame_size(self) -> int:
        """Smallest supported number of real atoms in a frame."""
        return max(child.min_frame_size() for child in self.descrpt_list)

    def requires_complete_frames(self) -> bool:
        """Keep molecular coordinates alongside any local neighborhoods."""
        return any(child.requires_complete_frames() for child in self.descrpt_list)

    def iter_leaf_descriptors(self) -> Iterator[BaseDescriptor]:
        for descriptor in self.descrpt_list:
            yield from descriptor.iter_leaf_descriptors()

    def get_rcut(self) -> float:
        """Returns the cut-off radius."""
        return np.max([descrpt.get_rcut() for descrpt in self.descrpt_list]).item()

    def get_dim_chg_spin(self) -> int:
        """Returns the dimension of charge_spin input (0 if not supported)."""
        return max(
            (descrpt.get_dim_chg_spin() for descrpt in self.descrpt_list), default=0
        )

    def has_chg_spin_ebd(self) -> bool:
        """Returns whether any sub-descriptor carries a charge/spin condition."""
        return any(descrpt.has_chg_spin_ebd() for descrpt in self.descrpt_list)

    def set_reference_charge_spin(self, conditions: Any) -> None:
        """Forward the reference condition to every sub-descriptor."""
        for descrpt in self.descrpt_list:
            descrpt.set_reference_charge_spin(conditions)

    def has_additive_energy(self) -> bool:
        """Return whether any sub-descriptor emits an additive site energy."""
        return any(descrpt.has_additive_energy() for descrpt in self.descrpt_list)

    def has_onsite_spin_energy(self) -> bool:
        """Return whether any sub-descriptor emits an additive on-site spin energy."""
        return any(descrpt.has_onsite_spin_energy() for descrpt in self.descrpt_list)

    def onsite_spin_energy(self, spin: Array, atype: Array) -> Array | None:
        """Aggregate additive on-site spin energies across sub-descriptors."""
        xp = array_api_compat.array_namespace(spin, atype)
        total = None
        for descrpt in self.descrpt_list:
            if not descrpt.has_onsite_spin_energy():
                continue
            child_e = descrpt.onsite_spin_energy(spin, atype)
            if child_e is not None:
                total = (
                    child_e
                    if total is None
                    else total + xp.astype(child_e, total.dtype)
                )
        return total

    def get_default_chg_spin(self) -> list[float] | None:
        """Returns the default charge_spin value, or None.

        ``None`` unless every sub-descriptor that supports charge_spin
        (``get_dim_chg_spin() > 0``) agrees on the same default value.
        """
        default_chg_spin = None
        found_chg_spin = False
        for descrpt in self.descrpt_list:
            if descrpt.get_dim_chg_spin() == 0:
                continue
            found_chg_spin = True
            child_default_chg_spin = descrpt.get_default_chg_spin()
            if child_default_chg_spin is None:
                return None
            if default_chg_spin is None:
                default_chg_spin = child_default_chg_spin
            elif child_default_chg_spin != default_chg_spin:
                return None
        return default_chg_spin if found_chg_spin else None

    def get_rcut_smth(self) -> float:
        """Returns the radius where the neighbor information starts to smoothly decay to 0."""
        # may not be a good idea...
        # Note: Using the minimum rcut_smth might not be appropriate in all scenarios. Consider using a different approach or provide detailed documentation on why the minimum value is chosen.
        return np.min([descrpt.get_rcut_smth() for descrpt in self.descrpt_list]).item()

    def get_sel(self) -> list[int]:
        """Returns the number of selected atoms for each type."""
        if self.mixed_types():
            return [
                np.max(
                    [descrpt.get_nsel() for descrpt in self.descrpt_list], axis=0
                ).item()
            ]
        else:
            return np.max(
                [descrpt.get_sel() for descrpt in self.descrpt_list], axis=0
            ).tolist()

    def get_ntypes(self) -> int:
        """Returns the number of element types."""
        return self.descrpt_list[0].get_ntypes()

    def get_type_map(self) -> list[str]:
        """Get the name to each type of atoms."""
        return self.descrpt_list[0].get_type_map()

    def adam_route_patterns(self) -> list[str]:
        """Collect child AdamW patterns under their indexed parameter paths."""
        return [
            f"descrpt_list.{index}.{pattern}"
            for index, descriptor in enumerate(self.descrpt_list)
            for pattern in descriptor.adam_route_patterns()
        ]

    def adamw_route_patterns(self) -> list[str]:
        """Collect child explicit AdamW override patterns under their indexed parameter paths."""
        return [
            f"descrpt_list.{index}.{pattern}"
            for index, descriptor in enumerate(self.descrpt_list)
            for pattern in descriptor.adamw_route_patterns()
        ]

    def get_dim_out(self) -> int:
        """Returns the output dimension."""
        return np.sum([descrpt.get_dim_out() for descrpt in self.descrpt_list]).item()

    def get_dim_emb(self) -> int:
        """Returns the output dimension."""
        return np.sum([descrpt.get_dim_emb() for descrpt in self.descrpt_list]).item()

    def get_rotation_dim(self) -> int:
        """Return the total width of the child rotation matrices."""
        return sum(child.get_rotation_dim() for child in self.descrpt_list)

    def mixed_types(self) -> bool:
        """Returns if the descriptor requires a neighbor list that distinguish different
        atomic types or not.
        """
        return any(descrpt.mixed_types() for descrpt in self.descrpt_list)

    def has_message_passing(self) -> bool:
        """Returns whether the descriptor has message passing."""
        return any(descrpt.has_message_passing() for descrpt in self.descrpt_list)

    def uses_multihop_geometry(self) -> bool:
        """Whether any child depends on edges of another center."""
        return any(child.uses_multihop_geometry() for child in self.descrpt_list)

    def has_message_passing_across_ranks(self) -> bool:
        """Returns whether per-layer node embeddings need MPI ghost exchange.

        ``True`` if any child descriptor needs cross-rank message passing
        (e.g. a hybrid wrapping a DPA3 with ``use_loc_mapping=False``).
        """
        return any(
            descrpt.has_message_passing_across_ranks() for descrpt in self.descrpt_list
        )

    def supports_edge_parallel(self) -> bool:
        """Returns whether the hybrid can run under domain decomposition.

        A veto by any child vetoes the whole concatenation: the hybrid
        output contains that child's block, so the composite is only as
        parallel-capable as its least capable member.
        """
        return all(descrpt.supports_edge_parallel() for descrpt in self.descrpt_list)

    def dense_lower_supports_comm(self) -> bool:
        """Returns whether every child's DENSE lower implements comm_dict.

        ALL rather than ANY: the dense with-comm trace passes ``comm_dict``
        to every child, so one child whose dense adapter raises on it (DPA4)
        makes the whole hybrid's dense comm path non-viable.
        """
        return all(descrpt.dense_lower_supports_comm() for descrpt in self.descrpt_list)

    def need_sorted_nlist_for_lower(self) -> bool:
        """Returns whether the descriptor needs sorted nlist when using `forward_lower`."""
        return True

    def get_env_protection(self) -> float:
        """Returns the protection of building environment matrix. All descriptors should be the same."""
        all_protection = [descrpt.get_env_protection() for descrpt in self.descrpt_list]
        same_as_0 = [math.isclose(ii, all_protection[0]) for ii in all_protection]
        if not all(same_as_0):
            raise ValueError(
                "Hybrid descriptor requires the same environment matrix protection for all descriptors. Found differing values."
            )
        return all_protection[0]

    def share_params(
        self, base_class: Any, shared_level: Any, resume: bool = False
    ) -> NoReturn:
        """
        Share the parameters of self to the base_class with shared_level during multitask training.
        If not start from checkpoint (resume is False),
        some separated parameters (e.g. mean and stddev) will be re-calculated across different classes.
        """
        raise NotImplementedError

    def change_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any = None
    ) -> None:
        """Change the type related params to new ones, according to `type_map` and the original one in the model.
        If there are new types in `type_map`, statistics will be updated accordingly to `model_with_new_type_stat` for these new types.
        """
        for ii, descrpt in enumerate(self.descrpt_list):
            descrpt.change_type_map(
                type_map=type_map,
                model_with_new_type_stat=model_with_new_type_stat.descrpt_list[ii]
                if model_with_new_type_stat is not None
                else None,
            )

    def compute_input_stats(
        self, merged: list[dict], path: DPPath | None = None
    ) -> None:
        """Update mean and stddev for descriptor elements."""
        for descrpt in self.descrpt_list:
            descrpt.compute_input_stats(merged, path)

    def set_stat_mean_and_stddev(
        self,
        mean: list[np.ndarray | list[Array]],
        stddev: list[np.ndarray | list[Array]],
    ) -> None:
        """Update mean and stddev for descriptor."""
        for ii, descrpt in enumerate(self.descrpt_list):
            descrpt.set_stat_mean_and_stddev(mean[ii], stddev[ii])

    def get_stat_mean_and_stddev(
        self,
    ) -> tuple[
        list[Array | list[Array]],
        list[Array | list[Array]],
    ]:
        """Get mean and stddev for descriptor."""
        mean_list = []
        stddev_list = []
        for ii, descrpt in enumerate(self.descrpt_list):
            mean_item, stddev_item = descrpt.get_stat_mean_and_stddev()
            mean_list.append(mean_item)
            stddev_list.append(stddev_item)
        return mean_list, stddev_list

    def enable_compression(
        self,
        min_nbor_dist: float,
        table_extrapolate: float = 5,
        table_stride_1: float = 0.01,
        table_stride_2: float = 0.1,
        check_frequency: int = -1,
    ) -> None:
        """Receive the statistics (distance, max_nbor_size and env_mat_range) of the training data.

        Parameters
        ----------
        min_nbor_dist
            The nearest distance between atoms
        table_extrapolate
            The scale of model extrapolation
        table_stride_1
            The uniform stride of the first table
        table_stride_2
            The uniform stride of the second table
        check_frequency
            The overflow check frequency
        """
        for descrpt in self.descrpt_list:
            descrpt.enable_compression(
                min_nbor_dist,
                table_extrapolate,
                table_stride_1,
                table_stride_2,
                check_frequency,
            )

    def call(
        self,
        coord_ext: Array,
        atype_ext: Array,
        nlist: Array,
        mapping: Array | None = None,
        fparam: Array | None = None,
        comm_dict: dict | None = None,
        charge_spin: Array | None = None,
    ) -> tuple[
        Array,
        Array | None,
        Array | None,
        Array | None,
        Array | None,
    ]:
        """Compute the descriptor.

        Parameters
        ----------
        coord_ext
            The extended coordinates of atoms. shape: nf x (nallx3)
        atype_ext
            The extended aotm types. shape: nf x nall
        nlist
            The neighbor list. shape: nf x nloc x nnei
        mapping
            The index mapping, not required by this descriptor.

        Returns
        -------
        descriptor
            The descriptor. shape: nf x nloc x (ng x axis_neuron)
        gr
            The rotationally equivariant and permutationally invariant single particle
            representation. shape: nf x nloc x ng x 3.
        g2
            The rotationally invariant pair-partical representation.
        h2
            The rotationally equivariant pair-partical representation.
        sw
            The smooth switch function.
        """
        return self.call_with_energy(
            coord_ext,
            atype_ext,
            nlist,
            mapping=mapping,
            fparam=fparam,
            comm_dict=comm_dict,
            charge_spin=charge_spin,
        )[:5]

    def call_with_energy(
        self,
        coord_ext: Array,
        atype_ext: Array,
        nlist: Array,
        mapping: Array | None = None,
        fparam: Array | None = None,
        comm_dict: dict | None = None,
        charge_spin: Array | None = None,
    ) -> tuple[
        Array, Array | None, Array | None, Array | None, Array | None, Array | None
    ]:
        """Evaluate every sub-descriptor and sum any additive site energies."""
        if self.nlist_cut_idx is None:
            raise NotImplementedError(
                "A hybrid descriptor requiring a full neighbor list needs a "
                "graph lower. Its per-type neighbor slices can truncate edges."
            )
        xp = array_api_compat.array_namespace(coord_ext, atype_ext, nlist)
        features = []
        if self.sel_no_mixed_types is not None:
            nl_distinguish_types = nlist_distinguish_types(
                nlist,
                atype_ext,
                self.sel_no_mixed_types,
            )
        else:
            nl_distinguish_types = None
        for descrpt, nci in zip(self.descrpt_list, self.nlist_cut_idx, strict=True):
            # cut the nlist to the correct length
            if self.mixed_types() == descrpt.mixed_types():
                nl = xp.take(nlist, nci, axis=2)
            else:
                # mixed_types is True, but descrpt.mixed_types is False
                assert nl_distinguish_types is not None
                nl = nl_distinguish_types[:, :, nci]
            kwargs = {"comm_dict": comm_dict, "charge_spin": charge_spin}
            if fparam is not None:
                kwargs["fparam"] = fparam
            child_e = None
            with self._descriptor_amp_context(descrpt):
                if descrpt.has_additive_energy():
                    odescriptor, gr, _g2, _h2, _sw, child_e = descrpt.call_with_energy(
                        coord_ext, atype_ext, nl, mapping, **kwargs
                    )
                else:
                    odescriptor, gr, _g2, _h2, _sw = descrpt(
                        coord_ext, atype_ext, nl, mapping, **kwargs
                    )[:5]
            features.append(GraphFeatures(odescriptor, gr, child_e))

        combined = _combine_features(features)
        return (
            combined.invariant,
            combined.rot_mat,
            None,
            None,
            None,
            combined.site_energy,
        )

    @classmethod
    def update_sel(
        cls,
        train_data: DeepmdDataSystem,
        type_map: list[str] | None,
        local_jdata: dict,
    ) -> tuple[dict, float | None]:
        """Update the selection and perform neighbor statistics.

        Parameters
        ----------
        train_data : DeepmdDataSystem
            data used to do neighbor statistics
        type_map : list[str], optional
            The name of each type of atoms
        local_jdata : dict
            The local data refer to the current class

        Returns
        -------
        dict
            The updated local data
        float
            The minimum distance between two atoms
        """
        children = []
        distances = []
        for child in local_jdata["list"]:
            child, distance = cls._descriptor_base.update_sel(
                train_data, type_map, child
            )
            if distance is not None:
                distances.append(distance)
            children.append(child)
        return {**local_jdata, "list": children}, min(distances, default=None)

    def serialize(self) -> dict:
        return {
            "@class": "Descriptor",
            "type": "hybrid",
            "@version": 1,
            "list": [descrpt.serialize() for descrpt in self.descrpt_list],
        }

    @classmethod
    def deserialize(cls, data: dict) -> "DescrptHybrid":
        data = data.copy()
        class_name = data.pop("@class")
        assert class_name == "Descriptor"
        class_type = data.pop("type")
        assert class_type == "hybrid"
        check_version_compatibility(data.pop("@version"), 1, 1)
        obj = cls(
            list=[BaseDescriptor.deserialize(ii) for ii in data["list"]],
        )
        return obj
