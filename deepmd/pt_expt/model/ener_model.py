# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Callable,
)
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
)

import torch
from torch.fx.experimental.proxy_tensor import (
    make_fx,
)

from deepmd.dpmodel.fitting.invar_fitting import (
    InvarFitting,
)
from deepmd.dpmodel.model.ener_model import (
    EnergyOutput,
)

from .dp_model import (
    RaggedModel,
)
from .make_model import (
    check_owned_frames,
    fused_atom_bias,
)
from .model import (
    BaseModel,
)
from .vacuum import (
    uses_fp64_vacuum,
)

if TYPE_CHECKING:
    from .graph_lower import (
        CanonicalRoute,
    )


def trace_named_lower(
    lower: Callable[..., dict[str, torch.Tensor]],
    inputs: dict[str, torch.Tensor],
    **make_fx_kwargs: Any,
) -> torch.fx.GraphModule:
    """Trace a lower called with its inputs by keyword, keeping their names.

    Parameters
    ----------
    lower
        Function of the inputs, by keyword, returning the output dict.
    inputs
        Sample inputs by name, in the positional order of the traced module.
    **make_fx_kwargs
        Additional arguments passed to :func:`make_fx`.

    Returns
    -------
    torch.fx.GraphModule
        Module taking the inputs positionally, each named by its key, so that
        a program exported from it names its inputs the same way.
    """
    names = tuple(inputs)

    def fn(*values: torch.Tensor) -> dict[str, torch.Tensor]:
        return lower(**dict(zip(names, values, strict=True)))

    module = make_fx(fn, **make_fx_kwargs)(*inputs.values())
    placeholders = [node for node in module.graph.nodes if node.op == "placeholder"]
    for node, name in zip(placeholders, names, strict=True):
        node._rename(name)
        node.target = node.name
    module.recompile()
    return module


def trace_canonical_graph(
    model: torch.nn.Module,
    inputs: dict[str, torch.Tensor | None],
    *,
    do_atomic_virial: bool,
    cast_condition: bool = False,
    _route: "CanonicalRoute | None" = None,
    **make_fx_kwargs: Any,
) -> torch.fx.GraphModule:
    """Trace the selected evaluator with only the tensor inputs in the archive ABI."""
    from deepmd.pt_expt.model.graph_lower import (
        resolve_canonical_lower,
    )

    route = _route or resolve_canonical_lower(model).prepare_weights(snapshot=False)
    # The isolated-site reference is evaluated in FP64 on the host. Bind it
    # before make_fx installs its proxy mode, which traces live model arithmetic.
    atom_bias = None
    if route.parts is not None and uses_fp64_vacuum(route.parts[0]):
        atom_bias = fused_atom_bias(model.atomic_model, route.parts[0])

    def lower(**tensors: torch.Tensor) -> dict[str, torch.Tensor]:
        if cast_condition:
            tensors["charge_spin"] = tensors["charge_spin"].float()
        return model._evaluate_canonical_graph(
            route, **tensors, do_atomic_virial=do_atomic_virial, atom_bias=atom_bias
        )

    return trace_named_lower(
        lower,
        {name: value for name, value in inputs.items() if value is not None},
        **make_fx_kwargs,
    )


class EnergyModelCommon(EnergyOutput, RaggedModel):
    """Energy evaluation and deployment on compact canonical graphs."""

    graph_exportable: ClassVar[bool] = True

    def forward_lower_canonical_graph(
        self,
        atype: torch.Tensor,
        n_node: torch.Tensor,
        n_local: torch.Tensor,
        source: torch.Tensor,
        edge_vec: torch.Tensor,
        destination_row_ptr: torch.Tensor,
        source_row_ptr: torch.Tensor,
        source_order: torch.Tensor,
        *,
        do_atomic_virial: bool,
        spin: torch.Tensor | None = None,
        charge_spin: torch.Tensor | None = None,
        coord: torch.Tensor | None = None,
        communicator: torch.Tensor | None = None,
        box: torch.Tensor | None = None,
        halo_send: torch.Tensor | None = None,
        halo_swaps: torch.Tensor | None = None,
        n_global: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Evaluate a compact canonical deployment graph.

        The evaluator selected by
        :func:`~deepmd.pt_expt.model.graph_lower.resolve_canonical_lower`
        serves the model: the fused operators of a compact canonical engine,
        or the graph forward of the model itself on a ``NeighborGraph`` view
        of the compact graph.

        Parameters
        ----------
        atype
            Flat local-plus-halo atom types with shape ``(N,)``, int64.
        n_node
            Per-frame total node counts with shape ``(nf,)``, int64.
        n_local
            Per-frame owned node counts with shape ``(nf,)``, int64.
        source
            Source-node indices with shape ``(S,)``, uint32 or int64, or their
            exported byte carrier with shape ``(S, W)`` for ``W`` equal to
            four or eight bytes.
        edge_vec
            Destination-major edge vectors with shape ``(S, 3)``, float32.
        destination_row_ptr
            Destination CSR offsets with shape ``(N + 1,)``, int64.
        source_row_ptr
            Source CSR offsets with shape ``(N + 1,)``, int64. A DPA4C model
            evaluated by a fused operator, which every DPA4C model without a
            long-range module is, also accepts a two-entry placeholder, which
            declines the per-atom virial; that output is then zero.
        source_order
            Source-grouped edge positions with shape ``(S,)``, int64, or a
            two-entry placeholder alongside a placeholder ``source_row_ptr``.
        do_atomic_virial
            Whether to return the per-node virial.
        spin
            Per-node magnetic moments with shape ``(N, 3)`` for a native-spin
            model, or ``None``. Ghost rows carry their owner's moment.
        charge_spin
            The charge/spin condition of every frame with shape ``(nf,
            dim_chg_spin)``, float64, for a model that reads it as an input
            (``get_dim_chg_spin() > 0``); ``None`` otherwise.
        coord
            Node positions with shape ``(N, 3)`` in Å, float64, for a model
            with a long-range module; ``None`` otherwise.
        communicator
            For a model with a long-range module or with further
            message-passing blocks, the address of the MPI_Comm handle of a
            frame decomposed into domains, one per rank, as an int64 CPU
            tensor of one element, whose owned nodes are then those of one
            domain; zero or ``None`` for a complete frame.
        box
            For a model with a long-range module, the cells of the frames
            with shape ``(nf, 9)``, float64 on the CPU, the rows of every
            row-major 3x3 cell its lattice vectors; a zero row marks a
            complete non-periodic frame, and ``None`` non-periodic frames.
            The halo nodes of a periodic frame are images of its owned
            nodes.
        n_global
            Optional global owned counts with shape ``(nf,)`` for intensive
            quantities, passed after the border plan when present.
        halo_send, halo_swaps
            For a model with further message-passing blocks, the send list and
            the swap table of the border plan of a single frame (see
            :class:`~deepmd.pt_expt.neighbor.canonical_graph.BorderPlan`), with
            ``communicator``; ``None`` for a frame without halo nodes.

        Returns
        -------
        dict[str, torch.Tensor]
            Public energy-model outputs on the flat node axis.
        """
        from deepmd.pt_expt.model.graph_lower import (
            resolve_canonical_lower,
        )

        return self._evaluate_canonical_graph(
            resolve_canonical_lower(self),
            atype,
            n_node=n_node,
            n_local=n_local,
            source=source,
            edge_vec=edge_vec,
            destination_row_ptr=destination_row_ptr,
            source_row_ptr=source_row_ptr,
            source_order=source_order,
            do_atomic_virial=do_atomic_virial,
            spin=spin,
            charge_spin=charge_spin,
            coord=coord,
            communicator=communicator,
            box=box,
            halo_send=halo_send,
            halo_swaps=halo_swaps,
            n_global=n_global,
        )

    def _evaluate_canonical_graph(
        self,
        route: "CanonicalRoute",
        atype: torch.Tensor,
        *,
        do_atomic_virial: bool,
        spin: torch.Tensor | None = None,
        charge_spin: torch.Tensor | None = None,
        coord: torch.Tensor | None = None,
        communicator: torch.Tensor | None = None,
        box: torch.Tensor | None = None,
        halo_send: torch.Tensor | None = None,
        halo_swaps: torch.Tensor | None = None,
        atom_bias: torch.Tensor | None = None,
        **graph_inputs: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        """Evaluate a bound route on its compact graph and optional frame inputs."""
        from deepmd.pt_expt.model.graph_lower import (
            CanonicalStatus,
        )
        from deepmd.pt_expt.neighbor.canonical_graph import (
            BorderPlan,
            CanonicalGraph,
            neighbor_graph_from_canonical,
            validate_canonical_graph_shapes,
        )

        if (halo_send is None) != (halo_swaps is None):
            raise ValueError(
                "the send list and the swap table of a border plan come together"
            )
        if route.status is CanonicalStatus.REJECTED:
            raise ValueError(route.reason)
        if route.status is not CanonicalStatus.SELECTED:
            raise ValueError("model is not eligible for compact canonical deployment")
        graph = CanonicalGraph(**graph_inputs)
        validate_canonical_graph_shapes(graph, atype.shape[0])
        border = None
        if halo_send is not None and halo_swaps is not None:
            if communicator is None:
                communicator = torch.zeros(1, dtype=torch.int64, device="cpu")
            border = BorderPlan(halo_send, halo_swaps, communicator)
        if route.evaluator == "graph":
            # The graph forward differentiates the energy with respect to the
            # edge vectors and assembles the force over both CSR views.
            view = neighbor_graph_from_canonical(graph, atype.shape[0])
            model_ret = self.forward_common_lower_graph(
                atype,
                view.n_node,
                view.n_local,
                view.edge_index,
                view.edge_vec,
                view.edge_mask,
                view.destination_order,
                view.destination_row_ptr,
                view.source_order,
                view.source_row_ptr,
                destination_sorted=True,
                do_atomic_virial=do_atomic_virial,
                charge_spin=charge_spin,
                spin=spin,
                comm_dict=border,
                n_global=view.n_global,
            )
            return self._translate_eager_call(
                model_ret, atype, do_atomic_virial=do_atomic_virial
            )
        assert route.engine is not None and route.parts is not None
        learned, _ = route.parts
        if learned.has_long_range():
            if coord is None:
                raise ValueError(
                    "a model with a long-range module reads the node positions"
                )
            if box is not None and not learned.long_range.periodic:
                from torch._subclasses.fake_tensor import (
                    is_fake,
                )

                if not is_fake(box) and bool(torch.any(box != 0)):
                    raise ValueError(
                        "A non-periodic long-range model cannot evaluate a periodic cell."
                    )
                box = None
            check_owned_frames(graph.n_node, graph.n_local, communicator, box)
        if atom_bias is None:
            atom_bias = fused_atom_bias(self.atomic_model, learned)
        energy, atom_energy, force, virial, atom_virial, force_mag, mask = (
            route.engine.evaluate(
                self,
                route,
                graph,
                atype,
                atom_bias,
                do_atomic_virial=do_atomic_virial,
                spin=spin,
                charge_spin=charge_spin,
                coord=coord,
                communicator=communicator,
                box=box,
                border=border,
            )
        )
        result = {
            "atom_energy": atom_energy,
            "energy": energy,
            "force": force,
            "virial": virial,
            "mask": mask,
        }
        if spin is not None and (force_mag is None or force_mag.ndim != 2):
            raise RuntimeError(
                "canonical native-spin inference did not return a "
                "per-node magnetic force"
            )
        if force_mag is not None and force_mag.ndim == 2:
            result["force_mag"] = force_mag
        if do_atomic_virial:
            result["atom_virial"] = atom_virial
        if self.has_spin():
            result["mask_mag"] = self._spin_active_mask(atype)
        return result

    def forward_lower_canonical_graph_exportable(
        self,
        atype: torch.Tensor,
        n_node: torch.Tensor,
        n_local: torch.Tensor,
        source: torch.Tensor,
        edge_vec: torch.Tensor,
        destination_row_ptr: torch.Tensor,
        source_row_ptr: torch.Tensor,
        source_order: torch.Tensor,
        charge_spin: torch.Tensor | None = None,
        coord: torch.Tensor | None = None,
        communicator: torch.Tensor | None = None,
        box: torch.Tensor | None = None,
        halo_send: torch.Tensor | None = None,
        halo_swaps: torch.Tensor | None = None,
        n_global: torch.Tensor | None = None,
        *,
        do_atomic_virial: bool,
        **make_fx_kwargs: Any,
    ) -> torch.nn.Module:
        """Trace the compact canonical deployment forward with ``make_fx``.

        The traced module takes the eight graph tensors, then the inputs that
        the model reads in the order ``charge_spin``, ``coord``,
        ``communicator``, ``box``, ``halo_send``, ``halo_swaps``, ``n_global``.

        Parameters
        ----------
        atype, n_node, n_local, source, edge_vec
            Compact graph node and edge tensors.
        destination_row_ptr, source_row_ptr, source_order
            Compact dual-CSR topology.
        charge_spin
            For a model that reads its charge/spin condition as an input, a
            sample condition with shape ``(nf, dim_chg_spin)``, float64;
            ``None`` otherwise.
        coord, communicator, box
            For a model with a long-range module, sample node positions with
            shape ``(N, 3)``, float64, a sample communicator, an int64 CPU
            tensor of one element, and sample cells with shape ``(nf, 9)``,
            float64 on the CPU; ``None`` otherwise.
        n_global
            Optional global owned counts with shape ``(nf,)`` for intensive
            quantities, passed after the border plan when present.
        halo_send, halo_swaps
            For a model with further message-passing blocks, a sample border
            plan, with the sample ``communicator``, which a model that has a
            long-range module as well reads once; ``None`` otherwise.
        do_atomic_virial
            Whether the traced output includes per-node virial.
        **make_fx_kwargs
            Additional arguments passed to :func:`make_fx`.

        Returns
        -------
        torch.nn.Module
            Traced compact deployment module of the eight graph inputs,
            followed by those of ``charge_spin``, ``coord``,
            ``communicator``, ``box``, ``halo_send`` and ``halo_swaps`` that
            the model reads.
        """
        has_long_range = coord is not None
        has_border = halo_send is not None
        if (
            (box is not None) != has_long_range
            or (halo_swaps is not None) != has_border
            or (communicator is not None) != (has_long_range or has_border)
        ):
            raise ValueError(
                "the compact lower takes the node positions and the cells of a "
                "long-range module together, the send list and the swap table "
                "of the border plan of further message-passing blocks "
                "together, and the communicator with either"
            )

        inputs = {
            "atype": atype,
            "n_node": n_node,
            "n_local": n_local,
            "source": source,
            "edge_vec": edge_vec,
            "destination_row_ptr": destination_row_ptr,
            "source_row_ptr": source_row_ptr,
            "source_order": source_order,
            "charge_spin": charge_spin,
            "coord": coord,
            "communicator": communicator,
            "box": box,
            "halo_send": halo_send,
            "halo_swaps": halo_swaps,
            "n_global": n_global,
        }
        return trace_canonical_graph(
            self, inputs, do_atomic_virial=do_atomic_virial, **make_fx_kwargs
        )


@BaseModel.register("ener")
class EnergyModel(EnergyModelCommon):
    """Differentiate the sum of fitted atomic energies."""

    fitting_type = InvarFitting
