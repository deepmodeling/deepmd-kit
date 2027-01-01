# SPDX-License-Identifier: LGPL-3.0-or-later
import math
from abc import (
    abstractmethod,
)
from collections.abc import (
    Callable,
    Iterator,
    Sequence,
)
from typing import (
    Any,
)

import array_api_compat
import numpy as np
import torch
from torch.fx.experimental.proxy_tensor import (
    get_proxy_mode,
)

from deepmd.dpmodel.definition.precision import (
    DEFAULT_PRECISION,
    GLOBAL_NP_FLOAT_PRECISION,
    PRECISION_DICT,
    cast_precision,
    get_xp_precision,
    numpy_dtype,
    safe_cast_array,
)
from deepmd.dpmodel.elements.type_map import (
    map_atom_ener,
    map_atom_exclude_types,
    remap_type_rows,
    transfer_rows_and_has_new_types,
)
from deepmd.dpmodel.fitting.projection.readout import (
    BaseFitting,
)
from deepmd.dpmodel.neighbor.local.exclusions import (
    AtomExclusions,
)
from deepmd.dpmodel.nn.experts.routing import (
    SLOT_ROW_CHUNK,
    ExpertComponent,
    ExpertCondition,
    RowLayout,
    UnitRoute,
    expert_parameter_roles,
)
from deepmd.dpmodel.nn.layers.network import (
    ExpertFittingNet,
    NativeLayer,
    NetworkCollection,
    layer_operations,
    layer_trainability,
)
from deepmd.dpmodel.nn.state.module import (
    matching_weights,
    set_buffer,
    share_parameters,
)
from deepmd.dpmodel.nn.state.seed import (
    child_seed,
)
from deepmd.dpmodel.options.model.fitting import (
    default_fparam_array,
    valid_hidden_widths,
)
from deepmd.dpmodel.stats.moments import (
    DEFAULT_STAT_PROTECT,
)
from deepmd.dpmodel.stats.parameters import (
    merge_parameter_moments,
    parameter_moments,
)
from deepmd.dpmodel.stats.samples import (
    StatCache,
)
from deepmd.tensors.array_api import (
    Array,
    to_numpy_array,
    xp_asarray_nodetach,
    xp_take_rows,
)


def fold_case_columns(layer: NativeLayer, case: np.ndarray) -> int:
    """Absorb constant trailing input columns into a projection's bias."""
    weight = to_numpy_array(layer.w)
    kept = weight.shape[0] - case.size
    offset = case.astype(np.float64) @ weight[kept:].astype(np.float64)
    if layer.b is not None:
        offset += to_numpy_array(layer.b).astype(np.float64)
    layer.set_weight("b", offset.astype(weight.dtype))
    layer.set_weight("w", weight[:kept].copy())
    return kept


def resolve_default_fparam(
    configured: list[float] | None, stored: Array | None
) -> list[float] | None:
    """Retain the configured precision when it reproduces the stored values."""
    if stored is not None:
        values = to_numpy_array(stored)
        if configured is None or not np.array_equal(
            values, np.asarray(configured, dtype=values.dtype)
        ):
            return values.tolist()
    return None if configured is None else list(configured)


def fitting_input_width(
    dim_descrpt: int,
    numb_fparam: int,
    numb_aparam: int,
    dim_case_embd: int,
    *,
    use_aparam_as_mask: bool,
    case_film_embd: bool,
) -> int:
    """Count the columns supplied to the first fitting projection."""
    return (
        dim_descrpt
        + numb_fparam
        + (0 if use_aparam_as_mask else numb_aparam)
        + (0 if case_film_embd else dim_case_embd)
    )


def require_rotation_matrix(gr: Array | None, descriptor: Array, width: int) -> Array:
    """Validate the descriptor basis and match the fitting precision."""
    expected = (*descriptor.shape[:-1], width, 3)
    if gr is None or gr.shape != expected:
        raise ValueError(
            f"Expected a descriptor rotation matrix with shape {expected}, "
            f"got {None if gr is None else gr.shape}."
        )
    xp = array_api_compat.array_namespace(descriptor)
    return xp.astype(gr, descriptor.dtype, copy=False)


class ElementRows:
    """Align atomic rows, references and affine maps by chemical element."""

    def __init__(self, atype: Array, ntypes: int, *, expand: bool = False) -> None:
        xp = array_api_compat.array_namespace(atype)
        self.shape = atype.shape
        types = xp.reshape(atype, (-1,))
        self.layout: RowLayout | None = None
        if expand:
            self.group = types
            self.chunk = 1
            elements = xp.arange(
                ntypes, dtype=types.dtype, device=array_api_compat.device(atype)
            )
            self.mask = (types[:, None] == elements)[:, None, :, None]
        else:
            self.layout = RowLayout.build(
                types, ntypes, chunk=SLOT_ROW_CHUNK, static=True
            )
            self.group = self.layout.chunk_group
            self.chunk = self.layout.chunk

    def gather(self, x: Array) -> Array:
        """Gather one row per atom or one shared reference per element."""
        if x.ndim == 2:
            return xp_take_rows(x, self.group)[:, None, :]
        xp = array_api_compat.array_namespace(x)
        if self.layout is None:
            return xp.reshape(x, (self.group.shape[0], 1, x.shape[-1]))
        rows = self.layout.to_chunks(xp.reshape(x, (-1, x.shape[-1])))
        return xp.reshape(rows, (self.group.shape[0], self.chunk, x.shape[-1]))

    def restore(self, x: Array) -> Array:
        """Discard padding and restore frame and atom axes."""
        xp = array_api_compat.array_namespace(x)
        if self.layout is not None:
            x = self.layout.from_chunks(xp.reshape(x, (-1, x.shape[-1])))
        return xp.reshape(x, (*self.shape, x.shape[-1]))

    def select(self, values: Sequence[Array]) -> Array:
        """Select the weights of each chunk without detaching trainable arrays."""
        xp = array_api_compat.array_namespace(self.group)
        table = array_api_compat.array_namespace(values[0]).stack(values)
        table = xp_asarray_nodetach(
            xp, table, device=array_api_compat.device(self.group)
        )
        return xp_take_rows(table, self.group)

    def project(self, x: Array, layers: list[NativeLayer]) -> Array:
        """Apply each element's weights before the common layer operation."""
        xp = array_api_compat.array_namespace(x)
        first = layers[0]
        weights = [layer.w for layer in layers]
        if self.layout is None:
            # Each row fills only its element's columns. Masking before the
            # product avoids overflow in unrelated low-precision networks.
            columns = xp.where(self.mask, x[:, :, None, :], 0.0)
            inputs = xp.reshape(columns, (*x.shape[:2], len(layers) * x.shape[2]))
            y = xp.matmul(inputs, xp.concat(weights, axis=0))
        else:
            y = xp.matmul(x, self.select(weights))
        if first.b is not None:
            y = y + self.select([layer.b for layer in layers])[:, None, :]
        timestep = None
        if first.idt is not None:
            timestep = self.select([layer.idt for layer in layers])[:, None, :]
        return first._activate(x, y, timestep)


class GeneralFitting(ExpertComponent, BaseFitting):
    r"""Map local descriptors to atomic readouts.

    Parameters
    ----------
    var_name
        Name of the network output before any tensor projection.
    ntypes
        Number of atom types.
    dim_descrpt
        Descriptor width.
    neuron
        Hidden layer widths. An empty list selects a linear projection.
    bias_atom_e
        Per-type offset added to the network output before calibration.
    resnet_dt
        Use a trainable step size in residual layers.
    numb_fparam, numb_aparam
        Number of conditioning values per frame and per atom.
    dim_case_embd
        Number of task embedding components.
    rcond
        Fitting record metadata. Output regression uses the cutoff stored
        by the atomic model that fits the bias.
    trainable
        A single flag or a flag for each hidden layer and the output layer.
        GLU networks, task increments and the shared router require all
        layer flags to be enabled.
    activation_function
        Activation of the hidden layers.
    precision
        Numerical precision of the network.
    use_aparam_as_mask
        Omit atomic parameters from the fitting input without excluding atoms.
    mixed_types
        Share a network across types or use one network per type.
    exclude_types
        Atom types whose network output is zero.
    zero_reference_mask: list[bool], optional
        Subtract the output at the zero descriptor before adding the bias.
        Each entry applies to one network, so a mixed-type fitting uses
        ``[True]`` and a per-type fitting uses one flag per type.
    vacuum_ref: bool
        Reference the network output of every atom to the output of the same
        network for an isolated atom of the same type under the same frame
        parameters, atomic parameters and case embedding. The output of an atom
        without neighbors is then exactly ``bias_atom_e`` of its type. The
        call takes the vacuum descriptor of every type until
        :meth:`fold_vacuum_reference` has folded the reference into the bias
        or stored the table.
    type_map
        Element names in type order.
    seed
        Seed for network initialization.
    default_fparam
        Fallback values for frames with missing parameters.
    network_records
        Serialized network collection to bind in place of random initialization.
    moe: dict, optional
        Mixture of experts (MoE) of the fitting network (see
        :class:`~deepmd.dpmodel.nn.experts.linear.ExpertWeights`), as
        ``{"n_experts": K, "element": ..., "mat_prob": p, "router":
        {...}}`` with the defaults of
        :func:`~deepmd.dpmodel.nn.experts.configuration.normalize_moe`. Every layer
        computes the atom ``i`` with the weight
        ``W + V_task + U_element(i) + sum_k c_k A_k``: the shared weight, the
        increment of the task of the model, the increment of the element of
        the atom and ``K`` experts mixed by a router that reads the task and
        the element of the atom. The increments of the task and the task
        embedding of the router belong to the fitting of a model, so that
        models sharing the network are tasks of it. MoE requires
        ``mixed_types`` and excludes the case embedding.
    """

    calibration_buffers = (
        "fparam_avg",
        "fparam_inv_std",
        "aparam_avg",
        "aparam_inv_std",
    )
    finetune_constants = ("default_fparam_tensor",)
    parameter_roles = expert_parameter_roles

    _network_collection = NetworkCollection
    _variable_names = (
        "bias_atom_e",
        "case_embd",
        "fparam_avg",
        "fparam_inv_std",
        "aparam_avg",
        "aparam_inv_std",
    )
    _type_rows = (("bias_atom_e", 0.0),)
    atom_ener: list[float | None] | None = None
    bias_atom_e: Array
    fparam_avg: Array | None
    fparam_inv_std: Array | None
    aparam_avg: Array | None
    aparam_inv_std: Array | None
    default_fparam_tensor: Array | None
    case_embd: Array | None
    vacuum_table: Array | None

    def __init__(
        self,
        var_name: str,
        ntypes: int,
        dim_descrpt: int,
        neuron: list[int] = [120, 120, 120],
        resnet_dt: bool = True,
        numb_fparam: int = 0,
        numb_aparam: int = 0,
        dim_case_embd: int = 0,
        bias_atom_e: Array | None = None,
        rcond: float | None = None,
        tot_ener_zero: bool = False,
        trainable: bool | list[bool] | None = None,
        activation_function: str = "tanh",
        precision: str = DEFAULT_PRECISION,
        layer_name: list[str | None] | None = None,
        use_aparam_as_mask: bool = False,
        spin: Any = None,
        mixed_types: bool = True,
        exclude_types: list[int] = [],
        zero_reference_mask: list[bool] | None = None,
        vacuum_ref: bool = False,
        type_map: list[str] | None = None,
        seed: int | list[int] | None = None,
        default_fparam: list[float] | None = None,
        moe: dict[str, Any] | None = None,
        *,
        network_records: dict | None = None,
        bias_out: bool = True,
    ) -> None:
        super().__init__()
        if tot_ener_zero:
            raise NotImplementedError("tot_ener_zero is not implemented")
        if spin is not None:
            raise NotImplementedError("spin is not implemented")
        if layer_name is not None:
            raise NotImplementedError("layer_name is not implemented")

        self.var_name = var_name
        self.ntypes = ntypes
        self.dim_descrpt = dim_descrpt
        self.neuron = list(neuron)
        if network_records is None and not valid_hidden_widths(self.neuron):
            raise ValueError(
                f"fitting_net.neuron must contain positive integers, got {self.neuron}."
            )
        self.resnet_dt = resnet_dt
        self.numb_fparam = numb_fparam
        self.numb_aparam = numb_aparam
        self.dim_case_embd = dim_case_embd
        self.default_fparam = None if default_fparam is None else list(default_fparam)
        self.rcond = rcond
        self.type_map = None if type_map is None else list(type_map)
        # GLU accepts a collective policy. Ordinary layers check the list
        # against the number of projections when constructing their network.
        self.trainable = (
            list(trainable)
            if isinstance(trainable, list)
            else layer_trainability(
                True if trainable is None else trainable, len(self.neuron) + 1
            )
        )
        self.activation_function = activation_function
        self.precision = precision
        if self.precision.lower() not in PRECISION_DICT:
            raise ValueError(
                f"Unsupported precision '{self.precision}'. Supported options are: {list(PRECISION_DICT.keys())}"
            )
        self.prec = PRECISION_DICT[self.precision.lower()]
        self.use_aparam_as_mask = use_aparam_as_mask
        self.mixed_types = mixed_types
        self.emask = AtomExclusions(self.ntypes, exclude_types)
        # An empty mask denotes a direct readout for every network.
        mask = tuple(zero_reference_mask or ())
        self.zero_reference_mask = mask if any(mask) else ()
        self.vacuum_ref = vacuum_ref
        self._init_moe(moe, charge_spin=False)
        if self.moe is not None and not self.mixed_types:
            raise ValueError(
                "MoE selects the weights of an atom by its element, so the "
                "fitting takes one network for all types (`mixed_types` true)"
            )
        if self.moe is not None and self.dim_case_embd:
            raise ValueError(
                "the task of an MoE fitting is its task increment; the "
                "fitting takes no case embedding (`dim_case_embd` 0)"
            )

        net_dim_out = self._net_out_dim()
        if bias_atom_e is None:
            bias_atom_e = np.zeros(
                (self.ntypes, net_dim_out), dtype=GLOBAL_NP_FLOAT_PRECISION
            )
        else:
            if bias_atom_e.shape != (self.ntypes, net_dim_out):
                raise ValueError(
                    f"Expected bias_atom_e with shape {(self.ntypes, net_dim_out)}, "
                    f"got {bias_atom_e.shape}."
                )
            bias_atom_e = bias_atom_e.astype(GLOBAL_NP_FLOAT_PRECISION)
        set_buffer(self, "bias_atom_e", bias_atom_e)
        for name, size in (("fparam", self.numb_fparam), ("aparam", self.numb_aparam)):
            set_buffer(
                self, f"{name}_avg", np.zeros(size, dtype=self.prec) if size else None
            )
            set_buffer(
                self,
                f"{name}_inv_std",
                np.ones(size, dtype=self.prec) if size else None,
            )
        set_buffer(
            self,
            "case_embd",
            np.zeros(self.dim_case_embd, dtype=self.prec)
            if self.dim_case_embd
            else None,
        )
        set_buffer(self, "vacuum_table", None, persistent=False)
        set_buffer(
            self,
            "default_fparam_tensor",
            default_fparam_array(self.default_fparam, self.numb_fparam, self.precision),
        )

        in_dim = fitting_input_width(
            self.dim_descrpt,
            self.numb_fparam,
            self.numb_aparam,
            self.dim_case_embd,
            use_aparam_as_mask=self.use_aparam_as_mask,
            case_film_embd=bool(self._case_args()),
        )
        self.nets = (
            self._make_networks(in_dim, net_dim_out, seed, bias_out=bias_out)
            if network_records is None
            else self._network_collection.deserialize(network_records)
        )
        self._init_experts(seed)

    def _make_networks(
        self,
        in_dim: int,
        net_dim_out: int,
        seed: int | list[int] | None,
        *,
        bias_out: bool,
    ) -> NetworkCollection:
        """Build the readout networks for the conditioned input width."""
        network_type = (
            "fitting_network" if self.moe is None else "expert_fitting_network"
        )
        net_cls = self._network_collection.NETWORK_TYPE_MAP[network_type]
        net_kwargs = {} if self.moe is None else {"experts": self._expert_counts()}
        return self._network_collection(
            1 if not self.mixed_types else 0,
            self.ntypes,
            network_type=network_type,
            networks=[
                net_cls(
                    in_dim,
                    net_dim_out,
                    self.neuron,
                    self.activation_function,
                    self.resnet_dt,
                    self.precision,
                    bias_out=bias_out,
                    seed=child_seed(seed, ii),
                    trainable=self.trainable,
                    **net_kwargs,
                )
                for ii in range(self.ntypes if not self.mixed_types else 1)
            ],
        )

    def _expert_units(self) -> list[Any]:
        """The fitting network, which is the one unit of the fitting."""
        return [] if self.moe is None else [self.nets[()]]

    def _init_experts(self, seed: int | list[int] | None) -> None:
        """
        Build the task increments and the router of the MoE.

        The router of a fitting reads no charge/spin state.
        """
        self._init_task_and_router(
            chg_spin_dim=0,
            precision=self.precision,
            seed=child_seed(seed, self.ntypes),
            trainable=all(self.trainable),
        )

    def _finish_merge(self) -> None:
        """Hold plain fitting networks after a merge that keeps no element."""
        if self.moe is None and issubclass(self.nets.network_type, ExpertFittingNet):
            self.nets.network_type = self.nets.NETWORK_TYPE_MAP["fitting_network"]

    def _run_expert_net(
        self, x: Array, route: UnitRoute, *, return_middle: bool = False
    ) -> tuple[Array | None, Array]:
        """
        Evaluate the expert network on the rows of a route.

        The network is one unit of the route: the rows enter the layout of
        the route once and every layer works on that layout.

        Parameters
        ----------
        x
            Network input with shape (R, in_dim).
        route
            Route of the rows.
        return_middle
            Whether the activation before the output layer is returned.

        Returns
        -------
        middle : Array or None
            The activation before the output layer with shape (R, width), or
            None when not requested.
        out : Array
            The network output with shape (R, dim_out).
        """
        net = self.nets[()]
        rows = route.enter(x)
        if not return_middle:
            return None, route.leave(net(rows, route=route))
        hidden = net.call_until_last(rows, route=route)
        out = net.call_last(hidden, route=route)
        return route.leave(hidden), route.leave(out)

    def _call_experts(
        self,
        xx: Array,
        xx_zeros: Array | None,
        xx_vac: Array | None,
        atype: Array,
        condition: ExpertCondition | None,
        return_middle: bool,
    ) -> tuple[Array | None, Array]:
        """
        Evaluate the expert network on the atoms and on their references.

        A reference of an atom, the zero descriptor or the isolated atom of
        its type, is evaluated with the weights of the atom itself.

        Parameters
        ----------
        xx
            Fitting input of the atoms with shape (nf, nloc, in_dim).
        xx_zeros
            Fitting input of the zero-descriptor references with the shape of
            ``xx``, or None.
        xx_vac
            Fitting input of the vacuum references with shape
            (ntypes, in_dim) per type or (nf, nloc, in_dim) per atom, or None.
        atype
            Atom types with shape (nf, nloc).
        condition
            Conditions of the frames of the atoms, or None.
        return_middle
            Whether the activation before the output layer is returned.

        Returns
        -------
        middle : Array or None
            The activation before the output layer with shape
            (nf, nloc, width), or None when not requested.
        outs : Array
            The referenced network output with shape (nf, nloc, dim_out).
        """
        xp = array_api_compat.array_namespace(xx, atype)
        nf, nloc, _ = xx.shape
        atype_flat = xp.reshape(atype, (nf * nloc,))
        (route,) = self._expert_route(atype_flat, condition)

        def flat(inputs: Array) -> Array:
            return xp.reshape(inputs, (nf * nloc, inputs.shape[-1]))

        middle, outs = self._run_expert_net(
            flat(xx), route, return_middle=return_middle
        )
        if xx_zeros is not None:
            outs = outs - self._run_expert_net(flat(xx_zeros), route)[1]
        if xx_vac is not None:
            # One reference row per type becomes the reference of every atom.
            reference = (
                xp.take(xx_vac, atype_flat, axis=0)
                if xx_vac.ndim == 2
                else flat(xx_vac)
            )
            outs = outs - self._run_expert_net(reference, route)[1]
        if middle is not None:
            middle = xp.reshape(middle, (nf, nloc, middle.shape[-1]))
        return middle, xp.reshape(outs, (nf, nloc, outs.shape[-1]))

    def _load_from_state_dict(
        self, state_dict: dict, prefix: str, *args: Any, **kwargs: Any
    ) -> None:
        """Bind the host default once when restoring the fitting buffer."""
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
        if prefix + "default_fparam_tensor" in state_dict:
            self.default_fparam = resolve_default_fparam(
                self.default_fparam, self.default_fparam_tensor
            )

    def structure_signature(self) -> dict[str, Any]:
        """Identify the input partition and realized operations of the readout."""
        # Equal total widths can hide incompatible feature boundaries.
        return {
            "dim_descrpt": self.dim_descrpt,
            "numb_fparam": self.numb_fparam,
            "numb_aparam": self.numb_aparam,
            "use_aparam_as_mask": self.use_aparam_as_mask,
            "dim_case_embd": self.dim_case_embd,
            "mixed_types": self.mixed_types,
            "ntypes": self.ntypes,
            "type_map": self.type_map,
            "activation_function": self.activation_function,
            "moe": self.moe,
            "embedding_width": getattr(self, "embedding_width", None),
            "fit_diag": getattr(self, "fit_diag", None),
            "layer operations": layer_operations(self.nets),
        }

    def _shared_layers(
        self, base: "GeneralFitting", level: int
    ) -> list[tuple[torch.nn.Module, torch.nn.Module]]:
        """Match the shared maps and their feature axes before binding."""
        if level != 0:
            raise NotImplementedError("Fitting networks support only shared_level=0.")
        if type(self) is not type(base):
            raise TypeError("Parameter sharing requires fitting nets of the same type.")
        reference = base.structure_signature()
        for name, value in self.structure_signature().items():
            if value != reference[name]:
                raise ValueError(
                    f"Shared fitting networks require matching {name}, "
                    f"got {value!r} and {reference[name]!r}."
                )

        layers = [(self.nets, base.nets)]
        if self.has_expert_router():
            layers.append((self.expert_router, base.expert_router))
        return layers

    def validate_sharing(self, source: "GeneralFitting", level: int) -> None:
        """Check actual shared weights without attaching task statistics."""
        for target, base in self._shared_layers(source, level):
            matching_weights(target, base)

    def _share_input_stats(
        self,
        base: "GeneralFitting",
        name: str,
        model_prob: float | None,
        resume: bool,
    ) -> None:
        """Merge one family of input statistics and bind its shared buffers."""
        avg = getattr(base, f"{name}_avg")
        if avg is None:
            return
        inv_std = getattr(base, f"{name}_inv_std")
        if not resume:
            base_stats = base.get_param_stats().get(name)
            local_stats = self.get_param_stats().get(name)
            if base_stats is not None and local_stats is not None:
                merged = merge_parameter_moments(base_stats, local_stats, model_prob)
                base._set_input_stats(name, merged)
        setattr(self, f"{name}_avg", avg)
        setattr(self, f"{name}_inv_std", inv_std)

    def share_params(
        self,
        base_class: "GeneralFitting",
        shared_level: int,
        model_prob: float | None = 1.0,
        resume: bool = False,
    ) -> None:
        """Share fitting maps, the expert router and input statistics.

        Each task retains its biases, case code, exclusions, default conditions
        and expert increments. A restart reuses the merged statistics.
        """
        layers = self._shared_layers(base_class, shared_level)
        if (
            not resume
            and self.get_param_stats()
            and base_class.get_param_stats()
            and self._stat_protection != base_class._stat_protection
        ):
            raise ValueError(
                "Shared input statistics require the same data_stat_protect, "
                f"got {base_class._stat_protection} and {self._stat_protection}."
            )
        for target, base in layers:
            share_parameters(target, base)
        for name in ("fparam", "aparam"):
            self._share_input_stats(base_class, name, model_prob, resume)

    def compute_input_stats(
        self,
        merged: Callable[[], list[dict]] | list[dict],
        protection: float = DEFAULT_STAT_PROTECT,
        stat_file_path: StatCache | None = None,
    ) -> None:
        """Normalize frame and atomic parameters from a common sample.

        Parameters
        ----------
        merged
            Systems with parameter arrays and scalar availability flags, or
            a sampler evaluated once if any required statistics are missing.
        protection
            Lower bound on each parameter's standard deviation.
        stat_file_path
            Optional cache of per-component counts, means and centered square sums.
        """
        widths = {
            "fparam": self.numb_fparam,
            "aparam": 0 if self.use_aparam_as_mask else self.numb_aparam,
        }
        self._param_stats = parameter_moments(
            merged, widths, stat_file_path, default_fparam=self.get_default_fparam()
        )
        self._stat_protection = protection
        for name, moments in self._param_stats.items():
            self._set_input_stats(name, moments)

    def _set_input_stats(self, name: str, moments: np.ndarray) -> None:
        """Store normalization constants in the input buffers' precision."""
        count, avg, squared = moments.T
        std = np.sqrt(squared / np.where(count > 0, count, 1))
        std = np.where(count > 0, np.maximum(std, self._stat_protection), 0.1)
        # Check both constants on the host before writing either buffer.
        # A positive floor can still overflow or round the reciprocal to zero.
        dtype = numpy_dtype(self[f"{name}_inv_std"])
        with np.errstate(over="ignore", divide="ignore", under="ignore"):
            inverse = 1.0 / std
            scale = inverse.astype(dtype)
            valid = np.isfinite(avg.astype(dtype)) & np.isfinite(scale) & (scale > 0)
        if not valid.all():
            raise ValueError(
                f"Invalid {name} statistics in columns {np.flatnonzero(~valid).tolist()}. "
                f"Expected a finite mean and a finite positive inverse standard "
                f"deviation in {dtype}. Check the input and data_stat_protect."
            )
        self._param_stats[name] = moments
        for key, value in ((f"{name}_avg", avg), (f"{name}_inv_std", inverse)):
            current = self[key]
            xp = array_api_compat.array_namespace(current)
            current[...] = xp.asarray(
                value, dtype=current.dtype, device=array_api_compat.device(current)
            )

    def get_param_stats(self) -> dict[str, np.ndarray]:
        """Get the weighted moments for sharing input normalization across tasks."""
        return getattr(self, "_param_stats", {})

    @abstractmethod
    def _net_out_dim(self) -> int:
        """Return the width before any rotation or tensor projection."""

    def get_dim_fparam(self) -> int:
        """Return the number of conditioning values per frame."""
        return self.numb_fparam

    def get_dim_aparam(self) -> int:
        """Return the number of conditioning values per atom."""
        return self.numb_aparam

    def has_default_fparam(self) -> bool:
        """Check if the fitting has default frame parameters."""
        return self.default_fparam is not None

    def get_default_fparam(self) -> list[float] | None:
        """Read the current default used for absent frame parameters."""
        return resolve_default_fparam(self.default_fparam, self.default_fparam_tensor)

    def parameter_types(self) -> Iterator[tuple[Array, set[int], set[int]]]:
        """A type-specific projection is read only at its selected centers."""
        selected = set(self.get_sel_type())
        for index in range(1 if self.mixed_types else self.ntypes):
            types = selected if self.mixed_types else selected & {index}
            for parameter in self.nets[index].parameters():
                yield parameter, types, types

    def get_sel_type(self) -> list[int]:
        """Get the selected atom types of this model.

        Only atoms with selected atom types have atomic contribution
        to the result of the model.
        If returning an empty list, all atom types are selected.
        """
        excluded = set(self.exclude_types)
        return [ii for ii in range(self.ntypes) if ii not in excluded]

    def get_type_map(self) -> list[str]:
        """Return the element names in type order."""
        return self.type_map

    def set_case_embd(self, case_idx: int) -> None:
        """Select the active task in the one-hot case embedding."""
        embedding = np.zeros(self.dim_case_embd, dtype=self.prec)
        embedding[case_idx] = 1
        self["case_embd"] = embedding

    def validate_type_map(self, type_map: list[str]) -> None:
        """Require named rows and one element-independent network."""
        super().validate_type_map(type_map)
        if not self.type_map:
            raise ValueError("Changing fitting types requires the source type_map.")
        if not self.mixed_types:
            raise ValueError(
                "A per-element fitting network cannot change its type map."
            )

    def change_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any | None = None
    ) -> None:
        """Reorder per-type state and give unseen elements the head's defaults.

        New bias rows start at zero. The reference model supplies descriptor
        statistics only and does not determine any fitting rows.
        """
        self.validate_type_map(type_map)
        remap_index, has_new_type = transfer_rows_and_has_new_types(
            self.type_map, type_map
        )
        self.remap_element_slots(type_map)
        self.type_map = list(type_map)
        self.ntypes = self.nets.ntypes = len(type_map)
        self.reinit_exclude(map_atom_exclude_types(self.exclude_types, remap_index))
        # The prescribed values follow the types. The zero-descriptor
        # reference belongs to the shared network and survives a subset.
        if self.atom_ener:
            self.atom_ener = map_atom_ener(self.atom_ener, remap_index)
        for name, default in self._type_rows:
            value = getattr(self, name)
            if has_new_type:
                xp = array_api_compat.array_namespace(value)
                extra = xp.full(
                    (len(type_map), *value.shape[1:]),
                    default,
                    dtype=value.dtype,
                    device=array_api_compat.device(value),
                )
                value = xp.concat([value, extra], axis=0)
            set_buffer(self, name, remap_type_rows(value, remap_index))
        # Stored references belong to the original type map.
        set_buffer(self, "vacuum_table", None, persistent=False)

    def __setitem__(self, key: str, value: Any) -> None:
        if key not in self._variable_names:
            raise KeyError(key)
        set_buffer(self, key, value)

    def __getitem__(self, key: str) -> Any:
        if key not in self._variable_names:
            raise KeyError(key)
        return getattr(self, key)

    @property
    def exclude_types(self) -> list[int]:
        """Return the atom types excluded from this fitting."""
        return self.emask.get_exclude_types()

    def reinit_exclude(self, exclude_types: list[int] | None = None) -> None:
        """Rebuild the type mask from an independent copy of the exclusions."""
        self.emask.reinit(self.ntypes, exclude_types or ())

    def serialize(self) -> dict:
        """Serialize the fitting to dict."""
        return {
            **({} if self.moe is None else {"moe": self.moe}),
            "@class": "Fitting",
            "@version": 5,
            "var_name": self.var_name,
            "ntypes": self.ntypes,
            "dim_descrpt": self.dim_descrpt,
            "neuron": self.neuron.copy(),
            "resnet_dt": self.resnet_dt,
            "numb_fparam": self.numb_fparam,
            "numb_aparam": self.numb_aparam,
            "dim_case_embd": self.dim_case_embd,
            "default_fparam": resolve_default_fparam(
                self.default_fparam, self.default_fparam_tensor
            ),
            "rcond": self.rcond,
            "activation_function": self.activation_function,
            "precision": self.precision,
            "mixed_types": self.mixed_types,
            "exclude_types": self.exclude_types,
            "vacuum_ref": self.vacuum_ref,
            "nets": self.nets.serialize(),
            "@variables": {
                **{name: to_numpy_array(self[name]) for name in self._variable_names},
                **self._task_and_router_variables(),
            },
            "type_map": self.type_map,
            "trainable": self.trainable.copy(),
            "use_aparam_as_mask": self.use_aparam_as_mask,
            # Portable fitting records reserve these fields at their defaults.
            "tot_ener_zero": False,
            "layer_name": None,
            "spin": None,
        }

    @classmethod
    def deserialize(cls, data: dict) -> "GeneralFitting":
        data = data.copy()
        data.pop("@class")
        data.pop("type")
        variables = data.pop("@variables").copy()
        data["default_fparam"] = resolve_default_fparam(
            data.get("default_fparam"), variables.pop("default_fparam_tensor", None)
        )
        data["network_records"] = data.pop("nets")
        obj = cls(**data)
        variables = obj._load_task_and_router(variables)
        for name, value in variables.items():
            obj[name] = value
        return obj

    def needs_vacuum_descriptor(self) -> bool:
        """Whether the call takes the vacuum descriptor of every type from the descriptor.

        A referencing fitting takes it until :meth:`fold_vacuum_reference` has
        folded the reference into the bias or stored the table.
        """
        return self.vacuum_ref and self.vacuum_table is None

    def uniform_conditioning(self) -> bool:
        """Whether every atom receives the same conditioning columns.

        Frame parameters vary between frames and atomic parameters between
        atoms, while the case embedding is shared by all atoms of a call.
        """
        return self.numb_fparam == 0 and (
            self.numb_aparam == 0 or self.use_aparam_as_mask
        )

    def conditioning_columns(
        self,
        descriptor: Array,
        fparam: Array | None,
        aparam: Array | None,
        *,
        include_case_embedding: bool = True,
    ) -> Array | None:
        """Normalized conditioning columns appended to the descriptor of every atom.

        Parameters
        ----------
        descriptor : Array
            Descriptor with shape (nf, nloc, nd); it supplies the frame and
            atom counts, the dtype and the device of the columns.
        fparam : Array, optional
            Frame parameters with shape (nf, numb_fparam). The default frame
            parameter is used when omitted.
        aparam : Array, optional
            Atomic parameters with shape (nf, nloc, numb_aparam).
        include_case_embedding : bool, default=True
            Append the case code as input columns. Feature-modulation
            fittings consume the case code separately.

        Returns
        -------
        Array or None
            The frame parameters, atomic parameters and case embedding of every
            atom, normalized and concatenated, with shape (nf, nloc, ncond);
            None when the descriptor alone is the fitting input.
        """
        if self.uniform_conditioning() and not (
            include_case_embedding and self.dim_case_embd
        ):
            return None
        xp = array_api_compat.array_namespace(descriptor)
        nf, nloc, _ = descriptor.shape
        device = array_api_compat.device(descriptor)
        dtype = get_xp_precision(xp, self.precision)

        def normalize(
            name: str,
            values: Array,
            avg: Array,
            inv_std: Array,
            shape: tuple[int, ...],
        ) -> Array:
            # Conditions can be integers, and a portable head can hold NumPy
            # statistics while the descriptor belongs to a different backend.
            values = xp_asarray_nodetach(xp, values, dtype=dtype, device=device)
            if math.prod(values.shape) != math.prod(shape):
                raise ValueError(
                    f"Expected input {name} compatible with {shape}, got {values.shape}."
                )
            mean = xp_asarray_nodetach(xp, avg, dtype=dtype, device=device)
            scale = xp_asarray_nodetach(xp, inv_std, dtype=dtype, device=device)
            return (xp.reshape(values, shape) - mean) * scale

        columns = []
        if self.numb_fparam > 0:
            frames = nf
            if fparam is None:
                fparam = self.default_fparam_tensor
                if fparam is None:
                    raise ValueError(
                        "Missing fparam and no default_fparam is configured."
                    )
                frames = 1
            rows = normalize(
                "fparam",
                fparam,
                self.fparam_avg,
                self.fparam_inv_std,
                (frames, 1, self.numb_fparam),
            )
            columns.append(xp.broadcast_to(rows, (nf, nloc, self.numb_fparam)))
        if self.numb_aparam > 0 and not self.use_aparam_as_mask:
            if aparam is None:
                raise ValueError("Missing aparam for the conditioned fitting network.")
            columns.append(
                normalize(
                    "aparam",
                    aparam,
                    self.aparam_avg,
                    self.aparam_inv_std,
                    (nf, nloc, self.numb_aparam),
                )
            )
        if include_case_embedding and self.dim_case_embd > 0:
            assert self.case_embd is not None
            case_embd = xp_asarray_nodetach(
                xp, self.case_embd, dtype=descriptor.dtype, device=device
            )
            columns.append(
                xp.broadcast_to(
                    xp.reshape(case_embd, (1, 1, -1)), (nf, nloc, self.dim_case_embd)
                )
            )
        return xp.concat(columns, axis=-1) if columns else None

    def vacuum_input(
        self,
        vacuum_descriptor: Array | None,
        atype: Array,
        cond: Array | None,
        *,
        include_case_embedding: bool = True,
    ) -> Array | None:
        """Fitting input rows of the vacuum references.

        The vacuum reference of an atom is an isolated atom of its type under
        the conditioning of the atom itself. With frame or atomic parameters
        the conditioning differs between atoms and the rows follow the atoms,
        with shape (nf, nloc, in_dim); so do they when the reference
        descriptor is given per atom. Otherwise one row per type suffices,
        with shape (ntypes, in_dim), and :meth:`vacuum_output`
        gathers the network output by type.

        Parameters
        ----------
        vacuum_descriptor : Array, optional
            Descriptor of an isolated atom of every type with shape
            (ntypes, dim_descrpt), or of the reference of every atom with
            shape (nf, nloc, dim_descrpt); None takes the table stored by
            :meth:`fold_vacuum_reference`.
        atype : Array
            Atom types with shape (nf, nloc).
        cond : Array, optional
            Conditioning columns of the atoms with shape (nf, nloc, ncond).
        include_case_embedding : bool, default=True
            Append the case code to uniformly conditioned reference rows.

        Returns
        -------
        Array or None
            The reference rows, or None when ``vacuum_ref`` is off.

        Raises
        ------
        ValueError
            If ``vacuum_ref`` is on and the vacuum descriptor is missing or
            has the wrong shape.
        """
        if not self.vacuum_ref:
            return None
        xp = array_api_compat.array_namespace(atype)
        if vacuum_descriptor is None:
            if self.vacuum_table is None:
                raise ValueError(
                    "vacuum_ref requires the vacuum descriptor of every atom type"
                )
            vacuum_descriptor = xp_asarray_nodetach(
                xp,
                self.vacuum_table,
                dtype=get_xp_precision(xp, self.precision),
                device=array_api_compat.device(atype),
            )
        if vacuum_descriptor.ndim == 3:
            # One reference row per atom, which carries no case embedding.
            expected = (*tuple(atype.shape), self.dim_descrpt)
            if tuple(vacuum_descriptor.shape) != expected:
                raise ValueError(
                    f"vacuum descriptor of shape {tuple(vacuum_descriptor.shape)} "
                    f"does not match {expected}"
                )
            if cond is None:
                return vacuum_descriptor
            return xp.concat([vacuum_descriptor, cond], axis=-1)
        if tuple(vacuum_descriptor.shape) != (self.ntypes, self.dim_descrpt):
            raise ValueError(
                f"vacuum descriptor of shape {tuple(vacuum_descriptor.shape)} "
                f"does not match ({self.ntypes}, {self.dim_descrpt})"
            )
        if not self.uniform_conditioning():
            assert cond is not None
            nf, nloc = atype.shape
            x_vac = xp.reshape(
                xp.take(vacuum_descriptor, xp.reshape(atype, (-1,)), axis=0),
                (nf, nloc, self.dim_descrpt),
            )
            return xp.concat([x_vac, cond], axis=-1)
        if not include_case_embedding or self.dim_case_embd == 0:
            return vacuum_descriptor
        assert self.case_embd is not None
        case_embd = xp_asarray_nodetach(
            xp,
            self.case_embd,
            dtype=vacuum_descriptor.dtype,
            device=array_api_compat.device(vacuum_descriptor),
        )
        return xp.concat(
            [
                vacuum_descriptor,
                xp.broadcast_to(
                    xp.reshape(case_embd, (1, -1)), (self.ntypes, self.dim_case_embd)
                ),
            ],
            axis=-1,
        )

    def vacuum_output(self, vacuum_property: Array, atype: Array) -> Array:
        """Network output of the vacuum reference of every atom.

        Parameters
        ----------
        vacuum_property : Array
            Network output on the rows of :meth:`vacuum_input`.
        atype : Array
            Atom types with shape (nf, nloc).

        Returns
        -------
        Array
            The reference output of every atom with shape (nf, nloc, dim_out).
        """
        if vacuum_property.ndim == 3:
            return vacuum_property
        xp = array_api_compat.array_namespace(vacuum_property, atype)
        nf, nloc = atype.shape
        return xp.reshape(
            xp.take(vacuum_property, xp.reshape(atype, (-1,)), axis=0),
            (nf, nloc, vacuum_property.shape[-1]),
        )

    def _case_args(self) -> tuple[Array, ...]:
        """Case codes passed separately to the network instead of as input columns."""
        return ()

    def vacuum_property(self, vacuum_descriptor: Array | None) -> Array:
        """Network output on the vacuum descriptor of every type.

        Defined under uniform conditioning, where the output of a reference
        depends on its type alone.

        Parameters
        ----------
        vacuum_descriptor : Array
            Descriptor of an isolated atom of every type with shape
            (ntypes, dim_descrpt).

        Returns
        -------
        Array
            The reference output of every type with shape (ntypes, dim_out),
            in the precision of ``vacuum_descriptor``.
        """
        if vacuum_descriptor is None:
            vacuum_descriptor = self.vacuum_table
        if vacuum_descriptor is None:
            raise ValueError(
                "vacuum_ref requires the vacuum descriptor of every atom type"
            )
        xp = array_api_compat.array_namespace(vacuum_descriptor)
        atype = xp.arange(
            self.ntypes,
            dtype=xp.int64,
            device=array_api_compat.device(vacuum_descriptor),
        )
        case_args = self._case_args()
        xx_vac = self.vacuum_input(
            xp.astype(vacuum_descriptor, get_xp_precision(xp, self.precision)),
            atype,
            None,
            include_case_embedding=not case_args,
        )
        if self.moe is not None:
            (route,) = self._expert_route(atype, None)
            out = self._run_expert_net(xx_vac, route)[1]
        elif self.mixed_types:
            out = self.nets[()](xx_vac, *case_args)
        else:
            out = xp.concat(
                [
                    self.nets[(type_i,)](xx_vac[type_i : type_i + 1, :], *case_args)
                    for type_i in range(self.ntypes)
                ],
                axis=0,
            )
        return xp.astype(out, vacuum_descriptor.dtype)

    def fold_vacuum_reference(self, vacuum_descriptor: Array) -> None:
        """Fold the vacuum reference into the fitting so the call needs no reference atoms.

        Under uniform conditioning the reference output of an atom is a
        constant of its type, so subtracting it from ``bias_atom_e`` yields
        the same outputs as the referenced call and the option is switched
        off. With frame or atomic parameters the reference output varies
        between atoms, so the vacuum descriptor is stored instead and the call
        evaluates the references from the stored table. Both are deployment
        constants: an exported model bakes them, checkpoints leave them out,
        and a fitting loaded from a checkpoint takes the reference from the
        descriptor again.

        Parameters
        ----------
        vacuum_descriptor : Array
            Descriptor of an isolated atom of every type with shape
            (ntypes, dim_descrpt).
        """
        if not self.vacuum_ref:
            return
        if not self.uniform_conditioning():
            set_buffer(
                self,
                "vacuum_table",
                to_numpy_array(vacuum_descriptor),
                persistent=False,
            )
            return
        reference = to_numpy_array(self.vacuum_property(vacuum_descriptor)).astype(
            GLOBAL_NP_FLOAT_PRECISION
        )
        self["bias_atom_e"] = to_numpy_array(self.bias_atom_e) - reference
        self.vacuum_ref = False

    def fold_case_embedding(self) -> None:
        """Fold the case embedding into the first layer so the call needs no case columns.

        The case embedding is the same trailing block of input columns for
        every atom, so its product with the rows of the first-layer weight
        that read it is a constant of the pre-activation. Adding that product
        to the bias and removing the rows yields a fitting without the case
        embedding that gives the same outputs. Export folds the fixed case of
        a deployed model, so that the frozen branch of a multi-task model with
        a shared fitting network is a plain fitting network. The fold rebuilds
        the first layers in place, so it applies to a fitting that no other
        branch shares. A first layer whose residual adds its input to the
        output also carries the case embedding past the activation; such a
        fitting keeps it.
        """
        if self.dim_case_embd == 0:
            return
        networks = [
            self.nets[ii] for ii in range(self.ntypes if not self.mixed_types else 1)
        ]
        for net in networks:
            width_in, width_out = net[0].w.shape
            if net[0].resnet and width_out in (width_in, 2 * width_in):
                return
        case_embd = to_numpy_array(self.case_embd)
        for net in networks:
            net.in_dim = fold_case_columns(net[0], case_embd)
            # The narrower input may activate an originally inactive residual.
            net[0].resnet = False
        self.dim_case_embd = 0
        set_buffer(self, "case_embd", None)

    @staticmethod
    def _evaluate_net(
        net: Any, xx: Array, case_args: tuple[Array, ...], return_middle: bool
    ) -> tuple[Array | None, Array]:
        """Read the input of the final projection only when requested."""
        if not return_middle:
            return None, net(xx, *case_args)
        hidden = net.call_until_last(xx, *case_args)
        return hidden, net.call_last(hidden)

    def _element_rows(self, atype: torch.Tensor, width: int) -> ElementRows:
        """Avoid sorting short GPU batches when the expanded product is small."""
        # A dense projection trades routing launches for extra columns. Bound
        # both the expanded input and the work of the widest square layer.
        # Traced programs must accept different row counts without shape guards.
        expand = False
        if (
            atype.is_cuda
            and not torch.compiler.is_compiling()
            and get_proxy_mode() is None
        ):
            width = max(width, *self.neuron, self._net_out_dim())
            entries = atype.numel() * self.ntypes * width
            expand = entries <= 2**20 and entries * width <= 2**26
        return ElementRows(atype, self.ntypes, expand=expand)

    def _element_features(
        self, rows: ElementRows, x: Array
    ) -> tuple[Array, list[NativeLayer]]:
        """Return the hidden activations and final projections in element order."""
        nets = [self.nets[i] for i in range(self.ntypes)]
        for index in range(len(self.neuron)):
            x = rows.project(x, [net[index] for net in nets])
        return x, [net[-1] for net in nets]

    def _call_by_type(
        self,
        xx: Array,
        xx_zeros: Array | None,
        xx_vac: Array | None,
        atype: Array,
        return_middle: bool,
    ) -> tuple[Array | None, Array]:
        """Read atoms and references with the weights of their element alone."""
        xp = array_api_compat.array_namespace(xx)
        rows = self._element_rows(atype, xx.shape[-1])
        inputs = rows.gather(xx)
        reference = None
        subtract = None
        if xx_vac is not None:
            reference = rows.gather(xx_vac)
        elif xx_zeros is not None:
            reference = rows.gather(xx_zeros)
            if not all(self.zero_reference_mask):
                # A network without a prescribed reference must never read
                # the synthetic zero descriptor. Repeat its own input instead.
                subtract = xp.zeros_like(rows.group, dtype=xp.bool)
                for index, enabled in enumerate(self.zero_reference_mask):
                    if enabled:
                        subtract = subtract | (rows.group == index)
                subtract = subtract[:, None, None]
                reference = xp.where(subtract, reference, inputs)
        if reference is not None:
            inputs = xp.concat([inputs, reference], axis=1)
        hidden, projections = self._element_features(rows, inputs)
        out = rows.project(hidden, projections)
        size = rows.chunk
        result = out[:, :size, :]
        if reference is not None:
            offset = out[:, size:, :]
            if subtract is not None:
                offset = xp.where(subtract, offset, xp.zeros_like(offset))
            result = result - offset
        middle = rows.restore(hidden[:, :size, :]) if return_middle else None
        return middle, rows.restore(result)

    @property
    def feature_width(self) -> int:
        """Width of the activation entering the output projection."""
        return self.neuron[-1] if self.neuron else self.nets[0].in_dim

    def _network_input(
        self,
        descriptor: Array,
        fparam: Array | None,
        aparam: Array | None,
    ) -> tuple[Array, Array | None, tuple[Array, ...]]:
        """Assemble physical rows and retain the columns shared with references."""
        case = self._case_args()
        columns = self.conditioning_columns(
            descriptor, fparam, aparam, include_case_embedding=not case
        )
        if columns is None:
            return descriptor, None, case
        xp = array_api_compat.array_namespace(descriptor)
        return xp.concat([descriptor, columns], axis=-1), columns, case

    @cast_precision
    def graph_features(
        self,
        descriptor: Array,
        atype: Array,
        *,
        fparam: Array | None,
        aparam: Array | None,
        condition: ExpertCondition | None = None,
    ) -> Array:
        """Read the last projection's input without projecting or fitting references.

        The invariant descriptor and conditions share a flat node axis. The
        output has shape (N, feature_width) in the same precision as a joint readout.
        """
        xp = array_api_compat.array_namespace(descriptor)
        x = xp.astype(descriptor, get_xp_precision(xp, self.precision), copy=False)
        x, _, case = self._network_input(x[:, None, :], fparam, aparam)
        if not self.mixed_types and self.ntypes > 1:
            rows = self._element_rows(atype[:, None], x.shape[-1])
            hidden, _ = self._element_features(rows, rows.gather(x))
            return rows.restore(hidden)[:, 0, :]
        if self.moe is not None:
            (route,) = self._expert_route(atype, condition)
            hidden = self.nets[()].call_until_last(route.enter(x[:, 0, :]), route=route)
            return route.leave(hidden)
        return self.nets[0].call_until_last(x, *case)[:, 0, :]

    def _call_common(
        self,
        descriptor: Array,
        atype: Array,
        fparam: Array | None = None,
        aparam: Array | None = None,
        vacuum_descriptor: Array | None = None,
        feature_outputs: dict[str, Array] | None = None,
        condition: ExpertCondition | None = None,
    ) -> dict[str, Array]:
        """Evaluate the shared scalar network before any tensor projection.

        Parameters
        ----------
        descriptor
            input descriptor. shape: nf x nloc x nd
        atype
            the atom type. shape: nf x nloc
        fparam
            The frame parameter. shape: nf x nfp. nfp being `numb_fparam`
        aparam
            The atomic parameter. shape: nf x nloc x nap. nap being `numb_aparam`
        vacuum_descriptor
            The descriptor of an isolated atom of every type, required by
            ``vacuum_ref``. shape: ntypes x nd, or nf x nloc x nd for
            references that follow the atoms
        feature_outputs
            Receive the final projection's input as ``atomic_feature`` in
            a namespace independent of the fitted quantity.
        condition
            Conditions of the frames of the atoms, by which an MoE fitting
            finds the frames of the merge-aware training (MAT).

        """
        xp = array_api_compat.array_namespace(descriptor, atype)
        nf, nloc, nd = descriptor.shape
        net_dim_out = self._net_out_dim()
        if nd != self.dim_descrpt:
            raise ValueError(f"Expected descriptor width {self.dim_descrpt}, got {nd}.")
        return_middle = feature_outputs is not None

        # === Step 1. Assemble the fitting input ===
        # The conditioning columns are shared by the atoms and by their vacuum
        # references, so that the reference of an atom differs from the atom
        # in its descriptor only.
        xx, cond, case_args = self._network_input(descriptor, fparam, aparam)
        xx_zeros = None
        if self.zero_reference_mask:
            xx_zeros = xp.zeros_like(descriptor)
            if cond is not None:
                xx_zeros = xp.concat([xx_zeros, cond], axis=-1)
        xx_vac = self.vacuum_input(
            vacuum_descriptor, atype, cond, include_case_embedding=not case_args
        )

        # === Step 2. Evaluate the fitting networks ===
        # Each network evaluates its hidden layers once, and the output layer
        # reads their activation, which is the middle output.
        results: dict[str, Array] = {}
        if not self.mixed_types and self.ntypes > 1:
            middle_outs, outs = self._call_by_type(
                xx, xx_zeros, xx_vac, atype, return_middle
            )
        elif self.moe is not None:
            middle_outs, outs = self._call_experts(
                xx, xx_zeros, xx_vac, atype, condition, return_middle
            )
        else:
            net = self.nets[0]
            middle_outs, outs = self._evaluate_net(net, xx, case_args, return_middle)
            if xx_zeros is not None:
                outs -= net(xx_zeros, *case_args)
            if xx_vac is not None:
                outs = outs - self.vacuum_output(net(xx_vac, *case_args), atype)
        bias_atom_e = xp_asarray_nodetach(
            xp,
            self.bias_atom_e,
            dtype=outs.dtype,
            device=array_api_compat.device(outs),
        )
        outs += xp.reshape(
            xp.take(bias_atom_e, xp.reshape(atype, (-1,)), axis=0),
            (nf, nloc, net_dim_out),
        )
        keep_mask = xp.astype(self.emask(atype), xp.bool)
        outs = xp.where(keep_mask[:, :, None], outs, xp.zeros_like(outs))
        results[self.var_name] = outs
        if feature_outputs is not None:
            feature_outputs["atomic_feature"] = safe_cast_array(
                middle_outs, self.precision, "global"
            )
        return results

    def call_graph(
        self,
        descriptor: Array,
        atype: Array,
        gr: Array | None = None,
        g2: Array | None = None,
        h2: Array | None = None,
        fparam: Array | None = None,
        aparam: Array | None = None,
        vacuum_descriptor: Array | None = None,
        feature_outputs: dict[str, Array] | None = None,
        condition: ExpertCondition | None = None,
        node_mask: Array | None = None,
    ) -> dict[str, Array]:
        """Evaluate the fitting on flat nodes with node-aligned conditions.

        Each node is evaluated independently. A singleton atom axis lets
        both layouts share conditioning, reference subtraction and output
        projections.

        Parameters
        ----------
        descriptor
            Node features with shape (N, nd).
        atype
            Atom types with shape (N,).
        gr
            Descriptor rotation matrices with shape (N, ng, 3).
        g2
            Invariant pair features passed through to the fitting.
        h2
            Equivariant pair features passed through to the fitting.
        fparam
            Frame parameters gathered by node with shape (N, nfp).
        aparam
            Atomic parameters with shape (N, nap).
        vacuum_descriptor
            Isolated-atom descriptors with shape (ntypes, nd) for a shared
            table or (N, 1, nd) for node-specific references.
        feature_outputs
            Receive ``atomic_feature`` on the flat node axis. With no hidden
            layers this is the fitting input.
        condition
            Frame conditions used by a mixture of experts during merge-aware
            training.
        node_mask
            Nodes with a requested prediction, with shape (N,). Inactive
            atomic parameters have zero normalized value.

        Returns
        -------
        dict[str, Array]
            Each output has shape (N, *shape) on the flat node axis.
        """
        xp = array_api_compat.array_namespace(descriptor, atype)
        if aparam is not None and self.numb_aparam:
            expected = (descriptor.shape[0], self.numb_aparam)
            if aparam.shape != expected:
                raise ValueError(
                    f"Expected graph aparam with shape {expected}, got {aparam.shape}."
                )
        # Graph features can retain the descriptor precision independently
        # of the interface precision. Project both predictions and embeddings
        # with the same network inputs, including the isolated-atom reference.
        dtype = get_xp_precision(xp, self.precision)
        descriptor = xp.astype(descriptor, dtype, copy=False)
        if aparam is not None and node_mask is not None and self.aparam_avg is not None:
            # Mask before normalization. A zero placeholder can overflow
            # in FP16 and contaminate weight gradients even at zero loss.
            device = array_api_compat.device(descriptor)
            mean = xp_asarray_nodetach(xp, self.aparam_avg, dtype=dtype, device=device)
            aparam = xp.where(
                node_mask[:, None],
                xp_asarray_nodetach(xp, aparam, dtype=dtype, device=device),
                mean,
            )
        kwargs: dict[str, Any] = {}
        if vacuum_descriptor is not None:
            kwargs["vacuum_descriptor"] = xp.astype(
                vacuum_descriptor, dtype, copy=False
            )
        if feature_outputs is not None:
            kwargs["feature_outputs"] = feature_outputs
        if condition is not None:
            kwargs["condition"] = condition
        ret = self(
            xp.expand_dims(descriptor, axis=1),
            xp.expand_dims(atype, axis=1),
            gr=None if gr is None else xp.expand_dims(gr, axis=1),
            g2=g2,
            h2=h2,
            fparam=fparam,
            aparam=None if aparam is None else xp.expand_dims(aparam, axis=1),
            **kwargs,
        )
        if feature_outputs is not None:
            feature_outputs["atomic_feature"] = xp.squeeze(
                feature_outputs["atomic_feature"], axis=1
            )
        return {name: xp.squeeze(value, axis=1) for name, value in ret.items()}
