# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training collectives and model distribution."""

from collections.abc import (
    Callable,
    Iterable,
    Sequence,
)
from dataclasses import (
    dataclass,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from deepmd.train.objective import (
        ModelWrapper,
    )


_MAX_STAGE = 3


@dataclass(frozen=True)
class ShardingPolicy:
    """What a ZeRO stage implies for the mechanics of a training run.

    Attributes
    ----------
    stage : int
        The ZeRO stage in effect, between zero and three. A run that is not
        distributed is always stage zero: there is nothing to shard across.
    """

    stage: int = 0

    def __post_init__(self) -> None:
        if not 0 <= self.stage <= _MAX_STAGE:
            raise ValueError(
                f"training.zero_stage must be 0, 1, 2, or 3, got {self.stage}"
            )

    @classmethod
    def from_training_params(
        cls,
        training_params: dict,
        *,
        is_distributed: bool,
        named: bool = False,
    ) -> "ShardingPolicy":
        """Read the policy from a normalized ``training`` section.

        Parameters
        ----------
        training_params : dict
            The normalized ``training`` section.
        is_distributed : bool
            Whether the run spans several ranks. A single-process run cannot
            shard anything, so any requested stage is dropped rather than
            rejected, which keeps one configuration usable in both settings.
        named : bool, optional
            Whether the model is a collection of named tasks.

        Returns
        -------
        ShardingPolicy
            The policy in effect for the run.
        """
        # Construct first, so that an out-of-range stage is rejected whether or
        # not this run is in a position to honour it.
        policy = cls(stage=int(training_params.get("zero_stage", 0)))
        if not is_distributed:
            return cls()
        policy._validate(training_params, named=named)
        return policy

    @property
    def enabled(self) -> bool:
        """Whether any training state is sharded."""
        return self.stage > 0

    @property
    def shards_optimizer_state(self) -> bool:
        """Whether the optimizer state is split across ranks."""
        return self.stage >= 1

    @property
    def shards_parameters(self) -> bool:
        """Whether parameters and gradients live as shards of a whole.

        A sharded parameter is a ``DTensor``, which rules out any reduction
        that assumes a rank holds the complete tensor.
        """
        return self.stage >= 2

    @property
    def reshards_after_forward(self) -> bool:
        """Whether parameters are released again once the forward is done."""
        return self.stage >= 3

    def _validate(self, training: dict[str, Any], *, named: bool) -> None:
        """Reject combinations incompatible with the selected ZeRO stage."""
        if not self.enabled:
            return
        if named and self.shards_parameters:
            raise ValueError(
                "training.zero_stage >= 2 is currently only supported in "
                "single-task training."
            )
        if training.get("change_bias_after_training"):
            raise ValueError(
                "training.zero_stage does not support change_bias_after_training."
            )
        if not self.shards_parameters:
            return
        if training.get("enable_ema"):
            raise ValueError(
                "training.enable_ema currently only supports training.zero_stage < 2."
            )
        if training.get("enable_compile"):
            raise ValueError(
                "training.enable_compile only supports training.zero_stage < 2: "
                "the compiled graph is traced from the parameters, which FSDP2 "
                "shards as DTensors."
            )

    def describe(self) -> str:
        """Return a one-line description of the strategy in effect."""
        if not self.enabled:
            return "Distributed data parallel without state sharding."
        if self.stage == 1:
            return "Enabled DDP + ZeRO Stage-1 Optimizer State Sharding."
        stage = "FULL_SHARD (Stage 3)" if self.stage >= 3 else "SHARD_GRAD_OP (Stage 2)"
        return f"Enabled FSDP2 {stage}."


class ElementRowReduction:
    """Reduce the gradients of a data-parallel step over the trained element rows.

    A row contributes only when its element occurs in the global batch. The
    union of encountered types fixes the message size for all ranks before
    the forward. Only those rows and the non-expert parameters travel in the
    gradient reduction. Unsent rows are identically zero on every rank.

    Parameters
    ----------
    components : Iterable[tuple[Sequence[torch.Tensor], Sequence[int]]]
        The element banks of every descriptor and fitting of the trained
        models, with the element slot of every atom type
        (:func:`~deepmd.dpmodel.model.expert_merge.element_banks`). Branches
        that share a component list it repeatedly. Every other parameter is
        reduced whole.
    device : torch.device
        Device of the gradients.
    """

    def __init__(
        self,
        components: Iterable[tuple[Sequence[torch.Tensor], Sequence[int]]],
        device: torch.device,
    ) -> None:
        # Component of every bank, and the bank row of every type per component.
        self._bank_component: dict[int, int] = {}
        rows_of_type = []
        for banks, slots in components:
            if id(banks[0]) in self._bank_component:
                continue
            for bank in banks:
                self._bank_component[id(bank)] = len(rows_of_type)
            # Row ``z - 1`` of a bank belongs to slot ``z``; slot 0 has none.
            rows_of_type.append([slot - 1 for slot in slots])
        self._rows_of_type = torch.tensor(rows_of_type, dtype=torch.int64, device="cpu")
        self._device = device
        self._rows: list[torch.Tensor] = []
        self._select(
            torch.ones(self._rows_of_type.shape[1], dtype=torch.bool, device="cpu")
        )

    def observe(self, atype: torch.Tensor) -> None:
        """
        Select the element rows of the next step from the atom types of its batch.

        Every rank calls this before the forward of a training step; it takes
        part in one collective and reads its result on the host.

        Parameters
        ----------
        atype : torch.Tensor
            Atom types of the batch of this rank; negative types are padding.
        """
        # Padding, of type -1, marks the entry behind those of the types.
        present = torch.zeros(
            self._rows_of_type.shape[1] + 1, dtype=torch.uint8, device=atype.device
        )
        present[atype.reshape(-1).clamp(min=-1)] = 1
        dist.all_reduce(present, op=dist.ReduceOp.MAX)
        self._select(present[:-1].cpu().bool())

    def _select(self, present: torch.Tensor) -> None:
        """Keep the bank rows of the present atom types; a type of slot 0 has none."""
        rows = self._rows_of_type[:, present]
        self._rows = [
            torch.unique(row[row >= 0]).to(self._device, non_blocking=True)
            for row in rows
        ]

    def hook(
        self, state: Any, bucket: dist.GradBucket
    ) -> torch.futures.Future[torch.Tensor]:
        """
        Average a gradient bucket across ranks over its trained element rows.

        The parameters without element rows and the selected rows of the banks
        are packed into one tensor, averaged and written back; the other rows
        are zero on every rank, which is their average. A bucket whose rows
        are all selected is averaged in place.

        Parameters
        ----------
        state : Any
            The state registered with the hook; unused.
        bucket : torch.distributed.GradBucket
            A bucket of the data-parallel wrapper, whose gradients are views
            of its buffer.

        Returns
        -------
        torch.futures.Future[torch.Tensor]
            The averaged buffer of the bucket.
        """
        buffer = bucket.buffer()
        parts = [
            (gradient, self._selected_rows(parameter))
            for parameter, gradient in zip(
                bucket.parameters(), bucket.gradients(), strict=True
            )
        ]
        sizes = [
            gradient.numel() if rows is None else rows.numel() * gradient[0].numel()
            for gradient, rows in parts
        ]
        if sum(sizes) == buffer.numel():
            packed = buffer
        else:
            packed = torch.cat(
                [
                    gradient.reshape(-1)
                    if rows is None
                    else gradient.index_select(0, rows).reshape(-1)
                    for gradient, rows in parts
                ]
            )
        packed.div_(dist.get_world_size())

        def unpack(future: torch.futures.Future) -> torch.Tensor:
            if packed is buffer:
                return buffer
            for (gradient, rows), values in zip(
                parts, packed.split(sizes), strict=True
            ):
                if rows is None:
                    gradient.copy_(values.view_as(gradient))
                else:
                    gradient.index_copy_(
                        0, rows, values.view(rows.numel(), *gradient.shape[1:])
                    )
            return buffer

        return dist.all_reduce(packed, async_op=True).get_future().then(unpack)

    def _selected_rows(self, parameter: torch.Tensor) -> torch.Tensor | None:
        """The rows of a bank that the step trains; None for another parameter."""
        component = self._bank_component.get(id(parameter))
        return None if component is None else self._rows[component]


def run_on_chief(
    action: Callable[[], None],
    *,
    is_chief: bool,
    synchronize_failure: Callable[[bool], bool] | None,
    operation: str,
) -> None:
    """Run a chief-only action and publish its outcome before the next collective.

    The chief preserves the original exception and traceback. Other ranks
    receive the failure flag even if the action exits before returning.
    """
    completed = False
    try:
        if is_chief:
            action()
        completed = True
    finally:
        if synchronize_failure is not None:
            failed = synchronize_failure(not completed)
            if failed and completed:
                raise RuntimeError(
                    f"Rank 0 failed during {operation}; see rank-0 logs."
                )


def broadcast_model_stat(model: torch.nn.Module) -> None:
    """Broadcast the calibrated parameters and buffers from the chief."""
    for parameter in model.parameters():
        dist.broadcast(parameter.data, src=0)
    for buffer in model.buffers():
        dist.broadcast(buffer, src=0)


def _may_have_unused_parameters(wrapper: "ModelWrapper") -> bool:
    """Determine whether a backward pass can omit trainable parameters."""
    from deepmd.dpmodel.model.expert_merge import (
        learned_atomic_models,
    )
    from deepmd.train.loss import (
        EnergyLoss,
        UniMolLoss,
    )

    if len(wrapper.tasks) > 1:
        return True
    task = next(iter(wrapper.tasks.values()))
    if isinstance(task.loss, UniMolLoss):
        return not task.loss.uses_all_heads
    # Energy derivatives can omit coordinate-independent offsets.
    if isinstance(task.loss, EnergyLoss) and not (task.loss.has_e or task.loss.has_ae):
        return True
    # Only a physical energy head consumes the descriptor's site energy.
    return any(
        part.descriptor.has_additive_energy()
        and not part.fitting_output_def().is_energy()
        for part in learned_atomic_models(task.model.atomic_model)
    )


def distribute(
    wrapper: "ModelWrapper",
    sharding: ShardingPolicy,
    device: torch.device,
) -> tuple[torch.nn.Module, ElementRowReduction | None]:
    """Wrap replicas in DDP or shard the registered model parameters in place."""
    from deepmd.dpmodel.model.expert_merge import (
        element_banks,
    )

    if not sharding.shards_parameters:
        kwargs: dict[str, Any] = {
            "find_unused_parameters": _may_have_unused_parameters(wrapper),
            "gradient_as_bucket_view": True,
        }
        if device.type == "cuda":
            kwargs |= {"device_ids": [device.index], "output_device": device.index}
        replica = torch.nn.parallel.DistributedDataParallel(wrapper, **kwargs)
        # The element banks of an MoE hold most of the parameters, and a
        # step trains the rows of the elements in its batches alone.
        components = [
            component
            for model in wrapper.model.values()
            for component in element_banks(model)
        ]
        rows = None
        if components:
            rows = ElementRowReduction(components, device)
            replica.register_comm_hook(None, rows.hook)
        return replica, rows

    try:
        from torch.distributed.device_mesh import (
            init_device_mesh,
        )
        from torch.distributed.fsdp import (
            fully_shard,
        )
    except ImportError as error:
        raise RuntimeError(
            "training.zero_stage>=2 requires FSDP2 "
            "(``torch.distributed.fsdp.fully_shard``), which is missing "
            f"from PyTorch {torch.__version__}. Set training.zero_stage "
            "to 0 or 1 to stay on the DDP / ZeRO-1 path."
        ) from error
    # Unlike the DDP constructor, FSDP2 does not broadcast: the ranks have
    # to already agree on the weights before they are cut into shards.
    broadcast_model_stat(wrapper)
    # The implicit mesh prefers an available accelerator, even for a CPU run.
    mesh = init_device_mesh(device.type, (dist.get_world_size(),))
    return fully_shard(
        wrapper,
        mesh=mesh,
        reshard_after_forward=sharding.reshards_after_forward,
    ), None
