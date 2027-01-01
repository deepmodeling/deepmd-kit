# SPDX-License-Identifier: LGPL-3.0-or-later
from abc import (
    ABC,
    abstractmethod,
)
from typing import (
    Any,
)

import array_api_compat
import numpy as np

from deepmd.dpmodel.definition.names import (
    j_get_type,
)
from deepmd.dpmodel.definition.precision import (
    get_xp_precision,
)
from deepmd.dpmodel.definition.registry import (
    PluginRegistry,
    PluginVariant,
)
from deepmd.tensors.array_api import (
    Array,
)
from deepmd.train.options.learning_rate import (
    validate_exp_decay,
    validate_lr_options,
    validate_wsd_decay,
)
from deepmd.train.options.training import (
    fraction_steps,
)


class BaseLR(ABC, PluginVariant, PluginRegistry, registry="lr"):
    """Learning-rate schedule with linear warmup followed by decay.

    Parameters
    ----------
    start_lr : float
        Positive rate at the end of warmup.
    num_steps : int
        Total number of updates, including warmup.
    stop_lr : float, optional
        Target rate at the end of training. Supply this or ``stop_lr_ratio``.
    stop_lr_ratio : float, optional
        Target rate as a fraction of ``start_lr``.
    warmup_steps : int, optional
        Number of warmup updates. A nonzero value excludes ``warmup_ratio``.
    warmup_ratio : float, optional
        Fraction of ``num_steps`` used for warmup, rounded down.
    warmup_start_factor : float, optional
        Initial warmup rate as a fraction of ``start_lr``.

    Raises
    ------
    ValueError
        If the starting rate is nonpositive or nonfinite, the target or
        warmup settings conflict, or warmup leaves no update in a nonempty run.
    """

    def __new__(cls: type, *args: Any, **kwargs: Any) -> Any:
        if cls is BaseLR:
            cls = cls.get_class_by_type(j_get_type(kwargs, "learning_rate"))
        return super().__new__(cls)

    def __init__(
        self,
        start_lr: float,
        num_steps: int,
        stop_lr: float | None = None,
        stop_lr_ratio: float | None = None,
        warmup_steps: int = 0,
        warmup_ratio: float | None = None,
        warmup_start_factor: float = 0.0,
    ) -> None:
        self.stop_lr = validate_lr_options(
            start_lr=start_lr,
            stop_lr=stop_lr,
            stop_lr_ratio=stop_lr_ratio,
            warmup_steps=warmup_steps,
            warmup_ratio=warmup_ratio,
            warmup_start_factor=warmup_start_factor,
        )
        if num_steps < 0:
            raise ValueError("num_steps must be non-negative")
        self.num_steps = int(num_steps)
        self.warmup_steps = (
            fraction_steps(self.num_steps, warmup_ratio)
            if warmup_ratio is not None
            else int(warmup_steps)
        )
        if self.num_steps > 0 and self.warmup_steps >= self.num_steps:
            raise ValueError("warmup_steps must be smaller than num_steps")
        if self.num_steps == 0 and self.warmup_steps != 0:
            raise ValueError("warmup_steps must be 0 when num_steps is 0")

        # Python scalars follow the step array's precision and device. NumPy
        # scalar parameters would promote float32 or mix array namespaces.
        self._start_lr = float(start_lr)
        self.warmup_start_lr = float(warmup_start_factor) * self._start_lr
        self.decay_num_steps = self.num_steps - self.warmup_steps

    @property
    def start_lr(self) -> float:
        """Rate at the end of warmup."""
        return self._start_lr

    @abstractmethod
    def _decay_value(self, step: Array) -> Array:
        """Return absolute rates for floating-point steps relative to warmup end."""

    def value(self, step: float | Array) -> Array | float:
        """Evaluate the schedule at absolute update indices.

        Scalar steps use double precision independently of the model interface.
        Floating-point arrays retain their precision. Integer arrays use the
        configured floating-point precision.
        """
        is_scalar = isinstance(step, (int, float))
        if is_scalar or not array_api_compat.is_array_api_obj(step):
            step = np.asarray(step, dtype=np.float64 if is_scalar else None)
        xp = array_api_compat.array_namespace(step)
        values = (
            step
            if xp.isdtype(step.dtype, "real floating")
            else xp.astype(step, get_xp_precision(xp, "global"))
        )
        if self.warmup_steps == 0:
            lr = self._decay_value(values)
        else:
            progress = values / self.warmup_steps
            warmup_lr = (
                self.warmup_start_lr
                + (self._start_lr - self.warmup_start_lr) * progress
            )
            relative = xp.clip(values - self.warmup_steps, 0.0, None)
            lr = xp.where(
                step < self.warmup_steps, warmup_lr, self._decay_value(relative)
            )
        return float(lr) if is_scalar else lr


@BaseLR.register("exp")
class LearningRateExp(BaseLR):
    r"""Exponential decay with the warmup and target settings of :class:`BaseLR`.

    At step :math:`t` after warmup, the rate is
    :math:`lr_0 r^{\lfloor t / s \rfloor}` for interval :math:`s` and factor
    :math:`r`. Smooth decay uses :math:`t/s` without rounding. The result is
    bounded below by ``stop_lr``.

    Parameters
    ----------
    decay_steps : int, optional
        Positive number of updates between rate changes. If ``decay_rate``
        is omitted and the interval equals or exceeds the number of updates
        after warmup, the schedule recalculates the interval from that length.
        With ``smooth=True``, this interval is the time scale of continuous decay.
    decay_rate : float, optional
        Multiplier per interval. By default it is derived from the target
        rate and the number of intervals after warmup.
    smooth : bool, optional
        Apply continuous exponential decay at each update.
    """

    def __init__(
        self,
        start_lr: float,
        num_steps: int,
        stop_lr: float | None = None,
        stop_lr_ratio: float | None = None,
        decay_steps: int = 5000,
        decay_rate: float | None = None,
        warmup_steps: int = 0,
        warmup_ratio: float | None = None,
        warmup_start_factor: float = 0.0,
        smooth: bool = False,
    ) -> None:
        super().__init__(
            start_lr=start_lr,
            stop_lr=stop_lr,
            stop_lr_ratio=stop_lr_ratio,
            num_steps=num_steps,
            warmup_steps=warmup_steps,
            warmup_ratio=warmup_ratio,
            warmup_start_factor=warmup_start_factor,
        )
        validate_exp_decay(decay_steps, decay_rate)
        decay_total = self.decay_num_steps
        if decay_rate is None and decay_steps >= decay_total:
            decay_steps = 100 if decay_total // 10 > 100 else decay_total // 100 + 1
        self.decay_steps = float(decay_steps)
        self.min_lr = self.stop_lr
        self.smooth = smooth

        if decay_rate is not None:
            self.decay_rate = float(decay_rate)
        elif decay_total == 0:
            self.decay_rate = 1.0
        else:
            # A positive logarithm argument permits a zero target rate.
            clamped_stop_lr = max(self.stop_lr, min(1e-10, self._start_lr))
            self.decay_rate = np.exp(
                np.log(clamped_stop_lr / self._start_lr)
                / (decay_total / self.decay_steps)
            ).item()

    def _decay_value(self, step: Array) -> Array:
        xp = array_api_compat.array_namespace(step)
        exponent = step / self.decay_steps if self.smooth else step // self.decay_steps
        rate = self._start_lr * xp.pow(self.decay_rate, exponent)
        return xp.clip(rate, self.min_lr, None)


@BaseLR.register("wsd")
class LearningRateWSD(BaseLR):
    r"""
    Warmup-stable-decay learning rate schedule with configurable decay rules.

    The schedule uses the shared warmup implementation from :class:`BaseLR`,
    then keeps the learning rate at ``start_lr`` during the stable phase, and
    finally applies one of the supported decay rules.

    Let :math:`\tau \in [0, 1]` denote the normalized progress within the
    decay phase.

    **Inverse-linear mode (``decay_type="inverse_linear"``):**

    .. math::

        lr(t) = \frac{1}{
            \tau / lr_{\text{stop}} + (1 - \tau) / lr_0
        }

    **Cosine mode (``decay_type="cosine"``):**

    .. math::

        lr(t) = lr_{\text{stop}} +
        \frac{lr_0 - lr_{\text{stop}}}{2}
        \left(1 + \cos(\pi \tau)\right)

    **Linear mode (``decay_type="linear"``):**

    .. math::

        lr(t) = lr_0 + \left(lr_{\text{stop}} - lr_0\right)\tau

    Parameters
    ----------
    decay_phase_ratio : float, optional
        Fraction of the total updates used for decay, in (0, 1]. For a
        nonempty run, decay lasts at least one update and cannot exceed
        the number of updates left after warmup.
    decay_type : str, optional
        Interpolation rule, one of ``inverse_linear``, ``cosine`` or ``linear``.
        All three require a positive target learning rate.
    """

    def __init__(
        self,
        start_lr: float,
        num_steps: int,
        stop_lr: float | None = None,
        stop_lr_ratio: float | None = None,
        warmup_steps: int = 0,
        warmup_ratio: float | None = None,
        warmup_start_factor: float = 0.0,
        decay_phase_ratio: float = 0.1,
        decay_type: str = "inverse_linear",
    ) -> None:
        super().__init__(
            start_lr=start_lr,
            stop_lr=stop_lr,
            stop_lr_ratio=stop_lr_ratio,
            num_steps=num_steps,
            warmup_steps=warmup_steps,
            warmup_ratio=warmup_ratio,
            warmup_start_factor=warmup_start_factor,
        )

        validate_wsd_decay(self.stop_lr, decay_phase_ratio, decay_type)
        self.decay_phase_ratio = float(decay_phase_ratio)
        self.decay_type = decay_type
        self.decay_phase_steps = max(
            1,
            min(
                fraction_steps(self.num_steps, self.decay_phase_ratio),
                self.decay_num_steps,
            ),
        )
        self.stable_steps = self.decay_num_steps - self.decay_phase_steps

    def _decay_value(self, step: Array) -> Array:
        xp = array_api_compat.array_namespace(step)
        start_lr, stop_lr = self._start_lr, self.stop_lr
        progress = (step - self.stable_steps) / self.decay_phase_steps
        tau = xp.clip(progress, 0.0, 1.0)
        if self.decay_type == "inverse_linear":
            decay_lr = 1.0 / (tau / stop_lr + (1.0 - tau) / start_lr)
        elif self.decay_type == "cosine":
            decay_lr = stop_lr + (start_lr - stop_lr) * 0.5 * (
                1.0 + xp.cos(xp.pi * tau)
            )
        else:
            decay_lr = start_lr + (stop_lr - start_lr) * tau
        rate = xp.where(step < self.stable_steps, start_lr, decay_lr)
        return xp.where(step >= self.decay_num_steps, stop_lr, rate)


@BaseLR.register("cosine")
class LearningRateCosine(BaseLR):
    r"""Cosine annealing with the warmup and target settings of :class:`BaseLR`.

    At step :math:`t` of :math:`T` post-warmup updates the rate is

    .. math::

        lr(t) = lr_{\text{stop}} + \frac{lr_0 - lr_{\text{stop}}}{2}
                \left(1 + \cos\left(\pi \frac{t}{T}\right)\right).
    """

    def __init__(
        self,
        start_lr: float,
        num_steps: int,
        stop_lr: float | None = None,
        stop_lr_ratio: float | None = None,
        warmup_steps: int = 0,
        warmup_ratio: float | None = None,
        warmup_start_factor: float = 0.0,
    ) -> None:
        super().__init__(
            start_lr=start_lr,
            stop_lr=stop_lr,
            stop_lr_ratio=stop_lr_ratio,
            num_steps=num_steps,
            warmup_steps=warmup_steps,
            warmup_ratio=warmup_ratio,
            warmup_start_factor=warmup_start_factor,
        )
        self.lr_min_factor = self.stop_lr / self.start_lr

    def _decay_value(self, step: Array) -> Array:
        xp = array_api_compat.array_namespace(step)
        if self.decay_num_steps == 0:
            return xp.full_like(step, self._start_lr)
        angle = xp.pi * (step / self.decay_num_steps)
        rate = self._start_lr * (
            self.lr_min_factor + 0.5 * (1 - self.lr_min_factor) * (1 + xp.cos(angle))
        )
        return xp.where(
            step >= self.decay_num_steps, self._start_lr * self.lr_min_factor, rate
        )


def make_learning_rate_schedule(
    lr_params: dict[str, Any],
    num_steps: int,
) -> BaseLR:
    """Build a registered learning-rate schedule for a training run.

    The ``learning_rate.type`` field selects an entry from the :class:`BaseLR`
    registry. Schedule construction leaves the input configuration unchanged.

    Parameters
    ----------
    lr_params : dict[str, Any]
        Learning-rate configuration, including the optional ``type`` key.
    num_steps : int
        Total number of training steps used to parameterize the schedule.

    Returns
    -------
    BaseLR
        The schedule selected by ``lr_params["type"]`` (``exp`` by default).
    """
    params = dict(lr_params)
    # ``type`` is optional in the public schema.  Supply the documented
    # exponential default before dispatching through the strict registry.
    params.setdefault("type", "exp")
    params["num_steps"] = num_steps
    return BaseLR(**params)
