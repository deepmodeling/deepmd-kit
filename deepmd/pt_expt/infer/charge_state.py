# SPDX-License-Identifier: LGPL-3.0-or-later
"""Host-side handling of the frame charge and spin-multiplicity condition.

A charge-conditioned model reaches its condition by one of two routes. An
uncompressed model reads it as an ordinary forward input, while a compressed
one folds it into frozen tables at export time and serves a different condition
by rebuilding them. Both routes start from the same user request, so this
module owns the step that turns that request into validated charge states, and
the rebuild that the folded route performs.

Every state a caller names is checked against the shared charge-state contract
before it can reach a tensor or a table rebuild, because neither the gather nor
the compiled kernel bounds-checks the row index.
"""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np
import torch

from deepmd.config.charge_state import (
    CHARGE_STATE_WIDTH,
    validate_charge_states,
)

if TYPE_CHECKING:
    from torch._inductor.package import (
        AOTICompiledModel,
    )


def charge_states(charge_spin: Any, width: int) -> np.ndarray:
    """Read a requested condition as validated charge states.

    Parameters
    ----------
    charge_spin : Any
        Requested condition, of any shape holding a whole number of states.
    width : int
        Number of values in one charge state.

    Returns
    -------
    np.ndarray
        The requested states with shape ``(n, width)``.

    Raises
    ------
    ValueError
        If the request does not hold at least one whole state, or names a
        state that no embedding table row answers.
    """
    if width <= 0:
        raise ValueError(f"a charge state must be at least one value wide, got {width}")
    values = np.asarray(charge_spin, dtype=np.float64).reshape(-1)
    if values.size == 0 or values.size % width:
        raise ValueError(
            f"charge_spin carries {values.size} values, which is not a positive "
            f"whole number of {width}-wide charge states."
        )
    if width != CHARGE_STATE_WIDTH:
        raise ValueError(
            f"Expected charge states of width {CHARGE_STATE_WIDTH}, got {width}"
        )
    validate_charge_states(values)
    return values.reshape(-1, width)


def charge_states_per_frame(
    charge_spin: Any, nframes: int, dim_chg_spin: int
) -> np.ndarray:
    """Read a requested condition as one validated state per frame.

    Parameters
    ----------
    charge_spin : Any
        Requested condition, holding one state for each frame.
    nframes : int
        Number of frames the forward covers.
    dim_chg_spin : int
        Number of values in one charge state.

    Returns
    -------
    np.ndarray
        The requested states with shape ``(nframes, dim_chg_spin)``.

    Raises
    ------
    ValueError
        If the request does not hold exactly one valid state per frame.
    """
    states = charge_states(charge_spin, dim_chg_spin)
    if states.shape[0] != nframes:
        raise ValueError(
            f"charge_spin must hold one charge state per frame: expected "
            f"{nframes} states of width {dim_chg_spin}, got {states.shape[0]}."
        )
    return states


def single_charge_state(charge_spin: Any, width: int) -> tuple[float, ...]:
    """Reduce a requested condition to the one state a folded snapshot serves.

    A folded condition lives in tables that are shared by the whole snapshot,
    so it is a property of the loaded model rather than of a frame. A request
    that names one state per frame is honoured only when every frame names the
    same one.

    Parameters
    ----------
    charge_spin : Any
        Requested condition, of any shape holding a whole number of states.
    width : int
        Number of values in one charge state.

    Returns
    -------
    tuple[float, ...]
        The requested state, with ``width`` values.

    Raises
    ------
    ValueError
        If the request does not hold at least one valid state, or holds
        several states that are not all equal.
    """
    states = charge_states(charge_spin, width)
    if not bool((states == states[0]).all()):
        raise ValueError(
            "This model folds one charge state into its frozen tables and "
            "therefore serves a single state at a time, but charge_spin names "
            f"{states.shape[0]} states that are not all equal."
        )
    return tuple(states[0].tolist())


class ChargeStateFold:
    """The rebuild of the frozen tables that carry a compressed charge state.

    A compressed charge-conditioned descriptor evaluates its frame condition
    once, when the model is frozen, into a handful of tables. Those tables
    reach the compiled lower as module constants, so serving a different
    condition means rebuilding them and writing them over those constants
    rather than re-evaluating the condition on every step. The archive
    therefore ships a second compiled artifact that performs the rebuild,
    together with the name of the constant each of its outputs replaces.

    Every lower lifts its constants independently, so the names hold only for
    the lower they were resolved against at freeze time. Only a compressed
    DPA4C descriptor folds a charge state. Its single-block graph lower needs
    no with-comm artifact, and its multi-block compressed canonical lower
    carries halo exchange in the main ABI. An archive with a fold therefore
    holds one inference lower and one set of constant names.

    Parameters
    ----------
    metadata : dict[str, Any]
        Parsed archive metadata.
    target : AOTICompiledModel
        The lower whose constants carry the condition.
    rebuild : AOTICompiledModel
        The nested program that rebuilds those constants.
    device : torch.device
        The device both programs run on.

    Attributes
    ----------
    width : int
        Number of values in a charge state this fold accepts.
    """

    def __init__(
        self,
        metadata: dict[str, Any],
        target: AOTICompiledModel,
        rebuild: AOTICompiledModel,
        device: torch.device,
    ) -> None:
        self._constants = [str(name) for name in metadata["charge_state_constants"]]
        self.width = len(metadata["default_chg_spin"])
        self._runner = rebuild
        self._target = target
        self._device = device
        self._applied: tuple[float, ...] | None = None

    @property
    def current(self) -> tuple[float, ...] | None:
        """Return the condition in the active constant buffer."""
        return self._applied

    def resolve(self, charge_spin: Any) -> tuple[float, ...]:
        """Reuse the validated state when a frame repeats the active condition."""
        if self._applied is not None:
            values = np.asarray(charge_spin, dtype=np.float64)
            if (
                values.size == self.width
                and tuple(values.reshape(-1).tolist()) == self._applied
            ):
                return self._applied
        return single_charge_state(charge_spin, self.width)

    def apply(self, charge_spin: tuple[float, ...]) -> None:
        """Rebuild the tables for a condition and write them over the constants.

        Rebuilding is skipped when the condition already applies, so a run that
        evaluates many frames at one condition pays for it once.

        Applying a condition overwrites loaded module state and is therefore
        not safe to interleave with a forward pass.

        Parameters
        ----------
        charge_spin : tuple[float, ...]
            The condition, with :attr:`width` values.

        Raises
        ------
        RuntimeError
            If the rebuild returns a different number of tables than the
            archive names constants.
        """
        if charge_spin == self._applied:
            return
        # AOTI copies its constants on the legacy stream. Run the rebuild
        # there as well. The submitting stream already orders all uses of
        # this model, including any preceding replay on another stream.
        if self._device.type == "cuda":
            caller = torch.cuda.current_stream(self._device)
            legacy = torch.cuda.default_stream(self._device)
            if caller != legacy:
                legacy.wait_stream(caller)
            with torch.cuda.stream(legacy):
                self._replace_tables(charge_spin)
            if caller != legacy:
                caller.wait_stream(legacy)
        else:
            self._replace_tables(charge_spin)
        self._applied = charge_spin

    def _replace_tables(self, charge_spin: tuple[float, ...]) -> None:
        # The rebuild consumes the condition in the (1, width) float32 layout
        # the inference lower would receive.
        state = torch.tensor([charge_spin], dtype=torch.float32, device="cpu")
        tables = self._runner(state.to(self._device, non_blocking=True))
        if len(tables) != len(self._constants):
            raise RuntimeError(
                f"The charge-state fold returned {len(tables)} tables but the "
                f"archive names {len(self._constants)} constants; it cannot "
                "serve a runtime charge state."
            )
        # An unnamed output belongs to a mechanism this model has disabled and
        # has no constant to reach.
        self._target.load_constants(
            {name: table for name, table in zip(self._constants, tables) if name},
            check_full_update=False,
        )
