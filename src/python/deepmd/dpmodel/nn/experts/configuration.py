# SPDX-License-Identifier: LGPL-3.0-or-later
"""Expert configuration and element slot assignment."""

from collections.abc import (
    Sequence,
)
from numbers import (
    Integral,
)
from typing import (
    Any,
)


def _count(name: str, value: Any) -> int:
    if not isinstance(value, Integral) or isinstance(value, bool):
        raise ValueError(f"Expected an integer for {name}, got {value!r}.")
    if value < 0:
        raise ValueError(f"`{name}` is non-negative; got {value}")
    return int(value)


def expert_counts(experts: Sequence[int]) -> list[int]:
    """Read the expert and element counts shared by the maps of one unit."""
    n_experts, n_elements = experts
    return [_count("n_experts", n_experts), _count("n_elements", n_elements)]


def normalize_moe(
    moe: dict[str, Any] | None, *, charge_spin: bool = True
) -> dict[str, Any] | None:
    """
    Normalize the mixture-of-experts configuration of a descriptor or a fitting.

    Parameters
    ----------
    moe : dict or None
        Configuration of the MoE:

        - ``n_experts`` (8): number of experts mixed by the router; ``0``
          builds no router.
        - ``element`` (true): the elements with an increment of their own.
          ``true`` gives every atom type one, ``false`` none, and a list of
          element symbols gives the listed types one. With element increments
          the router also reads the element of the atom.
        - ``mat_prob`` (0.37): probability of evaluating a training frame
          without element-specific increments, as in a merge retaining
          no element slots (merge-aware training).
        - ``router``: shape of the router, with ``dim`` (64) the width of the
          condition embedding and ``layers`` (1) the number of silu
          activations before the output heads: the first acts on the
          condition embedding, every further one on a linear map of that
          width.

    charge_spin : bool
        Whether the router reads the charge and spin multiplicity of the
        frame. A router without them reads the task and the element, so it
        requires element increments.

    Returns
    -------
    dict or None
        The configuration with every key present; None without ``moe``.

    Raises
    ------
    ValueError
        If a key is unknown or a value is out of range, or a router has no
        condition to read.
    """
    if moe is None:
        return None
    unknown = sorted(set(moe) - {"n_experts", "element", "mat_prob", "router"})
    if unknown:
        raise ValueError(
            "`moe` takes `n_experts`, `element`, `mat_prob` and `router`; "
            f"got {unknown}"
        )
    n_experts = _count("n_experts", moe.get("n_experts", 8))
    element = moe.get("element", True)
    if isinstance(element, (list, tuple)):
        if not all(isinstance(name, str) and name for name in element):
            raise ValueError(
                f"Expected element symbols in moe.element, got {element!r}."
            )
        element = list(element)
        if len(set(element)) != len(element):
            raise ValueError(
                f"moe.element must not contain duplicate symbols. Got {element}."
            )
        element = element or False
    elif not isinstance(element, bool):
        raise ValueError(
            f"`element` is true, false or a list of element symbols; got {element!r}"
        )
    mat_prob = float(moe.get("mat_prob", 0.37))
    if not 0.0 <= mat_prob < 1.0:
        raise ValueError(f"`mat_prob` is in [0, 1); got {mat_prob}")
    if n_experts and not (charge_spin or element):
        raise ValueError(
            "A router without charge/spin input requires element weights. "
            "Enable moe.element or set moe.n_experts to 0."
        )
    router = dict(moe.get("router") or {})
    unknown = sorted(set(router) - {"dim", "layers"})
    if unknown:
        raise ValueError(f"`router` takes `dim` and `layers`; got {unknown}")
    dim = _count("router.dim", router.get("dim", 64))
    layers = _count("router.layers", router.get("layers", 1))
    if dim < 1 or layers < 1:
        raise ValueError(
            f"router `dim` and `layers` are positive; got {dim} and {layers}"
        )
    return {
        "n_experts": n_experts,
        "element": element,
        "mat_prob": mat_prob,
        "router": {"dim": dim, "layers": layers},
    }


def element_names(
    element: bool | list[str], type_map: list[str] | None
) -> list[str] | None:
    """
    Elements with an increment of their own, in the order of their slots.

    Parameters
    ----------
    element : bool or list[str]
        The normalized ``element`` option (see :func:`normalize_moe`).
    type_map : list[str] or None
        Element symbol of every atom type.

    Returns
    -------
    list[str] or None
        The elements of the slots ``1, 2, ...``; None when ``element`` is
        ``True`` and the type map is unknown, where the slots are the types.
    """
    if element is False:
        return []
    if element is True:
        return None if type_map is None else list(type_map)
    return list(element)


def element_slots(
    element: bool | list[str], ntypes: int, type_map: list[str] | None
) -> list[int] | None:
    """
    Element slot of every atom type.

    Slot 0 holds no increment; the elements with an increment take the slots
    ``1, 2, ...`` in the order of ``element``, or of the types for ``True``.
    A type whose element is not listed takes slot 0, and a listed element
    that is not in the type map keeps its slot, which no atom takes.

    Parameters
    ----------
    element : bool or list[str]
        The normalized ``element`` option (see :func:`normalize_moe`).
    ntypes : int
        Number of atom types.
    type_map : list[str] or None
        Element symbol of every atom type; required by a list of elements.

    Returns
    -------
    list[int] or None
        The slot of every atom type; None without element increments.

    Raises
    ------
    ValueError
        If a list of elements is given without the type map.
    """
    if element is False:
        return None
    if element is True:
        return list(range(1, ntypes + 1))
    if type_map is None:
        raise ValueError("a list of elements needs the `type_map` of the model")
    slots = {name: index for index, name in enumerate(element, start=1)}
    return [slots.get(name, 0) for name in type_map]


def n_element_increments(element: bool | list[str], ntypes: int) -> int:
    """Number of element increments that the ``element`` option builds."""
    if element is False:
        return 0
    return ntypes if element is True else len(element)
