# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
    Literal,
    overload,
)

import numpy as np

from deepmd.common import (
    expand_sys_str,
)
from deepmd.data.reader import (
    DeepmdData,
)
from deepmd.data.sampling import (
    test_chunk_atoms,
)
from deepmd.evaluation.metrics import (
    real_atom_mask,
)
from deepmd.infer.deep_pot import (
    DeepPot,
)


def _component_deviation(
    values: np.ndarray, reference: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """Return the componentwise RMS over models and its reference."""
    if reference is None:
        reference = np.mean(values, axis=0)
    residual = values - reference
    np.square(residual, out=residual)
    return np.sqrt(np.mean(residual, axis=0)), reference


def _force_statistics(
    fs: np.ndarray,
    real_f: np.ndarray | None,
    relative: float | None,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exclude padding before taking differences or relative norms."""
    if mask is not None:
        fs = fs[:, mask]
        if real_f is not None:
            real_f = real_f[mask]
    components, center = _component_deviation(fs, real_f)
    deviation = np.linalg.norm(components, axis=-1)
    if relative is not None:
        deviation /= np.linalg.norm(center, axis=-1) + relative

    if mask is not None:
        # Keep the original atom columns in the detail file.
        detail = np.zeros(mask.shape, dtype=deviation.dtype)
        detail[mask] = deviation
        deviation = detail
    keep = True if mask is None else mask
    return (
        deviation.max(axis=-1, where=keep, initial=-np.inf),
        deviation.min(axis=-1, where=keep, initial=np.inf),
        deviation.mean(axis=-1, where=keep),
        deviation,
    )


@overload
def calc_model_devi_f(
    fs: np.ndarray,
    real_f: np.ndarray | None = None,
    relative: float | None = None,
    atomic: Literal[False] = ...,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...


@overload
def calc_model_devi_f(
    fs: np.ndarray,
    real_f: np.ndarray | None = None,
    relative: float | None = None,
    atomic: Literal[True] = ...,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: ...


@overload
def calc_model_devi_f(
    fs: np.ndarray,
    real_f: np.ndarray | None = None,
    relative: float | None = None,
    atomic: bool = False,
) -> tuple[np.ndarray, ...]: ...


def calc_model_devi_f(
    fs: np.ndarray,
    real_f: np.ndarray | None = None,
    relative: float | None = None,
    atomic: bool = False,
) -> tuple[np.ndarray, ...]:
    """Calculate model deviation of force.

    Parameters
    ----------
    fs : numpy.ndarray
        size of `n_models x n_frames x n_atoms x 3`
    real_f : numpy.ndarray or None
        real force, size of `n_frames x n_atoms x 3`. If given,
        the RMS real error is calculated instead.
    relative : float, default: None
        If given, calculate the relative model deviation of force. The
        value is the level parameter for computing the relative model
        deviation of the force.
    atomic : bool, default: False
        Whether return deviation of force in all atoms

    Returns
    -------
    max_devi_f : numpy.ndarray
        maximum deviation of force in all atoms
    min_devi_f : numpy.ndarray
        minimum deviation of force in all atoms
    avg_devi_f : numpy.ndarray
        average deviation of force in all atoms
    fs_devi : numpy.ndarray
        deviation of force in all atoms, returned if atomic=True
    """
    stats = _force_statistics(fs, real_f, relative)
    return stats if atomic else stats[:3]


def calc_model_devi_e(es: np.ndarray, real_e: np.ndarray | None = None) -> np.ndarray:
    """Calculate model deviation of total energy per atom.

    The total energy is normalized by the number of real atoms because
    its decomposition into atomic contributions is nonunique.

    Parameters
    ----------
    es : numpy.ndarray
        size of `n_models x n_frames x 1`
    real_e : numpy.ndarray
        real energy, size of `n_frames x 1`. If given,
        the RMS real error is calculated instead.

    Returns
    -------
    devi_e : numpy.ndarray
        energy deviation per atom in each frame
    """
    deviation, _ = _component_deviation(es, real_e)
    return np.squeeze(deviation, axis=-1)


def calc_model_devi_v(
    vs: np.ndarray,
    real_v: np.ndarray | None = None,
    relative: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculate model deviation of virial.

    Parameters
    ----------
    vs : numpy.ndarray
        size of `n_models x n_frames x 9`
    real_v : numpy.ndarray
        real virial, size of `n_frames x 9`. If given,
        the RMS real error is calculated instead.
    relative : float, default: None
        The level added to each frame's nine-component virial norm.
        The norm uses the reference virial when available and the ensemble
        mean otherwise.

    Returns
    -------
    max_devi_v : numpy.ndarray
        maximum deviation of virial in 9 elements
    min_devi_v : numpy.ndarray
        minimum deviation of virial in 9 elements
    avg_devi_v : numpy.ndarray
        root mean square deviation over the nine virial components
    """
    vs_devi, center = _component_deviation(vs, real_v)
    if relative is not None:
        # All nine components share the norm of their own frame.
        vs_devi /= np.linalg.norm(center, axis=-1, keepdims=True) + relative
    max_devi_v = np.max(vs_devi, axis=-1)
    min_devi_v = np.min(vs_devi, axis=-1)
    avg_devi_v = np.linalg.norm(vs_devi, axis=-1) / 3
    return max_devi_v, min_devi_v, avg_devi_v


def write_model_devi_out(
    devi: np.ndarray, fname: str, header: str = "", atomic: bool = False
) -> np.ndarray:
    """Write output of model deviation.

    Parameters
    ----------
    devi : numpy.ndarray
        the first column is the steps index
    fname : str
        the file name to dump
    header : str, default=""
        the header to dump
    atomic : bool, default: False
        whether atomic model deviation is printed
    """
    if not atomic:
        assert devi.shape[1] == 8
    else:
        assert devi.shape[1] > 8
    header = f"{header}\n{'step':10s}"
    for item in "vf":
        header += "{:19s}{:19s}{:19s}".format(
            f"max_devi_{item}",
            f"min_devi_{item}",
            f"avg_devi_{item}",
        )
    header += f"{'devi_e':19s}"
    if atomic:
        header += f"{'atm_devi_f(N)':19s}"
    with open(fname, "ab") as fp:
        np.savetxt(
            fp,
            devi,
            fmt=["%12d"] + ["%19.6e" for _ in range(devi.shape[1] - 1)],
            delimiter="",
            header=header,
        )
    return devi


def calc_model_devi(
    coord: np.ndarray,
    box: np.ndarray | None,
    atype: np.ndarray,
    models: list[DeepPot],
    fname: str | None = None,
    frequency: int = 1,
    mixed_type: bool = False,
    fparam: np.ndarray | None = None,
    aparam: np.ndarray | None = None,
    real_data: dict[str, np.ndarray | None] | None = None,
    atomic: bool = False,
    relative: float | None = None,
    relative_v: float | None = None,
) -> np.ndarray:
    """Python interface to calculate model deviation.

    Parameters
    ----------
    coord : numpy.ndarray, `n_frames x n_atoms x 3`
        Coordinates of system to calculate
    box : numpy.ndarray or None, `n_frames x 3 x 3`
        Box to specify periodic boundary condition. If None, no pbc will be used
    atype : numpy.ndarray
        Atom types with shape (n_atoms,) or (n_frames, n_atoms) for mixed
        types. A type of -1 denotes a padding slot.
    models : list of DeepPot models
        Models used to evaluate deviation
    fname : str or None
        File to dump results, default None
    frequency : int
        Steps between frames (if the system is given by molecular dynamics engine), default 1
    mixed_type : bool
        Whether the input atype is in mixed_type format or not
    fparam : numpy.ndarray
        frame specific parameters
    aparam : numpy.ndarray
        atomic specific parameters
    real_data : dict, optional
        Reference energy and virial per real atom and atomic forces, keyed
        by ``energy``, ``virial`` and ``force``. Omitted fields yield NaN
        in their output columns. A value of ``None`` selects the ensemble mean.
    atomic : bool, default: False
        If True, calculate the force model deviation of each atom.
    relative : float, default: None
        If given, calculate the relative model deviation of force. The
        value is the level parameter for computing the relative model
        deviation of the force.
    relative_v : float, default: None
        If given, calculate the relative model deviation of virial. The
        value is the level parameter for computing the relative model
        deviation of the virial.

    Returns
    -------
    model_devi : numpy.ndarray, `n_frames x 8`
        Model deviation results. The first column is index of steps, the other 7 columns are
        max_devi_v, min_devi_v, avg_devi_v, max_devi_f, min_devi_f, avg_devi_f, devi_e.
        Frames without real atoms have NaN statistics. With ``atomic=True``,
        appended force deviations follow input order with zeros at padding slots.

    Examples
    --------
    >>> from deepmd.tf.infer import calc_model_devi
    >>> from deepmd.tf.infer import DeepPot as DP
    >>> import numpy as np
    >>> coord = np.array([[1, 0, 0], [0, 0, 1.5], [1, 0, 3]]).reshape([1, -1])
    >>> cell = np.diag(10 * np.ones(3)).reshape([1, -1])
    >>> atype = [1, 0, 1]
    >>> graphs = [DP("graph.000.pb"), DP("graph.001.pb")]
    >>> model_devi = calc_model_devi(coord, cell, atype, graphs)
    """
    predictions = [
        dp.eval(coord, box, atype, fparam=fparam, aparam=aparam, mixed_type=mixed_type)[
            :3
        ]
        for dp in models
    ]
    nframes, natoms = predictions[0][1].shape[:2]
    mask = real_atom_mask(atype, nframes, natoms)
    counts = mask.sum(axis=1, keepdims=True)
    valid = slice(None) if counts.all() else counts[:, 0] > 0
    devi = np.full((nframes, 8 + (natoms if atomic else 0)), np.nan, dtype=np.float64)
    devi[:, 0] = np.arange(nframes, dtype=np.int64) * frequency
    # A missing key has no measurement. A present key with value None
    # requests deviation from the ensemble mean.
    reference = {
        key: None
        if real_data is None or real_data[key] is None
        else real_data[key][valid]
        for key in ("virial", "force", "energy")
        if real_data is None or key in real_data
    }
    if "virial" in reference:
        virials = np.stack([pred[2][valid] for pred in predictions])
        virials /= counts[valid]
        devi[valid, 1:4] = np.column_stack(
            calc_model_devi_v(virials, reference["virial"], relative_v)
        )
    if "force" in reference:
        forces = np.stack([pred[1][valid] for pred in predictions])
        atom_mask = mask[valid] if np.any(counts != natoms) else None
        stats = _force_statistics(forces, reference["force"], relative, atom_mask)
        devi[valid, 4:7] = np.column_stack(stats[:3])
        if atomic:
            devi[:, 8:] = 0
            devi[valid, 8:] = stats[3]
    if "energy" in reference:
        energies = np.stack([pred[0][valid] for pred in predictions])
        energies /= counts[valid]
        devi[valid, 7] = calc_model_devi_e(energies, reference["energy"])
    if fname:
        write_model_devi_out(devi, fname, atomic=atomic)
    return devi


def _references(data: dict[str, Any]) -> dict[str, np.ndarray]:
    """Convert only measured labels to the public per-atom convention."""
    types = data["type"]
    counts = real_atom_mask(types, *types.shape).sum(axis=1, keepdims=True)
    refs = {}
    for key in ("energy", "virial"):
        if data["find_" + key]:
            values = data[key]
            refs[key] = np.divide(
                values, counts, where=counts > 0, out=np.full_like(values, np.nan)
            )
    if data["find_force"]:
        refs["force"] = data["force"].reshape(*types.shape, 3)
    return refs


def make_model_devi(
    *,
    models: list,
    system: str,
    output: str,
    frequency: int,
    real_error: bool = False,
    atomic: bool = False,
    relative: float | None = None,
    relative_v: float | None = None,
    **kwargs: Any,
) -> list[np.ndarray]:
    """Make model deviation calculation.

    Parameters
    ----------
    models : list
        A list of paths of models to use for making model deviation
    system : str
        The path of system to make model deviation calculation
    output : str
        The output file for model deviation results
    frequency : int
        The number of steps that elapse between writing coordinates
        in a trajectory by a MD engine (such as Gromacs / LAMMPS).
        This parameter is used to determine the index in the output file.
    real_error : bool, default: False
        If True, calculate the RMS real error for each available label.
        Missing labels yield NaN. Each system must provide at least one
        energy, force or virial label.
    atomic : bool, default: False
        If True, calculate the force model deviation of each atom.
    relative : float, default: None
        If given, calculate the relative model deviation of force. The
        value is the level parameter for computing the relative model
        deviation of the force.
    relative_v : float, default: None
        If given, calculate the relative model deviation of virial. The
        value is the level parameter for computing the relative model
        deviation of the virial.
    **kwargs
        Arbitrary keyword arguments.
    """
    dp_models = [DeepPot(model, auto_batch_size=True) for model in models]
    first = dp_models[0]
    tmap = first.get_type_map()
    if any(dp.get_type_map() != tmap for dp in dp_models[1:]):
        raise RuntimeError("The models do not have the same type map.")
    systems = expand_sys_str(system)
    if not systems:
        raise RuntimeError("Did not find valid system")

    results = []
    for path in systems:
        dataset = DeepmdData(path, shuffle_test=False, type_map=tmap, sort_atoms=False)
        if (dim := first.get_dim_fparam()) > 0:
            dataset.add("fparam", dim, must=True)
        if (dim := first.get_dim_aparam()) > 0:
            dataset.add("aparam", dim, atomic=True, must=True)
        if real_error:
            dataset.add("energy", 1, high_prec=True)
            dataset.add("force", 3, atomic=True)
            dataset.add("virial", 9)

        # Consecutive chunks have uniform label availability and preserve
        # trajectory order, including frames with no available reference.
        width = 8 + (dataset.get_natoms() if atomic else 0)
        output_rows = np.full((dataset.nframes, width), np.nan, dtype=np.float64)
        output_rows[:, 0] = np.arange(dataset.nframes, dtype=np.int64) * frequency
        offset = 0
        has_labels = False
        for data in dataset.iter_test(chunk_atoms=test_chunk_atoms()):
            rows = slice(offset, offset + len(data["coord"]))
            offset = rows.stop
            real_data = None
            if real_error:
                real_data = _references(data)
                if not real_data:
                    continue
                has_labels = True
            devi = calc_model_devi(
                data["coord"],
                data["box"] if dataset.pbc else None,
                data["type"] if dataset.mixed_type else data["type"][0],
                dp_models,
                mixed_type=dataset.mixed_type,
                fparam=data.get("fparam"),
                aparam=data.get("aparam"),
                real_data=real_data,
                atomic=atomic,
                relative=relative,
                relative_v=relative_v,
            )
            output_rows[rows, 1:] = devi[:, 1:]
        if real_error and not has_labels:
            raise ValueError(
                f"--real_error requires energy, force or virial labels in {path}."
            )
        write_model_devi_out(output_rows, output, header=path, atomic=atomic)
        results.append(output_rows)
    return results
