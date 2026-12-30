# SPDX-License-Identifier: LGPL-3.0-or-later
"""Adapt a DPA descriptor with a scikit-learn regressor or a DeePMD fitting head."""

import logging
import os
from pathlib import (
    Path,
)
from typing import (
    Any,
    ClassVar,
)

import dpdata
import numpy as np

from deepmd.pretrained.registry import (
    resolve_model_source,
)
from dpa_adapt._validation import (
    validate_fparam_dim,
    validate_predictor_path,
)
from dpa_adapt.conditions import (
    ConditionManager,
    DPAConditionError,
)
from dpa_adapt.data.errors import (
    DPADataError,
)
from dpa_adapt.data.loader import (
    _condition_batches,
    _descriptor_conditions,
    _find_label_npys,
    _get_source,
    _resolve_label_key,
    load_data,
)
from dpa_adapt.data.type_map import (
    _is_placeholder_type_map,
)
from dpa_adapt.utils.dotdict import (
    DotDict,
)

_LOG = logging.getLogger("dpa_adapt")

# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def _load_labels(
    systems: list[dpdata.System],
    target_key: str | list[str],
) -> np.ndarray:
    """Load and concatenate labels from dpdata systems.

    *target_key* may be a single string (existing behaviour) or a list of
    strings (new: multi-property).  When a list is given each key is loaded
    independently and the results are stacked column-wise into a 2-D array
    of shape ``(n_frames, len(target_key))``.

    Each key is resolved through ``_LABEL_KEY_ALIASES`` so that
    ``"energy"`` → ``"energies"`` for backward compatibility.

    When a resolved key is not present in ``system.data`` (dpdata only
    loads standard DeePMD keys), this function falls back to reading
    ``set.*/{key}.npy`` directly from the system source directory.
    """
    keys = [target_key] if isinstance(target_key, str) else list(target_key)
    columns = []

    for key in keys:
        resolved = _resolve_label_key(key)
        all_labels = []
        for system in systems:
            if resolved in system.data:
                all_labels.append(np.asarray(system.data[resolved]))
                continue

            # Fallback: load set.*/{key}.npy directly from the system directory.
            source = _get_source(system)
            if source is not None:
                npy_paths = _find_label_npys(source, resolved)
                if npy_paths:
                    labels = [np.load(path) for path in npy_paths]
                    all_labels.append(np.concatenate(labels, axis=0))
                    continue

            # Neither dpdata nor direct .npy found — build a clear error.
            available = sorted(system.data.keys())
            if source is not None:
                set_dirs = sorted(Path(source).glob("set.*"))
                available_npy = sorted(
                    {p.name for sd in set_dirs for p in sd.glob("*.npy")}
                )
            else:
                available_npy = []
            msg = (
                f"Label key {resolved!r} not found. "
                f"Checked system.data keys: {available}."
            )
            if available_npy:
                msg += f" Checked set.*/npy files: {available_npy}."
            else:
                msg += " No system source path for direct .npy fallback."
            msg += f" (target_key={key!r})."
            raise DPADataError(msg)

        columns.append(np.concatenate(all_labels, axis=0))

    if len(columns) == 1:
        return columns[0]
    return np.column_stack(columns)


def _read_fparam_from_systems(
    systems: list[dpdata.System],
    expected_dim: int | None = None,
) -> dict[str, np.ndarray] | None:
    """Auto-read fparam.npy from each system's ``set.*/`` directories.

    Returns a dict mapping ``"fparam_0"``, ``"fparam_1"``, ... to 1-D
    arrays of length ``n_frames_total``, suitable for passing as
    ``conditions=`` to :meth:`ConditionManager.fit_transform`.

    Returns ``None`` when no system has a ``set.*/fparam.npy`` file and
    *expected_dim* is not set. When *expected_dim* is set, every system must
    provide fparams with exactly that width.
    """
    all_fparams = []
    for idx, system in enumerate(systems):
        source = _get_source(system) or f"system {idx}"
        for frames, conditions in _condition_batches(system, ("fparam",)):
            if "fparam" not in conditions:
                if expected_dim is not None:
                    raise DPAConditionError(
                        f"fparam_dim={expected_dim} but fparam.npy is missing in "
                        f"{source} for frames {frames.start}:{frames.stop}."
                    )
                continue
            values = conditions["fparam"]
            count = frames.stop - frames.start
            if (
                values.ndim != 2
                or len(values) != count
                or (expected_dim is not None and values.shape[1] != expected_dim)
            ):
                raise DPAConditionError(
                    f"fparam.npy in {source} has shape {values.shape}, expected "
                    f"({count}, {expected_dim or 'fparam_dim'})."
                )
            all_fparams.append(values)
    if not all_fparams:
        if expected_dim is not None:
            raise DPAConditionError(
                f"fparam_dim={expected_dim} but no set.*/fparam.npy files "
                "were found in the data."
            )
        return None
    combined = np.concatenate(all_fparams, axis=0)  # (n_frames, fparam_dim)
    return {f"fparam_{i}": combined[:, i] for i in range(combined.shape[1])}


def _read_data_type_map(system: dpdata.System) -> list[str]:
    """Read element symbols from a dpdata System's ``atom_names``.

    Returns an empty list when the names are dpdata's auto-generated
    ``Type_0`` / ``Type_1`` placeholders (which appear when the source
    data had no ``type_map.raw``).
    """
    names = list(system.data.get("atom_names", []))
    if not names or _is_placeholder_type_map(names):
        return []
    return names


def _load_npy_system(
    system: dpdata.System,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Extract (coords, boxes, atom_types) from a dpdata System.

    Adapts dpdata's native shapes to the format expected by
    ``_extract_features``:

    - coords     : (n_frames, n_atoms*3)  (flattened)
    - boxes      : (n_frames, 9) or None for non-periodic
    - atom_types : (n_atoms,) int

    Returns
    -------
    coords : np.ndarray, shape (n_frames, n_atoms*3)
    boxes : np.ndarray, shape (n_frames, 9), or None
    atom_types : np.ndarray, shape (n_atoms,)
    """
    d = system.data
    coords = np.asarray(d["coords"])  # (n_frames, n_atoms, 3)
    n_atoms = coords.shape[1]
    coords = coords.reshape(coords.shape[0], n_atoms * 3)

    cells = np.asarray(d["cells"])  # (n_frames, 3, 3)
    boxes = cells.reshape(cells.shape[0], 9)

    atom_types = np.asarray(d["atom_types"])  # (n_atoms,)

    if d.get("nopbc", False) or np.allclose(boxes, 0):
        boxes = None

    return coords, boxes, atom_types


# ---------------------------------------------------------------------------
# Descriptor-cache extraction helpers (here, not desc_cache.py, to avoid
# an import cycle: these need DPAFineTuner while finetuner imports cache
# helpers from desc_cache).
# ---------------------------------------------------------------------------


def load_or_extract(
    systems: list,
    pretrained: str,
    model_branch: str | None = None,
    pooling: str = "mean",
    cache: bool = True,
    type_map: list[str] | tuple[str, ...] | None = None,
) -> np.ndarray:
    """Return descriptors for *systems*, using the cache when possible.

    Parameters
    ----------
    systems : list[dpdata.System]
        Systems to extract descriptors from.
    pretrained : str
        Path to the DPA checkpoint.
    model_branch : str, optional
        Branch name.
    pooling : str
        Pooling strategy.
    cache : bool
        If False the cache is bypassed entirely.
    type_map : list[str] or tuple[str, ...], optional
        Element symbols used to build the descriptor model and cache key.

    Returns
    -------
    np.ndarray, shape ``(n_frames_total, feat_dim)``
    """
    extractor = DPAFineTuner(
        pretrained=pretrained,
        model_branch=model_branch,
        predictor="linear",
        pooling=pooling,
        type_map=list(type_map) if type_map else None,
    )
    if cache:
        return extractor._extract_features_cached(systems)
    return extractor._extract_features(systems)


def ensure_per_system_cache(
    systems: list,
    pretrained: str,
    model_branch: str | None = None,
    pooling: str = "mean",
    type_map: list[str] | tuple[str, ...] | None = None,
) -> None:
    """Ensure every system has its descriptors cached to disk.

    Existing cache files are reused as-is.  Missing ones are extracted one
    system at a time for low peak memory.
    """
    from dpa_adapt.data.desc_cache import (
        _per_system_cache_path,
    )

    missing: list = []
    for system in systems:
        if not _per_system_cache_path(
            system,
            pretrained,
            model_branch,
            pooling,
            type_map,
        ).is_file():
            missing.append(system)

    if not missing:
        _LOG.info(
            "All %d systems have per-system cache; nothing to extract.", len(systems)
        )
        return

    _LOG.info(
        "%d/%d systems missing per-system cache; extracting one by one...",
        len(missing),
        len(systems),
    )

    extractor = DPAFineTuner(
        pretrained=pretrained,
        model_branch=model_branch,
        predictor="linear",
        pooling=pooling,
        type_map=list(type_map) if type_map else None,
    )

    for i, system in enumerate(missing):
        cache_path = _per_system_cache_path(
            system,
            pretrained,
            model_branch,
            pooling,
            type_map,
        )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        desc = extractor._extract_features([system])
        np.save(cache_path, desc)
        if i > 0 and i % 50 == 0:
            _LOG.info("  per-system cache: %d/%d done", i, len(missing))

    _LOG.info("Per-system cache ready (%d systems).", len(systems))


# ---------------------------------------------------------------------------
# Public descriptor extraction
# ---------------------------------------------------------------------------


def extract_descriptors(
    data: str | list[str],
    pretrained: str,
    model_branch: str | None = None,
    pooling: str = "mean",
    cache: bool = True,
) -> np.ndarray:
    """
    Extract pooled DPA descriptors for one or more deepmd/npy systems.

    This is the same feature extraction pipeline ``DPAFineTuner.fit()`` uses
    internally, exposed as a standalone function so downstream tools (e.g.
    multi-task fine-tuning, auxiliary-data selection) can share it without
    constructing a finetuner.

    Parameters
    ----------
    data : str | list[str]
        Path(s) to deepmd/npy system directories.
    pretrained : str
        Path to the pretrained DPA checkpoint (.pt).
    model_branch : str, optional
        Branch name for multi-task checkpoints (e.g. ``"Omat24"``).
    pooling : str
        Pooling strategy. One of ``"mean"``, ``"sum"``, ``"mean+std"``,
        ``"mean+std+max+min"``.
    cache : bool
        Cache descriptors by geometry, species, conditions, checkpoint,
        branch and pooling method.

    Returns
    -------
    np.ndarray
        Pooled descriptor features, shape ``(n_frames_total, feat_dim)``.
        ``feat_dim`` depends on the pooling strategy.
    """
    systems = load_data(data)
    return load_or_extract(
        systems=systems,
        pretrained=pretrained,
        model_branch=model_branch,
        pooling=pooling,
        cache=cache,
    )


class DPAFineTuner:
    """Adapt a pretrained DPA model to a downstream property via transfer learning.

    Four strategies, selected by *strategy*.

    ====================  =====================================================
    ``frozen_sklearn``    (default, CPU) Freeze the DPA backbone, extract
                          descriptors once, pool, and fit a scikit-learn
                          regressor (Ridge, random forest, or MLP).
    ``frozen_head``      Freeze the backbone, train only a neural property
                          fitting net via ``dp train``.
    ``finetune``          Fine-tune the full network (descriptor + fitting
                          net) end-to-end via ``dp train``.
    ``mft``               Multi-task fine-tuning: a downstream property head
                          is trained jointly with an auxiliary force/energy
                          head to regularise the representation.  Requires
                          *aux_data* at ``fit()`` time.
    ====================  =====================================================

    Parameters
    ----------
    pretrained : str
        Path to the pretrained DPA checkpoint (``.pt``).
    model_branch : str or None
        Multi-task branch for descriptor extraction or single-task adaptation.
    predictor : str
        (frozen_sklearn only) scikit-learn head: ``"rf"``, ``"linear"`` /
        ``"ridge"``, or ``"mlp"``.
    pooling : str
        (frozen_sklearn only) Descriptor pooling: ``"mean"`` (default),
        ``"sum"``, ``"mean+std"``, or ``"mean+std+max+min"``.
    seed : int
        Random seed for the head or for full training.
    strategy : str
        ``"frozen_sklearn"`` (default), ``"frozen_head"``, ``"finetune"``,
        or ``"mft"``.

    property_name : str
        Label key written under ``set.*/`` (e.g. ``"bandgap"``).  Used by
        all non-``frozen_sklearn`` strategies, and by ``frozen_sklearn``
        when *target_key* is not passed explicitly to ``fit()``.
    task_dim : int
        Output dimensionality of the property fitting net.
    intensive : bool
        If True (default), the property is intensive and frame-averaged;
        if False it is extensive (summed).
    init_branch : str or None
        Override ``model_branch`` for single-task adaptation.
    learning_rate, stop_lr : float
        Start and end points of the exponential learning-rate schedule
        (training paradigms).
    decay_steps : int or None
        Steps between LR decays for the ``exp`` scheduler (DeePMD-kit
        native).  ``None`` (default) auto-selects: 1000 for
        ``frozen_head``/``finetune``; 1000 for MFT property mode,
        5000 for MFT ener mode.
    warmup_steps : int
        Linear LR warmup steps (deepmd-kit native).  0 = disabled.
    max_steps : int
        Total training steps (LP / FT / MFT).
    batch_size : str or int
        DeePMD-kit batch-size spec (e.g. ``"auto:512"`` or 128).
    loss_function : str
        ``"mse"`` or ``"smooth_mae"`` (training paradigms).
    fitting_net_params : dict or None
        Extra kwargs merged into the fitting-net config (e.g.
        ``{"neuron": [128, 128]}``).  Applies to ``frozen_head``,
        ``finetune``, and ``mft`` strategies.
    fparam_dim : int
        Dimension of per-frame context features (e.g. temperature,
        humidity).  When > 0, ``set.*/fparam.npy`` of shape
        ``(n_frames, fparam_dim)`` is read automatically for all
        strategies.  For ``frozen_sklearn``, fparam columns are
        standardized and concatenated to the descriptor via
        ``ConditionManager``. For an MFT energy task, a positive value must
        match the pretrained energy head's ``numb_fparam``. Default 0.
    output_dir : str
        Directory for ``input.json``, checkpoints, and logs.
    save_freq, disp_freq : int
        Checkpoint save and log-display intervals (steps).

    aux_branch : str
        (MFT only) Pre-trained branch for the auxiliary force/energy head.
    aux_prob : float
        (MFT only) Sampling weight of the auxiliary task.
    type_map : list[str] or None
        Element symbols. Joint training requires a map that covers both datasets.
        Auto-detected from the checkpoint if not provided.
    downstream_task_type : str
        (MFT only) Task type of the downstream head (``"property"`` etc.).
    aux_batch_size : str or int or None
        (MFT only) Batch-size spec for the auxiliary head.
    downstream_batch_size : str or int or None
        (MFT only) Batch-size spec for the downstream head.
    """

    _VALID_POOLING: ClassVar[set[str]] = {"mean", "sum", "mean+std", "mean+std+max+min"}
    _VALID_STRATEGIES: ClassVar[set[str]] = {
        "frozen_sklearn",
        "frozen_head",
        "finetune",
        "mft",
    }

    def __init__(
        self,
        pretrained: str,
        model_branch: str | None = None,
        predictor: str = "rf",
        pooling: str = "mean",
        seed: int = 42,
        # ---- training paradigms ----
        strategy: str = "frozen_sklearn",
        property_name: str = "property",
        task_dim: int = 1,
        intensive: bool = True,
        init_branch: str | None = None,
        learning_rate: float = 1e-3,
        stop_lr: float = 1e-5,
        decay_steps: int
        | None = None,  # None → auto: 1000 for training, MFT auto-detect
        warmup_steps: int = 0,
        max_steps: int = 100_000,
        batch_size: str | int = "auto:512",
        loss_function: str = "mse",
        fitting_net_params: dict | None = None,
        fparam_dim: int = 0,
        output_dir: str = "./dpa_output",
        save_freq: int = 10_000,
        disp_freq: int = 1_000,
        # ---- mft-only ----
        aux_branch: str = "Default",
        aux_prob: float = 0.5,
        type_map: list[str] | None = None,
        downstream_task_type: str = "property",
        aux_batch_size: str | int | None = None,
        downstream_batch_size: str | int | None = None,
    ) -> None:
        if pooling not in self._VALID_POOLING:
            raise ValueError(
                f"pooling must be one of {sorted(self._VALID_POOLING)}, got {pooling!r}"
            )
        if strategy not in self._VALID_STRATEGIES:
            raise ValueError(
                f"strategy must be one of {sorted(self._VALID_STRATEGIES)}; "
                f"got {strategy!r}"
            )
        validate_fparam_dim(fparam_dim)

        self.strategy = strategy

        self.pretrained = resolve_model_source(os.fspath(pretrained))
        self.model_branch = model_branch
        self._predictor_type = predictor
        self.pooling = pooling
        self.seed = seed

        # Training-paradigm params (unused by frozen_sklearn).
        self.property_name = property_name
        self.task_dim = task_dim
        self.intensive = intensive
        self.init_branch = init_branch if init_branch is not None else model_branch
        self.learning_rate = learning_rate
        self.stop_lr = stop_lr
        self.decay_steps = decay_steps
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.batch_size = batch_size
        self.loss_function = loss_function
        self.fitting_net_params = fitting_net_params
        self.fparam_dim = fparam_dim
        self.output_dir = output_dir
        self.save_freq = save_freq
        self.disp_freq = disp_freq

        # MFT-only parameters.
        self.aux_branch = aux_branch
        self.aux_prob = aux_prob
        self.type_map = type_map
        self.downstream_task_type = downstream_task_type
        self.aux_batch_size = aux_batch_size
        self.downstream_batch_size = downstream_batch_size

        if strategy == "mft":
            if not 0.0 <= float(aux_prob) <= 1.0:
                raise ValueError(
                    f"aux_prob must be in [0, 1] when strategy='mft'; got {aux_prob!r}."
                )
            if not isinstance(property_name, str) or not property_name.isidentifier():
                raise ValueError(
                    "property_name is required when strategy='mft' and must be a "
                    f"valid Python identifier; got {property_name!r}."
                )

        self._mft = None
        if self.type_map is None:
            self.type_map = []
        self._target_key = None
        self._task_dim = 1
        self.predictor = None  # sklearn object after fit()
        self._fitted = False
        self._model = None  # lazy-loaded descriptor model (cached)
        self._checkpoint_type_map = []  # set by _load_descriptor_model
        self._condition_manager = None

    def _load_descriptor_model(self) -> Any:
        """Load the chosen task once and use its element order for all systems."""
        from deepmd.infer import (
            DeepEval,
        )

        model = DeepEval(self.pretrained, head=self.model_branch)
        self._checkpoint_type_map = model.get_type_map()
        return model

    def _validate_type_map(
        self, user_type_map: list[str], systems: list[dpdata.System]
    ) -> None:
        """Raise DPADataError if any data element is not in the checkpoint type_map.

        The data type_map can be any subset of the checkpoint's type_map — order
        and contiguity are irrelevant. Local indices are remapped to checkpoint
        global indices in ``extract_features``.
        """
        ckpt = self._checkpoint_type_map
        if not ckpt:
            return  # checkpoint has no type_map metadata → skip

        ckpt_set = set(ckpt)

        def _check(candidate: list[str], source: str) -> None:
            unsupported = [e for e in candidate if e not in ckpt_set]
            if unsupported:
                ckpt_repr = (
                    f"{[*ckpt[:3], '...', *ckpt[-1:]]} ({len(ckpt)} elements)"
                    if len(ckpt) > 8
                    else str(ckpt)
                )
                raise DPADataError(
                    f"Element(s) in {source} not supported by this checkpoint.\n"
                    f"  Data type_map     : {candidate}\n"
                    f"  Checkpoint covers : {ckpt_repr}\n"
                    f"  Unsupported       : {unsupported}\n"
                    "Please re-convert your data with a supported element set."
                )

        if user_type_map:
            _check(user_type_map, "user-provided type_map")

        for system in systems:
            data_tm = _read_data_type_map(system)
            if data_tm:
                identifier = system.orig if hasattr(system, "orig") else "system"
                _check(data_tm, f"atom_names of {identifier}")

    def _remap_atom_types(
        self, atom_types: np.ndarray, system: dpdata.System
    ) -> np.ndarray:
        """Map local atom-type indices to checkpoint-global indices.

        ``atom_types`` are 0-based indices into the system's type_map.
        The model expects indices into the checkpoint's ``type_map``.
        """
        ckpt = self._checkpoint_type_map

        data_tm = _read_data_type_map(system) or list(self.type_map)

        identifier = system.orig if hasattr(system, "orig") else "system"

        if not data_tm:
            if ckpt and atom_types.size and int(atom_types.max()) >= len(ckpt):
                raise DPADataError(
                    f"No atom_names in system and no type_map provided, "
                    f"but atom type index {int(atom_types.max())} "
                    f"is out of range for the checkpoint type_map "
                    f"(size {len(ckpt)}). "
                    "Pass type_map=[...] to fit()."
                )
            return atom_types

        if not ckpt:
            return atom_types

        try:
            local_to_global = np.array(
                [ckpt.index(elem) for elem in data_tm],
                dtype=np.int64,
            )
        except ValueError as e:
            unsupported = [e for e in data_tm if e not in set(ckpt)]
            raise DPADataError(
                f"Element(s) in data type_map for {identifier!r} not "
                f"supported by this checkpoint.\n"
                f"  Data type_map : {data_tm}\n"
                f"  Unsupported   : {unsupported}"
            ) from e

        if atom_types.size and int(atom_types.max()) >= len(local_to_global):
            raise DPADataError(
                f"atom type index {int(atom_types.max())} in {identifier!r} "
                f"exceeds the data type_map size ({len(local_to_global)}). "
                "Check that type_map and atom_types are consistent."
            )

        return local_to_global[atom_types]

    def _extract_features_cached(self, systems: list[dpdata.System]) -> np.ndarray:
        """Read or compute the features of the requested structures."""
        from dpa_adapt.data.desc_cache import (
            _cache_dir,
            _cache_key,
        )

        try:
            key = _cache_key(
                systems,
                self.pretrained,
                self.model_branch,
                self.pooling,
                type_map=self.type_map,
            )
        except OSError as exc:
            _LOG.debug("Cannot identify the descriptor checkpoint: %s", exc)
            return self._extract_features(systems)

        path = _cache_dir() / f"{key}.npy"
        if path.is_file():
            try:
                return np.load(path)
            except (OSError, EOFError, ValueError) as exc:
                _LOG.warning("Cannot read descriptor cache %s: %s", path, exc)

        features = self._extract_features(systems)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, features)
        except OSError as exc:
            _LOG.warning("Cannot save descriptor cache %s: %s", path, exc)
        return features

    def _extract_features(self, systems: list[dpdata.System]) -> np.ndarray:
        """Pool atom descriptors with the sample standard deviation across atoms."""
        if self._model is None:
            self._model = self._load_descriptor_model()
        features = []
        for system in systems:
            coords, boxes, local_types = _load_npy_system(system)
            types = self._remap_atom_types(local_types, system)
            for frames, conditions in _descriptor_conditions(system, self._model):
                descriptor = self._model.eval_descriptor(
                    coords[frames],
                    None if boxes is None else boxes[frames],
                    types,
                    **conditions,
                )
                features.append(self._pool(descriptor))
        return np.concatenate(features, axis=0)

    def _pool(self, descriptor: np.ndarray) -> np.ndarray:
        if self.pooling == "sum":
            return descriptor.sum(axis=1)

        mean = descriptor.mean(axis=1)
        if self.pooling == "mean":
            return mean

        std = (
            descriptor.std(axis=1, ddof=1)
            if descriptor.shape[1] > 1
            else np.zeros_like(mean)
        )
        parts = [mean, std]
        if self.pooling == "mean+std+max+min":
            parts.extend((descriptor.max(axis=1), descriptor.min(axis=1)))
        return np.concatenate(parts, axis=-1)

    def _fit_training(
        self,
        train_data: str | list[str],
        valid_data: str | list[str] | None,
        type_map: list[str] | None,
    ) -> str:
        """Delegate to DPATrainer for single-task ``dp train``."""
        from dpa_adapt.trainer import (
            DPATrainer,
        )

        freeze = self.strategy == "frozen_head"
        trainer = DPATrainer(
            pretrained=self.pretrained,
            init_branch=self.init_branch,
            freeze_backbone=freeze,
            property_name=self.property_name,
            task_dim=self.task_dim,
            intensive=self.intensive,
            train_systems=train_data,
            valid_systems=valid_data,
            type_map=type_map,
            fitting_net_params=self.fitting_net_params,
            learning_rate=self.learning_rate,
            stop_lr=self.stop_lr,
            decay_steps=self.decay_steps if self.decay_steps is not None else 1000,
            warmup_steps=self.warmup_steps,
            max_steps=self.max_steps,
            batch_size=self.batch_size,
            loss_function=self.loss_function,
            fparam_dim=self.fparam_dim,
            seed=self.seed,
            output_dir=self.output_dir,
            save_freq=self.save_freq,
            disp_freq=self.disp_freq,
        )
        ckpt_path = trainer.fit()
        self.type_map = trainer.type_map or []
        self._fitted = True
        return ckpt_path

    def _run_training_predict(
        self, data: str | list[str], fmt: str | None = None
    ) -> DotDict:
        """Evaluate a single-task property checkpoint on DeePMD systems."""
        from dpa_adapt.evaluation import (
            evaluate_checkpoint,
            expand_systems,
            training_checkpoint,
        )

        if fmt is not None:
            raise ValueError(
                "fmt is not supported for frozen_head/finetune predict(). "
                "Provide deepmd/npy system directories."
            )
        return evaluate_checkpoint(
            training_checkpoint(self.output_dir), expand_systems(data, "data")
        )

    def fit(
        self,
        train_data: str | list[str],
        valid_data: str | list[str] | None = None,
        type_map: list[str] | None = None,
        target_key: str | list[str] | None = None,
        labels: np.ndarray | None = None,
        fmt: str | None = None,
        aux_data: str | list[str] | None = None,
    ) -> str | None:
        """Train the model.

        *frozen_sklearn* (default): extract descriptors, fit sklearn head.
        *frozen_head* / *finetune*: run ``dp train``.
        *mft*: multi-task fine-tuning (property head + force-field head).

        Parameters
        ----------
        train_data : str | list[str]
            Path(s) to deepmd/npy system directories.
        valid_data : str | list[str], optional
            Validation system directories.  Required for training paradigms;
            ignored by ``frozen_sklearn``.
        type_map : list[str], optional
            Element symbols.  Auto-inferred from the checkpoint and data
            ``type_map.raw`` when not provided.
        target_key : str, optional
            (frozen_sklearn) Label key, e.g. ``"energy"``.
        labels : np.ndarray, optional
            (frozen_sklearn) Pre-computed labels.
        fmt : str, optional
            Reserved for future format support.
        aux_data : str | list[str], optional
            (mft only) Auxiliary training system directories.  Required when
            ``strategy='mft'``; must be absent otherwise.
        """
        if self.strategy == "frozen_sklearn":
            return self._fit_sklearn(train_data, type_map, target_key, labels, fmt)

        if self.strategy == "mft":
            if aux_data is None:
                raise ValueError(
                    "strategy='mft' requires aux_data. "
                    "Provide auxiliary system directories for the force-field head."
                )
            if type_map is not None:
                self.type_map = type_map
                if self._mft is not None:
                    self._mft.type_map = type_map
            return self._fit_mft(train_data, aux_data, valid_data)

        # ---- single-task training paradigms ----
        if aux_data is not None:
            raise ValueError(
                f"aux_data is only valid when strategy='mft'; "
                f"got strategy={self.strategy!r}."
            )

        if type_map is None:
            type_map = self.type_map or None
        return self._fit_training(train_data, valid_data, type_map)

    def _fit_mft(
        self,
        train_data: str | list[str],
        aux_data: str | list[str],
        valid_data: str | list[str] | None = None,
    ) -> str:
        """Delegate to MFTFineTuner for multi-task fine-tuning."""
        mft = self._ensure_mft()
        mft.fit(train_data=train_data, aux_data=aux_data, valid_data=valid_data)
        self._fitted = True
        return self.output_dir

    def _ensure_mft(self) -> Any:
        """Create the MFT delegate on first use."""
        from dpa_adapt.mft import (
            MFTFineTuner,
        )

        if self._mft is None:
            self._mft = MFTFineTuner(
                pretrained=self.pretrained,
                aux_branch=self.aux_branch,
                aux_prob=self.aux_prob,
                type_map=self.type_map or None,
                fitting_net_params=self.fitting_net_params,
                downstream_task_type=self.downstream_task_type,
                property_name=self.property_name,
                task_dim=self.task_dim,
                intensive=self.intensive,
                learning_rate=self.learning_rate,
                stop_lr=self.stop_lr,
                decay_steps=self.decay_steps,
                warmup_steps=self.warmup_steps,
                max_steps=self.max_steps,
                batch_size=self.batch_size,
                aux_batch_size=self.aux_batch_size,
                downstream_batch_size=self.downstream_batch_size,
                seed=self.seed,
                fparam_dim=self.fparam_dim,
                output_dir=self.output_dir,
                save_freq=self.save_freq,
                disp_freq=self.disp_freq,
            )
        return self._mft

    def _fit_sklearn(
        self,
        data: str | list[str],
        type_map: list[str] | None = None,
        target_key: str | list[str] | None = None,
        labels: np.ndarray | None = None,
        fmt: str | None = None,
    ) -> None:
        """Fit a scikit-learn regressor on pooled and conditioned features."""
        if target_key is not None and labels is not None:
            raise ValueError(
                "target_key and labels are mutually exclusive; provide only one."
            )
        if target_key is None and labels is None:
            raise ValueError("Either target_key or labels must be provided.")

        self.type_map = type_map or self.type_map
        self._target_key = target_key if target_key is not None else "property"

        systems = load_data(data, fmt=fmt)
        if self._model is None:
            self._model = self._load_descriptor_model()
        self._validate_type_map(type_map or [], systems)

        features = self._extract_features_cached(systems)

        self._condition_manager = None
        if self.fparam_dim > 0:
            conditions = _read_fparam_from_systems(
                systems,
                expected_dim=self.fparam_dim,
            )
            self._condition_manager = ConditionManager()
            X_cond = self._condition_manager.fit_transform(conditions)
            features = np.concatenate([features, X_cond], axis=1)

        if labels is not None:
            y = np.asarray(labels)
        else:
            y = _load_labels(systems, self._target_key)

        self._task_dim = 1 if y.ndim == 1 else y.shape[-1]
        y_flat = y.ravel() if self._task_dim == 1 else y

        from sklearn.pipeline import (
            make_pipeline,
        )
        from sklearn.preprocessing import (
            StandardScaler,
        )

        from dpa_adapt.utils.sklearn_heads import (
            build_sklearn_head,
        )

        head = build_sklearn_head(
            self._predictor_type,
            seed=self.seed,
            n_outputs=self._task_dim,
        )
        self.predictor = make_pipeline(StandardScaler(), head)
        self.predictor.fit(features, y_flat)
        self._fitted = True

    def predict(self, data: str | list[str], fmt: str | None = None) -> DotDict:
        """
        Predict with the adapted model.

        ``frozen_sklearn`` extracts features and runs the fitted sklearn
        predictor. Training strategies evaluate the selected property head
        directly on the training checkpoint.

        Parameters
        ----------
        data : str | list[str]
            Path(s) to deepmd/npy system directories.
        fmt : str, optional
            Reserved for future format support.

        Returns
        -------
        DotDict
            ``predictions`` : np.ndarray, shape (n_frames, task_dim)
        """
        if self.strategy in {"frozen_head", "finetune"}:
            return self._run_training_predict(data, fmt=fmt)
        if self.strategy == "mft":
            if fmt is not None:
                raise ValueError(
                    "fmt is not supported for mft predict(); "
                    "provide deepmd/npy system directories."
                )
            return self._ensure_mft().predict(data)

        if not self._fitted:
            raise RuntimeError(
                "predict() was called before fit(). Train the model with fit() first."
            )

        systems = load_data(data, fmt=fmt)
        features = self._extract_features(systems)

        if self._condition_manager is not None:
            try:
                conditions = _read_fparam_from_systems(
                    systems,
                    expected_dim=self.fparam_dim if self.fparam_dim > 0 else None,
                )
            except DPAConditionError as e:
                raise DPAConditionError(
                    "This model was fit with fparam but set.*/fparam.npy "
                    f"could not be read from the prediction data: {e}"
                ) from e
            X_cond = self._condition_manager.transform(conditions)
            features = np.concatenate([features, X_cond], axis=1)

        raw = self.predictor.predict(features)
        predictions = np.asarray(raw).reshape(-1, self._task_dim)
        return DotDict({"predictions": predictions})

    def evaluate(self, data: str | list[str], fmt: str | None = None) -> DotDict:
        """
        Predict on ``data`` and compute evaluation metrics against stored labels.

        Parameters
        ----------
        data : str | list[str]
            Path(s) to deepmd/npy system directories with label files.
        fmt : str, optional
            Reserved for future format support.

        Returns
        -------
        DotDict
            mae, rmse, r2 : float
            predictions   : np.ndarray, shape (n_frames, task_dim)
            labels        : np.ndarray, shape (n_frames, task_dim)
        """
        if self.strategy == "mft":
            if fmt is not None:
                raise ValueError(
                    "fmt is not supported for mft evaluate(). "
                    "Provide deepmd/npy system directories."
                )
            result = self._ensure_mft().evaluate(data)
        else:
            result = self.predict(data, fmt=fmt)

        predictions = result.predictions
        if self.strategy != "frozen_sklearn":
            labels = result.labels
            ss_res = np.sum((predictions - labels) ** 2)
            ss_tot = np.sum((labels - labels.mean()) ** 2)
            result["r2"] = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
            return result

        systems = load_data(data, fmt=fmt)
        labels = _load_labels(systems, self._target_key)
        labels = labels.reshape(predictions.shape)

        if predictions.shape != labels.shape:
            raise DPADataError(
                f"Shape mismatch: predictions {predictions.shape} vs "
                f"labels {labels.shape}."
            )

        err = predictions - labels
        if isinstance(self._target_key, list):
            # Per-property metrics
            keys = self._target_key
            mae, rmse, r2 = {}, {}, {}
            for i, key in enumerate(keys):
                e_i = err[:, i]
                mae[key] = float(np.mean(np.abs(e_i)))
                rmse[key] = float(np.sqrt(np.mean(e_i**2)))
                ss_res_i = np.sum(e_i**2)
                ss_tot_i = np.sum((labels[:, i] - labels[:, i].mean()) ** 2)
                r2[key] = (
                    float(1.0 - ss_res_i / ss_tot_i) if ss_tot_i > 0 else float("nan")
                )
        else:
            mae = float(np.mean(np.abs(err)))
            rmse = float(np.sqrt(np.mean(err**2)))
            ss_res = np.sum(err**2)
            ss_tot = np.sum((labels - labels.mean()) ** 2)
            r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")

        return DotDict(
            {
                "mae": mae,
                "rmse": rmse,
                "r2": r2,
                "predictions": predictions,
                "labels": labels,
            }
        )

    def freeze(self, output_path: str | None = None) -> str:
        """Save a predictor bundle or export the fitted DeePMD task.

        Parameters
        ----------
        output_path : str, optional
            Path to the scikit-learn bundle (default ``frozen_model.pth``) or
            exported DeePMD model (default ``frozen_model.pte``).

        Returns
        -------
        str
            Path to the saved file.
        """
        if not self._fitted:
            raise RuntimeError(
                "freeze() was called before fit(). Train the model with fit() first."
            )

        if self.strategy != "frozen_sklearn":
            from deepmd.pt_expt.entrypoints.main import (
                freeze,
            )
            from dpa_adapt.evaluation import (
                training_checkpoint,
            )

            path = Path(output_path or "frozen_model.pte").absolute()
            if path.suffix not in {".pte", ".pt2"}:
                raise ValueError("Use a .pte or .pt2 output path for a DeePMD model.")
            path.parent.mkdir(parents=True, exist_ok=True)
            if self.strategy == "mft":
                mft = self._ensure_mft()
                checkpoint, head = mft.checkpoint(), mft.downstream_head
            else:
                checkpoint, head = training_checkpoint(self.output_dir), None
            freeze(checkpoint, output=str(path), head=head)
            return str(path)

        if self.predictor is None:
            raise RuntimeError(
                "freeze() expected a fitted sklearn predictor, but none was found."
            )

        bundle = {
            "format_version": 1,
            "pretrained": self.pretrained,
            "model_branch": self.model_branch,
            "predictor": self.predictor,
            "target_key": self._target_key,
            "type_map": self.type_map,
            "task_dim": self._task_dim,
            "predictor_type": self._predictor_type,
            "pooling": self.pooling,
            "condition_manager": self._condition_manager,
            "fparam_dim": self.fparam_dim,
        }

        output_path = str(output_path or "frozen_model.pth")
        validate_predictor_path(output_path)
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        import torch

        torch.save(bundle, output_path)
        _LOG.info("Predictor bundle saved to %s", output_path)
        return output_path
