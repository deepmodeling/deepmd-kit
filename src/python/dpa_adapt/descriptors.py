# SPDX-License-Identifier: LGPL-3.0-or-later
"""Pool a selected checkpoint's atomic features for downstream regressors."""

from __future__ import (
    annotations,
)

import hashlib
import logging
from contextlib import (
    closing,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
)

import numpy as np

from deepmd.pretrained import (
    resolve_model_path,
)
from dpa_adapt._validation import (
    _CONDITION_FIELDS,
    check_target_conditions,
    validate_pooling,
)
from dpa_adapt.data.desc_cache import (
    descriptor_key,
    descriptor_path,
    save_descriptors,
)
from dpa_adapt.data.errors import (
    DPADataError,
)
from dpa_adapt.data.loader import (
    _DataInput,
    _descriptor_conditions,
    frame_parameters,
    load_data,
    system_inputs,
)
from dpa_adapt.data.type_map import (
    data_type_map,
    remap_atom_types,
)

if TYPE_CHECKING:
    import dpdata

    from deepmd.infer import (
        DeepEval,
    )
    from dpa_adapt.conditions import (
        ConditionManager,
    )

_LOG = logging.getLogger(__name__)


class DescriptorExtractor:
    """Reuse a single inference session for all systems with the same task."""

    def __init__(
        self,
        pretrained: str | Path,
        model_branch: str | None,
        pooling: str,
        type_map: list[str] | None = None,
    ) -> None:
        validate_pooling(pooling)
        self.pretrained = resolve_model_path(pretrained)
        self.model_branch = model_branch
        self.pooling = pooling
        self.type_map = list(type_map) if type_map is not None else None
        self._model: DeepEval | None = None
        self._key: str | None = None
        self.checkpoint_digest: str | None = None

    def bind_checkpoint(self, expected: str | None = None) -> str:
        """Pin a fitted predictor to its resolved backbone and verify its contents."""
        if self.checkpoint_digest is None:
            self.pretrained = str(Path(self.pretrained).resolve(strict=True))
        key = descriptor_key(
            self.pretrained, self.model_branch, self.pooling, self.type_map
        )
        if self.checkpoint_digest is not None and self._key == key:
            return key
        with open(self.pretrained, "rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if expected is not None and digest != expected:
            raise DPADataError(
                f"Checkpoint {self.pretrained} differs from the predictor's fitted backbone."
            )
        self.checkpoint_digest = digest
        self._key = key
        return key

    def close(self) -> None:
        if self._model is not None:
            self._model.close()
            self._model = None

    def condition_keys(self) -> frozenset[str]:
        """Return condition columns consumed by descriptor extraction."""
        from deepmd.infer import (
            DeepEval,
        )

        if self._model is None:
            self._model = DeepEval(Path(self.pretrained), head=self.model_branch)
        keys = set()
        if self._model.get_dim_fparam() > 0:
            keys.add("fparam")
        if self._model.get_dim_aparam() > 0:
            keys.add("aparam")
        if self._model.has_chg_spin_ebd():
            keys.add("charge_spin")
        return frozenset(keys)

    def check_target_keys(
        self,
        target_key: str | list[str] | None,
        *,
        fparam_dim: int = 0,
        has_condition_manager: bool = False,
    ) -> None:
        """Reject any supervised target that overlaps an active input condition."""
        if target_key is None:
            return
        keys = [target_key] if isinstance(target_key, str) else target_key
        selected: set[str] = set()
        if fparam_dim > 0 or has_condition_manager:
            selected.add("fparam")
        check_target_conditions(target_key, selected)
        if any(
            isinstance(key, str) and key.casefold() in _CONDITION_FIELDS for key in keys
        ):
            check_target_conditions(target_key, self.condition_keys())

    def _compute(self, system: dpdata.System) -> np.ndarray:
        from deepmd.infer import (
            DeepEval,
        )

        if self._model is None:
            self._model = DeepEval(Path(self.pretrained), head=self.model_branch)
        model = self._model
        coords, boxes, local = system_inputs(system)
        types = remap_atom_types(
            local, data_type_map(system), model.get_type_map(), self.type_map
        )
        features = []
        for frames, conditions in _descriptor_conditions(system, model):
            species = types[frames] if types.ndim == 2 else types
            descriptor = model.eval_descriptor(
                coords[frames],
                None if boxes is None else boxes[frames],
                species,
                **conditions,
            )
            if np.any(species < 0):
                # Virtual sites contribute neither values nor counts, including
                # for extrema and the sample standard deviation.
                valid = np.broadcast_to(species >= 0, descriptor.shape[:2])
                if not valid.any(axis=1).all():
                    raise DPADataError("Each frame must contain a real atom.")
                features.extend(
                    self._pool(row[None, mask])
                    for row, mask in zip(descriptor, valid, strict=True)
                )
            else:
                features.append(self._pool(descriptor))
            del descriptor
        return features[0] if len(features) == 1 else np.concatenate(features)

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

    def _cache_key(self) -> str:
        if self.checkpoint_digest is not None:
            return self.bind_checkpoint(self.checkpoint_digest)
        key = descriptor_key(
            self.pretrained, self.model_branch, self.pooling, self.type_map
        )
        if self._key != key:
            self.close()
            self._key = key
        return key

    def _cached(
        self, system: dpdata.System, path: Path, *, required_on_disk: bool = False
    ) -> np.ndarray:
        if path.is_file():
            try:
                # Cross-validation reads each fold lazily. Mapping the array
                # checks its header and extent without loading its feature rows.
                return np.load(path, mmap_mode="r" if required_on_disk else None)
            except (OSError, EOFError, ValueError) as exc:
                _LOG.warning("Cannot read descriptor cache %s: %s", path, exc)

        features = self._compute(system)
        try:
            save_descriptors(path, features)
        except OSError as exc:
            if required_on_disk:
                raise
            _LOG.warning("Cannot save descriptor cache %s: %s", path, exc)
        return features

    def ensure_cached(self, systems: list[dpdata.System]) -> list[Path]:
        """Return readable cache paths in system order, writing missing arrays."""
        key = self._cache_key()
        paths = []
        for system in systems:
            path = descriptor_path(system, key)
            self._cached(system, path, required_on_disk=True)
            paths.append(path)
        return paths

    def extract(
        self, systems: list[dpdata.System], *, cache: bool = True
    ) -> np.ndarray:
        """Return pooled features in request order, including repeated systems."""
        key = None
        if cache:
            try:
                key = self._cache_key()
            except OSError as exc:
                if self.checkpoint_digest is not None:
                    raise
                _LOG.debug("Cannot identify the descriptor checkpoint: %s", exc)
        features = [
            self._cached(system, descriptor_path(system, key))
            if key is not None
            else self._compute(system)
            for system in systems
        ]
        return features[0] if len(features) == 1 else np.concatenate(features)


def regression_features(
    features: np.ndarray,
    systems: list[dpdata.System],
    fparam_dim: int,
    conditions: ConditionManager | None = None,
) -> np.ndarray:
    """Append frame conditions in the same order for fitting and prediction."""
    if not fparam_dim and conditions is None:
        return features
    context = frame_parameters(systems, fparam_dim)
    if conditions is not None:
        # A bundled manager defines its own named column order and scaling.
        context = conditions.transform(
            {f"fparam_{i}": col for i, col in enumerate(context.T)}
        )
    return np.column_stack((features, context))


def cache_descriptors(
    systems: list[dpdata.System],
    pretrained: str,
    model_branch: str | None = None,
    pooling: str = "mean",
    type_map: list[str] | None = None,
) -> list[Path]:
    """Materialize pooled features for lazy per-fold reads, then release the session."""
    reader = DescriptorExtractor(pretrained, model_branch, pooling, type_map)
    with closing(reader):
        return reader.ensure_cached(systems)


def extract_descriptors(
    data: _DataInput,
    pretrained: str,
    model_branch: str | None = None,
    pooling: str = "mean",
    cache: bool = True,
    type_map: list[str] | None = None,
) -> np.ndarray:
    """
    Extract pooled DPA descriptors for one or more deepmd/npy systems.

    Parameters
    ----------
    data : str, Path, dpdata.System or list
        DeePMD system directories or loaded systems in the desired frame order.
    pretrained : str
        Path to the pretrained DPA checkpoint (.pt).
    model_branch : str, optional
        Task name or alias for a multi-task checkpoint.
    pooling : str
        Pooling strategy. One of ``"mean"``, ``"sum"``, ``"mean+std"``,
        ``"mean+std+max+min"``.
    cache : bool
        Cache descriptors by geometry, species, conditions, checkpoint,
        branch and pooling method.
    type_map : list[str], optional
        Element order for systems without element names.

    Returns
    -------
    np.ndarray
        Pooled descriptor features, shape ``(n_frames_total, feat_dim)``.
        ``feat_dim`` depends on the pooling strategy.
    """
    reader = DescriptorExtractor(pretrained, model_branch, pooling, type_map)
    with closing(reader):
        return reader.extract(load_data(data), cache=cache)
