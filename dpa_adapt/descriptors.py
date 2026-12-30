# SPDX-License-Identifier: LGPL-3.0-or-later
"""Pool a selected checkpoint's atomic features for downstream regressors."""

from __future__ import (
    annotations,
)

import logging
from contextlib import (
    closing,
)
from typing import (
    TYPE_CHECKING,
)

import numpy as np

from deepmd.pretrained.registry import (
    resolve_model_source,
)
from dpa_adapt._validation import (
    validate_pooling,
)
from dpa_adapt.conditions import (
    DPAConditionError,
)
from dpa_adapt.data.desc_cache import (
    descriptor_path,
)
from dpa_adapt.data.loader import (
    _condition_batches,
    _DataInput,
    _descriptor_conditions,
    _get_source,
    load_data,
    system_inputs,
)
from dpa_adapt.data.type_map import (
    remap_atom_types,
)

if TYPE_CHECKING:
    from pathlib import (
        Path,
    )

    import dpdata

    from deepmd.infer import (
        DeepEval,
    )
    from dpa_adapt.conditions import (
        ConditionManager,
    )

_LOG = logging.getLogger(__name__)


def frame_parameters(systems: list[dpdata.System], width: int) -> dict[str, np.ndarray]:
    """Read a complete set of frame conditions for a fitted regressor."""
    rows = []
    for index, system in enumerate(systems):
        source = _get_source(system) or f"system {index}"
        for frames, batch in _condition_batches(system, ("fparam",)):
            values = batch.get("fparam")
            count = frames.stop - frames.start
            if values is None:
                raise DPAConditionError(
                    f"A fit with fparam requires fparam.npy in {source} for "
                    f"frames {frames.start}:{frames.stop}."
                )
            if (
                values.ndim != 2
                or len(values) != count
                or (width and values.shape[1] != width)
            ):
                raise DPAConditionError(
                    f"fparam.npy in {source} has shape {values.shape}, expected "
                    f"({count}, {width or 'fparam_dim'})."
                )
            rows.append(values)
    return {f"fparam_{i}": col for i, col in enumerate(np.concatenate(rows).T)}


class DescriptorExtractor:
    """Reuse a single inference session for all systems with the same task."""

    def __init__(
        self,
        pretrained: str,
        model_branch: str | None,
        pooling: str,
        type_map: list[str] | None = None,
    ) -> None:
        validate_pooling(pooling)
        self.pretrained = resolve_model_source(str(pretrained))
        self.model_branch = model_branch
        self.pooling = pooling
        self.type_map = type_map
        self._model: DeepEval | None = None

    def close(self) -> None:
        if self._model is not None:
            self._model.close()
            self._model = None

    def _compute(self, system: dpdata.System) -> np.ndarray:
        from deepmd.infer import (
            DeepEval,
        )

        if self._model is None:
            self._model = DeepEval(self.pretrained, head=self.model_branch)
        model = self._model
        coords, boxes, local = system_inputs(system)
        types = remap_atom_types(local, system, model.get_type_map(), self.type_map)
        features = []
        for frames, conditions in _descriptor_conditions(system, model):
            descriptor = model.eval_descriptor(
                coords[frames],
                None if boxes is None else boxes[frames],
                types,
                **conditions,
            )
            features.append(self._pool(descriptor))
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

    def _path(self, system: dpdata.System) -> Path:
        return descriptor_path(
            system, self.pretrained, self.model_branch, self.pooling, self.type_map
        )

    def _cached(self, system: dpdata.System) -> np.ndarray:
        try:
            path = self._path(system)
        except OSError as exc:
            _LOG.debug("Cannot identify the descriptor checkpoint: %s", exc)
            return self._compute(system)
        if path.is_file():
            try:
                return np.load(path)
            except (OSError, EOFError, ValueError) as exc:
                _LOG.warning("Cannot read descriptor cache %s: %s", path, exc)

        features = self._compute(system)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, features)
        except OSError as exc:
            _LOG.warning("Cannot save descriptor cache %s: %s", path, exc)
        return features

    def extract(
        self, systems: list[dpdata.System], *, cache: bool = True
    ) -> np.ndarray:
        """Return pooled features in request order, including repeated systems."""
        compute = self._cached if cache else self._compute
        if len(systems) == 1:
            return compute(systems[0])
        return np.concatenate([compute(system) for system in systems])

    def transform(
        self,
        systems: list[dpdata.System],
        conditions: ConditionManager | None,
        fparam_dim: int,
    ) -> np.ndarray:
        """Apply the same feature transform to prediction and committee inputs."""
        features = self.extract(systems, cache=False)
        if conditions is None:
            return features
        context = conditions.transform(frame_parameters(systems, fparam_dim))
        return np.concatenate([features, context], axis=1)


def cache_descriptors(
    systems: list[dpdata.System],
    pretrained: str,
    model_branch: str | None = None,
    pooling: str = "mean",
    type_map: list[str] | None = None,
) -> list[Path]:
    """Materialize missing descriptors for lazy, per-fold reads."""
    paths = []
    reader = DescriptorExtractor(pretrained, model_branch, pooling, type_map)
    with closing(reader):
        for system in systems:
            path = reader._path(system)
            if not path.is_file():
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, reader._compute(system))
            paths.append(path)
    return paths


def extract_descriptors(
    data: _DataInput,
    pretrained: str,
    model_branch: str | None = None,
    pooling: str = "mean",
    cache: bool = True,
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

    Returns
    -------
    np.ndarray
        Pooled descriptor features, shape ``(n_frames_total, feat_dim)``.
        ``feat_dim`` depends on the pooling strategy.
    """
    with closing(DescriptorExtractor(pretrained, model_branch, pooling)) as reader:
        return reader.extract(load_data(data), cache=cache)
