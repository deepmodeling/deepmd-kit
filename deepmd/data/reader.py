#!/usr/bin/env python3

# SPDX-License-Identifier: LGPL-3.0-or-later
import bisect
import copy
import functools
import hashlib
import logging
from collections.abc import (
    Iterator,
)
from typing import (
    Any,
)

import numpy as np

from deepmd.data.columns import (
    SetColumns,
    SetRows,
    assemble_rows,
    column_path,
    frame_count,
    grid_extent,
)
from deepmd.data.fields import (
    DataRequirementItem,
    DataRequirementSourcePolicy,
    atomic_source_names,
    availability_requirement_keys,
    canonical_data_key,
    frame_major_extent,
    frame_type_counts,
)
from deepmd.data.sampling import (
    FrameSelection,
    shuffled_rows,
)
from deepmd.env import (
    GLOBAL_ENER_FLOAT_PRECISION,
    GLOBAL_NP_FLOAT_PRECISION,
)
from deepmd.utils import random as dp_random
from deepmd.utils.path import (
    DPPath,
)

log = logging.getLogger(__name__)

# Bound both HDF5 point-selection work and decoded storage per active set.
_MAX_BLOCK_FRAMES = 128
_MAX_BLOCK_BYTES = 1 << 20


class DeepmdData:
    """Read a system of NumPy or HDF5 sets with a shared field layout.

    Parameters
    ----------
    sys_path
            Path to the data system
    set_prefix
            Prefix for the directories of different sets
    shuffle_test
            If the test data are shuffled
    type_map
            Gives the name of different atom types
    optional_type_map
            If the type_map.raw in each system is optional
    modifier
            Data modifier that has the method `modify_data`
    trn_all_set
            [DEPRECATED] Deprecated. Now all sets are trained and tested.
    sort_atoms : bool
            Sort atoms by atom types. Required to enable when the data is directly fed to
            descriptors except mixed types.
    """

    def __init__(
        self,
        sys_path: str,
        set_prefix: str = "set",
        shuffle_test: bool = True,
        type_map: list[str] | None = None,
        optional_type_map: bool = True,
        modifier: Any | None = None,
        trn_all_set: bool = False,
        sort_atoms: bool = True,
    ) -> None:
        """Constructor."""
        root = DPPath(sys_path)
        if not root.is_dir():
            raise FileNotFoundError(f"System {sys_path} is not found!")
        self.dirs = root.glob(set_prefix + ".*")
        if not len(self.dirs):
            raise FileNotFoundError(f"No {set_prefix}.* is found in {sys_path}")
        self.dirs.sort()
        # check mix_type format
        error_format_msg = "if one of the set is of mixed_type format, then all of the sets in this system should be of mixed_type format!"
        self.mixed_type = self._check_mode(self.dirs[0])
        for set_item in self.dirs[1:]:
            assert self._check_mode(set_item) == self.mixed_type, error_format_msg
        # load atom type
        self.atom_type = self._load_type(root)
        self.natoms = len(self.atom_type)
        # load atom type map
        self.type_map = self._load_type_map(root)
        assert optional_type_map or self.type_map is not None, (
            f"System {sys_path} must have type_map.raw in this mode! "
        )
        if self.type_map is not None:
            assert len(self.type_map) >= max(self.atom_type) + 1
        # check pbc
        self.pbc = self._check_pbc(root)
        # enforce type_map if necessary
        self.enforce_type_map = False
        if type_map is not None and self.type_map is not None and len(type_map):
            missing_elements = [elem for elem in self.type_map if elem not in type_map]
            if missing_elements:
                raise ValueError(
                    f"Elements {missing_elements} are not present in the provided `type_map`."
                )
            if not self.mixed_type:
                old_to_new_type_idx = np.array(
                    [type_map.index(name) for name in self.type_map], dtype=np.int32
                )
                self.atom_type = old_to_new_type_idx[self.atom_type].astype(np.int32)
            else:
                self.enforce_type_map = True
                sorter = np.argsort(type_map)
                self.type_idx_map = np.empty(len(self.type_map) + 1, dtype=np.int32)
                self.type_idx_map[:-1] = sorter[
                    np.searchsorted(type_map, self.type_map, sorter=sorter)
                ]
                self.type_idx_map[-1] = -1  # Virtual atom.
            self.type_map = type_map
        # Unnamed mixed systems index the model map; their type.raw contains
        # only placeholders. Non-mixed systems retain their own numeric domain,
        # which can include the virtual atom types of a spin model.
        self._model_ntypes = len(type_map or ())
        if self.mixed_type and self.type_map is None and not self._model_ntypes:
            raise RuntimeError("mixed_type format must have type_map!")
        # make idx map
        self.sort_atoms = sort_atoms
        self.idx_map = self._make_idx_map(self.atom_type)
        self.data_dict = {}
        # add box and coord
        self.add("box", 9, must=self.pbc)
        self.add("coord", 3, atomic=True, must=True)
        # the training times of each frame
        self.add("numb_copy", 1, default=1, dtype=int, source_policy="default")
        # set counters
        self.set_count = 0
        self.iterator = 0
        self._batch_set_size = 0
        self._batch_shuffle_state = None
        self.shuffle_test = shuffle_test
        # set modifier
        self.modifier = modifier
        self._set_sizes = {path: frame_count(path) for path in self.dirs}
        self.prefix_sum = np.cumsum(list(self._set_sizes.values())).tolist()
        self.nframes = self.prefix_sum[-1]

        self.use_modifier_cache = True
        if self.modifier is not None:
            if hasattr(self.modifier, "use_cache"):
                self.use_modifier_cache = self.modifier.use_cache
            # Cache for modified frames when use_modifier_cache is True
            self._modified_frame_cache = {}

    def add(
        self,
        key: str,
        ndof: int,
        atomic: bool = False,
        must: bool = False,
        high_prec: bool = False,
        type_sel: list[int] | None = None,
        repeat: int = 1,
        default: float = 0.0,
        dtype: np.dtype | None = None,
        output_natoms_for_type_sel: bool = False,
        special_shape: str | None = None,
        source_policy: DataRequirementSourcePolicy = "tracked",
    ) -> "DeepmdData":
        """Add a data item that to be loaded.

        Parameters
        ----------
        key
            The key of the item. The corresponding data is stored in `sys_path/set.*/key.npy`
        ndof
            The number of dof
        atomic
            The item is an atomic property.
            If False, the size of the data should be nframes x ndof
            If True, the size of data should be nframes x natoms x ndof
        must
            The data file `sys_path/set.*/key.npy` must exist.
            Optional tracked fields report missing data through ``find_<key>``.
        high_prec
            Load the data and store in float64, otherwise in float32
        type_sel
            Select certain type of atoms
        repeat
            Each component is repeated consecutively along the last axis.
        default : float, default=0.
            default value of data
        dtype : np.dtype, optional
            the dtype of data, overwrites `high_prec` if provided
        output_natoms_for_type_sel : bool, optional
            if True and type_sel is True, the atomic dimension will be natoms instead of nsel
        special_shape : str, optional
            Name of a loader-defined non-standard shape contract. ``"hessian"``
            stores one full-frame ``(3 * natoms) x (3 * natoms)`` matrix per frame.
            ``"frame_major"`` stores one variable-length ``(npoints, ndof)``
            array per frame (e.g. grid/density), kept as a frame-major
            ``(nframes, npoints, ndof)`` tensor without any natoms reshaping.
        source_policy
            Availability policy of the field, as in ``DataRequirementItem``.
        """
        requirement = DataRequirementItem(
            key,
            ndof,
            atomic=atomic,
            must=must,
            high_prec=high_prec,
            type_sel=type_sel,
            repeat=repeat,
            default=default,
            dtype=dtype,
            output_natoms_for_type_sel=output_natoms_for_type_sel,
            special_shape=special_shape,
            source_policy=source_policy,
        )
        self.add_data_requirements([requirement])
        return self

    def add_data_requirements(self, requirements: list[DataRequirementItem]) -> None:
        """Register source fields without mutating the caller's requirements."""
        for item in requirements:
            options = item.dict.copy()
            key = canonical_data_key(options.pop("key"), atomic=item.atomic)
            if key == "pair_margin":
                options["source_policy"] = "derived"
            elif item.source_policy == "derived":
                raise ValueError(f"Unknown derived field {key!r}")
            options["reduce"] = None
            self.data_dict[key] = options
        self._bind_columns()

    def reduce(self, key_out: str, key_in: str) -> "DeepmdData":
        """Generate a new item from the reduction of another atom.

        Parameters
        ----------
        key_out
            The name of the reduced item
        key_in
            The name of the data item to be reduced
        """
        assert key_in in self.data_dict, "cannot find input key"
        assert self.data_dict[key_in]["atomic"], "reduced property should be atomic"
        assert key_out not in self.data_dict, "output key should not have been added"
        assert self.data_dict[key_in]["repeat"] == 1, (
            "reduced properties should not have been repeated"
        )

        self.data_dict[key_out] = {
            "ndof": self.data_dict[key_in]["ndof"],
            "atomic": False,
            "must": True,
            "high_prec": True,
            "type_sel": None,
            "repeat": 1,
            "reduce": key_in,
        }
        self._bind_columns()
        return self

    def _bind_columns(self) -> None:
        """Bind source filenames and discard arrays for stale requirements."""
        self._column_names: dict[str, tuple[str, ...]] = {
            key: (key, source)
            for source, key in atomic_source_names(self.data_dict).items()
            if key != source
        }
        # The system's boundary condition determines cell availability across
        # all sets. A nonperiodic batch retains only the zero placeholder.
        if not self.pbc and not self.data_dict["box"]["must"]:
            self._column_names["box"] = ()
        # A compact type selection can have a different width in each frame.
        # Only the rows requested together must share one output shape.
        self._compact_mixed = self.mixed_type and any(
            field["atomic"]
            and field["type_sel"] is not None
            and not field["output_natoms_for_type_sel"]
            for field in self.data_dict.values()
        )
        for key in (
            "batch_set",
            "_batch_columns",
            "_batch_indices",
            "_batch_block",
            "test_set",
            "_test_rows",
            "_sampling_set_nframes",
        ):
            self.__dict__.pop(key, None)
        if hasattr(self, "_modified_frame_cache"):
            self._modified_frame_cache.clear()

    def get_data_dict(self) -> dict:
        """Get the `data_dict`."""
        return self.data_dict

    def check_batch_size(self, batch_size: int) -> tuple[DPPath, int] | None:
        """Return the first set smaller than a batch, if any."""
        for directory, size in self._set_sizes.items():
            if size < batch_size:
                return directory, size
        return None

    def check_test_size(self, test_size: int) -> tuple[DPPath, int] | None:
        """Return the first set smaller than the requested test size, if any."""
        return self.check_batch_size(test_size)

    def get_item_torch(
        self,
        index: int,
        num_worker: int = 1,
    ) -> dict:
        """Return the PyTorch loader frame at a system-wide index."""
        return self.get_single_frame(index, num_worker)

    def get_item_paddle(
        self,
        index: int,
        num_worker: int = 1,
    ) -> dict:
        """Return the Paddle loader frame at a system-wide index."""
        return self.get_single_frame(index, num_worker)

    def _columns(self, directory: DPPath) -> SetColumns:
        return SetColumns(directory, self._set_sizes[directory], self._column_names)

    def _copy_counts(self, directory: DPPath) -> np.ndarray:
        source = SetRows(self._columns(directory))
        _, copies = source.field(
            "numb_copy", self.data_dict["numb_copy"], self.atom_type, self.idx_map
        )
        return copies.ravel()

    @functools.cached_property
    def _sampling_set_nframes(self) -> np.ndarray:
        """Count frames in each set after its on-disk copy weights are applied."""
        return np.asarray(
            [self._copy_counts(path).sum() for path in self.dirs], dtype=np.int64
        )

    def _sampling_batches(self, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
        """Return nonempty set sizes and their draw counts after copy expansion."""
        sizes = self._sampling_set_nframes
        sizes = sizes[sizes > 0]
        return sizes, np.maximum(1, sizes // batch_size)

    def get_sampling_pass_length(self, batch_size: int) -> int:
        """Count actual draws in one pass, excluding sets with zero copies."""
        _, counts = self._sampling_batches(batch_size)
        return int(counts.sum())

    def get_mean_batch_nframes(self, batch_size: int) -> float:
        """Return the initial pass's mean batch size, including undersized sets.

        A set smaller than one batch is returned whole. Larger sets drop their
        short tail, as in :meth:`get_batch`. Copy weights are applied before
        counting batches.
        """
        sizes, counts = self._sampling_batches(batch_size)
        if not sizes.size:
            return 0.0
        return float(np.dot(counts, np.minimum(sizes, batch_size)) / counts.sum())

    def get_batch(self, batch_size: int) -> dict:
        """Draw a batch without crossing a set boundary."""
        directory, rows = self._draw_rows(batch_size)
        return self._read_batch(directory, rows)

    def _draw_rows(self, batch_size: int) -> tuple[DPPath, np.ndarray]:
        """Advance one draw, keeping selection independent of row decoding."""
        if self.iterator + batch_size > self._batch_set_size:
            for _ in self.dirs:
                directory = self.dirs[self.set_count % self.get_numb_set()]
                self._load_batch_set(directory, batch_size)
                self.set_count += 1
                if self._batch_set_size:
                    break
            else:
                raise ValueError(f"No frames with positive numb_copy in {self.dirs}")
        elif not hasattr(self, "_batch_indices"):
            # Reconstruct only the active shuffle. An exhausted set advances
            # directly to the next one without any additional RNG draws.
            iterator = self.iterator
            set_size = self._batch_set_size
            self._load_batch_set(
                self.dirs[(self.set_count - 1) % self.get_numb_set()],
                batch_size,
                shuffle_state=self._batch_shuffle_state,
            )
            if self._batch_set_size != set_size:
                raise ValueError("The restored data set has a different numb_copy size")
            self.iterator = iterator
        start = self.iterator
        self.iterator += batch_size
        return self._batch_columns.directory, self._batch_indices[start : self.iterator]

    def _read_batch(self, directory: DPPath, rows: np.ndarray) -> dict[str, Any]:
        """Gather one set in draw order, then derive fields for these rows only."""
        if directory != self._batch_columns.directory:
            batch = self._load_set(directory, rows)
            if self.modifier is not None:
                self.modifier.modify_data(batch, self)
        elif hasattr(self, "batch_set"):
            batch = self._get_subdata(self.batch_set, rows)
        else:
            batch = self._read_draws(rows)
        self._resolve_derived_fields(batch)
        return batch

    def _read_draws(self, rows: np.ndarray) -> dict[str, Any]:
        """Amortize decoding over consecutive draws from one shuffled set."""
        stop = self.iterator
        start = stop - len(rows)
        # A mixed batch can span multiple passes over the same set. Only
        # draws from the active shuffle form an interval in _batch_indices.
        if start < 0 or self._compact_mixed:
            return self._decode_rows(SetRows(self._batch_columns, rows))
        if self._batch_block is not None:
            begin, end, data = self._batch_block
            if begin <= start and stop <= end:
                return self._get_subdata(
                    data, np.arange(start - begin, stop - begin, dtype=np.intp)
                )

        # Decode just the first request to measure storage after expansion,
        # including repeated, sparse and defaulted fields. A subsequent block
        # covers at most as many draws as have already been consumed.
        size = min(
            _MAX_BLOCK_FRAMES, self._cache_capacity, start, self._batch_set_size - start
        )
        if size <= len(rows):
            data = self._decode_rows(SetRows(self._batch_columns, rows))
            if not self._cache_capacity:
                # Availability scalars are stored once, even when copy weights
                # make the first request larger than the physical set.
                fixed = sum(v.nbytes for v in data.values() if not v.ndim)
                per_frame = sum(v.nbytes for v in data.values() if v.ndim) // len(rows)
                self._cache_capacity = (_MAX_BLOCK_BYTES - fixed) // per_frame
            return data
        block = self._batch_indices[start : start + size]
        data = self._decode_rows(SetRows(self._batch_columns, block))
        self._batch_block = (start, start + size, data)
        return self._get_subdata(data, np.arange(len(rows), dtype=np.intp))

    def _progress_identity(self) -> dict[str, Any]:
        """Describe the source using metadata already read at construction."""
        return {
            "sets": [str(path) for path in self.dirs],
            "prefix_sum": self.prefix_sum,
            "atom_types": hashlib.sha256(self.atom_type.tobytes()).hexdigest(),
            "type_map": self.type_map,
            "sort_atoms": self.sort_atoms,
            "mixed_type": self.mixed_type,
            "pbc": self.pbc,
        }

    def state_dict(self) -> dict[str, Any]:
        """Return compact batch progress, without frame arrays or permutations.

        The shared :mod:`deepmd.utils.random` state must be checkpointed
        separately, once for all readers. Only the state before the active
        set's shuffle is retained here to reconstruct its order lazily.
        """
        return copy.deepcopy(
            {
                "version": 1,
                "identity": self._progress_identity(),
                "set_count": int(self.set_count),
                "iterator": int(self.iterator),
                "set_size": int(self._batch_set_size),
                "shuffle_state": self._batch_shuffle_state,
            }
        )

    def _validate_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("version") != 1:
            raise ValueError("Unsupported DeepmdData progress version")
        if state.get("identity") != self._progress_identity():
            raise ValueError("DeepmdData progress does not match the data source")
        for key in ("set_count", "iterator", "set_size"):
            if type(state.get(key)) is not int or state[key] < 0:
                raise ValueError(f"Invalid DeepmdData progress {key}")
        shuffle_state = state.get("shuffle_state")
        if state["set_count"] == 0:
            if state["iterator"] or state["set_size"] or shuffle_state is not None:
                raise ValueError("Invalid unstarted DeepmdData progress")
        elif shuffle_state is None:
            raise ValueError("Missing DeepmdData shuffle state")
        if shuffle_state is not None:
            # Validation uses a private generator, never the shared RNG.
            try:
                np.random.RandomState(0).set_state(shuffle_state)
            except (TypeError, ValueError, IndexError) as error:
                raise ValueError("Invalid DeepmdData shuffle state") from error

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore logical progress without loading or scanning frame data.

        A same-set canonical cache may be reused when its requirements have
        not changed. New readers reconstruct arrays only on the next batch.
        """
        self._validate_state_dict(state)
        active_set = (
            self.dirs[(state["set_count"] - 1) % self.get_numb_set()]
            if state["set_count"]
            else None
        )
        keep_set = (
            hasattr(self, "_batch_columns")
            and self._batch_columns.directory == active_set
        )
        keep_order = (
            keep_set
            and self._batch_shuffle_state == state["shuffle_state"]
            and self._batch_set_size == state["set_size"]
        )
        if not keep_set:
            self.__dict__.pop("batch_set", None)
            self.__dict__.pop("_batch_columns", None)
        if not keep_order:
            self.__dict__.pop("_batch_indices", None)
            self.__dict__.pop("_batch_block", None)
        self.set_count = state["set_count"]
        self.iterator = state["iterator"]
        self._batch_set_size = state["set_size"]
        self._batch_shuffle_state = copy.deepcopy(state["shuffle_state"])

    def _resolve_derived_fields(self, data: dict[str, Any]) -> None:
        """Compute the geometric filter only on the selected frames."""
        if "pair_margin" not in self.data_dict:
            return
        from deepmd.data.distance import (
            compute_min_pair_margin_batch,
            requirement_half_thresholds,
        )

        half = requirement_half_thresholds(
            float(self.data_dict["pair_margin"]["default"]),
            max(self.get_ntypes(), self._model_ntypes),
        )
        margins = compute_min_pair_margin_batch(
            data["coord"],
            data["box"] if self.pbc else None,
            data["type"],
            half,
            screened=True,
        )
        data["find_pair_margin"] = np.float32(1.0)
        data["pair_margin"] = margins.reshape(-1, 1).astype(
            GLOBAL_NP_FLOAT_PRECISION, copy=False
        )

    def get_test(self, ntests: int = -1) -> dict:
        """Read the sampled prefix, or all test frames for ``ntests=-1``.

        A ``find_*`` flag is a scalar when the field is uniformly present or
        absent and a vector with shape (nframes,) for mixed availability.
        """
        total = len(self.test_set.sets)
        count = total if ntests == -1 else min(ntests, total)
        return self._test_batch(np.arange(count, dtype=np.int64), include_missing=True)

    def iter_test(
        self,
        *,
        chunk_atoms: int,
        numb_test: float = float("inf"),
        hessian_output: bool = False,
    ) -> Iterator[dict]:
        """Yield test data in chunks bounded by ``chunk_atoms`` work units.

        Scalar find flags describe contiguous runs in the sampled order.
        The selected rows of each source column are read after determining
        the chunk size from availability and shape metadata.

        Parameters
        ----------
        chunk_atoms : int
            Work budget in atoms, frame-major points or Cartesian Hessian
            entries, whichever is largest. Each chunk holds at least one frame.
        numb_test : float, optional
            Upper bound on the number of frames served. A non-finite bound
            serves the whole test set.
        hessian_output : bool
            The model emits a full Hessian even on frames without a label.

        Yields
        ------
        dict
            One chunk of test data, keyed as :meth:`get_test`.
        """
        for idx in self.test_set.batches(
            self.natoms, chunk_atoms, numb_test, hessian_output
        ):
            yield self._test_batch(idx)

    def _test_batch(self, idx: np.ndarray, *, include_missing: bool = False) -> dict:
        """Gather each set once and restore the sampled frame order."""
        sets = self.test_set.sets[idx]
        rows = self.test_set.rows[idx]
        if not len(sets) or np.all(sets == sets[0]):
            directory = self.dirs[sets[0] if len(sets) else 0]
            return self._read_test_rows(directory, rows, include_missing)

        positions = np.argsort(sets, kind="stable")
        boundaries = np.flatnonzero(np.diff(sets[positions])) + 1
        parts = (
            (
                group,
                self._read_test_rows(
                    self.dirs[sets[group[0]]], rows[group], include_missing
                ),
            )
            for group in np.split(positions, boundaries)
        )
        return assemble_rows(parts, len(rows), self.data_dict)

    def _read_test_rows(
        self, directory: DPPath, rows: np.ndarray, include_missing: bool
    ) -> dict[str, Any]:
        data = self._load_set(directory, rows, include_missing=include_missing)
        self._resolve_derived_fields(data)
        if self.modifier is not None:
            self.modifier.modify_data(data, self)
        return data

    def get_ntypes(self) -> int:
        """Number of atom types in the system."""
        if self.type_map is not None:
            return len(self.type_map)
        if self.mixed_type:
            # With no dataset map, real frame types index the supplied model map;
            # type.raw contains only placeholder indices.
            return self._model_ntypes
        return max(self.get_atom_type()) + 1

    def get_type_map(self) -> list[str]:
        """Get the type map."""
        return self.type_map

    def get_atom_type(self) -> list[int]:
        """Get atom types."""
        return self.atom_type

    def get_numb_set(self) -> int:
        """Get number of training sets."""
        return len(self.dirs)

    def get_numb_batch(self, batch_size: int, set_idx: int) -> int:
        """Get the number of batches in a set."""
        nframes = self._set_sizes[self.dirs[set_idx]]
        return max(1, nframes // batch_size)

    def get_sys_numb_batch(self, batch_size: int) -> int:
        """Get the number of batches in the data system."""
        ret = 0
        for ii in range(len(self.dirs)):
            ret += self.get_numb_batch(batch_size, ii)
        return ret

    def get_natoms(self) -> int:
        """Get number of atoms."""
        return len(self.atom_type)

    def get_natoms_vec(self, ntypes: int) -> np.ndarray:
        """Get number of atoms and number of atoms in different types.

        Parameters
        ----------
        ntypes
            Number of types (may be larger than the actual number of types in the system).

        Returns
        -------
        natoms
            natoms[0]: number of local atoms
            natoms[1]: total number of atoms held by this processor
            natoms[i]: 2 <= i < Ntypes+2, number of type i atoms
        """
        natoms, natoms_vec = self._get_natoms_2(ntypes)
        tmp = [natoms, natoms]
        tmp = np.append(tmp, natoms_vec)
        return tmp.astype(np.int32)

    def get_single_frame(self, index: int, num_worker: int) -> dict:
        """Read one frame in atom-major layout for a native data loader."""
        if index < 0 or index >= self.nframes:
            raise IndexError(f"Frame index {index} out of range [0, {self.nframes})")
        cache = self.modifier is not None and self.use_modifier_cache
        if cache and index in self._modified_frame_cache:
            return self._modified_frame_cache[index]

        source = bisect.bisect_right(self.prefix_sum, index)
        row = index - (self.prefix_sum[source - 1] if source else 0)
        batch = self._load_set(self.dirs[source], np.asarray([row], dtype=np.int64))
        self._resolve_derived_fields(batch)
        frame = self.reformat_data_torch(self._get_subdata(batch, 0))
        frame["fid"] = index
        if self.modifier is not None:
            self.modifier.modify_data(frame, self)
            if cache:
                self._modified_frame_cache[index] = copy.deepcopy(frame)
        return frame

    def preload_and_modify_all_data_torch(self, num_worker: int) -> None:
        """Preload all frames and apply modifier to cache them.

        This method is useful when use_modifier_cache is True and you want to
        avoid applying the modifier repeatedly during training.
        """
        if not self.use_modifier_cache or self.modifier is None:
            return

        log.info("Preloading and modifying all data frames...")
        for i in range(self.nframes):
            if i not in self._modified_frame_cache:
                self.get_single_frame(i, num_worker)
                if (i + 1) % 100 == 0:
                    log.info(f"Processed {i + 1}/{self.nframes} frames")
        log.info("All frames preloaded and modified.")

    def avg(self, key: str) -> np.ndarray:
        """Average available observations, excluding missing tracked labels."""
        if key not in self.data_dict:
            raise RuntimeError(f"key {key} has not been added")
        field = self.data_dict[key]
        ndof = field["ndof"]
        total = np.zeros(ndof, dtype=GLOBAL_ENER_FLOAT_PRECISION)
        count = 0
        for directory in self.dirs:
            if field["reduce"] is not None or field["source_policy"] == "derived":
                data = self._load_set(directory)
                self._resolve_derived_fields(data)
                available, values = data["find_" + key], data[key]
            else:
                rows = SetRows(self._columns(directory))
                atom_type = self.atom_type
                if (
                    self.mixed_type
                    and field["atomic"]
                    and field["type_sel"] is not None
                ):
                    atom_type = self._mixed_frame_types(rows)
                available, values = rows.field(key, field, atom_type, self.idx_map)
            if available:
                observations = values.reshape(-1, ndof)
                total += observations.sum(axis=0, dtype=total.dtype)
                count += len(observations)
        if not count:
            raise ValueError(f"No observations of {key!r} are available in {self.dirs}")
        return total / count

    def _get_natoms_2(self, ntypes: int) -> tuple[int, np.ndarray]:
        sample_type = self.atom_type
        natoms = len(sample_type)
        natoms_vec = np.zeros(ntypes, dtype=np.int64)
        for ii in range(ntypes):
            natoms_vec[ii] = np.count_nonzero(sample_type == ii)
        return natoms, natoms_vec

    @staticmethod
    def _get_subdata(data: dict[str, Any], idx: np.ndarray | int) -> dict[str, Any]:
        """Select rows from a single set with scalar availability."""
        return {
            key: value if key.startswith("find_") else value[idx]
            for key, value in data.items()
        }

    def _load_batch_set(
        self, set_name: DPPath, batch_size: int, *, shuffle_state: tuple | None = None
    ) -> None:
        """Plan the next pass in canonical source order.

        Fixed-width multi-frame batches and set modifiers use a full array.
        Single-frame draws decode bounded blocks in shuffle order and retain
        small sets in source order on subsequent passes. Compact selections
        of mixed types are decoded at the requested batch width.
        """
        self._batch_block: tuple[int, int, dict[str, Any]] | None = None
        if (
            not hasattr(self, "_batch_columns")
            or self._batch_columns.directory != set_name
        ):
            self.__dict__.pop("batch_set", None)
            self._batch_columns = self._columns(set_name)
            self._cache_capacity = 0
        if not hasattr(self, "batch_set") and (
            (batch_size > 1 and not self._compact_mixed) or self.modifier is not None
        ):
            batch = self._load_set(set_name)
            if self.modifier is not None:
                self.modifier.modify_data(batch, self)
            self.batch_set = batch
        if hasattr(self, "batch_set"):
            copies = self.batch_set["numb_copy"]
        else:
            copies = self._copy_counts(set_name)
            # Reuse the measured byte budget only after a complete pass.
            # Zero-copy frames must never be decoded to populate the cache.
            if (
                shuffle_state is None
                and 0 < self._batch_columns.nframes <= self._cache_capacity
                and np.all(copies > 0)
            ):
                self.batch_set = self._decode_rows(SetRows(self._batch_columns))
        self._batch_shuffle_state = (
            dp_random.get_state()
            if shuffle_state is None
            else copy.deepcopy(shuffle_state)
        )
        self._batch_indices = shuffled_rows(copies, shuffle_state)
        self._batch_set_size = len(self._batch_indices)
        self.reset_get_batch()

    def reset_get_batch(self) -> None:
        self.iterator = 0

    def _sample_test_rows(self) -> tuple[np.ndarray, np.ndarray]:
        """Fix the test permutation independently of the selected label columns."""
        if not hasattr(self, "_test_rows"):
            if self.shuffle_test:
                copies = np.concatenate([self._copy_counts(path) for path in self.dirs])
                order = shuffled_rows(copies)
            else:
                order = np.arange(self.nframes, dtype=np.int64)
            boundaries = np.asarray([0, *self.prefix_sum])
            sets = np.searchsorted(boundaries[1:], order, side="right")
            self._test_rows = sets, order - boundaries[sets]
        return self._test_rows

    @functools.cached_property
    def test_set(self) -> FrameSelection:
        """Plan source rows and work budgets without reading label payloads."""
        flags = {}
        extent = np.zeros(len(self.dirs), dtype=np.int64)
        tracked = availability_requirement_keys(self.data_dict)
        for key, requirement in self.data_dict.items():
            grid = requirement.get("special_shape") == "frame_major"
            if key not in tracked and not grid and key != "hessian":
                continue
            paths = [
                column_path(directory, key, requirement["must"], self._column_names)
                for directory in self.dirs
            ]
            flags["find_" + key] = np.asarray([path is not None for path in paths])
            if grid:
                extents = np.array(
                    [
                        grid_extent(path, size, requirement["ndof"]) if path else 0
                        for path, size in zip(
                            paths, self._set_sizes.values(), strict=True
                        )
                    ]
                )
                sizes = np.unique(extents[extents > 0])
                if len(sizes) > 1:
                    raise ValueError(
                        f"The frame-major data {key} has inconsistent "
                        f"extents {sizes.tolist()} across the sets of this system"
                    )
                extent = np.maximum(extent, extents)

        sets, rows = self._sample_test_rows()
        return FrameSelection(sets, rows, flags, extent)

    def reformat_data_torch(self, data: dict[str, Any]) -> dict[str, Any]:
        """Expose the atom and component axes of one decoded frame."""
        for key, options in self.data_dict.items():
            if key in ("type", "hessian") or options.get("special_shape") == "hessian":
                continue
            if options["atomic"] and key in data:
                width = options["ndof"] * options["repeat"]
                data[key] = data[key].reshape(-1, width)
        data["atype"] = data["type"]
        if not self.pbc:
            data["box"] = None
        return data

    def _load_set(
        self,
        set_name: DPPath | str,
        rows: np.ndarray | None = None,
        *,
        include_missing: bool = True,
    ) -> dict[str, Any]:
        """Decode selected rows of every requested column in a single set."""
        directory = set_name if isinstance(set_name, DPPath) else DPPath(set_name)
        source = SetRows(self._columns(directory), rows)
        return self._decode_rows(source, include_missing=include_missing)

    def _decode_rows(
        self, rows: SetRows, *, include_missing: bool = True
    ) -> dict[str, Any]:
        directory = rows.source.directory
        atom_type = self._mixed_frame_types(rows) if self.mixed_type else self.atom_type
        data = {}
        for key, requirement in self.data_dict.items():
            reduced = requirement["reduce"]
            if reduced is not None:
                data["find_" + key] = data["find_" + reduced]
                ndof = requirement["ndof"]
                width = data[reduced].shape[1] // ndof
                values = data[reduced].reshape(rows.count, width, ndof)
                data[key] = values.sum(axis=1, dtype=GLOBAL_ENER_FLOAT_PRECISION)
                continue
            if requirement["source_policy"] == "derived":
                continue
            if not include_missing and key == "hessian":
                if rows.source.column(key, requirement["must"]) is None:
                    data["find_hessian"] = np.float32(0)
                    continue
            data["find_" + key], data[key] = rows.field(
                key, requirement, atom_type, self.idx_map
            )
        frame_major_extent(data, self.data_dict, directory, batched=True)
        if self.mixed_type:
            data["type"] = atom_type
            data["real_natoms_vec"] = frame_type_counts(
                atom_type,
                self.get_ntypes(),
                np.full(len(atom_type), self.natoms, dtype=np.int32),
                np.int32,
            )
        else:
            data["type"] = np.tile(atom_type[self.idx_map], (rows.count, 1))
        return data

    def _mixed_frame_types(self, rows: SetRows) -> np.ndarray:
        """Map selected frames to model types before selecting atomic labels."""
        directory = rows.source.directory
        types = rows.atom_types(self.natoms)
        ntypes = self.get_ntypes()
        limit = len(self.type_idx_map) - 1 if self.enforce_type_map else ntypes
        if types.dtype.kind not in "iuf" or not np.all((types >= -1) & (types < limit)):
            raise ValueError(
                f"Mixed atom types in {directory} must be integer indices equal to -1 or in [0, {limit})."
            )
        # A frame may be a read-only memory map. Advanced indexing returns an
        # owned array; without remapping the conversion must provide that copy.
        indices = types.astype(np.int32, copy=not self.enforce_type_map)
        if types.dtype.kind == "f" and not np.array_equal(types, indices):
            raise ValueError(
                f"Mixed atom types in {directory} must be integer indices."
            )
        return self.type_idx_map[indices] if self.enforce_type_map else indices

    def _load_type(self, sys_path: DPPath) -> np.ndarray:
        atom_type = (sys_path / "type.raw").load_txt(ndmin=1).astype(np.int32)
        return atom_type

    def _make_idx_map(self, atom_type: np.ndarray) -> np.ndarray:
        natoms = atom_type.shape[0]
        idx = np.arange(natoms, dtype=np.int64)
        # Mixed frames retain source order. Their type.raw contains placeholders.
        if self.sort_atoms and not self.mixed_type:
            return np.lexsort((idx, atom_type))
        return idx

    def _load_type_map(self, sys_path: DPPath) -> list[str] | None:
        fname = sys_path / "type_map.raw"
        if fname.is_file():
            return fname.load_txt(dtype=str, ndmin=1).tolist()
        else:
            return None

    def _check_pbc(self, sys_path: DPPath) -> bool:
        pbc = True
        if (sys_path / "nopbc").is_file():
            pbc = False
        return pbc

    def _check_mode(self, set_path: DPPath) -> bool:
        return (set_path / "real_atom_types.npy").is_file()
