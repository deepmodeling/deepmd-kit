#!/usr/bin/env python3

# SPDX-License-Identifier: LGPL-3.0-or-later
import bisect
import copy
import functools
import hashlib
import logging
from collections.abc import (
    Iterable,
    Iterator,
    Mapping,
)
from concurrent.futures import (
    ThreadPoolExecutor,
    as_completed,
)
from pathlib import (
    Path,
)
from typing import (
    Any,
    Literal,
)

import numpy as np

from deepmd.env import (
    GLOBAL_ENER_FLOAT_PRECISION,
    GLOBAL_NP_FLOAT_PRECISION,
    LRU_CACHE_SIZE,
)
from deepmd.utils import random as dp_random
from deepmd.utils.path import (
    DPH5Path,
    DPPath,
)

log = logging.getLogger(__name__)

DataRequirementSourcePolicy = Literal["tracked", "default", "derived"]


class DeepmdData:
    """Class for a data system.

    It loads data from hard disk, and maintains the data as a `data_dict`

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
        self.add("numb_copy", 1, must=False, default=1, dtype=int)
        # set counters
        self.set_count = 0
        self.iterator = 0
        self._batch_set_size = 0
        self._batch_shuffle_state = None
        self.shuffle_test = shuffle_test
        # set modifier
        self.modifier = modifier
        frames_list = [self._get_nframes(set_name) for set_name in self.dirs]
        self.nframes = np.sum(frames_list)
        # The prefix sum stores the range of indices contained in each directory, which is needed by get_item method
        self.prefix_sum = np.cumsum(frames_list).tolist()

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
            If must is False and the data file does not exist, the `data_dict[find_key]` is set to 0.0
        high_prec
            Load the data and store in float64, otherwise in float32
        type_sel
            Select certain type of atoms
        repeat
            The data will be repeated `repeat` times.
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
        """
        # normalize key: "atomic_" prefix -> "atom_", same convention as _load_set output
        if key.startswith("atomic_"):
            key = "atom_" + key[7:]
        data_config = {
            "ndof": ndof,
            "atomic": atomic,
            "must": must,
            "high_prec": high_prec,
            "type_sel": type_sel,
            "repeat": repeat,
            "reduce": None,
            "default": default,
            "dtype": dtype,
            "output_natoms_for_type_sel": output_natoms_for_type_sel,
        }
        if special_shape is not None:
            # Preserve the established dictionary schema for ordinary labels;
            # only non-standard tensors need this extra shape contract.
            data_config["special_shape"] = special_shape
        self.data_dict[key] = data_config
        self._invalidate_data_cache()
        return self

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
        self._invalidate_data_cache()
        return self

    def _invalidate_data_cache(self) -> None:
        """Discard arrays whose data requirements are no longer current."""
        for key in ("batch_set", "_batch_indices", "test_set"):
            self.__dict__.pop(key, None)
        if hasattr(self, "_modified_frame_cache"):
            self._modified_frame_cache.clear()

    def get_data_dict(self) -> dict:
        """Get the `data_dict`."""
        return self.data_dict

    def check_batch_size(self, batch_size: int) -> bool:
        """Check if the system can get a batch of data with `batch_size` frames."""
        for ii in self.dirs:
            if self.data_dict["coord"]["high_prec"]:
                tmpe = (
                    (ii / "coord.npy").load_numpy().astype(GLOBAL_ENER_FLOAT_PRECISION)
                )
            else:
                tmpe = (ii / "coord.npy").load_numpy().astype(GLOBAL_NP_FLOAT_PRECISION)
            if tmpe.ndim == 1:
                tmpe = tmpe.reshape([1, -1])
            if tmpe.shape[0] < batch_size:
                return ii, tmpe.shape[0]
        return None

    def check_test_size(self, test_size: int) -> bool:
        """Check if the system can get a test dataset with `test_size` frames."""
        return self.check_batch_size(test_size)

    def get_item_torch(
        self,
        index: int,
        num_worker: int = 1,
    ) -> dict:
        """Get a single frame data . The frame is picked from the data system by index. The index is coded across all the sets.

        Parameters
        ----------
        index
            index of the frame
        num_worker
            number of workers for parallel data modification
        """
        return self.get_single_frame(index, num_worker)

    def get_item_paddle(
        self,
        index: int,
        num_worker: int = 1,
    ) -> dict:
        """Get a single frame data . The frame is picked from the data system by index. The index is coded across all the sets.
        Same with PyTorch backend.

        Parameters
        ----------
        index
            index of the frame
        num_worker
            number of workers for parallel data modification
        """
        return self.get_single_frame(index, num_worker)

    @functools.cached_property
    def _sampling_set_nframes(self) -> np.ndarray:
        """Count frames in each set after its on-disk copy weights are applied."""
        sizes = []
        for set_dir, nframes in zip(
            self.dirs, np.diff([0, *self.prefix_sum]), strict=True
        ):
            _, copies = self._load_data(
                set_dir, "numb_copy", int(nframes), 1, must=False, default=1, dtype=int
            )
            sizes.append(int(copies.sum()))
        return np.asarray(sizes, dtype=np.int64)

    def get_mean_batch_nframes(self, batch_size: int) -> float:
        """Return the initial pass's mean batch size, including undersized sets.

        A set smaller than one batch is returned whole. Larger sets drop their
        short tail, as in :meth:`get_batch`. Copy weights are applied before
        counting batches.
        """
        sizes = self._sampling_set_nframes
        counts = np.maximum(1, sizes // batch_size)
        return float(np.dot(counts, np.minimum(sizes, batch_size)) / counts.sum())

    def get_batch(self, batch_size: int) -> dict:
        """Get a batch of data with `batch_size` frames. The frames are randomly picked from the data system.

        Parameters
        ----------
        batch_size
            size of the batch
        """
        if self.iterator + batch_size > self._batch_set_size:
            self._load_batch_set(self.dirs[self.set_count % self.get_numb_set()])
            self.set_count += 1
        elif not hasattr(self, "_batch_indices"):
            # Restore the active order only when it is actually needed. An
            # exhausted set can advance directly to the next one above.
            iterator = self.iterator
            set_size = self._batch_set_size
            self._load_batch_set(
                self.dirs[(self.set_count - 1) % self.get_numb_set()],
                shuffle_state=self._batch_shuffle_state,
            )
            if self._batch_set_size != set_size:
                raise ValueError("The restored data set has a different numb_copy size")
            self.iterator = iterator
        set_size = self._batch_set_size
        iterator_1 = self.iterator + batch_size
        if iterator_1 >= set_size:
            iterator_1 = set_size
        idx = self._batch_indices[self.iterator : iterator_1]
        self.iterator += batch_size
        ret = self._get_subdata(self.batch_set, idx)
        if "pair_margin" in self.data_dict:
            ret["find_pair_margin"] = np.float32(1.0)
            ret["pair_margin"] = self._derive_pair_margin_batch(
                ret["coord"],
                ret["box"] if self.pbc else None,
                ret["type"],
            )
        return ret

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
        keep_set = hasattr(self, "batch_set") and self._batch_set_name == active_set
        keep_order = (
            keep_set
            and self._batch_shuffle_state == state["shuffle_state"]
            and self._batch_set_size == state["set_size"]
        )
        if not keep_set:
            self.__dict__.pop("batch_set", None)
        if not keep_order:
            self.__dict__.pop("_batch_indices", None)
        self.set_count = state["set_count"]
        self.iterator = state["iterator"]
        self._batch_set_size = state["set_size"]
        self._batch_shuffle_state = copy.deepcopy(state["shuffle_state"])

    def _derive_pair_margin(
        self,
        coord: np.ndarray,
        box: np.ndarray | None,
        atype: np.ndarray,
    ) -> np.ndarray:
        """Derive the `pair_margin` requirement of one frame.

        The requirement has no file behind it: the frame and the batch read
        paths compute it from the frame geometry. The value is the frame's
        margin against the window each atom pair carries, so the filter keeps
        a frame whose value reaches one, and the scan stops at the first pair
        that settles the question.

        Parameters
        ----------
        coord
            Coordinates of one frame with shape (natoms * 3,) in Å.
        box
            Cell of one frame with shape (9,) in Å, or None without periodicity.
        atype
            Atom types of one frame with shape (natoms,).

        Returns
        -------
        np.ndarray
            Minimum pair margin with shape (1,), dimensionless.
        """
        from deepmd.dpmodel.utils.dist_check import (
            compute_min_pair_margin_single,
        )

        return np.array(
            [
                compute_min_pair_margin_single(
                    coord,
                    box,
                    atype,
                    self._pair_margin_half_thresholds(),
                    screened=True,
                )
            ],
            dtype=GLOBAL_NP_FLOAT_PRECISION,
        )

    def _pair_margin_half_thresholds(self) -> np.ndarray:
        """Resolve the per-type half-thresholds of the `pair_margin` window.

        Returns
        -------
        np.ndarray
            Half-thresholds in Å with shape (ntypes,), read-only because the
            table is shared by every reader of the same distance and type count.
        """
        from deepmd.dpmodel.utils.dist_check import (
            requirement_half_thresholds,
        )

        requirement = self.data_dict["pair_margin"]
        return requirement_half_thresholds(
            float(requirement.get("default", 0.0)),
            max(self.get_ntypes(), self._model_ntypes),
        )

    def _derive_pair_margin_batch(
        self,
        coord: np.ndarray,
        box: np.ndarray | None,
        atype: np.ndarray,
    ) -> np.ndarray:
        """Derive the `pair_margin` requirement of a whole batch.

        The batch is scanned in one pass, which is what a batch read pays for
        the requirement instead of one scan per frame. The value settles each
        frame against the window the requirement declares, as
        :meth:`_derive_pair_margin` does, and equals the minimum pair
        margin whenever that margin decides the frame; a frame the window
        accepts may carry a larger margin that it reaches.

        Parameters
        ----------
        coord
            Coordinates of the batch with shape (nframes, natoms * 3) in Å.
        box
            Cells of the batch with shape (nframes, 9) in Å, or None without
            periodicity.
        atype
            Atom types of the batch with shape (nframes, natoms).

        Returns
        -------
        np.ndarray
            Margin of every frame, with shape (nframes, 1), dimensionless.
        """
        from deepmd.dpmodel.utils.dist_check import (
            compute_min_pair_margin_batch,
        )

        margins = compute_min_pair_margin_batch(
            coord,
            box,
            atype,
            self._pair_margin_half_thresholds(),
            screened=True,
        )
        return margins.reshape(-1, 1).astype(GLOBAL_NP_FLOAT_PRECISION, copy=False)

    def get_test(self, ntests: int = -1) -> dict:
        """Get the test data with `ntests` frames.

        Parameters
        ----------
        ntests
            Size of the test data set. If `ntests` is -1, all test data will be get.
        """
        if not hasattr(self, "test_set"):
            self._load_test_set(self.shuffle_test)
        if ntests == -1:
            idx = None
        else:
            ntests_ = (
                ntests
                if ntests < self.test_set["type"].shape[0]
                else self.test_set["type"].shape[0]
            )
            # print('ntest', self.test_set['type'].shape[0], ntests, ntests_)
            idx = np.arange(ntests_, dtype=np.int64)
        ret = self._get_subdata(self.test_set, idx=idx)
        if self.modifier is not None:
            self.modifier.modify_data(ret, self)
        return ret

    def iter_test(
        self,
        *,
        chunk_atoms: int,
        numb_test: float = float("inf"),
    ) -> Iterator[dict]:
        """Yield test data in chunks bounded by ``chunk_atoms`` work units.

        The complete test system is materialized first, so chunking here bounds
        the evaluation batch and its predictions rather than source-data memory.
        For ordinary systems one frame costs ``natoms`` work units. For
        frame-major data such as density grids, the largest point extent also
        contributes so grids with many more points than atoms remain bounded.

        Parameters
        ----------
        chunk_atoms : int
            Upper bound on the per-chunk work proxy. A chunk always carries at
            least one frame, however many atoms or frame-major points it has.
        numb_test : float, optional
            Upper bound on the number of frames served. A non-finite bound
            serves the whole test set.

        Yields
        ------
        dict
            One chunk of test data, keyed as :meth:`get_test`.
        """
        if not hasattr(self, "test_set"):
            self._load_test_set(self.shuffle_test)
        total = int(self.test_set["type"].shape[0])
        if np.isfinite(numb_test):
            total = min(total, int(numb_test))
        frame_size = self.natoms
        for key, requirement in self.data_dict.items():
            if requirement.get("special_shape") != "frame_major":
                continue
            value = self.test_set.get(key)
            if not isinstance(value, np.ndarray) or value.ndim < 2:
                continue
            ndof = int(requirement["ndof"])
            extent = int(np.prod(value.shape[1:], dtype=np.int64)) // ndof
            frame_size = max(frame_size, extent)
        step = max(1, int(chunk_atoms) // max(1, frame_size))
        for begin in range(0, total, step):
            idx = np.arange(begin, min(begin + step, total), dtype=np.int64)
            chunk = self._get_subdata(self.test_set, idx=idx)
            if self.modifier is not None:
                self.modifier.modify_data(chunk, self)
            yield chunk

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
        set_name = self.dirs[set_idx]
        # Directly obtain the number of frames to avoid loading the entire dataset
        nframes = self._get_nframes(set_name)
        ret = nframes // batch_size
        if ret == 0:
            ret = 1
        return ret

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

    def _locate_frame(self, index: int) -> tuple[DPPath, int, int]:
        """Validate a global frame index and resolve its set directory and offset."""
        if index < 0 or index >= self.nframes:
            raise IndexError(f"Frame index {index} out of range [0, {self.nframes})")
        set_idx = bisect.bisect_right(self.prefix_sum, index)
        set_dir = self.dirs[set_idx]
        if not isinstance(set_dir, DPPath):
            set_dir = DPPath(set_dir)
        prev_end = 0 if set_idx == 0 else self.prefix_sum[set_idx - 1]
        local_idx = index - prev_end
        set_nframes = self.prefix_sum[set_idx] - prev_end
        return set_dir, local_idx, set_nframes

    def _load_single_frame_types(
        self,
        set_dir: DPPath,
        local_idx: int,
        set_nframes: int,
        *,
        batched: bool,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Load validated atom types (and ``real_natoms_vec`` if mixed) for one frame."""
        if not self.mixed_type:
            atom_type = self.atom_type[self.idx_map]
            return (atom_type.reshape(1, -1) if batched else atom_type), None
        type_path = set_dir / "real_atom_types.npy"
        # For HDF5 files, use load_numpy; for filesystem, use memmap.
        if isinstance(type_path, DPH5Path):
            mmap_types = type_path.load_numpy()
        else:
            mmap_types = self._get_memmap(type_path)
        frames = mmap_types.reshape(set_nframes, self.natoms)
        raw_types = frames[local_idx : local_idx + 1] if batched else frames[local_idx]
        return self._mixed_frame_types(raw_types, set_dir)

    def _validate_frame_major_extents(
        self,
        data: Mapping[str, Any],
        set_dir: DPPath,
        *,
        batched: bool,
    ) -> None:
        """Ensure all available frame-major fields in one frame share one extent.

        A grid/density mismatch would otherwise broadcast silently (or fail
        with a raw size error) far downstream in the loss.
        """
        min_ndim = 3 if batched else 2
        frame_major_extents = {}
        for kk, vv in self.data_dict.items():
            if (
                vv.get("special_shape") == "frame_major"
                and kk in data
                and float(data.get("find_" + kk, 0.0)) == 1.0
            ):
                arr = data[kk]
                extent = (
                    arr.shape[-2]
                    if arr.ndim >= min_ndim
                    else arr.shape[-1] // vv["ndof"]
                )
                frame_major_extents[kk] = extent
        if len(set(frame_major_extents.values())) > 1:
            raise ValueError(
                f"The frame-major data in {set_dir} have inconsistent "
                f"extents {frame_major_extents}; grid and density labels "
                "must share the same number of points"
            )

    def get_single_frame(self, index: int, num_worker: int) -> dict:
        """Orchestrates loading a single frame efficiently using memmap."""
        # Check if we have a cached modified frame and use_modifier_cache is True
        if (
            self.use_modifier_cache
            and self.modifier is not None
            and index in self._modified_frame_cache
        ):
            return self._modified_frame_cache[index]

        # 1. Validate index and resolve the containing set directory
        set_dir, local_idx, set_nframes = self._locate_frame(index)

        frame_data = {}
        # 2. Concurrently load all non-reduced items
        non_reduced_keys = [k for k, v in self.data_dict.items() if v["reduce"] is None]
        reduced_keys = [k for k, v in self.data_dict.items() if v["reduce"] is not None]
        # Use a thread pool to parallelize loading
        if non_reduced_keys:
            with ThreadPoolExecutor(max_workers=len(non_reduced_keys)) as executor:
                future_to_key = {
                    executor.submit(
                        self._load_single_data, set_dir, key, local_idx, set_nframes
                    ): key
                    for key in non_reduced_keys
                }
                for future in as_completed(future_to_key):
                    key = future_to_key[future]
                    frame_data["find_" + key], frame_data[key] = future.result()

        # 3. Compute reduced items from already loaded data
        for key in reduced_keys:
            vv = self.data_dict[key]
            k_in = vv["reduce"]
            ndof = vv["ndof"]
            frame_data["find_" + key] = frame_data["find_" + k_in]
            # Reshape to (natoms, ndof) and sum over atom axis
            tmp_in = (
                frame_data[k_in].reshape(-1, ndof).astype(GLOBAL_ENER_FLOAT_PRECISION)
            )
            frame_data[key] = np.sum(tmp_in, axis=0)

        # 4. Handle atom types (mixed or standard)
        frame_types, real_natoms_vec = self._load_single_frame_types(
            set_dir, local_idx, set_nframes, batched=False
        )
        frame_data["type"] = frame_types
        if real_natoms_vec is not None:
            frame_data["real_natoms_vec"] = real_natoms_vec

        # 5. Standardize keys and validate frame-major extents
        frame_data = {kk.replace("atomic", "atom"): vv for kk, vv in frame_data.items()}
        self._validate_frame_major_extents(frame_data, set_dir, batched=False)

        # 6. Reshape non-atomic data to match expected format [ndof];
        # frame-major arrays keep their per-frame (npoints, ndof) layout
        for kk in self.data_dict.keys():
            if (
                "find_" not in kk
                and kk in frame_data
                and not self.data_dict[kk]["atomic"]
                and self.data_dict[kk].get("special_shape") != "frame_major"
            ):
                frame_data[kk] = frame_data[kk].reshape(-1)
        frame_data["atype"] = frame_data["type"]

        if not self.pbc:
            frame_data["box"] = None

        frame_data["fid"] = index

        # === Derive the pair margin of the frame in the DataLoader worker ===
        if "pair_margin" in self.data_dict:
            frame_data["find_pair_margin"] = np.float32(1.0)
            frame_data["pair_margin"] = self._derive_pair_margin(
                frame_data["coord"],
                frame_data.get("box"),
                frame_data["type"],
            )

        if self.modifier is not None:
            with ThreadPoolExecutor(max_workers=num_worker) as executor:
                # Apply modifier if it exists
                future = executor.submit(
                    self.modifier.modify_data,
                    frame_data,
                    self,
                )
                # propagate any exception raised inside the modifier instead of
                # silently returning (and caching) an unmodified frame
                future.result()
            if self.use_modifier_cache:
                # Cache the modified frame to avoid recomputation
                self._modified_frame_cache[index] = copy.deepcopy(frame_data)
        return frame_data

    def get_mixed_type_possible_types(self) -> np.ndarray | None:
        """Return model type indices that can occur in this mixed-type system.

        Returns ``None`` for standard fixed-composition systems.
        """
        if not self.mixed_type:
            return None
        if self.enforce_type_map:
            # The trailing entry in type_idx_map is the -1 virtual-atom sentinel.
            return np.unique(self.type_idx_map[:-1]).astype(np.int64, copy=False)
        return np.arange(self.get_ntypes(), dtype=np.int64)

    def get_mixed_type_coverage(
        self,
    ) -> tuple[np.ndarray | None, list[list[int]] | None]:
        """Return full-system type counts and candidate frame indices.

        Atom-type arrays are validated and remapped through
        :meth:`_mixed_frame_types` so integral floating-point arrays, ``-1``
        padding, and ``type_map`` remapping match normal batch loading.
        """
        if not self.mixed_type:
            return None, None
        ntypes = self.get_ntypes()
        counts = np.zeros(ntypes, dtype=np.int64)
        frames_for_type: list[list[int]] = [[] for _ in range(ntypes)]
        frame_offset = 0
        for set_dir, frame_end in zip(self.dirs, self.prefix_sum, strict=True):
            raw_types = self._load_type_mix(set_dir)
            _, real_natoms_vec = self._mixed_frame_types(raw_types, set_dir)
            per_frame_counts = real_natoms_vec[:, 2:]
            expected_nframes = frame_end - frame_offset
            if len(per_frame_counts) != expected_nframes:
                raise ValueError(
                    f"Mixed atom types in {set_dir} have {len(per_frame_counts)} "
                    f"frames, expected {expected_nframes}."
                )
            counts += per_frame_counts.sum(axis=0, dtype=np.int64)
            for type_i in range(ntypes):
                frame_hits = np.flatnonzero(per_frame_counts[:, type_i] > 0)
                frames_for_type[type_i].extend((frame_hits + frame_offset).tolist())
            frame_offset = frame_end
        return counts, frames_for_type

    def has_stat_label(self, key: str) -> bool:
        """Return whether any set may supply global or atomic labels for ``key``."""
        if self.modifier is not None:
            return True
        for candidate in (key, f"atom_{key}", f"atomic_{key}"):
            info = self.data_dict.get(candidate)
            if info is None:
                continue
            source_key = info["reduce"] if info["reduce"] is not None else candidate
            for set_dir in self.dirs:
                set_path = set_dir if isinstance(set_dir, DPPath) else DPPath(set_dir)
                if self._get_data_path(set_path, source_key).is_file():
                    return True
        return False

    def get_single_batch(self, index: int) -> dict[str, Any]:
        """Load one frame in the exact batch layout returned by :meth:`get_batch`.

        Unlike :meth:`get_single_frame`, atomic arrays are flattened to
        ``(1, natoms * ndof)`` (with ``repeat`` applied), non-atomic arrays
        have shape ``(1, ndof)``, ``box`` retains its array layout, and
        single-frame-only keys (``atype``, ``fid``) are omitted.
        """
        set_dir, local_idx, set_nframes = self._locate_frame(index)

        # Reuse the already-loaded set cache when it matches without advancing
        # batch iteration counters or mutating RNG state.
        if (
            hasattr(self, "batch_set")
            and getattr(self, "_batch_set_name", None) == set_dir
        ):
            batch = self._get_subdata(
                self.batch_set, np.array([local_idx], dtype=np.int64)
            )
            if "pair_margin" in self.data_dict:
                batch["find_pair_margin"] = np.float32(1.0)
                batch["pair_margin"] = self._derive_pair_margin_batch(
                    batch["coord"],
                    batch["box"] if self.pbc else None,
                    batch["type"],
                )
            return batch

        batch_data: dict[str, Any] = {}
        for kk, vv in self.data_dict.items():
            if vv["reduce"] is not None:
                continue
            find_val, raw = self._load_single_data(set_dir, kk, local_idx, set_nframes)
            batch_data["find_" + kk] = find_val
            if vv.get("special_shape") == "frame_major":
                arr = raw[None, ...]
            else:
                arr = raw.reshape(1, -1)
                if vv["repeat"] != 1:
                    arr = np.repeat(arr, vv["repeat"]).reshape(1, -1)
            batch_data[kk] = arr

        for kk, vv in self.data_dict.items():
            if vv["reduce"] is not None:
                k_in = vv["reduce"]
                ndof = vv["ndof"]
                batch_data["find_" + kk] = batch_data["find_" + k_in]
                tmp_in = batch_data[k_in].astype(GLOBAL_ENER_FLOAT_PRECISION)
                batch_data[kk] = np.sum(
                    np.reshape(tmp_in, [1, self.natoms, ndof]), axis=1
                )

        self._validate_frame_major_extents(batch_data, set_dir, batched=True)

        batch_types, real_natoms_vec = self._load_single_frame_types(
            set_dir, local_idx, set_nframes, batched=True
        )
        batch_data["type"] = batch_types
        if real_natoms_vec is not None:
            batch_data["real_natoms_vec"] = real_natoms_vec

        batch_data = {kk.replace("atomic", "atom"): vv for kk, vv in batch_data.items()}
        if self.modifier is not None:
            self.modifier.modify_data(batch_data, self)
        if "pair_margin" in self.data_dict:
            batch_data["find_pair_margin"] = np.float32(1.0)
            batch_data["pair_margin"] = self._derive_pair_margin_batch(
                batch_data["coord"],
                batch_data["box"] if self.pbc else None,
                batch_data["type"],
            )
        return batch_data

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

    def avg(self, key: str) -> float:
        """Return the average value of an item."""
        if key not in self.data_dict.keys():
            raise RuntimeError(f"key {key} has not been added")
        info = self.data_dict[key]
        ndof = info["ndof"]
        eners = []
        for ii in self.dirs:
            data = self._load_set(ii)
            ei = data[key].reshape([-1, ndof])
            eners.append(ei)
        eners = np.concatenate(eners, axis=0)
        if eners.size == 0:
            return 0
        else:
            return np.average(eners, axis=0)

    def _idx_map_sel(self, atom_type: np.ndarray, type_sel: list[int]) -> np.ndarray:
        # Use vectorized operations instead of Python loop
        sel_mask = np.isin(atom_type, type_sel)
        new_types = atom_type[sel_mask]
        natoms = new_types.shape[0]
        idx = np.arange(natoms, dtype=np.int64)
        idx_map = np.lexsort((idx, new_types))
        return idx_map

    def _get_natoms_2(self, ntypes: int) -> tuple[int, np.ndarray]:
        sample_type = self.atom_type
        natoms = len(sample_type)
        natoms_vec = np.zeros(ntypes, dtype=np.int64)
        for ii in range(ntypes):
            natoms_vec[ii] = np.count_nonzero(sample_type == ii)
        return natoms, natoms_vec

    def _get_memmap(self, path: DPPath) -> np.memmap:
        """Get or create a memory-mapped object for a given npy file.
        Uses file path and modification time as cache keys to detect file changes
        and invalidate cache when files are modified.
        """
        abs_path = Path(str(path)).absolute()
        file_mtime = abs_path.stat().st_mtime
        return self._create_memmap(str(abs_path), str(file_mtime))

    def _get_subdata(
        self, data: dict[str, Any], idx: np.ndarray | None = None
    ) -> dict[str, Any]:
        new_data = {}
        for ii in data:
            dd = data[ii]
            if "find_" in ii:
                new_data[ii] = dd
            else:
                if idx is not None:
                    new_data[ii] = dd[idx]
                else:
                    new_data[ii] = dd
        return new_data

    def _load_batch_set(
        self, set_name: DPPath, *, shuffle_state: tuple | None = None
    ) -> None:
        if not hasattr(self, "batch_set") or self._batch_set_name != set_name:
            batch_set = self._load_set(set_name)
            if self.modifier is not None:
                self.modifier.modify_data(batch_set, self)
            self.batch_set = batch_set
            self._batch_set_name = set_name
        # Always index the canonical source order. Shuffling an already
        # shuffled cache cannot be reconstructed from just the latest RNG
        # state, and repeatedly expands frames with numb_copy > 1.
        nframes = self.batch_set["coord"].shape[0]
        self._batch_indices = np.repeat(
            np.arange(nframes, dtype=np.int64),
            self.batch_set["numb_copy"].reshape(nframes),
        )
        if shuffle_state is None:
            self._batch_shuffle_state = dp_random.get_state()
            dp_random.shuffle(self._batch_indices)
        else:
            self._batch_shuffle_state = copy.deepcopy(shuffle_state)
            rng = np.random.RandomState(0)
            rng.set_state(shuffle_state)
            rng.shuffle(self._batch_indices)
        self._batch_set_size = len(self._batch_indices)
        self.reset_get_batch()

    def reset_get_batch(self) -> None:
        self.iterator = 0

    def _load_test_set(self, shuffle_test: bool) -> None:
        test_sets = []
        for ii in self.dirs:
            test_set = self._load_set(ii)
            test_sets.append(test_set)
        # merge test sets
        self.test_set = {}
        assert len(test_sets) > 0
        for kk in test_sets[0]:
            if "find_" in kk:
                self.test_set[kk] = test_sets[0][kk]
            else:
                vv = self.data_dict.get(kk, {})
                if vv.get("special_shape") == "frame_major":
                    # sets of one system must agree on the frame-major extent:
                    # numpy would otherwise fail with a raw shape error
                    extents = {
                        (
                            ss[kk].shape[-2]
                            if ss[kk].ndim >= 3
                            else ss[kk].shape[-1] // vv["ndof"]
                        )
                        for ss in test_sets
                        if float(ss.get("find_" + kk, 0.0)) == 1.0
                    }
                    if len(extents) > 1:
                        raise ValueError(
                            f"The frame-major data {kk} has inconsistent "
                            f"extents {sorted(extents)} across the sets of "
                            "this system; every set must carry the same "
                            "number of points"
                        )
                self.test_set[kk] = np.concatenate(
                    [test_set[kk] for test_set in test_sets], axis=0
                )
        if shuffle_test:
            self.test_set, _ = self._shuffle_data(self.test_set)

    def _shuffle_data(self, data: dict[str, Any]) -> dict[str, Any]:
        ret = {}
        nframes = data["coord"].shape[0]
        idx = np.arange(nframes, dtype=np.int64)
        # the training times of each frame
        idx = np.repeat(idx, np.reshape(data["numb_copy"], (nframes,)))
        dp_random.shuffle(idx)
        for kk in data:
            if (
                isinstance(data[kk], np.ndarray)
                and data[kk].shape[0] == nframes
                and "find_" not in kk
                # frame-major arrays (e.g. grid/density) keep their 3D layout
                # (nframes, ngrid, ...) and shuffle along the frame axis
                and (
                    len(data[kk].shape) == 2
                    or self.data_dict.get(kk, {}).get("special_shape") == "frame_major"
                )
            ):
                ret[kk] = data[kk][idx]
            else:
                ret[kk] = data[kk]
        return ret, idx

    def _get_nframes(self, set_name: DPPath | str) -> int:
        if not isinstance(set_name, DPPath):
            set_name = DPPath(set_name)
        path = set_name / "coord.npy"
        if isinstance(set_name, DPH5Path):
            nframes = path.root[path._name].shape[0]
        else:
            # Read only the header to get shape
            with open(str(path), "rb") as f:
                version = np.lib.format.read_magic(f)
                if version[0] == 1:
                    shape, _fortran_order, _dtype = np.lib.format.read_array_header_1_0(
                        f
                    )
                elif version[0] in [2, 3]:
                    shape, _fortran_order, _dtype = np.lib.format.read_array_header_2_0(
                        f
                    )
                else:
                    raise ValueError(f"Unsupported .npy file version: {version}")
            nframes = shape[0] if len(shape) > 1 else 1
        return nframes

    def reformat_data_torch(self, data: dict[str, Any]) -> dict[str, Any]:
        """Modify the data format for the requirements of Torch backend.

        Parameters
        ----------
        data
            original data
        """
        for kk in self.data_dict.keys():
            if "find_" in kk:
                pass
            else:
                if kk in data and self.data_dict[kk]["atomic"]:
                    data[kk] = data[kk].reshape(-1, self.data_dict[kk]["ndof"])
        data["atype"] = data["type"]
        if not self.pbc:
            data["box"] = None
        return data

    def _load_set(self, set_name: DPPath) -> dict[str, Any]:
        # get nframes
        if not isinstance(set_name, DPPath):
            set_name = DPPath(set_name)
        path = set_name / "coord.npy"
        if self.data_dict["coord"]["high_prec"]:
            coord = path.load_numpy().astype(GLOBAL_ENER_FLOAT_PRECISION)
        else:
            coord = path.load_numpy().astype(GLOBAL_NP_FLOAT_PRECISION)
        if coord.ndim == 1:
            coord = coord.reshape([1, -1])
        nframes = coord.shape[0]
        assert coord.shape[1] == self.data_dict["coord"]["ndof"] * self.natoms
        # load keys
        data = {}
        for kk in self.data_dict.keys():
            if self.data_dict[kk]["reduce"] is None:
                data["find_" + kk], data[kk] = self._load_data(
                    set_name,
                    kk,
                    nframes,
                    self.data_dict[kk]["ndof"],
                    atomic=self.data_dict[kk]["atomic"],
                    high_prec=self.data_dict[kk]["high_prec"],
                    must=self.data_dict[kk]["must"],
                    type_sel=self.data_dict[kk]["type_sel"],
                    repeat=self.data_dict[kk]["repeat"],
                    default=self.data_dict[kk]["default"],
                    dtype=self.data_dict[kk]["dtype"],
                    output_natoms_for_type_sel=self.data_dict[kk][
                        "output_natoms_for_type_sel"
                    ],
                    special_shape=self.data_dict[kk].get("special_shape"),
                )
        for kk in self.data_dict.keys():
            if self.data_dict[kk]["reduce"] is not None:
                k_in = self.data_dict[kk]["reduce"]
                ndof = self.data_dict[kk]["ndof"]
                data["find_" + kk] = data["find_" + k_in]
                tmp_in = data[k_in].astype(GLOBAL_ENER_FLOAT_PRECISION)
                data[kk] = np.sum(
                    np.reshape(tmp_in, [nframes, self.natoms, ndof]), axis=1
                )

        # frame-major keys that share the same extent must agree on it:
        # a grid/density pair with different npoints would only fail far
        # downstream when the residual is formed
        frame_major_extents = {}
        for kk, vv in self.data_dict.items():
            if (
                vv.get("special_shape") == "frame_major"
                and kk in data
                and float(data.get("find_" + kk, 0.0)) == 1.0
            ):
                arr = data[kk]
                extent = arr.shape[-2] if arr.ndim >= 3 else arr.shape[-1] // vv["ndof"]
                frame_major_extents[kk] = extent
        if frame_major_extents:
            extents = set(frame_major_extents.values())
            if len(extents) > 1:
                raise ValueError(
                    f"The frame-major data in {set_name} have inconsistent "
                    f"extents {frame_major_extents}; grid and density labels "
                    "must share the same number of points"
                )

        if self.mixed_type:
            data["type"], data["real_natoms_vec"] = self._mixed_frame_types(
                self._load_type_mix(set_name).reshape(nframes, self.natoms), set_name
            )
        else:
            data["type"] = np.tile(self.atom_type[self.idx_map], (nframes, 1))

        # standardize keys
        data = {kk.replace("atomic", "atom"): vv for kk, vv in data.items()}
        return data

    def _mixed_frame_types(
        self, types: np.ndarray, directory: DPPath
    ) -> tuple[np.ndarray, np.ndarray]:
        """Map one or more frames and count real atoms in the model type domain."""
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
        types = self.type_idx_map[indices] if self.enforce_type_map else indices
        frames = types.reshape(-1, self.natoms)
        # Bin zero of each frame counts virtual atoms and is not returned.
        stride = ntypes + 1
        bins = np.arange(len(frames), dtype=np.int64)[:, None] * stride + frames + 1
        counts = np.bincount(bins.ravel(), minlength=len(frames) * stride).reshape(
            -1, stride
        )
        natoms_vec = np.full((len(frames), ntypes + 2), self.natoms, dtype=np.int32)
        natoms_vec[:, 2:] = counts[:, 1:]
        return types, natoms_vec.reshape(*types.shape[:-1], ntypes + 2)

    def _get_data_path(self, set_name: "DPPath", key: str) -> "DPPath":
        """Return the path for a data file, trying both atom_ and atomic_ naming."""
        path = set_name / (key + ".npy")
        if not path.is_file() and key.startswith("atom_"):
            alt = set_name / ("atomic_" + key[5:] + ".npy")
            if alt.is_file():
                return alt
        return path

    def _load_data(
        self,
        set_name: str,
        key: str,
        nframes: int,
        ndof_: int,
        atomic: bool = False,
        must: bool = True,
        repeat: int = 1,
        high_prec: bool = False,
        type_sel: list[int] | None = None,
        default: float = 0.0,
        dtype: np.dtype | None = None,
        output_natoms_for_type_sel: bool = False,
        special_shape: str | None = None,
    ) -> np.ndarray:
        is_hessian = special_shape == "hessian" or key == "hessian"
        if dtype is not None:
            pass
        elif high_prec:
            dtype = GLOBAL_ENER_FLOAT_PRECISION
        else:
            dtype = GLOBAL_NP_FLOAT_PRECISION
        path = self._get_data_path(set_name, key)
        # Frame-major data does not have an atom axis, so validate and return
        # it before preparing atom-selection bookkeeping.
        if special_shape == "frame_major" and path.is_file():
            data = path.load_numpy().astype(dtype)
            if data.ndim not in (2, 3):
                raise ValueError(
                    f"The frame-major data {key} in {set_name} must have shape "
                    f"(nframes, npoints * ndof) or (nframes, npoints, ndof), "
                    f"but got {data.shape}"
                )
            if data.shape[0] != nframes:
                raise ValueError(
                    f"The frame count of data {key} in {set_name} is "
                    f"{data.shape[0]}, which doesn't match the set's nframes {nframes}"
                )
            if data.ndim >= 3:
                # (nframes, npoints, ndof): trailing dim must be exactly ndof
                if data.shape[-1] != ndof_:
                    raise ValueError(
                        f"The data {key} in {set_name} has trailing dimension "
                        f"{data.shape[-1]}, which doesn't match the declared "
                        f"ndof {ndof_}"
                    )
            elif data.shape[-1] % ndof_ != 0:
                # (nframes, npoints*ndof) flattened: width must be a multiple
                raise ValueError(
                    f"The data {key} in {set_name} has trailing dimension "
                    f"{data.shape[-1]}, which is not a multiple of the "
                    f"declared ndof {ndof_}"
                )
            npoints = data.shape[1] if data.ndim == 3 else data.shape[1] // ndof_
            if npoints == 0:
                raise ValueError(
                    f"The frame-major data {key} in {set_name} must contain "
                    "at least one point per frame"
                )
            return np.float32(1.0), data
        if atomic:
            natoms = self.natoms
            idx_map = self.idx_map
            # if type_sel, then revise natoms and idx_map
            if type_sel is not None:
                # Use vectorized operations for better performance
                sel_mask = np.isin(self.atom_type, type_sel)
                natoms_sel = np.sum(sel_mask)
                idx_map_sel = self._idx_map_sel(self.atom_type, type_sel)
            else:
                natoms_sel = natoms
                idx_map_sel = idx_map
            ndof = ndof_ * natoms
        else:
            ndof = ndof_
            natoms_sel = 0
            idx_map_sel = None
        if path.is_file():
            data = path.load_numpy().astype(dtype)
            try:  # YWolfeee: deal with data shape error
                if is_hessian:
                    natoms = self.natoms
                    idx_map = self.idx_map
                    data = data.reshape(nframes, 3 * natoms, 3 * natoms)
                    num_chunks, chunk_size = len(idx_map), 3
                    idx_map_hess = np.arange(num_chunks * chunk_size)  # pylint: disable=no-explicit-dtype
                    idx_map_hess = idx_map_hess.reshape(num_chunks, chunk_size)
                    idx_map_hess = idx_map_hess[idx_map].flatten()
                    data = data[:, idx_map_hess, :]
                    data = data[:, :, idx_map_hess]
                    data = data.reshape([nframes, -1])
                    ndof = 9 * natoms * natoms
                elif atomic:
                    if type_sel is not None:
                        # check the data shape is nsel or natoms
                        if data.size == nframes * natoms_sel * ndof_:
                            if output_natoms_for_type_sel:
                                tmp = np.zeros(
                                    [nframes, natoms, ndof_], dtype=data.dtype
                                )
                                tmp[:, sel_mask] = data.reshape(
                                    [nframes, natoms_sel, ndof_]
                                )
                                data = tmp
                            else:
                                natoms = natoms_sel
                                idx_map = idx_map_sel
                                ndof = ndof_ * natoms
                        elif data.size == nframes * natoms * ndof_:
                            if output_natoms_for_type_sel:
                                pass
                            else:
                                data = data.reshape([nframes, natoms, ndof_])
                                data = data[:, sel_mask]
                                natoms = natoms_sel
                                idx_map = idx_map_sel
                                ndof = ndof_ * natoms
                        else:
                            raise ValueError(
                                f"The shape of the data {key} in {set_name}"
                                f"is {data.shape}, which doesn't match either"
                                f"({nframes}, {natoms_sel}, {ndof_}) or"
                                f"({nframes}, {natoms}, {ndof_})"
                            )
                    data = data.reshape([nframes, natoms, -1])
                    data = data[:, idx_map, :]
                    data = data.reshape([nframes, -1])
                data = np.reshape(data, [nframes, ndof])
            except ValueError as err_message:
                explanation = "This error may occur when your label mismatch its name, i.e. you might store global tensor in `atomic_tensor.npy` or atomic tensor in `tensor.npy`."
                log.error(str(err_message))
                log.error(explanation)
                raise ValueError(str(err_message) + ". " + explanation) from err_message
            if repeat != 1:
                data = np.repeat(data, repeat).reshape([nframes, -1])
            return np.float32(1.0), data
        elif must:
            raise RuntimeError(f"{path} not found!")
        else:
            if is_hessian:
                ndof = 9 * self.natoms * self.natoms
            elif atomic and type_sel is not None and not output_natoms_for_type_sel:
                ndof = ndof_ * natoms_sel
            if special_shape == "frame_major":
                # frame extent is unknown without the file; keep an empty
                # per-frame payload and rely on find=0 downstream
                data = np.full([nframes, 0, ndof], default, dtype=dtype)
            else:
                data = np.full([nframes, ndof], default, dtype=dtype)
            if repeat != 1:
                data = np.repeat(data, repeat).reshape([nframes, -1])
            return np.float32(0.0), data

    def _load_single_data(
        self, set_dir: DPPath, key: str, frame_idx: int, set_nframes: int
    ) -> tuple[np.float32, np.ndarray]:
        """
        Loads and processes data for a SINGLE frame from a SINGLE key,
        fully replicating the logic from the original _load_data method.

        Parameters
        ----------
        set_dir : DPPath
            The directory path of the set
        key : str
            The key name of the data to load
        frame_idx : int
            The local frame index within the set
        set_nframes : int
            The total number of frames in this set (to avoid redundant _get_nframes calls)
        """
        vv = self.data_dict[key]
        path = self._get_data_path(set_dir, key)
        is_hessian = vv.get("special_shape") == "hessian" or key == "hessian"

        if is_hessian:
            natoms = self.natoms
            idx_map = self.idx_map
        elif vv["atomic"]:
            natoms = self.natoms
            idx_map = self.idx_map
            # if type_sel, then revise natoms and idx_map
            if vv["type_sel"] is not None:
                # Use vectorized operations for better performance
                sel_mask = np.isin(self.atom_type, vv["type_sel"])
                natoms_sel = np.sum(sel_mask)
                idx_map_sel = self._idx_map_sel(self.atom_type, vv["type_sel"])
            else:
                natoms_sel = natoms
                idx_map_sel = idx_map
        else:
            natoms = 1
            natoms_sel = 0
            idx_map_sel = None
        ndof = vv["ndof"]

        # Determine target data type from requirements
        dtype = vv.get("dtype")
        if dtype is None:
            dtype = (
                GLOBAL_ENER_FLOAT_PRECISION
                if vv.get("high_prec")
                else GLOBAL_NP_FLOAT_PRECISION
            )

        # Branch 1: File does not exist
        if not path.is_file():
            if vv.get("must"):
                raise RuntimeError(f"{path} not found!")

            # Create a default array based on requirements
            if is_hessian:
                data = np.full([9 * natoms * natoms], vv["default"], dtype=dtype)
            elif vv.get("special_shape") == "frame_major":
                # frame extent is unknown without the file; an empty frame
                # dimension is the honest shape and find=0 marks it absent
                data = np.full([0, ndof], vv["default"], dtype=dtype)
            elif vv["atomic"]:
                if vv["type_sel"] is not None and not vv["output_natoms_for_type_sel"]:
                    natoms = natoms_sel
                data = np.full([natoms, ndof], vv["default"], dtype=dtype)
            else:
                # For non-atomic data, shape should be [ndof]
                data = np.full([ndof], vv["default"], dtype=dtype)
            return np.float32(0.0), data

        # Branch 2: Data loading
        if isinstance(path, DPH5Path):
            # For HDF5 files, use load_numpy which handles HDF5 datasets
            mmap_obj = path.load_numpy().astype(dtype)
        else:
            # For filesystem paths, use memmap for better performance
            mmap_obj = self._get_memmap(path)

        # Validate frame-major layout before indexing, so that shuffling
        # cannot pair a structure with another frame's grid or density label.
        if vv.get("special_shape") == "frame_major":
            if mmap_obj.ndim not in (2, 3):
                raise ValueError(
                    f"The frame-major data {key} in {set_dir} must have shape "
                    f"(nframes, npoints * ndof) or (nframes, npoints, ndof), "
                    f"but got {mmap_obj.shape}"
                )
            if mmap_obj.shape[0] != set_nframes:
                raise ValueError(
                    f"The frame count of data {key} in {set_dir} is "
                    f"{mmap_obj.shape[0]}, which doesn't match the set's "
                    f"nframes {set_nframes}"
                )
            if mmap_obj.ndim >= 3:
                if mmap_obj.shape[-1] != ndof:
                    raise ValueError(
                        f"The data {key} in {set_dir} has trailing dimension "
                        f"{mmap_obj.shape[-1]}, which doesn't match the declared "
                        f"ndof {ndof}"
                    )
            elif mmap_obj.shape[-1] % ndof != 0:
                raise ValueError(
                    f"The data {key} in {set_dir} has trailing dimension "
                    f"{mmap_obj.shape[-1]}, which is not a multiple of the "
                    f"declared ndof {ndof}"
                )
            npoints = (
                mmap_obj.shape[1] if mmap_obj.ndim == 3 else mmap_obj.shape[1] // ndof
            )
            if npoints == 0:
                raise ValueError(
                    f"The frame-major data {key} in {set_dir} must contain "
                    "at least one point per frame"
                )

        # corner case: single frame. frame-major arrays always carry a
        # leading frame dimension (validated above), so no expansion is needed.
        if set_nframes == 1 and vv.get("special_shape") != "frame_major":
            mmap_obj = mmap_obj[None, ...]
        # Slice the single frame and make an in-memory copy for modification
        data = mmap_obj[frame_idx].copy().astype(dtype, copy=False)

        try:
            if vv.get("special_shape") == "frame_major":
                return np.float32(1.0), data
            if is_hessian:
                data = data.reshape(3 * natoms, 3 * natoms)
                num_chunks, chunk_size = len(idx_map), 3
                idx_map_hess = np.arange(num_chunks * chunk_size, dtype=int).reshape(
                    num_chunks, chunk_size
                )
                idx_map_hess = idx_map_hess[idx_map].flatten()
                data = data[idx_map_hess, :]
                data = data[:, idx_map_hess]
                data = data.reshape(-1)
            elif vv["atomic"]:
                # Handle type_sel logic
                if vv["type_sel"] is not None:
                    if mmap_obj.shape[1] == natoms_sel * ndof:
                        if vv["output_natoms_for_type_sel"]:
                            tmp = np.zeros([natoms, ndof], dtype=data.dtype)
                            # sel_mask needs to be applied to the original atom layout
                            tmp[sel_mask] = data.reshape([natoms_sel, ndof])
                            data = tmp
                        else:  # output is natoms_sel
                            natoms = natoms_sel
                            idx_map = idx_map_sel
                    elif mmap_obj.shape[1] == natoms * ndof:
                        data = data.reshape([natoms, ndof])
                        if vv["output_natoms_for_type_sel"]:
                            pass
                        else:
                            data = data[sel_mask]
                            idx_map = idx_map_sel
                            natoms = natoms_sel
                    else:  # Shape mismatch error
                        raise ValueError(
                            f"The shape of the data {key} in {set_dir} has width {mmap_obj.shape[1]}, which doesn't match either ({natoms_sel * ndof}) or ({natoms * ndof})"
                        )

                # data should be 2D here: [natoms, ndof]
                data = data.reshape([natoms, -1])
                data = data[idx_map, :]
            else:
                data = data.reshape([ndof])

            # Atomic: return [natoms, ndof] or flattened hessian above
            # Non-atomic: return [ndof]
            return np.float32(1.0), data

        except ValueError as err_message:
            explanation = (
                "This error may occur when your label mismatches its name, "
                "e.g., global tensor stored in `atomic_tensor.npy` or atomic tensor in `tensor.npy`."
            )
            log.exception(
                "Single-frame load failed for key=%s, set=%s, frame=%d. %s",
                key,
                set_dir,
                frame_idx,
                explanation,
            )
            raise ValueError(f"{err_message}. {explanation}") from err_message

    def _load_type(self, sys_path: DPPath) -> np.ndarray:
        atom_type = (sys_path / "type.raw").load_txt(ndmin=1).astype(np.int32)
        return atom_type

    def _load_type_mix(self, set_name: DPPath) -> np.ndarray:
        type_path = set_name / "real_atom_types.npy"
        return type_path.load_numpy().reshape([-1, self.natoms])

    def _make_idx_map(self, atom_type: np.ndarray) -> np.ndarray:
        natoms = atom_type.shape[0]
        idx = np.arange(natoms, dtype=np.int64)
        if self.sort_atoms:
            idx_map = np.lexsort((idx, atom_type))
        else:
            idx_map = idx
        return idx_map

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

    @staticmethod
    @functools.lru_cache(maxsize=LRU_CACHE_SIZE)
    def _create_memmap(path_str: str, mtime_str: str) -> np.memmap:
        """A cached helper function to create memmap objects.
        Using lru_cache to limit the number of open file handles.

        Parameters
        ----------
        path_str
            The file path as a string.
        mtime_str
            The modification time as a string, used for cache invalidation.
        """
        with open(path_str, "rb") as f:
            version = np.lib.format.read_magic(f)
            if version[0] == 1:
                shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(f)
            elif version[0] in [2, 3]:
                shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(f)
            else:
                raise ValueError(f"Unsupported .npy file version: {version}")
            offset = f.tell()
        order = "F" if fortran_order else "C"
        # Create a read-only memmap
        return np.memmap(
            path_str, dtype=dtype, mode="r", shape=shape, order=order, offset=offset
        )


class DataRequirementItem:
    """A class to store the data requirement for data systems.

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
        If must is False and the data file does not exist, the `data_dict[find_key]` is set to 0.0
    high_prec
        Load the data and store in float64, otherwise in float32
    type_sel
        Select certain type of atoms
    repeat
        The data will be repeated `repeat` times.
    default : float, default=0.
        default value of data
    dtype : np.dtype, optional
        the dtype of data, overwrites `high_prec` if provided
    output_natoms_for_type_sel : bool, optional
        if True and type_sel is True, the atomic dimension will be natoms instead of nsel
    special_shape : str, optional
        Name of a loader-defined non-standard shape contract. ``"hessian"``
        stores one full-frame ``(3 * natoms) x (3 * natoms)`` matrix per frame.
        ``"frame_major"`` stores one variable-length ``(npoints, ndof)`` array
        per frame (e.g. grid/density), kept frame-major without natoms
        reshaping.
    source_policy : {"tracked", "default", "derived"}, optional
        How source availability affects the consumer. ``"tracked"`` keeps
        source presence in the ``find_*`` contract. ``"default"`` treats the
        configured default as valid input and reports the resolved field
        available. ``"derived"`` computes the value from structural frame
        data. Only optional tracked fields require availability-homogeneous
        batching.
    """

    def __init__(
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
    ) -> None:
        if source_policy not in {"tracked", "default", "derived"}:
            raise ValueError(
                "source_policy must be 'tracked', 'default', or 'derived', "
                f"got {source_policy!r}"
            )
        if must and source_policy != "tracked":
            raise ValueError(
                f"mandatory data requirement {key!r} cannot use "
                f"source_policy={source_policy!r}"
            )
        self.key = key
        self.ndof = ndof
        self.atomic = atomic
        self.must = must
        self.high_prec = high_prec
        self.type_sel = type_sel
        self.repeat = repeat
        self.default = default
        self.dtype = dtype
        self.output_natoms_for_type_sel = output_natoms_for_type_sel
        self.special_shape = special_shape
        self.source_policy = source_policy
        self.dict = self.to_dict()

    def to_dict(self) -> dict:
        data = {
            "key": self.key,
            "ndof": self.ndof,
            "atomic": self.atomic,
            "must": self.must,
            "high_prec": self.high_prec,
            "type_sel": self.type_sel,
            "repeat": self.repeat,
            "default": self.default,
            "dtype": self.dtype,
            "output_natoms_for_type_sel": self.output_natoms_for_type_sel,
            "source_policy": self.source_policy,
        }
        if self.special_shape is not None:
            data["special_shape"] = self.special_shape
        return data

    def __getitem__(self, key: str) -> np.ndarray:
        if key not in self.dict:
            raise KeyError(key)
        return self.dict[key]

    def __eq__(self, value: object, /) -> bool:
        if not isinstance(value, DataRequirementItem):
            return False
        return self.dict == value.dict

    def __repr__(self) -> str:
        return f"DataRequirementItem({self.dict})"


def has_data_requirement(requirements: Iterable[DataRequirementItem], key: str) -> bool:
    """Return whether a collection requests data identified by ``key``.

    Consumers should use requirement items as the contract with losses instead
    of reinterpreting loss-specific configuration such as prefactors.
    """
    return any(item.key == key for item in requirements)


def min_pair_dist_requirement(min_pair_dist: float) -> DataRequirementItem | None:
    """
    Build the frame-filter requirement of a dataset's ``min_pair_dist``.

    Parameters
    ----------
    min_pair_dist : float
        The ``training_data.min_pair_dist`` value, a distance in Å. Zero or
        less leaves the dataset unfiltered.

    Returns
    -------
    DataRequirementItem or None
        The requirement of the derived ``pair_margin`` field, or None when no
        filter applies.
    """
    if min_pair_dist <= 0.0:
        return None
    # The default carries the filter distance in Å. The field holds each frame's
    # margin against that distance, a dimensionless ratio the filter compares
    # against one.
    return DataRequirementItem(
        "pair_margin",
        1,
        atomic=False,
        must=False,
        high_prec=False,
        default=min_pair_dist,
        source_policy="derived",
    )
