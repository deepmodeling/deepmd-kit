# SPDX-License-Identifier: LGPL-3.0-or-later
import pickle
from collections.abc import (
    Callable,
)
from importlib.util import (
    find_spec,
)
from typing import (
    TYPE_CHECKING,
    ClassVar,
)

from deepmd.backend.backend import (
    Backend,
)

FITTING_PRODUCTS = {"auto": 6, "fp32": 0, "fp16x6": 6, "fp16x3": 3}

if TYPE_CHECKING:
    from argparse import (
        Namespace,
    )

    from deepmd.dpmodel.neighbor.statistics import (
        NeighborStat,
    )
    from deepmd.infer.deep_eval import (
        DeepEvalBackend,
    )
    from deepmd.nvalchemi import (
        NValchemiAdapter,
    )


@Backend.register("pt-expt")
@Backend.register("pytorch-exportable")
class PyTorchExportableBackend(Backend):
    """PyTorch exportable backend."""

    name = "PyTorch-Exportable"
    """The formal name of the backend."""
    features: ClassVar[Backend.Feature] = (
        Backend.Feature.ENTRY_POINT
        | Backend.Feature.DEEP_EVAL
        | Backend.Feature.NEIGHBOR_STAT
        | Backend.Feature.IO
        | Backend.Feature.NVALCHEMI
    )
    """The features of the backend."""
    output_suffixes: ClassVar[tuple[str, ...]] = (".pte", ".pt2")
    suffixes: ClassVar[list[str]] = [*output_suffixes, ".pt"]

    @classmethod
    def match_filename(cls, filename: str) -> int:
        """Claim shared .pt inputs only when their weights identify PT-expt."""
        if not str(filename).lower().endswith(".pt"):
            return super().match_filename(filename)
        from deepmd.pt_expt.checkpoint import (
            CheckpointPath,
        )

        try:
            dialect = CheckpointPath.probe(filename)
        except (
            ImportError,
            OSError,
            EOFError,
            ValueError,
            RuntimeError,
            pickle.UnpicklingError,
        ):
            # Invalid or unavailable archives retain the suffix owner's diagnostic.
            return 0
        return 2 if dialect == "pt-expt" else 0

    def is_available(self) -> bool:
        """Check if the backend is available.

        Returns
        -------
        bool
            Whether the backend is available.
        """
        return find_spec("torch") is not None

    @property
    def entry_point_hook(self) -> Callable[["Namespace"], None]:
        """The entry point hook of the backend.

        Returns
        -------
        Callable[[Namespace], None]
            The entry point hook of the backend.
        """
        from deepmd.pt_expt.entrypoints.main import main as deepmd_main

        return deepmd_main

    @property
    def deep_eval(self) -> type["DeepEvalBackend"]:
        """The Deep Eval backend of the backend.

        Returns
        -------
        type[DeepEvalBackend]
            The Deep Eval backend of the backend.
        """
        from deepmd.pt_expt.infer.deep_eval import (
            DeepEval,
        )

        return DeepEval

    @property
    def nvalchemi_adapter(self) -> type["NValchemiAdapter"]:
        """Return the PT-expt graph adapter."""
        from deepmd.pt_expt.infer.nvalchemi_adapter import (
            PTExptAdapter,
        )

        return PTExptAdapter

    @property
    def neighbor_stat(self) -> type["NeighborStat"]:
        """The neighbor statistics of the backend.

        Returns
        -------
        type[NeighborStat]
            The neighbor statistics of the backend.
        """
        from deepmd.pt_expt.neighbor.statistics import (
            NeighborStat,
        )

        return NeighborStat

    @property
    def serialize_hook(self) -> Callable[[str], dict]:
        """The serialize hook to convert the model file to a dictionary.

        Returns
        -------
        Callable[[str], dict]
            The serialize hook of the backend.
        """
        from deepmd.pt_expt.export.serialization import (
            serialize_from_file,
        )

        return serialize_from_file

    @property
    def deserialize_hook(self) -> Callable[[str, dict], list[str]]:
        """The deserialize hook to convert the dictionary to a model file.

        Returns
        -------
        Callable[[str, dict], list[str]]
            The hook returns the ordered method citation keys stored in the artifact.
        """
        from deepmd.pt_expt.export.serialization import (
            deserialize_to_file,
        )

        return deserialize_to_file
