# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
    NoReturn,
)

import torch

from deepmd.dpmodel.model.base_model import (
    make_base_model,
)
from deepmd.pt.model.atomic_model.dp_atomic_model import (
    DPAtomicModel,
)
from deepmd.pt_expt.runtime import (
    env,
)
from deepmd.utils.path import (
    DPPath,
)


class BaseModel(torch.nn.Module, make_base_model()):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Construct a basic model for different tasks."""
        torch.nn.Module.__init__(self)
        self.model_def_script = ""
        self.register_buffer(
            "min_nbor_dist", torch.tensor(-1.0, dtype=torch.float64, device=env.DEVICE)
        )

    def export_lower_input_kind(self) -> str:
        """Return the lower-input ABI that preserves this model's semantics.

        Returns
        -------
        str
            ``"nlist"`` for the standard PyTorch model contract. Models with
            a graph-native deployment ABI override this method.
        """
        # The standard model truncates before forwarding to the descriptor.
        # A linear composition can contain multiple learned atomic models.
        if any(
            isinstance(module, DPAtomicModel)
            and module.descriptor.requires_full_neighbor_list()
            for module in self.modules()
        ):
            raise ValueError(
                "The standard PyTorch neighbor list truncates to sel, but the "
                "descriptor requires all neighbors within the cutoff. Use a "
                "DPA4/SeZM model with a graph lower for inference."
            )
        return "nlist"

    def compute_or_load_stat(
        self,
        sampled_func: Any,
        stat_file_path: DPPath | None = None,
        preset_observed_type: list[str] | None = None,
    ) -> NoReturn:
        """
        Compute or load the statistics parameters of the model,
        such as mean and standard deviation of descriptors or the energy bias of the fitting net.
        When `sampled` is provided, all the statistics parameters will be calculated (or re-calculated for update),
        and saved in the `stat_file_path`(s).
        When `sampled` is not provided, it will check the existence of `stat_file_path`(s)
        and load the calculated statistics parameters.

        Parameters
        ----------
        sampled_func
            The sampled data frames from different data systems.
        stat_file_path
            The path to the statistics files.
        """
        raise NotImplementedError

    def predict_atomic_outputs_for_stat(
        self,
        coord: torch.Tensor,
        atype: torch.Tensor,
        box: torch.Tensor | None,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        charge_spin: torch.Tensor | None = None,
        spin: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Return complete atomic outputs used by residual output statistics.

        Final model classes own this prediction contract because only they know
        the complete physical forward, including model-level preprocessing and
        analytical contributions. Implementations must not compute derivatives
        or mutate compile caches.

        Parameters
        ----------
        coord
            Local coordinates with shape (nf, nloc, 3).
        atype
            Local atom types with shape (nf, nloc).
        box
            Simulation cells with shape (nf, 9), or ``None``.
        fparam
            Optional frame parameters.
        aparam
            Optional atomic parameters.
        charge_spin
            Optional frame-level charge and spin conditions.
        spin
            Optional native per-atom spin vectors.

        Returns
        -------
        dict[str, torch.Tensor]
            Complete atomic outputs for output-statistics regression.
        """
        raise NotImplementedError

    @torch.jit.export
    def get_observed_type_list(self) -> list[str]:
        """Get observed types (elements) of the model during data statistics.

        Returns
        -------
        observed_type_list: a list of the observed types in this model.
        """
        raise NotImplementedError

    @torch.jit.export
    def get_model_def_script(self) -> str:
        """Get the model definition script."""
        return self.model_def_script

    @torch.jit.export
    def get_min_nbor_dist(self) -> float | None:
        """Get the minimum distance between two atoms."""
        if self.min_nbor_dist.item() == -1.0:
            return None
        return self.min_nbor_dist.item()

    @torch.jit.export
    def get_ntypes(self) -> int:
        """Returns the number of element types."""
        return len(self.get_type_map())
