# SPDX-License-Identifier: LGPL-3.0-or-later
"""NumPy predictions on the periodic water frame and seeded fitting inputs.

The accompanying arrays come from the NumPy equations at c39973c35. For
each named configuration in the descriptor, fitting and model tests, the
reference uses the same parameter seeds, statistics and conditions. The
descriptor calculation extends the six positions in angstrom with periodic
images, selects explicit slots and evaluates the scalar features and
rotation basis in local atom order. The fitting calculations use Gaussian
features from the indicated seed. The model calculations retain both
frame and site outputs, including masks. The linear and blended model
cases use the seeded periodic geometry and the open or periodic five-atom
frame from the composition tests. The two expert cases use the specified
expert parameters on the two-frame H-C-O geometry with seeds 2 and 9,
respectively. Energies are in eV. Other model outputs use the units of their respective synthetic labels.

Keys have the form case/field. Descriptors and individual atomic models
use a leading atom axis. Frame calculations have a leading frame axis
followed by the atom axis for site quantities. A Cartesian component axis
has length three. The reference uses double precision inputs and outputs,
including for networks with reduced internal precision. Tolerances allow
for accumulation order and the precision of the individual networks.
"""

from pathlib import (
    Path,
)

import numpy as np
import torch


def assert_predictions(
    case: str,
    outputs: dict[str, torch.Tensor],
    *,
    atol: float = 1e-10,
    rtol: float = 1e-10,
) -> None:
    """Compare the complete set of named arrays, including shapes and dtypes."""
    with np.load(Path(__file__).with_suffix(".npz")) as arrays:
        expected = {
            key.split("/")[1]: torch.from_numpy(arrays[key])
            for key in arrays
            if key.startswith(f"{case}/")
        }
    assert expected and expected.keys() == outputs.keys()
    for name, value in outputs.items():
        actual = value.detach().cpu()
        assert torch.isfinite(actual).all(), (case, name)
        target = expected[name]
        if target.is_floating_point():
            torch.testing.assert_close(actual, target, atol=atol, rtol=rtol)
        else:
            torch.testing.assert_close(actual, target, atol=0, rtol=0)
