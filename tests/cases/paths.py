# SPDX-License-Identifier: LGPL-3.0-or-later
from pathlib import (
    Path,
)

CASES = Path(__file__).resolve().parent
EXAMPLES = CASES.parents[1] / "examples"
infer_path = CASES / "infer"
