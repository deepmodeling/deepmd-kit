# SPDX-License-Identifier: LGPL-3.0-or-later
"""Run kernel probes with independent CUDA state."""

import json
import subprocess
import sys
from collections.abc import (
    Callable,
)
from typing import (
    Any,
)

from tests.cases.data.paths import (
    REPO_ROOT,
)


def run_in_process(probe: Callable[..., Any], *arguments: Any) -> Any:
    """Isolate CUDA caches and profiler records in a fresh interpreter."""
    module = probe.__module__
    code = (
        "import importlib, json, sys\n"
        "module = importlib.import_module(sys.argv[1])\n"
        "from deepmd.execution.runtime.target import backend_device, cuda_device\n"
        "with cuda_device(backend_device()):\n"
        "    result = getattr(module, sys.argv[2])(*json.loads(sys.argv[3]))\n"
        "print('result:', json.dumps(result))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, module, probe.__name__, json.dumps(arguments)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    (report,) = [
        line for line in result.stdout.splitlines() if line.startswith("result:")
    ]
    return json.loads(report.removeprefix("result:"))
