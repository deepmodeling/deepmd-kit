# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check installed Python and native entry points from outside the checkout."""

import json
import platform
import sys
from importlib import (
    metadata,
)
from pathlib import (
    Path,
)


def check(target: str) -> dict[str, str]:
    import torch

    import deepmd
    from deepmd.execution.runtime.native import (
        load,
    )

    distribution = metadata.distribution("deepmd-kit")
    package = Path(deepmd.__file__).resolve().parent
    if package != distribution.locate_file(
        "deepmd"
    ).resolve() or not package.is_relative_to(Path(sys.prefix).resolve()):
        raise ValueError(
            f"Expected the installed distribution under {sys.prefix}, found {package}"
        )
    if deepmd.__version__ != distribution.version:
        raise ValueError(
            f"Expected version {distribution.version}, loaded {deepmd.__version__}"
        )
    library = load()
    native = target != "portable"
    if (library is not None) != native:
        raise ValueError(f"{target}: unexpected installed native runtime {library}")
    if native:
        record = json.loads((package / "lib/native.json").read_bytes())
        if (
            Path(library._name).resolve()
            != (package / "lib" / record["library"]).resolve()
        ):
            raise ValueError(f"Found a different SDK installation: {library._name}")
        if target != "native-cpu":
            torch.cuda.synchronize()
            sys.stdout.write(f"GPU {torch.cuda.get_device_properties(0)}\n")
    sys.stdout.write(
        f"DeePMD-kit {distribution.version} in {package}, Torch {torch.__version__}\n"
    )
    return {
        "system": sys.platform,
        "machine": platform.machine().lower(),
        "python": platform.python_version(),
        "version": distribution.version,
        "torch": metadata.version("torch"),
        "torch_build": str(torch.__version__),
    }


if __name__ == "__main__":
    runtime = check(sys.argv[1])
    if len(sys.argv) == 3:
        Path(sys.argv[2]).write_text(json.dumps(runtime))
