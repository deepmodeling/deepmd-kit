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


def check(target: str) -> dict:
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
    torch_package = Path(torch.__file__).resolve().parent
    torch_dist = metadata.distribution("torch")
    # PyPI builds can report a local CUDA suffix only at import time.
    torch_build = str(torch.__version__)
    if (
        torch_package != torch_dist.locate_file("torch").resolve()
        or not torch_package.is_relative_to(Path(sys.prefix).resolve())
        or torch_dist.version not in (torch_build, torch_build.partition("+")[0])
    ):
        raise ValueError(
            f"Expected installed torch {torch_dist.version} under {sys.prefix}, "
            f"loaded {torch_build} in {torch_package}"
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
        "torch": torch_dist.version,
        "torch_build": torch_build,
        "abi": record["abi"] if native else None,
        "dependencies": {
            dist.name: dist.version
            for dist in metadata.distributions(path=[str(package.parent)])
        },
    }


if __name__ == "__main__":
    runtime = check(sys.argv[1])
    if len(sys.argv) == 3:
        Path(sys.argv[2]).write_text(json.dumps(runtime))
