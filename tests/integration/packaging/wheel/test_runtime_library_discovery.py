# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check first use when an external client loads the SDK before Python."""

import ctypes
import json
import shutil
import subprocess
import sys
from importlib import (
    metadata,
)
from pathlib import (
    Path,
)

import pytest


@pytest.mark.native_ci
@pytest.mark.skipif(sys.platform != "linux", reason="Uses the ELF SONAME")
def test_preloaded_sdk(tmp_path: Path) -> None:
    """Use a fresh dispatcher even when other tests have loaded the wheel."""
    subprocess.run([sys.executable, __file__], check=True, cwd=tmp_path)


if __name__ == "__main__":
    import torch

    from deepmd.execution.runtime.native import (
        load,
    )

    directory = Path(metadata.distribution("deepmd-kit").locate_file("deepmd/lib"))
    record = json.loads((directory / "native.json").read_bytes())
    library = directory / record["library"]
    first = ctypes.CDLL(shutil.copyfile(library, Path.cwd() / library.name))
    assert first.dp_initialize(record["abi"], b"another build", None) != 0
    assert not hasattr(torch.ops.deepmd, "neighbor_search")

    # A failed registration must leave the namespace usable. A fragment can
    # declare an operator without claiming the whole namespace.
    fragment = torch.library.Library("deepmd", "FRAGMENT")
    fragment.define("existing(Tensor x) -> Tensor")
    with pytest.raises(RuntimeError, match="deepmd::existing"):
        load()
    assert not hasattr(torch.ops.deepmd, "neighbor_search")
    del fragment

    loaded = load()
    assert loaded is not None and loaded._handle == first._handle
    assert hasattr(torch.ops.deepmd, "neighbor_search")
    second = ctypes.CDLL(library)
    assert second.dp_initialize(record["abi"], record["build_id"].encode(), None) != 0
