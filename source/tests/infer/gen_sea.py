#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Export the water model and its metadata variant for native inference tests."""

import os
import shutil

from gen_common import (
    export_yaml,
    prepare_runtime,
)


def main() -> None:
    prepare_runtime()
    base_dir = os.path.dirname(__file__)
    pt2_path = os.path.join(base_dir, "deeppot_sea.pt2")
    export_yaml(os.path.join(base_dir, "deeppot_sea.yaml"), pt2_path)

    # Produce a variant for regression-testing the C++ "atomic &&
    # !do_atomic_virial" throw path by copying the .pt2 archive and
    # flipping the do_atomic_virial flag in its metadata.json — much
    # cheaper than running a second AOTInductor compile.  The compiled
    # graph itself supports atomic virial; only the C++ guard differs.
    pt2_no_aviral = os.path.join(base_dir, "deeppot_sea_no_atomic_virial.pt2")
    print(f"Patching to {pt2_no_aviral} ...")  # noqa: T201
    shutil.copyfile(pt2_path, pt2_no_aviral)
    _patch_no_atomic_virial(pt2_no_aviral)

    print("Done!")  # noqa: T201


def _patch_no_atomic_virial(pt2_path: str) -> None:
    """Flip do_atomic_virial=False in the metadata.json of a .pt2 archive.

    The .pt2 is a ZIP archive; the metadata blob lives at
    ``model/extra/metadata.json``.  We rewrite the archive with that one entry
    replaced and all other entries preserved verbatim.
    """
    import json
    import zipfile

    from deepmd.pt_expt.export.archive import (
        PT2_EXTRA_PREFIX,
    )

    metadata_name = PT2_EXTRA_PREFIX + "metadata.json"
    tmp_path = pt2_path + ".tmp"
    # Keep mapped tensor records uncompressed.
    with zipfile.ZipFile(pt2_path, "r") as src:
        names = src.namelist()
        meta = json.loads(src.read(metadata_name).decode("utf-8"))
        meta["do_atomic_virial"] = False
        with zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_STORED) as dst:
            for name in names:
                if name == metadata_name:
                    dst.writestr(name, json.dumps(meta))
                else:
                    dst.writestr(name, src.read(name))
    os.replace(tmp_path, pt2_path)


if __name__ == "__main__":
    main()
