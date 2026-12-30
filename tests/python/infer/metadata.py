# SPDX-License-Identifier: LGPL-3.0-or-later
import zipfile
from pathlib import (
    Path,
)


def _strip_extra_model_json(src: Path, dst: Path) -> None:
    """Copy ``src`` to ``dst`` dropping any ``extra/model.json`` entry.

    ``torch.export.save`` lays the archive out as
    ``<tmp_prefix>/extra/{model,metadata,model_def_script}.json``; the
    tmp prefix is chosen at save time so we match by suffix rather than
    by an exact path.  Every other entry (including the AOTI-compiled
    binaries for ``.pt2``) is copied through unmodified.
    """
    with zipfile.ZipFile(src, "r") as zin, zipfile.ZipFile(dst, "w") as zout:
        for info in zin.infolist():
            if info.filename.endswith("extra/model.json"):
                continue
            zout.writestr(info, zin.read(info.filename))
