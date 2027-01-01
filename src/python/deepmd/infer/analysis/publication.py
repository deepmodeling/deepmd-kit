# SPDX-License-Identifier: LGPL-3.0-or-later
"""Protect source datasets while publishing analysis outputs."""

from __future__ import (
    annotations,
)

from contextlib import (
    contextmanager,
)
from itertools import (
    chain,
)
from pathlib import (
    Path,
)
from shutil import (
    copyfileobj,
)
from tempfile import (
    TemporaryDirectory,
)
from typing import (
    TYPE_CHECKING,
)

from deepmd.data.reading.paths import (
    system_files,
)
from deepmd.files.identity import (
    check_output_paths,
)
from deepmd.files.log_file import (
    log_destinations,
)
from deepmd.files.publication import (
    append_file,
    publish_dataset,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
        Iterator,
    )

    from deepmd.data.reading.paths import (
        SystemPath,
    )
    from deepmd.files.identity import (
        InputFile,
    )


@contextmanager
def staged_results(
    directory: Path,
    inputs: Iterable[str | Path | InputFile],
    targets: Iterable[Path] | None = None,
    *,
    systems: Iterable[str | SystemPath] = (),
    append: bool = False,
) -> Iterator[Path]:
    """Publish result files only after every system has been evaluated.

    Deviation paths are known before reading the data. Detail filenames
    depend on the observed labels and frame groups. Validate the whole set
    of destinations before replacing any file or appending the new rows.
    """
    inputs = tuple(inputs)
    systems = tuple(systems)
    if targets is not None:
        outputs = [*targets, *log_destinations()]
        check_output_paths(
            outputs, chain(inputs, system_files(systems, outputs=outputs))
        )
    elif not directory.exists():
        check_output_paths([directory], system_files(systems, outputs=[directory]))
    directory.mkdir(parents=True, exist_ok=True)
    # Resolve directory links before tempfile normalizes the path.
    directory = directory.resolve()
    with TemporaryDirectory(dir=directory) as workspace:
        staged = Path(workspace)
        yield staged
        files = {directory / path.name: path for path in staged.iterdir()}
        if not files:
            return
        # A reader may close after its original path has been replaced.
        # Check both pinned identities and current paths at publication.
        check_output_paths(
            files,
            chain(inputs, log_destinations(), system_files(systems, outputs=files)),
        )
        for target in files:
            if target.exists() and not target.is_file():
                raise ValueError(f"Expected a regular output file, got {target}.")
        if len(files) > 1:
            publish_dataset(files, directory)
            return
        target, path = files.popitem()
        if append and target.exists():
            with append_file(target) as output, path.open("rb") as source:
                copyfileobj(source, output)
        else:
            path.replace(target)
