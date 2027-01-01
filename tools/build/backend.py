# SPDX-License-Identifier: LGPL-3.0-or-later
"""PEP 517 hooks for the Python and native DeePMD-kit distributions."""

from __future__ import (
    annotations,
)

import os
import tomllib
from argparse import (
    ArgumentParser,
)
from contextlib import (
    ExitStack,
    contextmanager,
)
from pathlib import (
    Path,
)
from tempfile import (
    TemporaryDirectory,
)
from typing import (
    TYPE_CHECKING,
    Literal,
)

from scikit_build_core import (
    build,
)
from scikit_build_core.builder.builder import (
    get_cmake_args_from_settings,
)
from scikit_build_core.settings.skbuild_read_settings import (
    SettingsReader,
)

from . import (
    resources,
)
from .metadata import (
    ROOT,
    active_build,
    resolve,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

type Settings = dict[str, str | list[str]]
type State = Literal[
    "wheel", "editable", "metadata_wheel", "metadata_editable", "sdist"
]


def _settings(
    config: Settings | None, state: State
) -> tuple[Settings, str | None, str | None]:
    settings = dict(config or {})
    native = settings.pop("deepmd.native", None)
    release = settings.pop("deepmd.release", None)
    if isinstance(native, list) or isinstance(release, list):
        raise ValueError("Choose a single DeePMD build target.")
    if release is not None and state not in ("wheel", "metadata_wheel"):
        raise ValueError("deepmd.release requires a direct wheel build.")
    if state == "sdist" and native is not None:
        raise ValueError("Select deepmd.native when building the wheel from the sdist.")
    compiled = native is not None or release is not None
    if compiled:
        settings.setdefault("wheel.cmake", "true")
    with (ROOT / "pyproject.toml").open("rb") as stream:
        effective = SettingsReader(tomllib.load(stream), settings, state=state).settings
    if (
        effective.sdist.cmake
        or effective.wheel.cmake != compiled
        or effective.wheel.platlib not in (None, compiled)
        or effective.wheel.tags
        or effective.wheel.py_api
    ):
        raise ValueError(
            "Wheel contents and tags are determined by the DeePMD build target."
        )
    if compiled:
        if effective.install.components != ["python"] or effective.wheel.install_dir:
            raise ValueError(
                "Native wheels require the python component at the wheel root."
            )
        # Only the project selects the build family and the LibTorch paired to
        # the wheel. Delegate all other CMake option precedence to the backend.
        parser = ArgumentParser(add_help=False)
        parser.add_argument("-D", action="append", default=[])
        args, _ = parser.parse_known_args(
            get_cmake_args_from_settings(effective, os.environ)
        )
        options = {
            key.partition(":")[0].partition("=")[0]
            for key in (*effective.cmake.define, *args.D)
        }
        reserved = {"Torch_DIR", "Torch_ROOT", "DEEPMD_NATIVE", "DEEPMD_CUDA_VERSION"}
        if release is not None:
            reserved.update(
                {
                    "CMAKE_CUDA_ARCHITECTURES",
                    "DEEPMD_ENABLE_DPA4_ALL_SHAPES",
                    "DEEPMD_ENABLE_DPA4_FP64",
                }
            )
        if options & reserved:
            raise ValueError(
                f"Conflicting CMake settings: {sorted(options & reserved)}"
            )
    return settings, native, release


@contextmanager
def _configured(config: Settings | None, state: State) -> Iterator[Settings]:
    settings, native, release = _settings(config, state)
    target = resolve(native, release)
    for key, value in target.defines.items():
        settings[f"cmake.define.{key}"] = value
    with ExitStack() as stack:
        stack.callback(active_build.reset, active_build.set(target))
        if state == "sdist":
            for source in resources.select(ROOT):
                settings[f"sdist.force-include.{source.as_posix()}"] = source.as_posix()
        elif state in ("wheel", "editable"):
            staging = Path(stack.enter_context(TemporaryDirectory()))
            resources.stage(ROOT, staging)
            for path in sorted(staging.rglob("*")):
                if not path.is_file():
                    continue
                destination = path.relative_to(staging).as_posix()
                # A redirect-mode editable otherwise points .py assets and
                # top-level data files at the transient staging directory.
                if state == "editable":
                    path = path.rename(path.with_name(path.name + ".data"))
                settings[f"wheel.force-include.{path.as_posix()}"] = destination
        yield settings


def get_requires_for_build_sdist(config_settings: Settings | None = None) -> list[str]:
    settings, _, _ = _settings(config_settings, "sdist")
    return build.get_requires_for_build_sdist(settings)


def get_requires_for_build_wheel(config_settings: Settings | None = None) -> list[str]:
    settings, _, _ = _settings(config_settings, "wheel")
    return build.get_requires_for_build_wheel(settings)


def get_requires_for_build_editable(
    config_settings: Settings | None = None,
) -> list[str]:
    settings, _, _ = _settings(config_settings, "editable")
    return build.get_requires_for_build_editable(settings)


def prepare_metadata_for_build_wheel(
    metadata_directory: str, config_settings: Settings | None = None
) -> str:
    with _configured(config_settings, "metadata_wheel") as settings:
        return build.prepare_metadata_for_build_wheel(metadata_directory, settings)


def prepare_metadata_for_build_editable(
    metadata_directory: str, config_settings: Settings | None = None
) -> str:
    with _configured(config_settings, "metadata_editable") as settings:
        return build.prepare_metadata_for_build_editable(metadata_directory, settings)


def build_sdist(sdist_directory: str, config_settings: Settings | None = None) -> str:
    with _configured(config_settings, "sdist") as settings:
        return build.build_sdist(sdist_directory, settings)


def build_wheel(
    wheel_directory: str,
    config_settings: Settings | None = None,
    metadata_directory: str | None = None,
) -> str:
    with _configured(config_settings, "wheel") as settings:
        return build.build_wheel(wheel_directory, settings, metadata_directory)


def build_editable(
    wheel_directory: str,
    config_settings: Settings | None = None,
    metadata_directory: str | None = None,
) -> str:
    with _configured(config_settings, "editable") as settings:
        return build.build_editable(wheel_directory, settings, metadata_directory)
