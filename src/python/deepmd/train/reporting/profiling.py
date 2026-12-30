# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training profiler scheduling and trace publication."""

from __future__ import (
    annotations,
)

import time
from dataclasses import (
    dataclass,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
)

import torch

if TYPE_CHECKING:
    from deepmd.train.progress.storage import (
        CheckpointStore,
    )
    from deepmd.train.reporting.selection import (
        FullValidator,
    )


def _trace_is_closed(path: Path) -> bool:
    """Detect a truncated Chrome trace without deserializing the events."""
    import re

    strings = re.compile(rb'"[^"\\]*(?:\\.[^"\\]*)*"')
    depth = 0
    last = b""
    with path.open("rb") as stream:
        for line in stream:
            tokens = strings.sub(b"", line).strip()
            if b'"' in tokens:
                return False
            depth += tokens.count(b"{") - tokens.count(b"}")
            if tokens:
                last = tokens[-1:]
    return depth == 0 and last == b"}"


@dataclass(frozen=True)
class TraceOutput:
    """Trace destinations for one training rank."""

    profile_file: Path | None
    profile_log_dir: Path | None
    rank: int
    world_size: int

    @classmethod
    def from_config(
        cls, training_params: dict, rank: int, world_size: int
    ) -> TraceOutput:
        profile_file = (
            Path(training_params.get("profiling_file", "timeline.json"))
            if training_params.get("profiling")
            else None
        )
        profile_log_dir = (
            Path(training_params.get("tensorboard_log_dir", "log"))
            if training_params.get("enable_profiler")
            else None
        )
        return cls(profile_file, profile_log_dir, rank, world_size)

    @property
    def destination(self) -> Path | None:
        """Return the effective Chrome trace path for this rank."""
        path = self.profile_file
        if path is not None and self.world_size > 1:
            suffix = ".json.gz" if path.name.endswith(".json.gz") else path.suffix
            path = path.with_name(
                f"{path.name.removesuffix(suffix)}.rank{self.rank}{suffix}"
            )
        return path

    def check_paths(
        self,
        *outputs: Path | None,
        stores: tuple[CheckpointStore, ...] = (),
        validators: tuple[FullValidator | None, ...] = (),
    ) -> None:
        """Reject paths shared with a training artifact or numbered checkpoint."""
        target = self.destination
        if target is None:
            return
        path = target.resolve()
        files = [output for output in outputs if output is not None]
        for store in stores:
            files.append(store.alias)
            if store.pointer_file is not None:
                files.append(store.pointer_file)
            if store.holds(path):
                raise ValueError(f"profiling_file conflicts with checkpoint {target}")
        for validator in validators:
            if validator is None:
                continue
            files.append(validator.full_val_file)
            if (
                path.parent == validator.checkpoint_dir.resolve()
                and validator.best_checkpoint_pattern.fullmatch(path.name)
            ):
                raise ValueError(
                    f"profiling_file conflicts with best checkpoint {target}"
                )
        if any(path == output.resolve() for output in files):
            raise ValueError(f"profiling_file conflicts with training output {target}")

    def create_profiler(
        self, steps: int, *, device: torch.device
    ) -> torch.profiler.profile | None:
        if steps <= 0 or (self.profile_file is None and self.profile_log_dir is None):
            return None
        active = min(3, steps)
        wait = min(1, steps - active)
        warmup = min(15, steps - active - wait)
        activities = [torch.profiler.ProfilerActivity.CPU]
        if device.type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        return torch.profiler.profile(
            activities=activities,
            record_shapes=True,
            with_stack=True,
            schedule=torch.profiler.schedule(
                wait=wait, warmup=warmup, active=active, repeat=1
            ),
            on_trace_ready=self.write,
        )

    def write(self, profiler: torch.profiler.profile) -> None:
        import gzip
        import shutil
        import tempfile

        path = self.destination
        event = None
        if self.profile_log_dir is not None:
            self.profile_log_dir.mkdir(parents=True, exist_ok=True)
            extension = (
                "json.gz" if path is not None and path.suffix == ".gz" else "json"
            )
            event = (
                self.profile_log_dir
                / f"rank{self.rank}.{time.time_ns()}.pt.trace.{extension}"
            )
        target = path if path is not None else event
        if target is None:
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as staging:
            trace = Path(staging) / "trace.json"
            profiler.export_chrome_trace(str(trace))
            if not _trace_is_closed(trace):
                raise OSError(f"Profiler did not write a complete trace for {target}")
            if target.suffix == ".gz":
                compressed = trace.with_suffix(".json.gz")
                with trace.open("rb") as src, gzip.open(compressed, "wb") as dest:
                    shutil.copyfileobj(src, dest)
                trace = compressed
            if event is not None and path is not None:
                with tempfile.TemporaryDirectory(dir=event.parent) as event_dir:
                    staged_event = Path(event_dir) / trace.name
                    shutil.copyfile(trace, staged_event)
                    staged_event.replace(event)
            trace.replace(target)
