# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training profiler scheduling and trace publication."""

from __future__ import (
    annotations,
)

import json
import time
from dataclasses import (
    dataclass,
)
from pathlib import (
    Path,
)

import torch


def _verify_trace(path: Path, target: Path) -> None:
    """Reject malformed or incomplete Chrome traces before publication."""
    message = f"Profiler did not write a complete trace for {target}"

    def invalid_number(value: str) -> None:
        raise OSError(f"{message}: invalid number {value}")

    with path.open("rb") as stream:
        try:
            trace = json.load(stream, parse_constant=invalid_number)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise OSError(message) from error
    if not isinstance(trace, dict) or not isinstance(trace.get("traceEvents"), list):
        raise OSError(f"{message}: expected a traceEvents array")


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

    def _destination(self, rank: int) -> Path:
        """Apply the rank suffix immediately before the trace extension."""
        path = self.profile_file
        assert path is not None
        if self.world_size > 1:
            suffix = ".json.gz" if path.name.endswith(".json.gz") else path.suffix
            path = path.with_name(
                f"{path.name.removesuffix(suffix)}.rank{rank}{suffix}"
            )
        return path

    def destinations(self) -> list[Path]:
        """Resolve all rank-specific traces for the run's path check."""
        if self.profile_file is None:
            return []
        return [self._destination(rank) for rank in range(self.world_size)]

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

        path = self._destination(self.rank) if self.profile_file is not None else None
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
            _verify_trace(trace, target)
            if target.suffix == ".gz":
                compressed = trace.with_suffix(".json.gz")
                with trace.open("rb") as src, gzip.open(compressed, "wb") as dest:
                    shutil.copyfileobj(src, dest)
                trace = compressed
            if event is None:
                trace.replace(target)
                return
            if path is None:
                event.hardlink_to(trace)
                return
            # Stage on each destination filesystem. A hard link publishes
            # the complete event exclusively, even if timestamps collide.
            with tempfile.TemporaryDirectory(dir=event.parent) as event_dir:
                staged_event = Path(event_dir) / trace.name
                shutil.copyfile(trace, staged_event)
                event.hardlink_to(staged_event)
                try:
                    trace.replace(path)
                except OSError as failure:
                    try:
                        if event.samefile(staged_event):
                            event.unlink()
                    except OSError as cleanup:
                        failure.add_note(f"Could not roll back {event}: {cleanup}")
                    raise
