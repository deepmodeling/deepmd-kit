# SPDX-License-Identifier: LGPL-3.0-or-later
"""Distributed checkpoint validation and transaction rollback under Gloo."""

from contextlib import (
    closing,
)
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)
from unittest.mock import (
    patch,
)

import pytest
import torch
import torch.distributed as dist

from deepmd.data.progress import (
    DATA_PROGRESS_CHECKPOINT_KEY,
)
from deepmd.train.reporting.selection import (
    TOPK_RECORDS_INFO_KEY,
)
from deepmd.train.run import (
    Trainer,
)

from ...cases.training.checkpoint_guard import (
    checkpoint_trainer,
    record_recovered_gradients,
    validate_candidate,
)
from .ddp_launcher import (
    spawn_two_ranks,
)


def _distributed_checkpoint_worker(rank: int) -> None:
    """Run regular DDP and ZeRO-1 collection after a rank-local failure."""
    for stage in (0, 1):
        for boundary in ("live_best", "ema_best", "regular"):
            directory = Path.cwd() / f"{stage}-{boundary}"
            with closing(checkpoint_trainer(directory, stage=stage)) as trainer:
                assert trainer.rank == rank
                _check_publication(trainer, directory, boundary)
            dist.barrier()


def _check_publication(trainer: Trainer, path: Path, boundary: str) -> None:
    rank = trainer.rank
    # Distinct reader positions detect missing or swapped rank records.
    for _ in range(rank + 1):
        trainer.get_data()
    ema = boundary == "ema_best"
    if boundary != "regular":
        validator = trainer.ema_full_validator if ema else trainer.full_validator
        old_state = deepcopy(validator.state_store)

    def save(step: int) -> None:
        if boundary == "regular":
            trainer.save_checkpoint(step)
        else:
            validate_candidate(trainer, validator, step=step, metric=0.5, ema=ema)

    # Rank 0 has no accumulated norm at all. It must still join
    # the preflight and see rank 1's historical failure before
    # any checkpoint state collection (in particular ZeRO).
    if rank == 1:
        record_recovered_gradients(trainer)
    with (
        patch.object(
            trainer.checkpoints,
            "collect",
            wraps=trainer.checkpoints.collect,
        ) as collect,
        patch("torch.save", wraps=torch.save) as serialize,
        pytest.raises(RuntimeError, match="Non-finite gradient norm"),
    ):
        save(1)
    collect.assert_not_called()
    serialize.assert_not_called()
    if boundary != "regular":
        assert validator.state_store == old_state
        assert not validator.topk_records
    assert not list(path.glob("*.pt"))

    # A finite interval still saves normally. Materialize Adam
    # state so live saves exercise actual ZeRO consolidation.
    for parameter in trainer.wrapper.parameters():
        parameter.grad = torch.ones_like(parameter)
    trainer.optimizer.step()
    trainer.nonfinite_grad_guard.update(torch.tensor(1.0, device="cpu"))
    with patch.object(
        trainer.checkpoints,
        "collect",
        wraps=trainer.checkpoints.collect,
    ) as collect:
        save(2)
    if boundary != "regular":
        # Each rank records the identity of the file published by the chief.
        file_ids = [None] * dist.get_world_size()
        (record,) = validator.state_store[TOPK_RECORDS_INFO_KEY]
        dist.all_gather_object(file_ids, record["file_id"])
        assert len(set(file_ids)) == 1
    expected_calls = 2 if boundary == "regular" else 1
    if rank != 0:
        if not trainer.sharding.enabled:
            expected_calls = 0
        elif boundary == "regular":
            # All ranks own a complete EMA replica under ZeRO-1.
            expected_calls = 1
    assert collect.call_count == expected_calls
    if boundary != "regular":
        # A tie at a later step cannot displace the earlier model.
        with patch.object(
            dist, "all_gather_object", wraps=dist.all_gather_object
        ) as gather:
            save(3)
        gather.assert_not_called()
    if rank == 0:
        checkpoint_path = (
            trainer.ckpt_store.path_for(2)
            if boundary == "regular"
            else path / f"{validator.store.prefix}.{record['file_id']}-2.t-1.pt"
        )
        checkpoint = torch.load(checkpoint_path, weights_only=True)
        if ema:
            assert "optimizer" not in checkpoint
        else:
            assert len(checkpoint["optimizer"]["state"]) == len(
                trainer.checkpoints.parameters
            )
            progress = checkpoint[DATA_PROGRESS_CHECKPOINT_KEY]
            assert progress["world_size"] == 2
            assert [
                local["tasks"]["Default"]["systems"][0]["iterator"]
                for local in progress["ranks"]
            ] == [1, 2]
        if boundary != "regular":
            assert validator.state_store[TOPK_RECORDS_INFO_KEY] == [record]
            assert (record["metric"], record["step"]) == (0.5, 2)
    if boundary == "regular":
        previous = {p: p.read_bytes() for p in path.glob("*.pt")}

        def fail_ema(state: dict, target: Path, **kwargs: object) -> None:
            if isinstance(state, dict) and set(state) == {"model"}:
                target.write_bytes(b"partial")
                raise OSError("incomplete EMA checkpoint")
            original_save(state, target, **kwargs)

        original_save = torch.save
        with (
            patch("torch.save", fail_ema),
            pytest.raises(OSError if rank == 0 else RuntimeError),
        ):
            save(2)
        assert {p: p.read_bytes() for p in path.glob("*.pt")} == previous


@pytest.mark.cpu_ci
@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(), reason="Gloo is required"
)
def test_rank_local_failure_precedes_zero_checkpoint_collectives(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DEVICE", "cpu")
    spawn_two_ranks(_distributed_checkpoint_worker, tmp_path, timeout=20)
