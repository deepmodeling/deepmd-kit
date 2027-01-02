# SPDX-License-Identifier: LGPL-3.0-or-later
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from tests.support.training.publication import (
    publish_validation,
)


@pytest.mark.parametrize("metric", ["e", "v"])
def test_resume_per_atom_ranking(tmp_path: Path, metric: str) -> None:
    from deepmd.metrics.reduction import (
        MetricTotal,
    )
    from deepmd.train.options.validation import (
        ENERGY_FULL_VALIDATION_PROFILE,
    )
    from deepmd.train.reporting.selection import (
        FullValidator,
        validation_ranking_id,
    )
    from deepmd.train.reporting.validation import (
        compute_system_metrics,
    )
    from deepmd.train.reporting.validation_log import (
        validation_report,
    )

    state = {
        "full_validation_metric": f"{metric}:mae",
        "full_validation_topk_records": [{"step": 1, "metric": 0.5}],
    }
    old = tmp_path / "best.ckpt-1.t-1.pt"
    old.write_bytes(b"original")

    def resume(
        source: str = "water",
        *,
        save_best: bool = True,
        criterion: str = metric,
        interface_dtype: str = "torch.float64",
    ) -> FullValidator:
        report = validation_report(ENERGY_FULL_VALIDATION_PROFILE, f"{criterion}:mae")
        validator = FullValidator(
            report=report,
            ranking_id=validation_ranking_id(
                report, (source,), interface_dtype=interface_dtype
            ),
            batches=(scores,),
            compare=lambda batch: batch,
            start_step=0,
            validation_freq=1,
            save_best=save_best,
            full_val_file=tmp_path / "val.log",
            state_store=state,
            num_steps=10,
            rank=0,
            restart_training=True,
            checkpoint_dir=tmp_path,
        )
        validator.restore()
        return validator

    scores = compute_system_metrics(
        ENERGY_FULL_VALIDATION_PROFILE,
        {"energy": np.ones((2, 1)), "virial": np.full((2, 9), 2.0)},
        {
            "type": np.array([[0, -1], [0, 1]]),
            "energy": np.zeros((2, 1)),
            "virial": np.zeros((2, 9)),
            "find_energy": 1.0,
            "find_virial": 1.0,
        },
        True,
    )
    result = publish_validation(resume(), 2)
    expected = 0.75 if metric == "e" else 1.5
    assert result.selected_metric_key == f"mae_{metric}_per_atom"
    assert result.selected_metric_value == pytest.approx(expected)
    record = resume().topk_records[0]
    assert record.step == 2
    assert record.metric == pytest.approx(expected)
    first = Path(result.saved_best_path)
    assert not resume("nio").topk_records
    assert not resume(interface_dtype="torch.float32").topk_records
    assert resume().topk_records == [record]
    first.write_bytes(b"water")
    assert not resume().topk_records
    other = resume("nio")
    assert not other.topk_records
    second = publish_validation(other, 3, "nio")
    published = resume("nio").topk_records
    assert published[0].step == 3
    # A better score with saving disabled cannot replace a published candidate.
    scores = {result.selected_metric_key: MetricTotal(0.0, 1.0, "mean")}
    paused = publish_validation(resume("nio", save_best=False), 4)
    assert paused.selected_metric_value == 0.0
    scores = {result.selected_metric_key: MetricTotal(expected * 2, 1.0, "mean")}
    resumed = resume("nio")
    assert resumed.topk_records == published
    assert publish_validation(resumed, 5).saved_best_path is None
    # Switching back to a metric cannot confer ownership of a preceding run.
    alternate = "v" if metric == "e" else "e"
    scores[f"mae_{alternate}_per_atom"] = MetricTotal(0.1, 1.0, "mean")
    for step, criterion in enumerate((alternate, metric), 6):
        saved = publish_validation(resume("nio", criterion=criterion), step)
        assert Path(saved.saved_best_path).is_file()
    assert first.read_bytes() == b"water"
    assert torch.load(second.saved_best_path, weights_only=True)["payload"] == "nio"
    assert old.read_bytes() == b"original"
