# SPDX-License-Identifier: LGPL-3.0-or-later
import math
from collections.abc import (
    Callable,
)
from pathlib import (
    Path,
)
from typing import (
    Any,
)

import pytest

from deepmd.dpmodel.train import (
    AbstractTrainer,
    LearningCurveWriter,
    RankContext,
    TrainerConfig,
    TrainingMetricAccumulator,
    TrainingTask,
    TrainingTaskCollection,
    TrainStepResult,
)
from deepmd.dpmodel.train.trainer import (
    run_on_chief,
)


class DummyData:
    def __init__(self, values: list[float]) -> None:
        self.values = values
        self.index = 0
        self.requirements: list[Any] = []

    def __len__(self) -> int:
        return len(self.values)

    def get_batch(self) -> dict[str, float]:
        value = self.values[self.index % len(self.values)]
        self.index += 1
        return {"value": value}

    def add_data_requirements(self, requirements: list[Any]) -> None:
        self.requirements.extend(requirements)


class DummyTrainer(AbstractTrainer):
    def __init__(
        self,
        trainer_config: TrainerConfig,
        *,
        rank_context: RankContext | None = None,
        metric_accumulator: TrainingMetricAccumulator | None = None,
    ) -> None:
        super().__init__(
            trainer_config,
            rank_context=rank_context,
            metric_accumulator=metric_accumulator,
        )
        self.steps: list[tuple[str, int, float]] = []
        self.checkpoints: list[int] = []
        self.skipped: set[int] = set()

    def train_step(self, task: TrainingTask, step: int) -> TrainStepResult:
        batch = task.training_data.get_batch()
        self.steps.append((task.key, step, batch["value"]))
        return TrainStepResult(
            task_key=task.key,
            step=step,
            payload=batch,
            train_results=None if step in self.skipped else {"rmse": batch["value"]},
            step_applied=step not in self.skipped,
        )

    def evaluate_training(
        self,
        task: TrainingTask,
        step: int,
        step_result: TrainStepResult | None,
    ) -> dict[str, float]:
        if step_result is None or step_result.task_key != task.key:
            return {"rmse": 0.0}
        return {"rmse": float(step_result.payload["value"])}

    def evaluate_validation(
        self,
        task: TrainingTask,
        step: int,
        step_result: TrainStepResult | None,
    ) -> dict[str, float] | None:
        if task.validation_data is None:
            return None
        values = [
            float(task.validation_data.get_batch()["value"])
            for _ in range(task.valid_numb_batch)
        ]
        return {"rmse": sum(values) / len(values)}

    def learning_rate(self, step: int) -> float:
        return 0.1 / (step + 1)

    def save_checkpoint(self, step: int) -> None:
        self.checkpoints.append(step)


def _lcurve_steps(path: Path) -> list[int]:
    steps = []
    for line in path.read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        steps.append(int(line.split()[0]))
    return steps


def test_single_task_collection_adds_requirements() -> None:
    train_data = DummyData([1.0])
    valid_data = DummyData([2.0])
    tasks = TrainingTaskCollection.single(
        train_data,
        valid_data,
        data_requirements=["energy"],
    )

    task = tasks.select()
    task.add_data_requirements()

    assert not tasks.is_multitask
    assert tasks.select() is task
    assert train_data.requirements == ["energy"]
    assert valid_data.requirements == ["energy"]


def test_task_collection_rejects_duplicate_sequence_keys() -> None:
    with pytest.raises(ValueError, match="unique"):
        TrainingTaskCollection(
            [
                TrainingTask("task", DummyData([1.0])),
                TrainingTask("task", DummyData([2.0])),
            ]
        )


def test_task_collection_rejects_unknown_probability_keys() -> None:
    with pytest.raises(ValueError, match="Unknown task probabilities"):
        TrainingTaskCollection(
            [
                TrainingTask("task_a", DummyData([1.0])),
                TrainingTask("task_b", DummyData([2.0])),
            ],
            probabilities={"task_a": 1.0, "task_b": 1.0, "stale": 1.0},
        )


def test_learning_curve_row_uses_training_metric_order() -> None:
    row = LearningCurveWriter().format_row(
        step=1,
        learning_rate=0.1,
        train_results={"rmse": 1.0, "mae": 2.0},
        valid_results={"mae": 3.0},
    )

    assert row.split() == ["1", "nan", "1.00e+00", "3.00e+00", "2.00e+00", "1.0e-01"]


def test_single_task_averages_only_training_steps(tmp_path: Path) -> None:
    train_data = DummyData([1.0, 3.0, 9.0])
    valid_data = DummyData([20.0, 30.0])
    path = tmp_path / "averages.out"
    trainer = DummyTrainer(
        TrainerConfig(num_steps=3, disp_freq=3, disp_file=str(path)),
        metric_accumulator=TrainingMetricAccumulator({"Default": ("rmse",)}),
    )
    trainer.run(TrainingTaskCollection.single(train_data, valid_data))
    rows = [
        line.split()
        for line in path.read_text().splitlines()
        if not line.startswith("#")
    ]
    assert [float(row[2]) for row in rows] == [1.0, 6.0]
    assert [float(row[1]) for row in rows] == [20.0, 30.0]
    assert train_data.index == 3
    assert valid_data.index == 2


@pytest.mark.parametrize("average", [False, True])
def test_skipped_display_step(tmp_path: Path, average: bool) -> None:
    """Only applied steps contribute, while validation keeps its own clock."""
    path = tmp_path / "skipped.out"
    trainer = DummyTrainer(
        TrainerConfig(num_steps=6, disp_freq=3, disp_file=str(path)),
        metric_accumulator=TrainingMetricAccumulator({"Default": ("rmse",)})
        if average
        else None,
    )
    trainer.skipped = {0, 2, 3, 4, 5}
    data = DummyData([float("nan"), 3.0, float("nan"), 7.0, 8.0, 9.0])
    trainer.run(TrainingTaskCollection.single(data, DummyData([1.0, 2.0, 3.0])))
    rows = [
        line.split()
        for line in path.read_text().splitlines()
        if not line.startswith("#")
    ]
    assert [float(row[1]) for row in rows] == [1.0, 2.0, 3.0]
    first, middle, last = (float(row[2]) for row in rows)
    assert math.isnan(first) and math.isnan(last)
    assert middle == 3.0 if average else math.isnan(middle)


@pytest.mark.parametrize("average", [False, True])
def test_display_failure_reaches_peers(tmp_path: Path, average: bool) -> None:
    """A skipped batch permits progress, but an applied NaN stops every rank."""
    notifications: list[bool] = []

    class DistributedTrainer(DummyTrainer):
        def _run_on_chief(self, action: Callable[[], None], *, operation: str) -> None:
            def broadcast(failed: bool) -> bool:
                if self.rank_context.is_chief:
                    notifications.append(failed)
                    return failed
                return notifications.pop(0)

            run_on_chief(
                action,
                is_chief=self.rank_context.is_chief,
                synchronize_failure=broadcast,
                operation=operation,
            )

    for rank, error in enumerate(
        ("NaN detected", "Rank 0 failed during training display")
    ):
        trainer = DistributedTrainer(
            TrainerConfig(
                num_steps=3, disp_freq=1, disp_file=str(tmp_path / "nan.out")
            ),
            rank_context=RankContext(rank=rank, world_size=2),
            metric_accumulator=TrainingMetricAccumulator({"Default": ("rmse",)})
            if average
            else None,
        )
        trainer.skipped = {0}
        data = DummyData([float("nan"), float("nan") if rank == 0 else 1.0, 2.0])
        with pytest.raises(RuntimeError, match=error):
            trainer.run(TrainingTaskCollection.single(data))
        assert data.index == 2
    assert not notifications


def test_nonchief_resets_metric_windows(tmp_path: Path) -> None:
    accumulator = TrainingMetricAccumulator({"Default": ("rmse",)})
    trainer = DummyTrainer(
        TrainerConfig(num_steps=2, disp_freq=2, disp_file=str(tmp_path / "rank.out")),
        rank_context=RankContext(rank=1, world_size=2),
        metric_accumulator=accumulator,
    )
    trainer.run(TrainingTaskCollection.single(DummyData([1.0, 3.0])))
    assert accumulator.count("Default") == 0
    assert not (tmp_path / "rank.out").exists()


def test_abstract_trainer_drives_single_task_loop(tmp_path: Path) -> None:
    lcurve = tmp_path / "lcurve.out"
    trainer = DummyTrainer(
        TrainerConfig(
            num_steps=3,
            disp_file=str(lcurve),
            disp_freq=2,
            save_freq=2,
            timing_in_training=False,
        )
    )
    tasks = TrainingTaskCollection.single(
        DummyData([1.0, 2.0, 3.0]),
        DummyData([10.0, 20.0]),
        valid_numb_batch=2,
    )

    trainer.run(tasks)

    assert trainer.steps == [
        ("Default", 0, 1.0),
        ("Default", 1, 2.0),
        ("Default", 2, 3.0),
    ]
    assert trainer.checkpoints == [2, 3]
    assert _lcurve_steps(lcurve) == [1, 2]
    assert "rmse_val" in lcurve.read_text()


def test_progress_is_logged_after_the_losses(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Each display reports the losses first and closes with the wall time.

    The order matches the other backends, so a single log parser serves them
    all, and the run ends with the average step time.
    """
    trainer = DummyTrainer(
        TrainerConfig(
            num_steps=4,
            disp_file=str(tmp_path / "lcurve.out"),
            disp_freq=2,
            save_freq=4,
        )
    )
    tasks = TrainingTaskCollection.single(DummyData([1.0]), DummyData([2.0]))

    with caplog.at_level("INFO", logger="deepmd.dpmodel.train.trainer"):
        trainer.run(tasks)

    messages = [record.message for record in caplog.records]
    display = [message for message in messages if message.startswith("Batch       2:")]
    assert [segment.split(":")[1].strip().split(" ")[0] for segment in display] == [
        "trn",
        "val",
        "total",
    ]
    assert any(message.startswith("average training time:") for message in messages)


def test_non_chief_rank_skips_user_visible_outputs(tmp_path: Path) -> None:
    lcurve = tmp_path / "lcurve.out"
    trainer = DummyTrainer(
        TrainerConfig(
            num_steps=3,
            disp_file=str(lcurve),
            disp_freq=1,
            save_freq=1,
            timing_in_training=False,
        ),
        rank_context=RankContext(rank=1, world_size=2),
    )
    tasks = TrainingTaskCollection.single(
        DummyData([1.0, 2.0, 3.0]),
        DummyData([10.0]),
    )

    trainer.run(tasks)

    assert trainer.steps == [
        ("Default", 0, 1.0),
        ("Default", 1, 2.0),
        ("Default", 2, 3.0),
    ]
    assert trainer.checkpoints == []
    assert not lcurve.exists()


def test_collective_checkpointing_reaches_every_rank(tmp_path: Path) -> None:
    class CollectiveTrainer(DummyTrainer):
        @property
        def checkpoint_is_collective(self) -> bool:
            return True

    lcurve = tmp_path / "lcurve.out"
    trainer = CollectiveTrainer(
        TrainerConfig(
            num_steps=2,
            disp_file=str(lcurve),
            disp_freq=1,
            save_freq=1,
            timing_in_training=False,
        ),
        rank_context=RankContext(rank=1, world_size=2),
    )

    trainer.run(TrainingTaskCollection.single(DummyData([1.0, 2.0]), DummyData([10.0])))

    # Assembling a checkpoint from shards is collective, so a non-chief rank
    # takes part in it while still writing none of the chief's own output.
    assert trainer.checkpoints == [1, 2]
    assert not lcurve.exists()


def test_abstract_trainer_runs_full_validation_before_checkpoint(
    tmp_path: Path,
) -> None:
    class RecordingTrainer(DummyTrainer):
        def __init__(self, trainer_config: TrainerConfig) -> None:
            super().__init__(trainer_config)
            self.events: list[str] = []

        def run_full_validation(
            self,
            *,
            step: int,
            display_step: int,
            learning_rate: float,
        ) -> None:
            self.events.append(f"full:{display_step}:{learning_rate:.2f}")

        def save_checkpoint(self, step: int) -> None:
            self.events.append(f"save:{step}")
            super().save_checkpoint(step)

    trainer = RecordingTrainer(
        TrainerConfig(
            num_steps=2,
            disp_file=str(tmp_path / "lcurve.out"),
            disp_freq=1,
            save_freq=1,
            display_in_training=False,
        )
    )

    trainer.run(TrainingTaskCollection.single(DummyData([1.0, 2.0])))

    assert trainer.events == ["full:1:0.10", "save:1", "full:2:0.05", "save:2"]


def test_abstract_trainer_tears_down_when_lcurve_open_fails(tmp_path: Path) -> None:
    events: list[str] = []

    def record_begin(tasks: TrainingTaskCollection) -> None:
        events.append("begin")

    def record_end(tasks: TrainingTaskCollection) -> None:
        events.append("end")

    trainer = DummyTrainer(
        TrainerConfig(
            num_steps=1,
            disp_file=str(tmp_path / "missing" / "lcurve.out"),
            disp_freq=1,
            save_freq=1,
        )
    )
    trainer.on_train_begin = record_begin
    trainer.on_train_end = record_end

    with pytest.raises(FileNotFoundError):
        trainer.run(
            TrainingTaskCollection.single(
                DummyData([1.0]),
                None,
            )
        )

    assert events == ["begin", "end"]


def test_multitask_training_uses_single_task_as_collection_item(
    tmp_path: Path,
) -> None:
    lcurve = tmp_path / "lcurve.out"
    trainer = DummyTrainer(
        TrainerConfig(
            num_steps=1,
            disp_file=str(lcurve),
            disp_freq=1,
            save_freq=1,
            timing_in_training=False,
        )
    )
    tasks = TrainingTaskCollection(
        [
            TrainingTask(
                "task_a",
                DummyData([1.0]),
                DummyData([11.0]),
            ),
            TrainingTask(
                "task_b",
                DummyData([2.0]),
                DummyData([22.0]),
            ),
        ],
        probabilities={"task_a": 1.0, "task_b": 0.0},
    )

    trainer.run(tasks)

    assert trainer.steps == [("task_a", 0, 1.0)]
    assert trainer.checkpoints == [1]
    assert tasks["task_b"].training_data.index == 0
    lcurve_text = lcurve.read_text()
    assert "rmse_val_task_a" in lcurve_text
    assert "rmse_trn_task_b" in lcurve_text


def test_symmetric_virial_uses_learning_curve_column_names(tmp_path: Path) -> None:
    from deepmd.dpmodel.loss.ener import (
        EnergyLoss,
    )

    class VirialTrainer(DummyTrainer):
        def evaluate_training(
            self, task: TrainingTask, step: int, step_result: TrainStepResult | None
        ) -> dict[str, float]:
            return {"rmse": 1.0, "rmse_v": 2.0}

    rows = []
    for enabled in (False, True):
        path = tmp_path / f"curve_{enabled}.out"
        trainer = VirialTrainer(TrainerConfig(num_steps=1, disp_file=str(path)))
        trainer.losses = {"Default": EnergyLoss(1.0, symm_virial=enabled)}
        trainer.run(TrainingTaskCollection.single(DummyData([1.0])))
        content = path.read_text()
        assert "symm_v=" not in content
        header = next(
            line for line in content.splitlines() if line.startswith("# step")
        )
        name = "rmse_symm_v_trn" if enabled else "rmse_v_trn"
        assert header.split() == ["#", "step", "rmse_trn", name, "lr"]
        rows.append([line for line in content.splitlines() if not line.startswith("#")])
    assert rows[0] == rows[1]


def test_symmetric_virial_display_is_task_specific() -> None:
    writer = LearningCurveWriter(["a", "b"], symm_virial_tasks=["a"])
    values = {"a": {"rmse": 1.0, "mae_v": 2.0}, "b": {"rmse": 3.0, "mae_v": 4.0}}
    header = writer.format_header(values, values)
    assert "mae_symm_v_val_a" in header
    assert "mae_symm_v_trn_a" in header
    assert "mae_v_val_b" in header
    assert "mae_v_trn_b" in header
    assert list(values["a"]) == ["rmse", "mae_v"]
    single = LearningCurveWriter(["a"], symm_virial_tasks=["a"])
    assert "mae_symm_v_trn" in single.format_header(values["a"], values["a"])
