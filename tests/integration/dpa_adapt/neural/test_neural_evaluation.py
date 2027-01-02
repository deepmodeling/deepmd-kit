# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training inputs, physical frame alignment and identity of published outputs."""

from pathlib import (
    Path,
)

import numpy as np
import pytest

from dpa_adapt import (
    DPATrainer,
    NeuralModel,
)
from dpa_adapt.evaluation.scoring import (
    regression_scores,
)


def test_trainer_evaluate_streams_without_concatenation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stream summaries over unequal chunks, retaining every requested occurrence."""
    from deepmd.dpmodel import (
        build,
    )
    from tests.cases.model_inputs.dpa3 import (
        deployment_config,
    )
    from tests.integration.dpa_adapt.fixtures.systems import (
        write_system,
    )
    from tests.support.checkpoint.writing import (
        _save_pt_checkpoint,
    )

    # The target architecture is identical for these two different backbones.
    params = {name: deployment_config() for name in ("first", "second")}
    params["first"]["model_branch_alias"] = ["source"]
    params["second"]["descriptor"]["seed"] = 2
    models = {name: build(config) for name, config in params.items()}
    pretrained = str(tmp_path / "source.pt")
    _save_pt_checkpoint(models, {"model_dict": params}, pretrained)
    # A 4-atom budget splits the 2-atom systems into unequal 2-frame and 1-frame chunks.
    monkeypatch.setenv("DP_TEST_CHUNK_ATOMS", "4")
    # Large constant offset tests numerical stability of streaming variance for R2.
    offset = 1e9
    labels_a = offset + np.array([[1.0, 2.0], [3.0, 6.0], [5.0, 8.0]])
    labels_b = offset + np.array([[2.0, 4.0], [4.0, 10.0]])
    training = tmp_path / "training"
    sys_a = str(write_system(training / "sys_a", nframes=3, levels=labels_a))
    sys_b = str(write_system(tmp_path / "sys_b", nframes=2, levels=labels_b))

    trainer = DPATrainer(
        pretrained=pretrained,
        init_branch="source",
        freeze_backbone=True,
        property_name="levels",
        task_dim=2,
        train_systems=str(training),
        valid_systems=sys_b,
        fitting_net_params={"neuron": [4], "precision": "float64"},
        max_steps=1,
        batch_size=1,
        output_dir=str(tmp_path / "out"),
    )
    trained = trainer.fit()
    manifest = trained.checkpoint.path.with_name("manifest_train.txt")
    assert manifest.read_text().splitlines() == [sys_a]
    order = [sys_b, str(training), sys_b]
    full = trained.evaluate(order)
    assert full.n_frames == 7
    assert full.n_systems == 3
    expected_labels = np.vstack((labels_b, labels_a, labels_b))
    np.testing.assert_array_equal(full.labels, expected_labels)
    assert full.predictions.shape == expected_labels.shape

    from collections.abc import (
        Iterator,
    )

    from deepmd import (
        infer,
    )
    from deepmd.data.reading.dataset import (
        Dataset,
    )
    from deepmd.infer.analysis.predictions import (
        PredictionBatch,
    )

    predict = infer.iter_predictions
    chunks = []

    def check_summary(
        session: infer.Session, dataset: Dataset, **kwargs: object
    ) -> Iterator[PredictionBatch]:
        for part in predict(session, dataset, **kwargs):
            chunks.append(len(part.selection))
            yield part

    monkeypatch.setattr(infer, "iter_predictions", check_summary)
    streamed = trained.evaluate(order, include_arrays=False)
    assert chunks == [2, 2, 1, 2]

    diff = full.predictions - expected_labels
    expected_mae = float(np.mean(np.abs(diff)))
    expected_rmse = float(np.sqrt(np.mean(diff**2)))
    expected_r2 = 1 - np.mean(diff**2) / np.var(expected_labels - offset)

    assert streamed.n_valid == streamed.n_frames == 7
    assert "predictions" not in streamed and "labels" not in streamed
    assert streamed.mae == pytest.approx(expected_mae)
    assert streamed.rmse == pytest.approx(expected_rmse)
    assert streamed.r2 == pytest.approx(expected_r2, rel=1e-12, abs=1e-12)


@pytest.mark.cpu_ci
def test_summary_variance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A non-binary constant has zero variance for every evaluation chunk size."""
    from tests.integration.dpa_adapt.fixtures.systems import (
        write_system,
    )

    monkeypatch.setenv("DP_TEST_CHUNK_ATOMS", "4")
    const = np.full(3, 0.1)
    system = write_system(tmp_path / "const", levels=const)
    assert np.isnan(regression_scores(np.zeros(3), const)[2])
    trained = _scalar_model(tmp_path, "levels")
    result = trained.evaluate(str(system), include_arrays=False)
    assert result.n_frames == 3
    assert np.isnan(result.r2)
    assert "labels" not in result and "predictions" not in result


def _scalar_model(root: Path, label: str, *, invalid: bool = False) -> NeuralModel:
    import hashlib

    from deepmd import (
        checkpoint,
    )
    from deepmd.dpmodel import (
        build,
    )
    from deepmd.train import (
        PublishedCheckpoint,
    )
    from tests.cases.model_inputs.se_a import (
        model_params,
    )

    params = model_params()
    params["type_map"] = ["O", "H"]
    params["fitting_net"].update(type="property", property_name=label, task_dim=1)
    model = build(params)
    if invalid:
        # Finite atomic contributions overflow only when summed over the frame.
        model.get_out_bias().fill_(np.finfo(np.float64).max)
    path = root / ("invalid.pt" if invalid else f"{label}.pt")
    checkpoint.write(path, model)
    published = PublishedCheckpoint(path, hashlib.sha256(path.read_bytes()).hexdigest())
    return NeuralModel(published, None, label, 1)


@pytest.mark.cpu_ci
def test_masked_readout_values(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A literal type label is distinct from the atom types in each chunk."""
    from tests.cases.sources.lmdb import (
        _array,
        water_frame,
        write_lmdb,
    )

    monkeypatch.setenv("DP_TEST_CHUNK_ATOMS", "4")
    frames = [
        {**water_frame(2), "type": _array(np.array(value)), "frame_mask": i != 1}
        for i, value in enumerate((1.0, np.nan, 3.0))
    ]
    meta = {"nframes": 3, "frame_idx_fmt": "012d", "type_map": ["O", "H"]}
    path = write_lmdb(tmp_path / "data.lmdb", meta, frames)
    trained = _scalar_model(tmp_path, "type")
    scores = trained.evaluate(str(path))
    assert scores.n_valid == 2
    np.testing.assert_array_equal(scores.comparable, [True, False, True])
    errors = scores.predictions[[0, 2], 0] - [1.0, 3.0]
    assert scores.mae == pytest.approx(np.mean(np.abs(errors)))
    frames[2]["type"] = _array(np.array(np.nan))
    invalid = write_lmdb(tmp_path / "bad.lmdb", meta, frames)
    with pytest.raises(ValueError, match=r"Non-finite.*type.*bad\.lmdb.*frame 2"):
        trained.evaluate(str(invalid))
    invalid_model = _scalar_model(tmp_path, "type", invalid=True)
    with pytest.raises(ValueError, match=r"prediction for type.*data\.lmdb.*frame 0"):
        invalid_model.evaluate(str(path))
