# SPDX-License-Identifier: LGPL-3.0-or-later
import math
from itertools import (
    pairwise,
)

import numpy as np
import pytest

from deepmd.metrics.reduction import (
    WeightedMetrics,
)
from deepmd.train.loss.potential.energy import (
    EnergyLoss,
)
from deepmd.train.loss.potential.spin import (
    EnergySpinLoss,
)
from deepmd.train.loss.properties.frame import (
    PropertyLoss,
)
from deepmd.train.loss.properties.grid_density import (
    GridDensityLoss,
)
from deepmd.train.loss.properties.population import (
    PopulationLoss,
)
from deepmd.train.loss.properties.tensor import (
    TensorLoss,
)
from deepmd.train.loss.supervision.definition import (
    Loss,
)
from deepmd.train.loss.supervision.reduction import (
    BatchMetrics,
)
from deepmd.train.loss.unimol.pretraining import (
    UniMolLoss,
)


@pytest.mark.parametrize("metric", ["rmse_h", "rmse_hvp"])
def test_validation_weights_physical_atoms_and_valid_frames(metric: str) -> None:
    """The composite objective keeps its atom weight and H/HVP count valid frames."""
    metrics = WeightedMetrics()
    first = BatchMetrics(np.array([[0, 1, -1], [2, 2, -1]]))
    first.add(
        metric, np.array([4.0, 0.0]), np.array([True, False]), "rms", domain="frame"
    )
    first.objective(np.array(100.0))
    metrics.merge(first.totals)

    second = BatchMetrics(np.zeros(6, dtype=int), np.array([2, 3, 1]))
    second.add(
        metric,
        np.array([16.0, 16.0, 0.0]),
        np.array([True, True, False]),
        "rms",
        domain="frame",
    )
    second.objective(np.array(400.0))
    metrics.merge(second.totals)
    assert metrics.result() == {
        "rmse": (math.sqrt(2200.0 / 7), 7.0),
        metric: (math.sqrt(12.0), 3.0),
    }


@pytest.mark.parametrize(
    "edges, objective",
    [((0, 2, 3, 4), 20 / 3), ((0, 4), 12), ((0, 1, 2, 3, 4), 16 / 3)],
)
def test_validation_objective_counts_the_union_of_labeled_frames(
    edges: tuple[int, ...], objective: float
) -> None:
    """The combined objective pools batch means. Each physical metric pools labels."""
    loss = EnergyLoss(
        1.0,
        start_pref_e=1.0,
        limit_pref_e=1.0,
        start_pref_f=1.0,
        limit_pref_f=1.0,
        start_pref_h=1.0,
        limit_pref_h=1.0,
    )
    metrics = WeightedMetrics()
    found = {
        "energy": np.array([1, 0, 0, 0]),
        "force": np.array([1, 1, 0, 0]),
        "hessian": np.array([0, 0, 1, 0]),
    }
    for start, stop in pairwise(edges):
        rows = slice(start, stop)
        nframes = rows.stop - rows.start
        pred, labels = {}, {}
        for key, width in (("energy", 1), ("force", 3), ("hessian", 9)):
            valid = found[key][rows]
            pred[key] = np.zeros((nframes, width))
            labels[key] = np.where(valid[:, None], 2.0, np.nan) + pred[key]
            labels[f"find_{key}"] = valid
        report = BatchMetrics(np.zeros((nframes, 1), dtype=int))
        loss(1.0, 1, pred, labels, report=report)
        metrics.merge(report.totals)
    assert metrics.result() == {
        "rmse_e": pytest.approx((2.0, 1.0)),
        "rmse_f": pytest.approx((2.0, 6.0)),
        "rmse_h": pytest.approx((2.0, 1.0)),
        "rmse": pytest.approx((math.sqrt(objective), 3.0)),
    }


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize(
    "loss, expected",
    [
        (
            EnergyLoss(1.0),
            {"rmse_e": (math.sqrt(2), 2.0), "rmse_f": (math.sqrt(3), 12.0)},
        ),
        (EnergyLoss(1.0, loss_func="mae"), {"mae_e": (1.0, 2.0), "mae_f": (1.5, 12.0)}),
        (
            PropertyLoss(1, "property", intensive=True, metric=["mae", "rmse"]),
            {"mae": (1.0, 2.0), "rmse": (math.sqrt(2), 2.0)},
        ),
        (GridDensityLoss(), {"mae_d": (1.0, 2.0), "rmse_d": (math.sqrt(2), 2.0)}),
        (
            PopulationLoss(metric=["mae", "rmse"]),
            {"mae": (1.5, 8.0), "rmse": (math.sqrt(3), 8.0)},
        ),
        (
            TensorLoss("dipole", 3, "dipole", pref_atomic=1.0, pref=1.0),
            {
                "rmse_local_dipole": (math.sqrt(3), 12.0),
                "rmse_global_dipole": (math.sqrt(2), 6.0),
            },
        ),
    ],
    ids=["energy-rmse", "energy-mae", "property", "density", "population", "dipole"],
)
def test_validation_uses_the_sampling_axis_of_each_loss(
    split: bool, loss: Loss, expected: dict[str, tuple[float, float]]
) -> None:
    """One and three atoms distinguish atomic and frame errors across batches."""
    types = np.array([[0, -1, -1], [0, 0, 0]])
    errors = np.array([[0.0], [2.0]])
    atom_errors = np.broadcast_to(errors, types.shape)
    prediction = {
        "force": np.repeat(atom_errors[..., None], 3, axis=2),
        "energy": errors * np.array([[1], [3]]),
        "property": errors,
        "population": np.repeat(atom_errors[..., None], 2, axis=2),
        "density": np.repeat(errors, 3, axis=1),
        "dipole": np.repeat(atom_errors[..., None], 3, axis=2),
        "global_dipole": np.repeat(errors * np.array([[1], [3]]), 3, axis=1),
        "mask": types >= 0,
    }
    labels = {
        "force": np.zeros((2, 3, 3)),
        "energy": np.zeros((2, 1)),
        "property": np.zeros((2, 1)),
        "atom_population": np.zeros((2, 3, 2)),
        "density": np.zeros((2, 3)),
        "atom_dipole": np.zeros((2, 3, 3)),
        "dipole": np.zeros((2, 3)),
    }
    batches = (slice(0, 1), slice(1, 2)) if split else (slice(None),)
    metrics = WeightedMetrics()
    for rows in batches:
        outputs = {k: v[rows] for k, v in prediction.items()}
        batch = {k: v[rows] for k, v in labels.items()}
        batch.update(dict.fromkeys(("find_" + key for key in labels), True))
        report = BatchMetrics(types[rows])
        loss(1.0, 3, outputs, batch, report=report)
        metrics.merge(report.totals)
    actual = metrics.result()
    for key, value in expected.items():
        assert actual[key] == pytest.approx(value)


@pytest.mark.parametrize("split", [False, True])
def test_validation_frame_denominator_matches_empty_frame_losses(split: bool) -> None:
    """Frame diagnostics count empty real frames, matching intensive and GF losses."""
    types = np.array([[-1, -1], [0, 0]])
    batches = (slice(0, 1), slice(1, 2)) if split else (slice(None),)

    prop = PropertyLoss(1, "property", intensive=True, metric=["mae", "rmse"])
    prop_acc = WeightedMetrics()
    pred_p = np.array([[2.0], [4.0]])
    for rows in batches:
        report = BatchMetrics(types[rows])
        prop(
            1.0,
            2,
            {"property": pred_p[rows]},
            {"property": np.zeros((2, 1))[rows]},
            report=report,
        )
        prop_acc.merge(report.totals)
    assert prop_acc.result() == {
        "mae": pytest.approx((3.0, 2.0)),
        "rmse": pytest.approx((math.sqrt(10.0), 2.0)),
    }

    # Masked frames remain excluded even when empty real frames are counted.
    masked_acc = WeightedMetrics()
    frame_mask = np.array([True, False])
    for rows in batches:
        lab = {"property": np.zeros((2, 1))[rows], "frame_mask": frame_mask[rows]}
        report = BatchMetrics(types[rows])
        prop(1.0, 2, {"property": pred_p[rows]}, lab, report=report)
        masked_acc.merge(report.totals)
    assert masked_acc.result() == {
        "mae": pytest.approx((2.0, 1.0)),
        "rmse": pytest.approx((2.0, 1.0)),
    }

    gf = EnergyLoss(
        1.0,
        start_pref_e=0.0,
        limit_pref_e=0.0,
        start_pref_f=0.0,
        limit_pref_f=0.0,
        start_pref_gf=1.0,
        limit_pref_gf=1.0,
        numb_generalized_coord=1,
    )
    gf_acc = WeightedMetrics()
    pred_gf = {
        "force": np.broadcast_to([1.0, 0.0, 0.0], (2, 2, 3)).copy(),
        "mask": types >= 0,
    }
    lab_gf = {
        "force": np.zeros((2, 2, 3)),
        "drdq": np.ones((2, 2, 3, 1)),
        "find_force": np.array([True, True]),
        "find_drdq": np.array([True, True]),
    }
    for rows in batches:
        outputs = {k: v[rows] for k, v in pred_gf.items()}
        batch = {k: v[rows] for k, v in lab_gf.items()}
        report = BatchMetrics(types[rows])
        gf(1.0, 2, outputs, batch, report=report)
        gf_acc.merge(report.totals)
        assert report.totals["rmse_gf"].weight > 0
    assert gf_acc.result()["rmse_gf"] == pytest.approx((math.sqrt(2.0), 2.0))


@pytest.mark.parametrize("kind", ["mae", "mse"])
def test_validation_pools_labeled_magnetic_components(kind: str) -> None:
    """Independent real and magnetic masks survive both rectangular and ragged axes."""
    loss = EnergySpinLoss(
        start_pref_fr=1.0,
        limit_pref_fr=1.0,
        start_pref_fm=1.0,
        limit_pref_fm=1.0,
        loss_func=kind,
    )
    metrics = WeightedMetrics()
    prefix = "rmse" if kind == "mse" else "mae"
    real, magnetic = f"{prefix}_fr", f"{prefix}_fm"
    for errors, sites, magnetic_sites, sizes, labels in (
        (1.0, (2, 4), [[1, 0, 0, 0], [0, 0, 0, 0]], None, {}),
        (
            3.0,
            (7,),
            [1, 1, 0, 1, 1, 1, 1],
            np.array([4, 2, 1]),
            {
                "find_force": np.array([False, True, True]),
                "find_force_mag": np.array([True, False, True]),
                "frame_mask": np.array([True, True, False]),
            },
        ),
        (math.nan, (1, 2), [[0, 0]], None, {"find_force": False}),
    ):
        force = np.full((*sites, 3), errors)
        prediction = {
            "force": force,
            "force_mag": force,
            "mask_mag": np.array(magnetic_sites)[..., None],
            "n_node": sizes,
        }
        batch = {
            "force": np.zeros_like(force),
            "force_mag": np.zeros_like(force),
            "find_force": True,
            "find_force_mag": True,
            **labels,
        }
        report = BatchMetrics(np.zeros(sites, dtype=int), sizes)
        loss(1.0, sites[-1], prediction, batch, report=report)
        metrics.merge(report.totals)
    result = metrics.result()
    assert result[real] == (math.sqrt(2.6) if kind == "mse" else 1.4, 30.0)
    assert result[magnetic] == (math.sqrt(7) if kind == "mse" else 2.5, 12.0)


def test_pretraining_uses_token_coordinate_pair_and_molecule_counts() -> None:
    """Unselected molecules contribute only to the two norm regularizers."""
    from deepmd.train.loss.unimol.pretraining import (
        DIST_MEAN,
    )

    loss = UniMolLoss(beta=0.0)
    mask = np.array([[1, 1, 0], [1, 1, 1], [1, 0, 0]], dtype=bool)
    labels = {
        "unimol_token_target": np.array([[1, 0, 0], [1, 1, 1], [0, 0, 0]]),
        "unimol_coord_target": np.zeros((3, 3, 3)),
        "unimol_dist_target": np.full((3, 3, 5), DIST_MEAN),
    }
    logits = np.zeros((3, 3, 2))
    logits[1, :, 1] = -1
    residual = np.arange(1.0, 4.0)[:, None, None]
    prediction = {
        "mask": mask,
        "token_logits": logits,
        "coord_update": np.broadcast_to(residual, (3, 3, 3)),
        "pair_dist": np.broadcast_to(residual, (3, 3, 5)),
        "x_norm": residual[:, 0],
        "delta_pair_norm": 2 * residual[:, 0],
    }
    token = (math.log(2) + 3 * math.log1p(math.e)) / 4
    # The distance term includes two extra columns per selected atom.
    expected = token + 5 * 7 / 4 + 10 * 34 / 19 + 0.01 * (2 + 4)
    for bounds in ((0, 3), (0, 1, 2, 3)):
        acc = WeightedMetrics()
        for start, stop in pairwise(bounds):
            rows = slice(start, stop)
            report = BatchMetrics(np.where(mask[rows], 0, -1))
            loss(
                1.0,
                3,
                {key: value[rows] for key, value in prediction.items()},
                {key: value[rows] for key, value in labels.items()},
                report=report,
            )
            acc.merge(report.totals)
        result = acc.result()
        loss.finish_validation(result)
        assert result["token_loss"] == pytest.approx((token, 4))
        assert result["coord_loss"] == pytest.approx((7 / 4, 12))
        assert result["dist_loss"] == pytest.approx((34 / 19, 19))
        assert result["x_norm_loss"] == (2, 3)
        assert result["delta_pair_norm_loss"] == (4, 3)
        assert result["pretrain_loss"] == pytest.approx((expected, 1))
