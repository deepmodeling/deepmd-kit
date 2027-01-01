# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exercise the same trained pt-expt archive throughout an NVIDIA installation."""

from contextlib import (
    closing,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd import (
    deploy,
    execution,
    infer,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.cli.main import (
    main,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
)
from deepmd.train.session.loop import (
    Trainer,
)
from deepmd.train.session.workflow import (
    resolve_training,
)
from tests.cases.reference.pt_expt.trained_dimer import (
    SOURCE,
    load_dimer,
)
from tests.cases.sources.npy import (
    write_system,
)
from tests.cases.training.config import (
    minimal_input,
)


@pytest.mark.cuda_default_ci
def test_cuda_checkpoint_workflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep the parent neighbor cutoff and the five original C-N frame identities."""
    monkeypatch.chdir(tmp_path)
    path = SOURCE
    device = torch.device("cuda", torch.cuda.current_device())
    target = execution.Target(device)
    names = ("energy", "force", "virial")
    coord, types, cells, expected = load_dimer()
    frames = AtomicFrames(coord, types, pbc=True, cell=cells)
    with infer.open_session(path) as session:
        assert session.device == device
        prediction = session.predict(frames, outputs=names)
        assert tuple(prediction) == names
        np.testing.assert_array_equal(prediction.valid("force"), np.ones((5, 2), bool))
        for name in names:
            assert prediction.specs[name].unit == ("eV/Å" if name == "force" else "eV")
            assert prediction[name].shape == expected[name].shape
            np.testing.assert_allclose(
                prediction[name],
                expected[name],
                atol=1e-11,
                rtol=1e-11,
            )

    # Zero reference forces give a nonzero gradient even when transfer is exact.
    data = write_system(
        tmp_path / "cn",
        types,
        [
            {
                "coord": coord.reshape(len(coord), -1),
                "box": cells.reshape(5, 9),
                "energy": expected["energy"].ravel(),
                "force": np.zeros((len(coord), 6)),
                "virial": expected["virial"].reshape(5, 9),
            }
        ],
        type_map=["C", "N"],
    )
    main(["test", "-m", str(path), "-s", data, "-d", "actual"])
    for name, suffix, width in zip(names, "efv", (1, 3, 9), strict=True):
        rows = np.loadtxt(f"actual.{suffix}.out", ndmin=2)
        np.testing.assert_allclose(
            rows[:, -width:], expected[name].reshape(-1, width), atol=1e-11, rtol=1e-11
        )

    config = minimal_input({"type_map": ["C", "N"]})
    config["training"]["training_data"] = {"systems": [data], "batch_size": len(coord)}
    source = TrainingSource.load(finetune_model=path)
    with pytest.raises(ValueError, match="restart"):
        TrainingSource.load(restart_model=path)
    inputs = AtomicFrames(
        torch.as_tensor(coord, device=device),
        torch.as_tensor(types, dtype=torch.long, device=device),
        pbc=True,
        cell=torch.as_tensor(cells, device=device),
    )
    reference = torch.as_tensor(expected["force"], device=device)
    settings = resolve_training(config, source, use_pretrain_script=True)
    with closing(Trainer(*settings)) as trainer:
        model = trainer.tasks["Default"].model
        evaluate = execution.bind(model, execution.Request(("force",)), target)
        torch.testing.assert_close(
            evaluate(inputs)["force"], reference, atol=1e-11, rtol=1e-11
        )
        assert trainer.run().updates_applied == 1
        assert not torch.allclose(evaluate(inputs)["force"], reference)

    rng_state = torch.cuda.get_rng_state(device)
    main(["freeze", "-c", str(path), "-o", "model.pt2"])
    assert torch.equal(torch.cuda.get_rng_state(device), rng_state)
    request = execution.Request(names)
    with pytest.raises(ValueError, match="joint"):
        deploy.load(
            "model.pt2", request=request, target=execution.Target(torch.device("cpu"))
        )
    evaluate = deploy.load("model.pt2", request=request, target=target)
    outputs = evaluate(inputs)
    assert tuple(outputs) == names
    for name, value in outputs.items():
        torch.testing.assert_close(
            value,
            torch.as_tensor(expected[name], device=device),
            atol=1e-11,
            rtol=1e-11,
        )
