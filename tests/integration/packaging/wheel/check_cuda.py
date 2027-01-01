# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exercise the installed NVIDIA wheel without optional or test dependencies."""

import argparse
import hashlib
import json
import os
import sys
import tomllib
from collections.abc import (
    Iterator,
)
from contextlib import (
    contextmanager,
)
from importlib import (
    metadata,
)
from pathlib import (
    Path,
)
from unittest.mock import (
    patch,
)

import torch
from torch.profiler import (
    ProfilerActivity,
    profile,
)

from deepmd.execution.runtime import native as _library


def periodic_neighbor_search() -> list[str]:
    """Check actual periodic backend calls, image shifts and frame ownership."""
    import nvalchemiops.torch.neighbors as nv
    import vesin_torch

    from deepmd import (
        execution,
    )
    from deepmd.atomistic.frames import (
        AtomicFrames,
    )
    from deepmd.dpmodel import (
        build,
    )
    from tests.cases.model_inputs.dpa4c import (
        _config,
    )

    # A 21 Å box exercises the external periodic cell list. Rolling the flat
    # site indices changes which atoms are adjacent across a row boundary.
    width = 21
    axis = torch.arange(width, dtype=torch.float64, device="cuda")
    sites = torch.cartesian_prod(axis, axis, axis)
    coords = torch.stack((sites, sites.roll(1, 0)))
    basis = torch.eye(3, dtype=coords.dtype, device=coords.device)
    cell = (basis * width).repeat(2, 1, 1)
    types = torch.zeros(coords.shape[:2], dtype=torch.long, device=coords.device)
    config = _config()
    config["descriptor"]["rcut"] = 1.25
    model = build(config).cuda().eval()
    evaluate = execution.bind(
        model, execution.Request(("force",)), execution.Target(coords.device)
    )

    # Each center has six unit displacements. Wrap only for the owner lookup,
    # retaining the Cartesian position of the image on the physical edge.
    directions = torch.cat((basis, -basis))
    images = coords[:, :, None, :] + directions
    strides = torch.tensor([width**2, width, 1], device=coords.device)
    owners = ((images.long() % width) * strides).sum(-1)
    nloc = len(sites)
    owners[1] = nloc + (owners[1] + 1) % nloc
    owners, order = owners.sort()
    image_shifts = (
        (images / width).floor().gather(2, order[..., None].expand_as(images))
    )
    assert not torch.equal(owners[0, 0], owners[1, 0] - nloc)
    checked = []
    for frames, expected, owner, method in (
        (1, "vesin", vesin_torch.NeighborList, "compute"),
        (2, "nv", nv, "neighbor_list"),
    ):
        batch = AtomicFrames(
            coords[:frames], types[:frames], pbc=True, cell=cell[:frames]
        )
        with patch.object(
            owner, method, autospec=True, side_effect=getattr(owner, method)
        ) as call:
            graph, _, _ = evaluate.computation.neighborhood(batch)
        call.assert_called()
        checked.append(expected)
        neighbors, centers = graph.edge_index[:, graph.edge_mask]
        indices = (centers * (frames * nloc) + neighbors).argsort()
        rows = torch.arange(frames * nloc, device=coords.device)
        assert torch.equal(centers[indices], rows.repeat_interleave(6))
        assert torch.equal(neighbors[indices], owners[:frames].flatten())
        vectors = directions[order[:frames]].reshape(-1, 3)
        actual = graph.edge_vec[graph.edge_mask][indices]
        torch.testing.assert_close(actual, vectors)
        positions = coords[:frames].reshape(-1, 3)
        shifts = (
            positions[centers[indices]] + actual - positions[neighbors[indices]]
        ) / width
        torch.testing.assert_close(shifts, image_shifts[:frames].reshape(-1, 3))
    return checked


@contextmanager
def _check_launches(enabled: bool, operators: dict[str, str]) -> Iterator[set[str]]:
    """Associate each dispatcher call with its own device kernel."""
    launched = set()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        yield launched

    device = torch.cuda.current_device()
    for event in trace.events():
        if event.name not in operators:
            continue
        assert enabled, f"{event.name} executed with CUDA specialization disabled"
        # PyTorch may attach a launch to the registered autograd function
        # immediately inside the dispatcher event.
        kernels = [
            kernel.name
            for call in (event, *event.cpu_children)
            for kernel in call.kernels
            if kernel.device == device
        ]
        assert any(operators[event.name] in name for name in kernels), (
            event.name,
            kernels,
        )
        launched.add(event.name)
    if enabled:
        missing = operators.keys() - launched
        assert not missing, f"Missing CUDA launches for {sorted(missing)}"


def _force_step(
    model: torch.nn.Module, coord: torch.Tensor, types: torch.Tensor, enabled: bool
) -> tuple[dict[str, torch.Tensor], set[str]]:
    """Fit a harmonic force field and predict a second geometry after the update."""
    from deepmd.execution.geometry.frames import (
        forward_graph,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, eps=1e-3)
    next_coord = coord * 0.9
    previous_force = (
        forward_graph(model.eval(), next_coord, types)["force"].detach().clone()
    )
    with _check_launches(
        enabled,
        {
            "deepmd::sezm_so2_value_fwd": "so2_value_fwd_kernel",
            "deepmd::sezm_so2_value_bwd": "rotate_mix_bwd_kernel",
        },
    ) as forward:
        output = forward_graph(model.train(), coord, types)
    assert output["force"].abs().max() > 0
    loss = (output["force"] + coord).square().mean()
    assert torch.isfinite(loss) and loss > 0
    with _check_launches(
        enabled, {"deepmd::sezm_so2_value_bwd2": "rotate_mix_bwd2_kernel"}
    ) as backward:
        loss.backward()

    weight = model.atomic_model.descriptor.blocks[0].so2_conv.so2_linears[0].weight_m0
    assert weight.dtype == torch.float32 and weight.is_cuda
    before = weight.detach().clone()
    optimizer.step()
    assert not torch.equal(weight, before)
    with _check_launches(
        enabled,
        {
            "deepmd::dpa4_zonal_scatter": "zonal_scatter_fwd_kernel",
            "deepmd::dpa4_zonal_scatter_backward": "zonal_scatter_bwd_kernel",
        },
    ) as prediction_kernels:
        prediction = forward_graph(model.eval(), next_coord, types)
    assert not torch.allclose(prediction["force"], previous_force)
    values = {
        f"{stage}/{name}": values[name].detach()
        for stage, values in (("train", output), ("predict", prediction))
        for name in ("energy", "force", "virial")
    }
    return values, forward | backward | prediction_kernels


def force_training_and_prediction(
    checkpoint: Path, *, offline: bool = False
) -> list[str]:
    """Compare both levels of force differentiation with unfused PyTorch."""
    from deepmd.dpmodel import (
        build,
    )
    from tests.cases.data.spin import (
        four_atom_spin_inputs,
    )
    from tests.cases.model_inputs.dpa4 import (
        dpa4_model_config,
    )
    from tests.cases.model_inputs.parameters import (
        perturb_parameters,
    )
    from tests.support.execution.dpa4_kernels import (
        KERNEL_LEVELS,
        parameter_gradients,
    )

    config = dpa4_model_config()
    config["descriptor"].update(
        channels=32,
        lmax=1,
        n_blocks=1,
        mixing_layers=2,
        radial_so2_mode="degree_channel",
        radial_so2_rank=1,
        random_gamma=False,
        precision="float32",
    )
    config["fitting_net"]["precision"] = "float32"
    levels = dict.fromkeys(KERNEL_LEVELS, "0")
    with patch.dict(os.environ, levels):
        reference = build(config).cuda()
        if offline:
            saved = torch.load(checkpoint, weights_only=True, map_location="cuda")
            coord, atype = saved["coord"], saved["types"]
            initial = saved["weights"]
            reference.load_state_dict(initial)
        else:
            positions, types, _, _ = four_atom_spin_inputs()
            coord = torch.as_tensor(positions, dtype=torch.float32, device="cuda")
            atype = torch.as_tensor(types, device="cuda")
            # Activate zero residual projections before copying the weights.
            perturb_parameters(reference, seed=541)
            initial = {k: v.clone() for k, v in reference.state_dict().items()}
        expected, _ = _force_step(reference, coord, atype, enabled=False)

    levels.update(DP_CUDA_TRAIN="1", DP_CUDA_INFER="1")
    with patch.dict(os.environ, levels):
        accelerated = build(config).cuda()
        accelerated.load_state_dict(initial)
        actual, kernels = _force_step(accelerated, coord, atype, enabled=True)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)
    torch.testing.assert_close(
        parameter_gradients(accelerated),
        parameter_gradients(reference),
        atol=4e-5,
        rtol=5e-4,
    )
    torch.testing.assert_close(
        dict(accelerated.named_parameters()),
        dict(reference.named_parameters()),
        atol=2e-6,
        rtol=2e-5,
    )
    if offline:
        torch.testing.assert_close(actual, saved["outputs"], atol=2e-5, rtol=2e-4)
    else:
        torch.save(
            {"weights": initial, "coord": coord, "types": atype, "outputs": actual},
            checkpoint,
        )
    return sorted(kernels)


def _check_mismatch(build: dict) -> dict:
    """Reject the other release's PyTorch build before any registration."""
    required = build["torch_version"]
    actual = str(torch.__version__)
    assert required != actual
    try:
        _library.load()
    except RuntimeError as error:
        message = str(error)
        assert message.endswith(
            f"requires PyTorch {required} (CUDA {build['torch_cuda']}), "
            f"found {actual} (CUDA {torch.version.cuda})."
        ), message
    else:
        raise AssertionError(f"Loaded {required} kernels with {actual}")
    registered = [
        name
        for name in torch._C._dispatch_get_all_op_names()
        if name.startswith(("deepmd::", "deepmd_train::"))
    ]
    assert not registered, registered
    return {
        "rejected": actual.partition("+")[2],
        "required": required,
        "actual": actual,
        "abi": build["abi"],
        "error": message,
        "registered": registered,
    }


def _check_installation(root: Path, architectures: list[str], *, offline: bool) -> None:
    """Replay one force-training step from identical weights and coordinates."""
    if not offline:
        root.mkdir()
    phase = "offline" if offline else "default"
    cache = root / f"warp-{phase}"
    cache.mkdir()
    os.environ["WARP_CACHE_PATH"] = str(cache)
    capability = torch.cuda.get_device_capability()
    arch = f"{capability[0]}{capability[1]}"
    assert arch in architectures, (arch, architectures)
    assert _library.load() is not None
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    search = periodic_neighbor_search()
    import warp

    assert any(
        path.suffix in {".cubin", ".ptx"} for path in cache.rglob("*nvalchemiops*")
    ), f"No compiled NVALCHEMI kernels in {cache}"
    driver = warp.get_cuda_driver_version()
    assert driver is not None
    checkpoint = root / "force.pt"
    kernels = force_training_and_prediction(checkpoint, offline=offline)
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    report = {
        "checkpoint": digest,
        "device": torch.cuda.get_device_name(),
        "capability": list(capability),
        "driver": driver[0] * 1000 + driver[1] * 10,
        "torch": str(torch.__version__),
        "warp": warp.__version__,
        "kernels": kernels,
        "search": search,
    }
    if offline:
        assert report == json.loads((root / "default.json").read_bytes())
    (root / f"{phase}.json").write_text(json.dumps(report), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--work-dir", type=Path)
    mode.add_argument("--mismatch", type=Path, metavar="REPORT")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Installation checks require Python assertions")

    root = Path(__file__).resolve().parents[4]
    with (root / "tools/release/targets.toml").open("rb") as stream:
        targets = tomllib.load(stream)
    target = metadata.version("deepmd-kit").partition("+")[2]
    installation = _library.installed()
    assert installation is not None and target in targets, target
    library, build = installation
    assert library.resolve().is_relative_to(Path(sys.prefix).resolve())
    assert Path(_library.__file__).resolve().is_relative_to(library.parent.parent)
    assert Path(torch.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    assert build["torch_version"] == targets[target]["torch"]
    assert build["torch_cuda"] == targets[target]["cuda"]
    assert metadata.version("torch") == str(torch.__version__)
    runtime = targets[str(torch.__version__).partition("+")[2]]
    assert runtime["torch"] == str(torch.__version__)
    assert runtime["cuda"] == torch.version.cuda
    if args.mismatch:
        if args.offline:
            parser.error("--offline requires --work-dir")
        args.mismatch.write_text(json.dumps(_check_mismatch(build)), encoding="utf-8")
        return
    # The isolated interpreter needs the shared test inputs, not src/python.
    sys.path.insert(0, str(root))
    import tests

    sys.path.pop(0)
    assert Path(tests.__file__).resolve() == root / "tests/__init__.py"
    _check_installation(
        args.work_dir.resolve(), build["cuda_architectures"], offline=args.offline
    )


if __name__ == "__main__":
    main()
