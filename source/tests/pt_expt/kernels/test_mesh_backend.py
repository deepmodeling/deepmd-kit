# SPDX-License-Identifier: LGPL-3.0-or-later
"""The `midtown` mesh backend of the latent-charge operator.

`latent_charge_sum` carries the long-range term of periodic frames on a mesh.
The default `bspline` backend is the smooth particle-mesh Ewald sum; the
`midtown` backend is the CubeS2 spline and cuFFT of the SOG library. Both take
the same arguments and return the same quantities, so the same call with one or
the other backend must agree to the accuracy of the mesh, and the narrow first
version of `midtown` must reject the inputs it does not serve instead of
silently changing the physics.
"""

from __future__ import (
    annotations,
)

import pytest
import torch

from deepmd.pt_expt.kernels.long_range import (
    latent_charge_sum,
    op_available,
)
from deepmd.pt_expt.long_range.kernel import (
    SOGKernel,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not op_available(),
    reason="the long-range operator is CUDA only",
)

COULOMB = 14.3996454784255


def _system(atoms: int = 64, length: float = 9.0):
    generator = torch.Generator(device="cpu").manual_seed(0)
    coord = (
        torch.rand(atoms, 3, generator=generator, dtype=torch.float64) * length
    ).cuda()
    charge = torch.randn(atoms, 1, generator=generator, dtype=torch.float32).cuda()
    mask = torch.ones(atoms, dtype=torch.bool, device="cuda")
    n_node = torch.tensor([atoms], dtype=torch.long, device="cuda")
    total = torch.zeros(1, dtype=torch.float64, device="cuda")
    box = torch.tensor(
        [[length, 0.0, 0.0, 0.0, length, 0.0, 0.0, 0.0, length]],
        dtype=torch.float64,
    )
    return coord, charge, mask, n_node, total, box


def _kernel() -> SOGKernel:
    return SOGKernel(
        amplitude=[0.7, -0.2, 0.1],
        width=[0.8, 1.7, 3.2],
        precision="float32",
    )


def _evaluate(mesh_backend: str):
    coord, charge, mask, n_node, total, box = _system()
    return latent_charge_sum(
        coord,
        charge,
        mask,
        n_node,
        total,
        kernel=_kernel(),
        channel=0,
        prefactor=COULOMB,
        box=box,
        order=6,
        spacing=0.3,
        mesh_backend=mesh_backend,
    )


def test_midtown_matches_bspline() -> None:
    """The two mesh backends agree on energy, gradient, force and virial."""
    reference = _evaluate("bspline")
    midtown = _evaluate("midtown")
    names = ("atom_energy", "charge_gradient", "force", "atom_virial", "virial")
    for name, ref, got in zip(names, reference, midtown, strict=False):
        ref = ref.detach().to(torch.float64)
        got = got.detach().to(torch.float64)
        scale = max(float(ref.abs().max()), 1e-12)
        # Both are meshes: they agree to the mesh accuracy of the 0.3 A grid
        # (the measured spread is below 1.5e-3 at this spacing).
        error = float((ref - got).abs().max()) / scale
        assert error < 5e-3, f"{name}: relative error {error:.3e}"


def test_midtown_matches_bspline_on_a_tilted_cell() -> None:
    """A triclinic cell runs in fractional coordinates with the metric k."""
    coord, charge, mask, n_node, total, _ = _system()
    tilted = torch.tensor(
        [[9.0, 0.0, 0.0, 0.8, 9.0, 0.0, 0.3, 0.2, 9.0]], dtype=torch.float64
    )
    common = {
        "kernel": _kernel(),
        "channel": 0,
        "prefactor": COULOMB,
        "box": tilted,
        "order": 6,
        "spacing": 0.25,
    }
    reference = latent_charge_sum(
        coord, charge, mask, n_node, total, mesh_backend="bspline", **common
    )
    midtown = latent_charge_sum(
        coord, charge, mask, n_node, total, mesh_backend="midtown", **common
    )
    names = ("atom_energy", "charge_gradient", "force", "atom_virial", "virial")
    for name, ref, got in zip(names, reference, midtown, strict=False):
        ref = ref.detach().to(torch.float64)
        got = got.detach().to(torch.float64)
        scale = max(float(ref.abs().max()), 1e-12)
        error = float((ref - got).abs().max()) / scale
        assert error < 5e-3, f"{name}: relative error {error:.3e}"


def test_midtown_rejects_a_multi_channel_charge() -> None:
    coord, charge, mask, n_node, total, box = _system()
    two = torch.cat([charge, charge * 0.5], dim=1)
    with pytest.raises(RuntimeError, match="one channel"):
        latent_charge_sum(
            coord,
            two,
            mask,
            n_node,
            total,
            kernel=_kernel(),
            channel=0,
            prefactor=COULOMB,
            box=box,
            order=6,
            spacing=0.6,
            mesh_backend="midtown",
        )


def test_unknown_mesh_backend_is_rejected() -> None:
    coord, charge, mask, n_node, total, box = _system()
    with pytest.raises(ValueError, match="mesh backend"):
        latent_charge_sum(
            coord,
            charge,
            mask,
            n_node,
            total,
            kernel=_kernel(),
            channel=0,
            prefactor=COULOMB,
            box=box,
            order=6,
            spacing=0.6,
            mesh_backend="nope",
        )


def _evaluate_midtown(spacing: float, force_mode: str):
    coord, charge, mask, n_node, total, box = _system()
    return latent_charge_sum(
        coord,
        charge,
        mask,
        n_node,
        total,
        kernel=_kernel(),
        channel=0,
        prefactor=COULOMB,
        box=box,
        order=6,
        spacing=spacing,
        mesh_backend="midtown",
        force_mode=force_mode,
    )


def test_midtown_force_modes_agree_on_a_fine_mesh() -> None:
    """AD and ik differentiate the same mesh; they converge as it refines.

    AD is the exact gradient of the mesh energy (one order lower in the mesh
    spacing); ik differentiates the potential in Fourier space (one order
    higher).  On a fine mesh both reproduce the same force, so the two branches
    of the CUDA gather must agree there -- a mismatch is a broken branch, not
    an accuracy difference.
    """
    ad = _evaluate_midtown(0.2, "ad")
    ik = _evaluate_midtown(0.2, "ik")
    # Energy, the charge gradient and the virial come from the same potential
    # mesh in both modes; they agree to float32 rounding even though the two
    # gathers evaluate the weights through different code paths.
    for name, ref, got in zip(
        ("atom_energy", "charge_gradient", "virial"),
        ad[:2] + ad[4:],
        ik[:2] + ik[4:],
        strict=False,
    ):
        ref = ref.detach().to(torch.float64)
        got = got.detach().to(torch.float64)
        scale = max(float(ref.abs().max()), 1e-12)
        error = float((ref - got).abs().max()) / scale
        assert error < 1e-6, f"{name} must not depend on force_mode: {error:.3e}"
    f_ad = ad[2].detach().to(torch.float64)
    f_ik = ik[2].detach().to(torch.float64)
    scale = max(float(f_ad.abs().max()), 1e-12)
    error = float((f_ad - f_ik).abs().max()) / scale
    assert error < 2e-3, f"force: AD vs ik differ by {error:.3e}"


def test_midtown_ik_is_more_accurate_than_ad() -> None:
    """The ik mode gains an order over AD against the B-spline reference."""
    coord, charge, mask, n_node, total, box = _system()
    common = {
        "kernel": _kernel(),
        "channel": 0,
        "prefactor": COULOMB,
        "box": box,
        "order": 6,
        "spacing": 0.6,
    }
    reference = (
        latent_charge_sum(
            coord, charge, mask, n_node, total, mesh_backend="bspline", **common
        )[2]
        .detach()
        .to(torch.float64)
    )
    scale = max(float(reference.abs().max()), 1e-12)
    errors = {}
    for mode in ("ad", "ik"):
        force = (
            latent_charge_sum(
                coord,
                charge,
                mask,
                n_node,
                total,
                mesh_backend="midtown",
                force_mode=mode,
                **common,
            )[2]
            .detach()
            .to(torch.float64)
        )
        errors[mode] = float((force - reference).abs().max()) / scale
    assert errors["ik"] < errors["ad"], (
        f"ik error {errors['ik']:.3e} should be below AD {errors['ad']:.3e}"
    )


def test_ik_requires_the_midtown_backend() -> None:
    coord, charge, mask, n_node, total, box = _system()
    with pytest.raises(ValueError, match="midtown or quads"):
        latent_charge_sum(
            coord,
            charge,
            mask,
            n_node,
            total,
            kernel=_kernel(),
            channel=0,
            prefactor=COULOMB,
            box=box,
            order=6,
            spacing=0.6,
            mesh_backend="bspline",
            force_mode="ik",
        )


def test_unknown_force_mode_is_rejected() -> None:
    coord, charge, mask, n_node, total, box = _system()
    with pytest.raises(ValueError, match="force mode"):
        latent_charge_sum(
            coord,
            charge,
            mask,
            n_node,
            total,
            kernel=_kernel(),
            channel=0,
            prefactor=COULOMB,
            box=box,
            order=6,
            spacing=0.6,
            mesh_backend="midtown",
            force_mode="nope",
        )


@pytest.mark.parametrize("mesh_backend", ["midtown", "quads", "bspline"])
@pytest.mark.parametrize("order", [4, 6])
@pytest.mark.parametrize("full_brick", [False, True])
def test_slab_solve_matches_replicated(
    monkeypatch, mesh_backend, order, full_brick
) -> None:
    """The z-slab distributed solve reproduces the replicated solve in every
    spline mode.

    The slab backend carries the CubeS2, QuadS and cardinal-B-spline stencils.
    At a single rank it skips NCCL (the two all-to-alls are the identity), so
    this exercises the spline-specific compact half-spectrum green table
    (`build_green_slab_half`) and the two-transpose FFT without MPI.  Both
    sides run the same single-precision pipeline (float32 mesh, 64-bit
    fixed-point spread, packed `float2` green table) now that the slab shares
    the replicated solve's precision contract; the CubeS2 case pins BOTH sides
    to Form B so the comparison isolates the spline machinery rather than the
    Form-A window measurement (which has its own parity run).  QuadS inverts
    the window exactly and B-spline inverts its assignment factor, both on
    either side.  Any spline-dependent slip in the green table -- the one silent
    failure mode of this path -- shows up as a mismatch here.

    `full_brick` is the path a rank owning atoms at ANY z takes (the LAMMPS
    processor grid is not 1 x 1 x np): the spread covers the whole box height
    and the periodic ghosts fold inside the rank's own brick.  At np == 1 it is
    already the default (`ZL == nz`); forcing it pins the env switch and the
    fold/ghost-fill pair that the multi-rank all-reduce path sits on top of.
    """
    coord, charge, mask, n_node, total, box = _system()
    common = {
        "kernel": _kernel(),
        "channel": 0,
        "prefactor": COULOMB,
        "box": box,
        "order": order,
        "spacing": 0.4,
        "mesh_backend": mesh_backend,
    }
    monkeypatch.delenv("SOG_MIDTOWN_SLAB", raising=False)
    monkeypatch.delenv("SOG_MIDTOWN_FULLBRICK", raising=False)
    if mesh_backend == "midtown":
        monkeypatch.setenv("SOG_MIDTOWN_FORM_A", "0")
    reference = latent_charge_sum(coord, charge, mask, n_node, total, **common)
    monkeypatch.setenv("SOG_MIDTOWN_SLAB", "1")
    if full_brick:
        monkeypatch.setenv("SOG_MIDTOWN_FULLBRICK", "1")
    slab = latent_charge_sum(coord, charge, mask, n_node, total, **common)
    names = ("atom_energy", "charge_gradient", "force", "atom_virial", "virial")
    for name, ref, got in zip(names, reference, slab, strict=False):
        ref = ref.detach().to(torch.float64)
        got = got.detach().to(torch.float64)
        scale = max(float(ref.abs().max()), 1e-12)
        error = float((ref - got).abs().max()) / scale
        assert error < 1e-3, f"{mesh_backend}-{order} {name}: {error:.3e}"


def test_midtown_cuda_graph_replay_and_cross_stream_eager(monkeypatch) -> None:
    """Replayed CUDA-graph midtown solves stay ordered with eager solves on other streams."""
    monkeypatch.delenv("SOG_MIDTOWN_SLAB", raising=False)
    monkeypatch.delenv("SOG_MIDTOWN_DIST", raising=False)
    coord, charge_a, mask, n_node, total, box = _system()
    charge_b = (-1.35 * charge_a).contiguous()
    common = {
        "kernel": _kernel().to("cuda"),
        "channel": 0,
        "prefactor": COULOMB,
        "box": box,
        "order": 6,
        "spacing": 0.4,
        "mesh_backend": "midtown",
    }

    # Reference outputs computed cleanly in isolation.
    ref_a = latent_charge_sum(coord, charge_a, mask, n_node, total, **common)
    ref_b = latent_charge_sum(coord, charge_b, mask, n_node, total, **common)
    torch.cuda.synchronize()

    # Capture solve A into a CUDA graph after eager warmup.
    stream_a = torch.cuda.Stream()
    stream_b = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream_a):
        _ = latent_charge_sum(coord, charge_a, mask, n_node, total, **common)
    torch.cuda.synchronize()
    with torch.cuda.graph(graph, stream=stream_a):
        out_a = latent_charge_sum(coord, charge_a, mask, n_node, total, **common)
    torch.cuda.synchronize()

    # Interleave graph replays on stream_a with eager solves on stream_b without
    # host synchronization between launches so shared d_red relies on the
    # external event wait/record nodes.
    last_b = None
    for _ in range(8):
        with torch.cuda.stream(stream_a):
            graph.replay()
        with torch.cuda.stream(stream_b):
            last_b = latent_charge_sum(coord, charge_b, mask, n_node, total, **common)
    torch.cuda.synchronize()

    assert last_b is not None
    names = ("atom_energy", "charge_gradient", "force", "atom_virial", "virial")
    for name, ref, got in zip(names, ref_a, out_a, strict=True):
        torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5, msg=f"graph {name}")
    for name, ref, got in zip(names, ref_b, last_b, strict=True):
        torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5, msg=f"eager {name}")


@pytest.mark.parametrize(
    ("order", "force_mode", "form_a"),
    [
        (6, "ad", "1"),
        (6, "ad", "0"),
        (4, "ad", "1"),
        (6, "ik", "1"),
    ],
)
def test_midtown_pinned_box_cuda_graph_variable_cell(
    monkeypatch, order: int, force_mode: str, form_a: str
) -> None:
    """Variable-cell CUDA-graph replays read the live pinned box bit-for-bit."""
    monkeypatch.delenv("SOG_MIDTOWN_SLAB", raising=False)
    monkeypatch.delenv("SOG_MIDTOWN_DIST", raising=False)
    monkeypatch.setenv("SOG_MIDTOWN_FORM_A", form_a)

    coord_base, charge, mask, n_node, total, _ = _system(atoms=128, length=18.0)
    # All cells below map to the same 48x48x48 mesh at spacing=0.5.
    box_a = torch.tensor(
        [[23.5, 0.0, 0.0, 0.0, 23.5, 0.0, 0.0, 0.0, 23.5]], dtype=torch.float64
    )
    box_b = torch.tensor(
        [[23.9, 0.0, 0.0, 0.0, 23.1, 0.0, 0.0, 0.0, 23.6]], dtype=torch.float64
    )
    box_c = torch.tensor(
        [[23.2, 0.0, 0.0, 0.0, 23.7, 0.0, 0.0, 0.0, 23.3]], dtype=torch.float64
    )
    box_tilted = torch.tensor(
        [[23.6, 0.0, 0.0, 0.9, 23.2, 0.0, -0.5, 0.7, 23.4]], dtype=torch.float64
    )
    common = {
        "kernel": _kernel().to("cuda"),
        "channel": 0,
        "prefactor": COULOMB,
        "order": order,
        "spacing": 0.5,
        "mesh_backend": "midtown",
        "force_mode": force_mode,
    }
    names = ("atom_energy", "charge_gradient", "force", "atom_virial", "virial")

    def _fresh_eval(c: torch.Tensor, b: torch.Tensor) -> list[torch.Tensor]:
        # Force a different grid first so the reference rebuilds cleanly from
        # scratch and cannot inherit cached state from the sequence under test.
        box_other = torch.tensor(
            [[19.0, 0.0, 0.0, 0.0, 19.0, 0.0, 0.0, 0.0, 19.0]], dtype=torch.float64
        )
        _ = latent_charge_sum(c, charge, mask, n_node, total, box=box_other, **common)
        out = latent_charge_sum(c, charge, mask, n_node, total, box=b.clone(), **common)
        torch.cuda.synchronize()
        return [t.clone() for t in out]

    coord = coord_base.clone()
    ref_a = _fresh_eval(coord, box_a)
    ref_b = _fresh_eval(coord, box_b)
    ref_tilted = _fresh_eval(coord, box_tilted)

    # 1. Pure eager pinned transitions:
    #    ortho -> tilted -> repeated tilted -> ortho -> repeated ortho.
    #    Must keep host-side metric/volume coherent when the repeated call hits
    #    the `same == true` eager path.
    box_eager = box_a.clone().pin_memory()
    _ = latent_charge_sum(coord, charge, mask, n_node, total, box=box_eager, **common)
    for label, target_box, ref in (
        ("eager ortho->tilted", box_tilted, ref_tilted),
        ("eager repeated tilted", box_tilted, ref_tilted),
        ("eager tilted->ortho", box_b, ref_b),
        ("eager repeated ortho", box_b, ref_b),
    ):
        box_eager.copy_(target_box)
        got = latent_charge_sum(
            coord, charge, mask, n_node, total, box=box_eager, **common
        )
        torch.cuda.synchronize()
        for name, r, g in zip(names, ref, got, strict=True):
            torch.testing.assert_close(
                g, r, rtol=1e-6, atol=1e-6, msg=f"{label} {name}"
            )

    # 2. CUDA graph captured at BOTH orthorhombic and tilted starting cells:
    #    covers ortho -> (ortho, tilted) and tilted -> (ortho, tilted) with
    #    Form A dynamically dispatched on device.
    for start_label, start_box, next_boxes in (
        ("capture-ortho", box_a, [box_b, box_tilted]),
        ("capture-tilted", box_tilted, [box_a, box_b, box_tilted]),
    ):
        box_pin = start_box.clone().pin_memory()
        coord.copy_(coord_base)
        # Force a fresh grid setup starting at `start_box` (including tilted
        # warmup with Form A enabled) before capturing.
        _ = _fresh_eval(coord, start_box)
        _ = latent_charge_sum(coord, charge, mask, n_node, total, box=box_pin, **common)
        torch.cuda.synchronize()

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream), torch.cuda.graph(graph):
            out_graph = latent_charge_sum(
                coord, charge, mask, n_node, total, box=box_pin, **common
            )
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

        captured_runs: list[
            tuple[int, torch.Tensor, torch.Tensor, list[torch.Tensor]]
        ] = []
        for idx, box_new in enumerate(next_boxes):
            box_pin.copy_(box_new)
            coord.copy_(coord_base + 0.1 * (idx + 1))
            graph.replay()
            torch.cuda.synchronize()
            captured_runs.append(
                (idx, box_new, coord.clone(), [t.clone() for t in out_graph])
            )

        del graph, out_graph
        for idx, box_new, coord_i, got in captured_runs:
            ref = _fresh_eval(coord_i, box_new)
            for name, r, g in zip(names, ref, got, strict=True):
                torch.testing.assert_close(
                    g, r, rtol=1e-6, atol=1e-6, msg=f"{start_label} case {idx} {name}"
                )

    # 3. Interleaved replay(B) -> eager(A) -> replay(C) -> eager(A) on the same
    #    grid, tilt and Form with distinct volumes: the second eager(A) must
    #    not consume stale replay(C) state.
    coord.copy_(coord_base)
    box_pin = box_b.clone().pin_memory()
    _ = latent_charge_sum(coord, charge, mask, n_node, total, box=box_pin, **common)
    torch.cuda.synchronize()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream), torch.cuda.graph(graph):
        _out_interleave = latent_charge_sum(
            coord, charge, mask, n_node, total, box=box_pin, **common
        )
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    for eager_kind, box_eager_a in (
        ("pageable", box_a.clone()),
        ("pinned", box_a.clone().pin_memory()),
    ):
        box_pin.copy_(box_b)
        graph.replay()
        torch.cuda.synchronize()
        _ = latent_charge_sum(
            coord, charge, mask, n_node, total, box=box_eager_a, **common
        )
        torch.cuda.synchronize()

        box_pin.copy_(box_c)
        graph.replay()
        torch.cuda.synchronize()
        got_second_a = latent_charge_sum(
            coord, charge, mask, n_node, total, box=box_eager_a, **common
        )
        torch.cuda.synchronize()
        for name, r, g in zip(names, ref_a, got_second_a, strict=True):
            torch.testing.assert_close(
                g, r, rtol=1e-6, atol=1e-6, msg=f"interleaved({eager_kind}) {name}"
            )


def test_midtown_triclinic_form_a_accuracy_virial_and_graph(monkeypatch) -> None:
    """Triclinic Form A improves accuracy, is continuous at zero tilt, and matches FD virial."""
    monkeypatch.delenv("SOG_MIDTOWN_SLAB", raising=False)
    monkeypatch.delenv("SOG_MIDTOWN_DIST", raising=False)

    hmat = torch.tensor(
        [[15.6, 0.0, 0.0], [2.7, 15.3, 0.0], [-1.8, 2.1, 15.4]],
        dtype=torch.float64,
    )
    gen = torch.Generator(device="cpu").manual_seed(11)
    atoms = 96
    coord = (torch.rand(atoms, 3, generator=gen, dtype=torch.float64) @ hmat).cuda()
    charge = torch.randn(atoms, 1, generator=gen, dtype=torch.float32).cuda()
    charge -= charge.mean()
    mask = torch.ones(atoms, dtype=torch.bool, device="cuda")
    n_node = torch.tensor([atoms], dtype=torch.long, device="cuda")
    total = torch.zeros(1, dtype=torch.float64, device="cuda")
    box = hmat.reshape(1, 9)
    kernel = _kernel().to("cuda")

    # 1. Order-4 triclinic Form A is markedly more accurate than Form B vs fine bspline.
    ref_bs = latent_charge_sum(
        coord,
        charge,
        mask,
        n_node,
        total,
        kernel=kernel,
        channel=0,
        prefactor=COULOMB,
        box=box,
        order=8,
        spacing=0.25,
        mesh_backend="bspline",
    )
    e_ref = float(ref_bs[0].sum().item())
    v_ref = ref_bs[4].to(torch.float64)

    monkeypatch.setenv("SOG_MIDTOWN_FORM_A", "0")
    out_b = latent_charge_sum(
        coord,
        charge,
        mask,
        n_node,
        total,
        kernel=kernel,
        channel=0,
        prefactor=COULOMB,
        box=box,
        order=4,
        spacing=0.5,
        mesh_backend="midtown",
    )
    monkeypatch.setenv("SOG_MIDTOWN_FORM_A", "1")
    out_a = latent_charge_sum(
        coord,
        charge,
        mask,
        n_node,
        total,
        kernel=kernel,
        channel=0,
        prefactor=COULOMB,
        box=box,
        order=4,
        spacing=0.5,
        mesh_backend="midtown",
    )
    err_e_b = abs(float(out_b[0].sum().item()) - e_ref) / abs(e_ref)
    err_e_a = abs(float(out_a[0].sum().item()) - e_ref) / abs(e_ref)
    err_v_b = float((out_b[4].to(torch.float64) - v_ref).norm() / v_ref.norm())
    err_v_a = float((out_a[4].to(torch.float64) - v_ref).norm() / v_ref.norm())
    assert err_e_a < 0.1 * err_e_b
    assert err_v_a < 0.2 * err_v_b

    # 1b. Zero-tilt continuity: a tiny shear (1e-6 A) across tilt=0 must stay
    #     continuous under Form A (no Form A <-> Form B jump at order 4).
    h_ortho = torch.diag(torch.tensor([15.6, 15.3, 15.4], dtype=torch.float64))
    h_tiny = h_ortho.clone()
    h_tiny[1, 0] = 1e-6
    out_ortho = latent_charge_sum(
        coord,
        charge,
        mask,
        n_node,
        total,
        kernel=kernel,
        channel=0,
        prefactor=COULOMB,
        box=h_ortho.reshape(1, 9),
        order=4,
        spacing=0.5,
        mesh_backend="midtown",
    )
    out_tiny = latent_charge_sum(
        coord,
        charge,
        mask,
        n_node,
        total,
        kernel=kernel,
        channel=0,
        prefactor=COULOMB,
        box=h_tiny.reshape(1, 9),
        order=4,
        spacing=0.5,
        mesh_backend="midtown",
    )
    monkeypatch.setenv("SOG_MIDTOWN_FORM_A", "0")
    out_tiny_b = latent_charge_sum(
        coord,
        charge,
        mask,
        n_node,
        total,
        kernel=kernel,
        channel=0,
        prefactor=COULOMB,
        box=h_tiny.reshape(1, 9),
        order=4,
        spacing=0.5,
        mesh_backend="midtown",
    )
    monkeypatch.setenv("SOG_MIDTOWN_FORM_A", "1")
    e_ortho = float(out_ortho[0].sum().item())
    e_tiny = float(out_tiny[0].sum().item())
    e_tiny_b = float(out_tiny_b[0].sum().item())
    # Remaining ~2e-4 eV delta is only the Nyquist planes zeroed in the metric
    # branch, >1000x smaller than the old Form A <-> Form B jump across tilt=0.
    assert abs(e_tiny - e_ortho) < 1e-3
    assert abs(e_tiny - e_ortho) < 0.01 * abs(e_tiny_b - e_ortho)
    torch.testing.assert_close(
        out_tiny[2].to(torch.float64),
        out_ortho[2].to(torch.float64),
        rtol=1e-3,
        atol=1e-3,
    )

    # 2. 6-component central strain FD virial check on triclinic Form A (order 6).
    out6 = latent_charge_sum(
        coord,
        charge,
        mask,
        n_node,
        total,
        kernel=kernel,
        channel=0,
        prefactor=COULOMB,
        box=box,
        order=6,
        spacing=0.4,
        mesh_backend="midtown",
    )
    v_ana = out6[4].reshape(3, 3).cpu().to(torch.float64)
    delta = 1.5e-3
    v_fd = torch.zeros(3, 3, dtype=torch.float64)
    for a in range(3):
        for b in range(a, 3):
            eps = torch.zeros(3, 3, dtype=torch.float64)
            if a == b:
                eps[a, a] = delta
            else:
                eps[a, b] = 0.5 * delta
                eps[b, a] = 0.5 * delta
            ip = torch.eye(3, dtype=torch.float64) + eps
            im = torch.eye(3, dtype=torch.float64) - eps
            ep = float(
                latent_charge_sum(
                    coord @ ip.cuda(),
                    charge,
                    mask,
                    n_node,
                    total,
                    kernel=kernel,
                    channel=0,
                    prefactor=COULOMB,
                    box=(hmat @ ip).reshape(1, 9),
                    order=6,
                    spacing=0.4,
                    mesh_backend="midtown",
                )[0]
                .sum()
                .item()
            )
            em = float(
                latent_charge_sum(
                    coord @ im.cuda(),
                    charge,
                    mask,
                    n_node,
                    total,
                    kernel=kernel,
                    channel=0,
                    prefactor=COULOMB,
                    box=(hmat @ im).reshape(1, 9),
                    order=6,
                    spacing=0.4,
                    mesh_backend="midtown",
                )[0]
                .sum()
                .item()
            )
            val = -(ep - em) / (2.0 * delta)
            v_fd[a, b] = val
            v_fd[b, a] = val
    rel_frob = float((v_ana - v_fd).norm() / v_fd.norm())
    assert rel_frob < 5e-4, f"triclinic Form A FD virial mismatch: {rel_frob:.3e}"

    # 3. CUDA graph capture at triclinic Form A replays bit-for-bit across tri -> ortho.
    box_tri0 = torch.tensor(
        [[23.5, 0.0, 0.0, 1.2, 23.4, 0.0, -0.7, 0.9, 23.6]], dtype=torch.float64
    )
    next_boxes = [
        torch.tensor(
            [[23.8, 0.0, 0.0, 1.7, 23.1, 0.0, -0.4, 1.1, 23.3]], dtype=torch.float64
        ),
        torch.tensor(
            [[23.6, 0.0, 0.0, 0.0, 23.2, 0.0, 0.0, 0.0, 23.4]], dtype=torch.float64
        ),
    ]
    box_pin = box_tri0.clone().pin_memory()
    coord_g = coord.clone()
    common = {
        "kernel": kernel,
        "channel": 0,
        "prefactor": COULOMB,
        "order": 6,
        "spacing": 0.5,
        "mesh_backend": "midtown",
        "force_mode": "ad",
    }
    _ = latent_charge_sum(coord_g, charge, mask, n_node, total, box=box_pin, **common)
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream), torch.cuda.graph(graph):
        out_graph = latent_charge_sum(
            coord_g, charge, mask, n_node, total, box=box_pin, **common
        )
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    for bnew in next_boxes:
        box_pin.copy_(bnew)
        graph.replay()
        torch.cuda.synchronize()
        got = [t.clone() for t in out_graph]
        ref = latent_charge_sum(
            coord_g, charge, mask, n_node, total, box=bnew.clone(), **common
        )
        torch.cuda.synchronize()
        for r, g in zip(ref, got, strict=True):
            torch.testing.assert_close(g, r, rtol=0.0, atol=0.0)
