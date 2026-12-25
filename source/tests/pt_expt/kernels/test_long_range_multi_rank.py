# SPDX-License-Identifier: LGPL-3.0-or-later
"""The share of a domain of the frame virial of `latent_charge_sum`.

The operator sums one frame across the domains of an MPI communicator: each
rank passes the charged nodes it owns, the call gathers them and evaluates the
whole frame, and every output is the part of the caller's nodes.  The per-node
outputs (energy, charge gradient, force, atomic virial) can therefore be
checked against a single-domain evaluation of the whole frame on each rank
alone, while the per-frame virial is a share: only the sum over the ranks is
the frame virial ``W``.  A backend that returned ``W`` itself on every rank
would be counted once per rank by the caller's frame sum, and the long-range
pressure would drift with the rank count.

Run under MPI, on a GPU, with at least two ranks::

    mpirun -np 2 python -m pytest \
        source/tests/pt_expt/kernels/test_long_range_multi_rank.py

The module skips without the operator, without CUDA, or without an OpenMPI
communicator of two or more ranks.
"""

from __future__ import (
    annotations,
)

import array
import atexit
import ctypes
import os
import signal

import numpy as np
import pytest
import torch

from deepmd.pt_expt.kernels.long_range import (
    latent_charge_sum,
    op_available,
)
from deepmd.pt_expt.long_range.kernel import (
    SOGKernel,
)

COULOMB = 14.3996454784255
#: The tag of the exchange of the virial shares, and the number of its entries.
TAG = 7
ENTRIES = 9


def _mpi():
    """The MPI library, the world communicator handle and ``MPI_DOUBLE``.

    The operator reads an ``MPI_Comm`` variable at the address it is given, so
    the test hands it a variable that holds the handle of the world
    communicator.  OpenMPI exports that handle as the address of its global
    ``ompi_mpi_comm_world``; MPICH has no such global, so both handles come
    from ``MPI_Comm_f2c`` / ``MPI_Type_f2c`` of the Fortran handles mpi4py
    knows.  ``(None, None, None)`` without an MPI to read.
    """
    for name in ("libmpi.so.12", "libmpi.so.40", "libmpi.so"):
        try:
            mpi = ctypes.CDLL(name, mode=ctypes.RTLD_GLOBAL)
        except OSError:
            continue
        world, mpi_double = _handles(mpi)
        if world is None:
            continue
        initialized = ctypes.c_int()
        mpi.MPI_Initialized(ctypes.byref(initialized))
        if not initialized.value:
            mpi.MPI_Init(None, None)
            # A rank that initializes MPI has to finalize it, or mpirun
            # reports the whole job as an abnormal termination.
            atexit.register(mpi.MPI_Finalize)
        return mpi, world, mpi_double
    return None, None, None


def _visible_devices() -> int:
    """How many GPUs the job has, not only the ones this rank may open.

    A launcher that binds one GPU per rank makes ``torch.cuda.device_count()``
    one on every rank while the job still has one device per rank; it exports
    the job-wide count so the slab cases know whether the ranks are distinct.
    """
    return int(os.environ.get("DP_VISIBLE_GPUS", torch.cuda.device_count()) or 1)


def _require_slab() -> bool:
    """Whether the caller requires the z-slab NCCL cases to execute."""
    return os.environ.get("DP_REQUIRE_LONG_RANGE_SLAB", "0") == "1"


def _skip_or_fail_slab(reason: str, *, require: bool) -> None:
    if require:
        pytest.fail(reason)
    pytest.skip(reason)


def _require_cuda_and_op(*, require: bool) -> None:
    if not torch.cuda.is_available() or not op_available():
        _skip_or_fail_slab(
            "the long-range operator is CUDA only",
            require=require,
        )


def _handles(mpi):
    """The world communicator and the double datatype, through any MPI."""
    try:
        from mpi4py import (
            MPI,
        )
    except ImportError:
        MPI = None
    if MPI is not None and hasattr(mpi, "MPI_Comm_f2c"):
        mpi.MPI_Comm_f2c.argtypes = [ctypes.c_int]
        mpi.MPI_Comm_f2c.restype = ctypes.c_void_p
        mpi.MPI_Type_f2c.argtypes = [ctypes.c_int]
        mpi.MPI_Type_f2c.restype = ctypes.c_void_p
        return (
            ctypes.c_void_p(mpi.MPI_Comm_f2c(int(MPI.COMM_WORLD.py2f()))),
            ctypes.c_void_p(mpi.MPI_Type_f2c(int(MPI.DOUBLE.py2f()))),
        )
    try:
        return (
            ctypes.c_void_p(
                ctypes.addressof(ctypes.c_char.in_dll(mpi, "ompi_mpi_comm_world"))
            ),
            ctypes.c_void_p(
                ctypes.addressof(ctypes.c_char.in_dll(mpi, "ompi_mpi_double"))
            ),
        )
    except (ValueError, AttributeError):
        return None, None


def _system(atoms: int = 192, length: float = 12.4447):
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


@pytest.mark.parametrize("mesh_backend", ["bspline", "midtown"])
@pytest.mark.parametrize("slab", [False, True])
def test_rank_shares_add_up_to_the_frame_virial(
    mesh_backend: str, slab: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The shares of the ranks sum to the frame virial of one domain.

    ``slab`` exercises the z-slab distributed mesh (two NCCL transposes); at
    two ranks the slab and the replicated solve must return the same per-node
    parts and the same frame virial.
    """
    monkeypatch.delenv("SOG_MIDTOWN_SLAB", raising=False)
    monkeypatch.delenv("SOG_MIDTOWN_FULLBRICK", raising=False)
    if mesh_backend == "midtown":
        monkeypatch.setenv("SOG_MIDTOWN_FORM_A", "0")
    _require_cuda_and_op(require=slab and _require_slab())
    mpi, world, mpi_double = _mpi()
    if mpi is None:
        _skip_or_fail_slab(
            "the test needs an MPI world communicator (mpi4py or OpenMPI)",
            require=slab and _require_slab(),
        )
    rank = ctypes.c_int()
    size = ctypes.c_int()
    mpi.MPI_Comm_rank(world, ctypes.byref(rank))
    mpi.MPI_Comm_size(world, ctypes.byref(size))
    rank, size = rank.value, size.value
    if size < 2:
        _skip_or_fail_slab(
            "the test needs at least two MPI ranks (mpirun -np 2)",
            require=slab and _require_slab(),
        )
    if slab and _visible_devices() < size:
        _skip_or_fail_slab(
            f"the slab solve needs one GPU per rank (got {_visible_devices()} for {size} ranks)",
            require=_require_slab(),
        )
    torch.cuda.set_device(rank % torch.cuda.device_count())

    coord, charge, mask, n_node, total, box = _system()
    kernel = SOGKernel(
        amplitude=[0.7, -0.2, 0.1], width=[0.8, 1.7, 3.2], precision="float32"
    )
    common = {
        "kernel": kernel,
        "channel": 0,
        "prefactor": COULOMB,
        "box": box,
        "order": 6,
        "spacing": 0.4,
        "mesh_backend": mesh_backend,
    }
    reference = latent_charge_sum(coord, charge, mask, n_node, total, **common)
    if slab:
        monkeypatch.setenv("SOG_MIDTOWN_SLAB", "1")

    # The nodes of this domain.  The slab solve needs contiguous z slabs
    # (the LAMMPS processor grid is 1 x 1 x nprocs); the replicated solve
    # accepts the same split, so use it for both.
    atoms = coord.shape[0]
    if slab:
        # Assign atoms to the z slab that contains them, exactly as a
        # 1 x 1 x nprocs LAMMPS processor grid would.  Splitting by atom
        # count would let a rank own atoms on both sides of its slab.
        length = float(box[0, 0])
        slab_of = (coord[:, 2] / length * size).floor().clamp(0, size - 1)
        owned = torch.nonzero(slab_of == rank, as_tuple=False).flatten()
    else:
        owned = torch.arange(rank, atoms, size, dtype=torch.long, device="cuda")
    handle = ctypes.c_void_p(world.value)
    communicator = torch.tensor(
        [ctypes.addressof(handle)], dtype=torch.int64, device="cpu"
    )
    share = latent_charge_sum(
        coord[owned].contiguous(),
        charge[owned].contiguous(),
        mask[owned].contiguous(),
        torch.tensor([owned.numel()], dtype=torch.long, device="cuda"),
        total,
        communicator=communicator,
        **common,
    )
    # Collect per-node parity failures locally, complete the MPI virial share
    # exchange first so a failing non-root rank cannot deadlock rank 0 inside
    # MPI_Recv, and then assert every error.
    node_errors: list[str] = []
    for name, got, ref in (
        ("energy", share[0], reference[0][owned]),
        ("charge_gradient", share[1], reference[1][owned]),
        ("force", share[2], reference[2][owned]),
        ("atom_virial", share[3], reference[3][owned]),
    ):
        if got.shape != ref.shape:
            node_errors.append(
                f"{name} of rank {rank}: shape {tuple(got.shape)} != {tuple(ref.shape)}"
            )
            continue
        got = got.detach().to(torch.float64)
        ref = ref.detach().to(torch.float64)
        scale = max(float(ref.abs().max()), 1e-12)
        error = float((got - ref).abs().max()) / scale
        if not (error < 5e-3):
            node_errors.append(f"{name} of rank {rank}: relative error {error:.3e}")

    # The frame virial is the sum of the shares: rank 0 receives those of the
    # other ranks and adds its own.  A rank that returned the frame virial
    # itself would make this sum ``size`` times the frame virial.
    mine = array.array("d", share[4][0].detach().cpu().tolist())
    virial_errors: list[str] = []
    if rank == 0:
        share_sum = array.array("d", mine)
        status = ctypes.create_string_buffer(256)
        for source in range(1, size):
            other = array.array("d", [0.0] * ENTRIES)
            mpi.MPI_Recv(
                ctypes.cast(other.buffer_info()[0], ctypes.c_void_p),
                ENTRIES,
                mpi_double,
                source,
                TAG,
                world,
                status,
            )
            for k, value in enumerate(other):
                share_sum[k] += value
        frame = reference[4][0].detach().to(torch.float64).cpu()
        scale = max(float(frame.abs().max()), 1.0)
        for k in range(ENTRIES):
            rel_err = abs(share_sum[k] - float(frame[k])) / scale
            if not (rel_err < 5e-3):
                virial_errors.append(
                    f"{mesh_backend}: the shares of {size} ranks sum to "
                    f"{share_sum[k]:.6f} for component {k} of the frame virial "
                    f"{float(frame[k]):.6f}"
                )
    else:
        mpi.MPI_Send(
            ctypes.cast(mine.buffer_info()[0], ctypes.c_void_p),
            ENTRIES,
            mpi_double,
            0,
            TAG,
            world,
        )
    all_errors = node_errors + virial_errors
    assert not all_errors, "; ".join(all_errors)


@pytest.mark.parametrize("mesh_backend", ["bspline", "midtown"])
def test_an_empty_rank_joins_the_slab_collective(
    mesh_backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rank with no atoms still enters the z-slab NCCL collectives.

    This is the shape a LAMMPS ``1 x 1 x nprocs`` grid produces when one
    subdomain is empty.  The call must return empty per-node outputs on that
    rank and finite shares on the owner, not abort inside a kernel launch or
    hang in an all-to-all.
    """
    monkeypatch.delenv("SOG_MIDTOWN_SLAB", raising=False)
    monkeypatch.delenv("SOG_MIDTOWN_FULLBRICK", raising=False)
    _require_cuda_and_op(require=_require_slab())
    mpi, world, mpi_double = _mpi()
    if mpi is None:
        _skip_or_fail_slab(
            "the test needs an MPI world communicator (mpi4py or OpenMPI)",
            require=_require_slab(),
        )
    rank = ctypes.c_int()
    size = ctypes.c_int()
    mpi.MPI_Comm_rank(world, ctypes.byref(rank))
    mpi.MPI_Comm_size(world, ctypes.byref(size))
    rank, size = rank.value, size.value
    if size < 2:
        _skip_or_fail_slab(
            "the test needs at least two MPI ranks (mpirun -np 2)",
            require=_require_slab(),
        )
    if _visible_devices() < size:
        _skip_or_fail_slab(
            f"the slab solve needs one GPU per rank (got {_visible_devices()} for {size} ranks)",
            require=_require_slab(),
        )
    torch.cuda.set_device(rank % torch.cuda.device_count())

    coord, charge, mask, n_node, total, box = _system()
    # Keep all owned atoms inside rank 0's z-band [0, length / size) so the
    # slab brick on rank 0 covers every atom without out-of-band coordinates.
    coord = coord.clone()
    coord[:, 2] = coord[:, 2] / size
    owned = (
        torch.arange(coord.shape[0], dtype=torch.long, device="cuda")
        if rank == 0
        else torch.empty(0, dtype=torch.long, device="cuda")
    )
    kernel = SOGKernel(
        amplitude=[0.7, -0.2, 0.1], width=[0.8, 1.7, 3.2], precision="float32"
    )
    handle = ctypes.c_void_p(world.value)
    communicator = torch.tensor(
        [ctypes.addressof(handle)], dtype=torch.int64, device="cpu"
    )
    monkeypatch.setenv("SOG_MIDTOWN_SLAB", "1")
    if mesh_backend == "midtown":
        monkeypatch.setenv("SOG_MIDTOWN_FORM_A", "0")
    out = latent_charge_sum(
        coord[owned].contiguous(),
        charge[owned].contiguous(),
        mask[owned].contiguous(),
        torch.tensor([owned.numel()], dtype=torch.long, device="cuda"),
        total,
        communicator=communicator,
        kernel=kernel,
        channel=0,
        prefactor=COULOMB,
        box=box,
        order=6,
        spacing=0.4,
        mesh_backend=mesh_backend,
    )
    torch.cuda.synchronize()
    n = owned.numel()
    assert out[0].shape == (n, 1)
    assert out[1].shape == (n, 1)
    assert out[2].shape == (n, 3)
    assert out[3].shape == (n, 9)
    assert out[4].shape == (1, 9)
    assert torch.isfinite(out[4]).all()


def test_local_spread_ignores_trailing_padding_and_keeps_nonperiodic_direct(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-rank SOG_MIDTOWN_DIST=1 excludes trailing padding and routes box=None to direct_sum."""
    monkeypatch.delenv("SOG_MIDTOWN_SLAB", raising=False)
    monkeypatch.delenv("SOG_MIDTOWN_FULLBRICK", raising=False)
    monkeypatch.setenv("SOG_MIDTOWN_DIST", "1")
    monkeypatch.setenv("SOG_MIDTOWN_FORM_A", "0")
    _require_cuda_and_op(require=False)
    mpi, world, _ = _mpi()
    if mpi is None:
        pytest.skip("the test needs an MPI world communicator (mpi4py or OpenMPI)")
    rank = ctypes.c_int()
    size = ctypes.c_int()
    mpi.MPI_Comm_rank(world, ctypes.byref(rank))
    mpi.MPI_Comm_size(world, ctypes.byref(size))
    rank, size = rank.value, size.value
    if size < 2:
        pytest.skip("the test needs at least two MPI ranks (mpirun -np 2)")
    torch.cuda.set_device(rank % torch.cuda.device_count())

    coord, charge, mask, _n_node, total, box = _system()
    owned = torch.arange(rank, coord.shape[0], size, dtype=torch.long, device="cuda")
    n_real = owned.numel()
    pad = 5
    gen = torch.Generator(device="cpu").manual_seed(101 + rank)
    pad_coord = (
        torch.rand(pad, 3, generator=gen, dtype=torch.float64) * 12.4447
    ).cuda()
    pad_charge = torch.randn(pad, 1, generator=gen, dtype=torch.float32).cuda()
    # Mark trailing padding rows True so only n_node_per_frame excludes them.
    pad_mask = torch.ones(pad, dtype=torch.bool, device="cuda")

    handle = ctypes.c_void_p(world.value)
    communicator = torch.tensor(
        [ctypes.addressof(handle)], dtype=torch.int64, device="cpu"
    )
    kernel = SOGKernel(
        amplitude=[0.7, -0.2, 0.1], width=[0.8, 1.7, 3.2], precision="float32"
    ).to("cuda")
    n_node_t = torch.tensor([n_real], dtype=torch.long, device="cuda")
    common = {
        "kernel": kernel,
        "channel": 0,
        "prefactor": COULOMB,
        "order": 6,
        "spacing": 0.4,
        "mesh_backend": "midtown",
        "communicator": communicator,
    }
    plain = latent_charge_sum(
        coord[owned].contiguous(),
        charge[owned].contiguous(),
        mask[owned].contiguous(),
        n_node_t,
        total,
        box=box,
        **common,
    )
    padded = latent_charge_sum(
        torch.cat([coord[owned], pad_coord], dim=0).contiguous(),
        torch.cat([charge[owned], pad_charge], dim=0).contiguous(),
        torch.cat([mask[owned], pad_mask], dim=0).contiguous(),
        n_node_t,
        total,
        box=box,
        **common,
    )
    # Complete all collective MPI operator calls (including the non-periodic
    # gather_domain_rows call) before asserting per-rank parity so a local
    # mismatch on one rank can never strand peer ranks inside a collective.
    nonperiodic = latent_charge_sum(
        coord[owned].contiguous(),
        charge[owned].contiguous(),
        mask[owned].contiguous(),
        n_node_t,
        total,
        box=None,
        **common,
    )
    errors: list[str] = []
    for name, got, ref in zip(
        ("energy", "charge_gradient", "force", "atom_virial"),
        padded[:4],
        plain[:4],
        strict=True,
    ):
        expected_shape = (n_real + pad, *ref.shape[1:])
        if tuple(got.shape) != expected_shape:
            errors.append(
                f"{name} of rank {rank}: shape {tuple(got.shape)} != {expected_shape}"
            )
            continue
        try:
            torch.testing.assert_close(got[:n_real], ref, rtol=1e-5, atol=1e-5)
        except AssertionError as exc:
            errors.append(f"{name} of rank {rank}: {exc}")
        if not bool(torch.all(got[n_real:] == 0)):
            errors.append(f"{name} of rank {rank}: non-zero trailing padding rows")
    try:
        torch.testing.assert_close(padded[4], plain[4], rtol=1e-5, atol=1e-5)
    except AssertionError as exc:
        errors.append(f"virial of rank {rank}: {exc}")
    for idx, tensor in enumerate(nonperiodic):
        if not bool(torch.isfinite(tensor).all()):
            errors.append(f"nonperiodic[{idx}] of rank {rank}: non-finite values")
    assert not errors, "; ".join(errors)


@pytest.mark.parametrize("mode", ["slab", "local"])
def test_asymmetric_invalid_row_count_fails_on_all_ranks(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An invalid rank-local row count raises promptly on every rank without hanging."""
    monkeypatch.delenv("SOG_MIDTOWN_SLAB", raising=False)
    monkeypatch.delenv("SOG_MIDTOWN_DIST", raising=False)
    monkeypatch.delenv("SOG_MIDTOWN_FULLBRICK", raising=False)
    monkeypatch.setenv("SOG_MIDTOWN_FORM_A", "0")
    if mode == "slab":
        monkeypatch.setenv("SOG_MIDTOWN_SLAB", "1")
    else:
        monkeypatch.setenv("SOG_MIDTOWN_DIST", "1")
    _require_cuda_and_op(require=mode == "slab" and _require_slab())
    mpi, world, _ = _mpi()
    if mpi is None:
        _skip_or_fail_slab(
            "the test needs an MPI world communicator (mpi4py or OpenMPI)",
            require=mode == "slab" and _require_slab(),
        )
    rank = ctypes.c_int()
    size = ctypes.c_int()
    mpi.MPI_Comm_rank(world, ctypes.byref(rank))
    mpi.MPI_Comm_size(world, ctypes.byref(size))
    rank, size = rank.value, size.value
    if size < 2:
        _skip_or_fail_slab(
            "the test needs at least two MPI ranks (mpirun -np 2)",
            require=mode == "slab" and _require_slab(),
        )
    if mode == "slab" and _visible_devices() < size:
        _skip_or_fail_slab(
            f"the slab solve needs one GPU per rank (got {_visible_devices()} for {size} ranks)",
            require=_require_slab(),
        )
    torch.cuda.set_device(rank % torch.cuda.device_count())

    coord, charge, mask, _n_node, total, box = _system()
    length = float(box[0, 0])
    slab_of = (coord[:, 2] / length * size).floor().clamp(0, size - 1)
    owned = torch.nonzero(slab_of == rank, as_tuple=False).flatten()
    n_real = owned.numel()
    # Rank 0 intentionally declares one more node than coord rows; other ranks
    # pass a valid count. Collective validation must fail promptly on ALL ranks.
    declared = n_real + 1 if rank == 0 else n_real
    handle = ctypes.c_void_p(world.value)
    communicator = torch.tensor(
        [ctypes.addressof(handle)], dtype=torch.int64, device="cpu"
    )
    kernel = SOGKernel(
        amplitude=[0.7, -0.2, 0.1], width=[0.8, 1.7, 3.2], precision="float32"
    ).to("cuda")
    with pytest.raises(RuntimeError, match="invalid n_node_per_frame"):
        latent_charge_sum(
            coord[owned].contiguous(),
            charge[owned].contiguous(),
            mask[owned].contiguous(),
            torch.tensor([declared], dtype=torch.long, device="cuda"),
            total,
            communicator=communicator,
            kernel=kernel,
            channel=0,
            prefactor=COULOMB,
            box=box,
            order=6,
            spacing=0.4,
            mesh_backend="midtown",
        )


def _build_fused_dpa4c_model(
    n_blocks: int, device: torch.device
) -> tuple[object, torch.Tensor]:
    """Build a deterministic compressed float32 DPA4C + SOG model on ``device``."""
    from deepmd.pt_expt.model.get_model import (
        get_model,
    )
    from deepmd.pt_expt.model.make_model import (
        fused_atom_bias,
    )

    rcut: float | list[float] = [2.5] * n_blocks if n_blocks > 1 else 2.5
    config = {
        "type_map": ["A", "B"],
        "descriptor": {
            "type": "dpa4c",
            "rcut": rcut,
            "n_blocks": n_blocks,
            "channels": 16,
            "lmax": 2,
            "n_radial": 4,
            "precision": "float32",
            "seed": 17,
        },
        "fitting_net": {
            "type": "ener",
            "neuron": [32, 32],
            "activation_function": "silu",
            "resnet_dt": False,
            "precision": "float32",
            "seed": 19,
        },
        "long_range": {
            "type": "latent_charge",
            "channels": 1,
            "charge_net": {
                "neuron": [32, 32],
                "activation_function": "silu",
                "resnet_dt": False,
                "precision": "float32",
                "seed": 23,
            },
            "kernel": {
                "type": "sog",
                "amplitude": [0.7, -0.2, 0.1],
                "width": [0.8, 1.7, 3.2],
            },
            "periodic": True,
            "mesh_backend": "midtown",
            "pme_order": 6,
            "pme_spacing": 0.6,
            "charge_constraint": {"source": "neutral"},
        },
    }
    model = get_model(config).to(device).eval()
    gen = torch.Generator(device="cpu").manual_seed(29)
    with torch.no_grad():
        for param in model.parameters():
            noise = torch.randn(param.shape, generator=gen, dtype=torch.float32)
            param.add_(0.05 * noise.to(device=param.device, dtype=param.dtype))
    model.atomic_model.enable_compression(0.5)
    learned, _ = model.atomic_model.fused_decomposition()
    atom_bias = fused_atom_bias(model.atomic_model, learned).to(device)
    return learned, atom_bias


def _canonical_graph_for_atoms(
    coord_np: np.ndarray,
    atype_np: np.ndarray,
    box_np: np.ndarray,
    rcut: float,
    n_local_count: int,
    device: torch.device,
):
    """Build a ``CanonicalGraph`` (including empty node sets) on ``device``."""
    from deepmd.dpmodel.utils.neighbor_graph import (
        NeighborGraph,
        build_neighbor_graph,
    )
    from deepmd.pt_expt.utils.canonical_graph import (
        CanonicalGraph,
        canonical_graph_from_neighbor_graph,
    )

    n_total = int(atype_np.shape[0])
    if n_total == 0:
        return CanonicalGraph(
            n_node=torch.zeros(1, dtype=torch.int64, device=device),
            n_local=torch.zeros(1, dtype=torch.int64, device=device),
            source=torch.zeros(2, dtype=torch.uint32, device=device),
            edge_vec=torch.zeros((2, 3), dtype=torch.float32, device=device),
            destination_row_ptr=torch.zeros(1, dtype=torch.int64, device=device),
            source_row_ptr=torch.zeros(1, dtype=torch.int64, device=device),
            source_order=torch.zeros(2, dtype=torch.int64, device=device),
        )
    ng = build_neighbor_graph(
        coord_np.reshape(1, n_total, 3),
        atype_np.reshape(1, n_total),
        box_np.reshape(1, 9),
        rcut,
        canonicalize=True,
    )
    gpu_ng = NeighborGraph(
        n_node=torch.tensor([n_total], dtype=torch.int64, device=device),
        n_local=torch.tensor([n_local_count], dtype=torch.int64, device=device),
        edge_index=torch.as_tensor(ng.edge_index, device=device),
        edge_vec=torch.as_tensor(ng.edge_vec, dtype=torch.float32, device=device),
        edge_mask=torch.as_tensor(ng.edge_mask, device=device),
        destination_order=torch.as_tensor(ng.destination_order, device=device),
        destination_row_ptr=torch.as_tensor(
            ng.destination_row_ptr, dtype=torch.int64, device=device
        ),
        source_order=torch.as_tensor(ng.source_order, device=device),
        source_row_ptr=torch.as_tensor(
            ng.source_row_ptr, dtype=torch.int64, device=device
        ),
        destination_sorted=bool(ng.destination_sorted),
    )
    return canonical_graph_from_neighbor_graph(gpu_ng)


@pytest.mark.parametrize("mode", ["replicated", "slab"])
@pytest.mark.parametrize("layout", ["uneven_halo", "empty_rank"])
def test_fused_dpa4c_long_range_uneven_and_empty_ranks(
    mode: str, layout: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fused DPA4C canonical long-range handles uneven halo/owned and empty ranks.

    Directly exercises ``dpa4c_canonical_compress_long_range_energy_force``
    under two or more MPI ranks without ``LocalNodeExtent``:

    - ``uneven_halo``: 2-block descriptor with a ``BorderPlan`` where rank 0
      has ``owned < node_count`` (4 owned + 1 halo) and rank 1 has
      ``owned == node_count > 0`` (4 owned, 0 halo). Both ranks must opt into
      the slab node-count hint uniformly instead of deadlocking.
    - ``empty_rank``: rank 0 owns all atoms (``owned == node_count > 0``) while
      every other rank has ``node_count == 0``, exercising the early empty-rank
      collective branch.
    """
    from deepmd.pt_expt.kernels.dpa4c.canonical import (
        long_range_op_available,
    )
    from deepmd.pt_expt.kernels.dpa4c.canonical_long_range import (
        dpa4c_canonical_compress_long_range_energy_force,
    )
    from deepmd.pt_expt.utils.canonical_graph import (
        BorderPlan,
    )

    monkeypatch.delenv("SOG_MIDTOWN_SLAB", raising=False)
    monkeypatch.delenv("SOG_MIDTOWN_DIST", raising=False)
    monkeypatch.delenv("SOG_MIDTOWN_FULLBRICK", raising=False)
    monkeypatch.setenv("SOG_MIDTOWN_FORM_A", "0")
    is_slab = mode == "slab"
    if is_slab:
        monkeypatch.setenv("SOG_MIDTOWN_SLAB", "1")
    _require_cuda_and_op(require=is_slab and _require_slab())
    if not long_range_op_available():
        _skip_or_fail_slab(
            "the fused DPA4C long-range operator is not available",
            require=is_slab and _require_slab(),
        )
    mpi, world, mpi_double = _mpi()
    if mpi is None:
        _skip_or_fail_slab(
            "the test needs an MPI world communicator (mpi4py or OpenMPI)",
            require=is_slab and _require_slab(),
        )
    rank_c = ctypes.c_int()
    size_c = ctypes.c_int()
    mpi.MPI_Comm_rank(world, ctypes.byref(rank_c))
    mpi.MPI_Comm_size(world, ctypes.byref(size_c))
    rank, size = rank_c.value, size_c.value
    if size < 2:
        _skip_or_fail_slab(
            "the test needs at least two MPI ranks (mpirun -np 2)",
            require=is_slab and _require_slab(),
        )
    if is_slab and _visible_devices() < size:
        _skip_or_fail_slab(
            f"the slab solve needs one GPU per rank (got {_visible_devices()} for {size} ranks)",
            require=_require_slab(),
        )
    torch.cuda.set_device(rank % torch.cuda.device_count())
    device = torch.device("cuda", torch.cuda.current_device())

    length = 24.0
    dz = length / size
    box_np = np.array(
        [[length, 0.0, 0.0, 0.0, length, 0.0, 0.0, 0.0, length]], dtype=np.float64
    )
    box = torch.from_numpy(box_np)
    offsets = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.1, 0.3, 0.2],
            [-0.4, 1.0, -0.3],
            [0.3, -0.7, 0.5],
        ],
        dtype=np.float64,
    )
    cluster_types = np.array([0, 1, 0, 1], dtype=np.int64)

    n_blocks = 2 if layout == "uneven_halo" else 1
    learned, atom_bias = _build_fused_dpa4c_model(n_blocks, device)

    handle = ctypes.c_void_p(world.value)
    communicator = torch.tensor(
        [ctypes.addressof(handle)], dtype=torch.int64, device="cpu"
    )

    if layout == "uneven_halo":
        # One well-separated 4-atom cluster centered inside each rank's z-slab
        # (> 5 A apart, beyond rcut=2.5 A so cross-cluster interaction is pure
        # long range). Rank 0 appends rank 1's atom 0 as a halo row so rank 0
        # has owned (4) < node_count (5) while rank 1 has owned == node_count (4)
        # with no LocalNodeExtent.
        clusters = [
            offsets + np.array([4.0 + 3.0 * r, 4.0 + 2.5 * r, r * dz + 0.5 * dz])
            for r in range(size)
        ]
        full_coord_np = np.concatenate(clusters, axis=0)
        full_atype_np = np.tile(cluster_types, size)
        owned_start = 4 * rank
        owned_end = owned_start + 4
        n_owned = 4
        if rank == 0:
            local_coord_np = np.concatenate([clusters[0], clusters[1][:1]], axis=0)
            local_atype_np = np.concatenate([cluster_types, cluster_types[:1]], axis=0)
            border = BorderPlan(
                send_nodes=torch.empty(0, dtype=torch.int32, device=device),
                swaps=torch.tensor([[1, 1, 0, 1, 4]], dtype=torch.int32),
                communicator=communicator,
            )
        elif rank == 1:
            local_coord_np = clusters[1]
            local_atype_np = cluster_types
            border = BorderPlan(
                send_nodes=torch.tensor([0], dtype=torch.int32, device=device),
                swaps=torch.tensor([[0, 0, 1, 0, 4]], dtype=torch.int32),
                communicator=communicator,
            )
        else:
            local_coord_np = clusters[rank]
            local_atype_np = cluster_types
            border = BorderPlan(
                send_nodes=torch.empty(0, dtype=torch.int32, device=device),
                swaps=torch.empty((0, 5), dtype=torch.int32),
                communicator=communicator,
            )
    else:
        # All 8 atoms sit inside rank 0's z-slab [0, L / size); every other
        # rank passes zero atoms and enters the empty-rank early branch.
        c0 = offsets + np.array([4.0, 4.0, 0.5 * dz])
        c1 = offsets + np.array([14.0, 14.0, 0.5 * dz])
        full_coord_np = np.concatenate([c0, c1], axis=0)
        full_atype_np = np.tile(cluster_types, 2)
        border = None
        if rank == 0:
            local_coord_np = full_coord_np
            local_atype_np = full_atype_np
            owned_start, owned_end, n_owned = 0, 8, 8
        else:
            local_coord_np = np.zeros((0, 3), dtype=np.float64)
            local_atype_np = np.zeros((0,), dtype=np.int64)
            owned_start, owned_end, n_owned = 0, 0, 0

    full_graph = _canonical_graph_for_atoms(
        full_coord_np,
        full_atype_np,
        box_np,
        2.5,
        int(full_atype_np.shape[0]),
        device,
    )
    local_graph = _canonical_graph_for_atoms(
        local_coord_np, local_atype_np, box_np, 2.5, n_owned, device
    )

    with torch.no_grad():
        ref_e, _ref_ae, ref_f, ref_v, _ref_av, _ref_m = (
            dpa4c_canonical_compress_long_range_energy_force(
                learned.descriptor,
                learned.fitting_net,
                learned.long_range,
                full_graph,
                torch.as_tensor(full_atype_np, dtype=torch.int64, device=device),
                torch.as_tensor(full_coord_np, dtype=torch.float64, device=device),
                None,
                box,
                atom_bias,
            )
        )

        # Bound the collective multi-rank call so any rank-divergence deadlock
        # fails promptly instead of hanging the job.
        def _on_timeout(_signum: int, _frame: object) -> None:
            raise TimeoutError(
                f"fused DPA4C multi-rank ({mode}/{layout}) timed out on rank {rank}"
            )

        prev_handler = signal.signal(signal.SIGALRM, _on_timeout)
        signal.alarm(60)
        try:
            got_e, got_ae, got_f, got_v, got_av, got_m = (
                dpa4c_canonical_compress_long_range_energy_force(
                    learned.descriptor,
                    learned.fitting_net,
                    learned.long_range,
                    local_graph,
                    torch.as_tensor(local_atype_np, dtype=torch.int64, device=device),
                    torch.as_tensor(local_coord_np, dtype=torch.float64, device=device),
                    communicator,
                    box,
                    atom_bias,
                    border=border,
                )
            )
            torch.cuda.synchronize(device)
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, prev_handler)

    # Complete the MPI reduction before asserting so a mismatch on one rank
    # cannot strand rank 0 inside MPI_Recv.
    errors: list[str] = []
    if n_owned == 0:
        if got_ae.shape != (0, 1) or got_f.shape != (0, 3) or got_av.shape != (0, 3, 3):
            errors.append(f"rank {rank}: unexpected empty-rank shapes")
        if got_m.shape != (0,):
            errors.append(f"rank {rank}: unexpected empty-rank mask shape")
        if float(got_e.abs().max()) != 0.0 or float(got_v.abs().max()) != 0.0:
            errors.append(f"rank {rank}: non-zero energy/virial on empty rank")
    else:
        got_f_owned = got_f[:n_owned].detach().to(torch.float64)
        ref_f_owned = ref_f[owned_start:owned_end].detach().to(torch.float64)
        f_scale = max(float(ref_f_owned.abs().max()), 1.0)
        f_err = float((got_f_owned - ref_f_owned).abs().max()) / f_scale
        if not (f_err < 5e-3):
            errors.append(f"{mode}/{layout} rank {rank}: force rel error {f_err:.3e}")

    payload = array.array(
        "d",
        [
            float(got_e[0, 0].detach().cpu()),
            *got_v[0].reshape(9).detach().cpu().tolist(),
        ],
    )
    count_payload = 10
    if rank == 0:
        totals = array.array("d", payload)
        status = ctypes.create_string_buffer(256)
        for source in range(1, size):
            other = array.array("d", [0.0] * count_payload)
            mpi.MPI_Recv(
                ctypes.cast(other.buffer_info()[0], ctypes.c_void_p),
                count_payload,
                mpi_double,
                source,
                TAG + 1,
                world,
                status,
            )
            for k, value in enumerate(other):
                totals[k] += value
        ref_e_val = float(ref_e[0, 0].detach().cpu())
        e_scale = max(abs(ref_e_val), 1.0)
        e_err = abs(totals[0] - ref_e_val) / e_scale
        if not (e_err < 5e-3):
            errors.append(
                f"{mode}/{layout}: energy sum {totals[0]:.6f} != {ref_e_val:.6f} "
                f"(rel error {e_err:.3e})"
            )
        ref_v_flat = ref_v[0].reshape(9).detach().to(torch.float64).cpu()
        v_scale = max(float(ref_v_flat.abs().max()), 1.0)
        for k in range(9):
            v_err = abs(totals[1 + k] - float(ref_v_flat[k])) / v_scale
            if not (v_err < 5e-3):
                errors.append(
                    f"{mode}/{layout}: virial[{k}] sum {totals[1 + k]:.6f} != "
                    f"{float(ref_v_flat[k]):.6f} (rel error {v_err:.3e})"
                )
    else:
        mpi.MPI_Send(
            ctypes.cast(payload.buffer_info()[0], ctypes.c_void_p),
            count_payload,
            mpi_double,
            0,
            TAG + 1,
            world,
        )
    assert not errors, "; ".join(errors)
