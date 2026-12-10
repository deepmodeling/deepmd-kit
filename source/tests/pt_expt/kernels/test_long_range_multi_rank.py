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
