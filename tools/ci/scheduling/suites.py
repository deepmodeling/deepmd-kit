# SPDX-License-Identifier: LGPL-3.0-or-later
"""Select test files, marker filters and mandatory cases for each installed target."""

from pathlib import (
    Path,
)

_KERNELS = {
    "neighbor_search": (
        "neighbors",
        "tests/python/geometry/search/test_periodic_backends.py::test_periodic_neighbor_search",
    ),
    "prediction": (
        "scientific",
        "tests/integration/workflows/test_cuda_checkpoint.py::test_cuda_checkpoint_workflow",
    ),
    "force_training": (
        "scientific",
        "tests/integration/packaging/wheel/test_cuda_execution.py::test_cuda_force_training_and_prediction",
    ),
}


def select_suites(
    name: str,
    *,
    hosts: bool = False,
    compiled: bool = False,
    kernels: tuple[str, ...] = (),
) -> dict[str, dict]:
    """Assign every test file to an installed environment before collection."""
    common = []
    dedicated = {
        key: []
        for key in ("distributed", "nvalchemi", "dpa_adapt", "ipi", "lammps", "mpi")
    }
    for path in sorted(Path("tests").rglob("test_*.py")):
        file = path.as_posix()
        if path.parts[1] not in ("integration", "python"):
            raise ValueError(f"Test file outside the declared roots: {file}")
        group = path.parts[2] if path.parts[1] == "integration" else "python"
        if group in dedicated:
            dedicated[group].append(file)
        elif file == "tests/python/geometry/search/test_periodic_backends.py":
            dedicated["nvalchemi"].append(file)
        elif group != "ci" or name == "portable":
            common.append(file)

    cuda = name not in ("portable", "native-cpu")
    excluded = ["windows_ci"]
    excluded += ["cpu_ci", "native_cpu_ci"] if cuda else ["cuda_ci", "cuda_default_ci"]
    science = {
        "resource": "gpu" if cuda else "cpu",
        "paths": common,
        "required": [],
    }
    suites = {"scientific": science}
    if name == "native-cpu":
        science["required"] = [
            "tests/python/execution/kernels/dpa4c/descriptor/test_selection.py::"
            "test_operator_rejects_invalid_launch_inputs[cpu-8]"
        ]
        science["paths"] += dedicated["nvalchemi"]
        science["include_markers"] = ["native_ci", "native_cpu_ci"]
        return suites
    if name == "cuda-wide":
        science["exclude_markers"] = [*excluded, "cuda_default_ci"]
        science["required"] = [
            "tests/python/execution/kernels/dpa4c/descriptor/test_selection.py::"
            f"test_operator_rejects_invalid_launch_inputs[cuda-{width}]"
            for width in (8, 64)
        ]
        return suites

    distributed = {
        "resource": "nccl" if cuda else "cpu",
        "paths": dedicated["distributed"],
        "exclude_markers": excluded,
        "required": [
            "tests/integration/distributed/test_training_ddp.py::test_ddp_multitask_gradient"
        ],
    }
    suites["distributed"] = distributed
    if cuda:
        if sorted(kernels) != sorted(_KERNELS):
            raise ValueError(
                f"{name}: expected kernels {sorted(_KERNELS)}, got {kernels}"
            )
        registration = [
            "tests/integration/packaging/wheel/test_operators.py::test_native_operator_registration",
            "tests/integration/packaging/wheel/test_runtime_library_discovery.py::test_preloaded_sdk",
        ]
        suites["registration"] = {
            "resource": "gpu",
            "paths": [node.split("::")[0] for node in registration],
            "include_markers": ["native_ci"],
            "required": registration,
        }
        science["include_markers"] = ["cuda_default_ci"]
        science["required"] = [
            "tests/python/models/composition/bridging/test_dpa4c_zbl.py::TestCompressedDPA4CZBLBridging::test_automatic_compact_export[64]",
            "tests/python/execution/kernels/dpa4c/descriptor/test_selection.py::test_selective_compilation_preset_union_and_fallback[presets]",
            "tests/python/execution/kernels/dpa4/rotation/test_so2_value_train.py::test_unsupported_value_dtypes_are_rejected[fp64]",
        ]
        distributed["required"].append(
            "tests/integration/distributed/test_nvalchemi.py::test_repartitioned_frames_match_single_domain"
        )
        suites["neighbors"] = {
            "resource": "gpu",
            "paths": dedicated["nvalchemi"],
            "exclude_markers": excluded,
            "required": [],
        }
        for kernel in kernels:
            suite, node = _KERNELS[kernel]
            suites[suite]["required"].append(node)
    else:
        science["exclude_markers"] = [*excluded, "native_ci", "native_cpu_ci"]
        science["required"] = [
            "tests/integration/workflows/test_entrypoint.py::test_train_and_resume_from_prefix"
        ]
        suites["applications"] = {
            "resource": "cpu",
            "paths": dedicated["dpa_adapt"],
            "exclude_markers": excluded,
            "required": [],
        }
        if compiled:
            path = "tests/python/train/step/test_compiled_step.py"
            suites["compiled"] = {
                "resource": "gpu",
                "paths": [path],
                "exact": True,
                "required": [
                    f"{path}::test_compiled_batch_shapes[se_e2_a]",
                    f"{path}::test_compiled_batch_shapes[dpa1]",
                    f"{path}::test_compiled_varying_nframes_with_params",
                ],
            }
    if hosts:
        mpi = "tests/integration/mpi/test_border_exchange.py::"
        suites["mpi"] = {
            "resource": "mpi_cuda" if cuda else "cpu",
            "paths": dedicated["mpi"],
            "include_markers": ["mpi_cuda" if cuda else "mpi_cpu"],
            "required": [
                mpi + f"test_relay_and_repeated_images[{transport}]"
                for transport in ("cuda", "nccl")
            ]
            if cuda
            else [
                mpi + "test_relay_and_repeated_images[cpu]",
                mpi + "test_feature_pullback_after_migration",
                mpi + "test_reject_inconsistent_rounds_before_transfer",
            ],
        }
        communication = "tests/integration/lammps/mpi/test_comm_style.py::"
        migration = "cuda" if cuda else "host"
        suites["lammps"] = {
            "resource": "kokkos" if cuda else "cpu",
            "paths": dedicated["lammps"],
            "include_markers": ["kokkos", "cuda_ci"] if cuda else [],
            "exclude_markers": excluded if cuda else [*excluded, "kokkos"],
            "required": [communication + f"test_domain_migration[{migration}]"],
        }
        if not cuda:
            suites["lammps"]["required"].append(communication + "test_first_atom_type")
            suites["ipi"] = {
                "resource": "cpu",
                "paths": dedicated["ipi"],
                "required": [
                    "tests/integration/ipi/test_driver_numeric.py::test_interleaved_replicas"
                ],
            }
    return suites
