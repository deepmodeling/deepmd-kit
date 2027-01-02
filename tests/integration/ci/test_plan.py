# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exercise change selection, independent targets and the global release gate."""

import tomllib

import pytest
import yaml

from tests.cases.data.paths import (
    REPO_ROOT,
)
from tools.ci.clients.loader import (
    required_clients,
)
from tools.ci.results.gate import (
    incomplete,
    verify_run,
)
from tools.ci.results.receipts import (
    check_consumers,
)
from tools.ci.scheduling.plan import (
    REPOSITORY,
    program_groups,
    select_checks,
)
from tools.ci.testing.verify_suite import (
    digest,
)


def test_selection_and_dependencies(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO_ROOT)
    targets = tomllib.loads((REPO_ROOT / "tools/release/targets.toml").read_text())
    event = {"name": "merge_group", "ref": "refs/heads/merge", "repository": REPOSITORY}
    docs = select_checks(event, ["doc/howto.md"], targets)
    assert {name for name, required in docs["checks"].items() if required} == {
        "build_docs"
    }
    outcome = {"plan": "success", **dict.fromkeys(docs["checks"], "skipped")}
    outcome["build_docs"] = "success"
    assert verify_run(docs, {}, [], [], outcome) == []
    with pytest.raises(ValueError, match="build_docs"):
        verify_run(docs, {}, [], [], {**outcome, "build_docs": "cancelled"})

    for changes in (None, ["src/cpp/include/deepmd/c_api.h"], ["skills/use/SKILL.md"]):
        plan = select_checks(event, changes, targets)
        assert plan["targets"]["portable"]["source"] == "sdist"
        portable = plan["targets"]["portable"]
        api = set(portable["api_groups"])
        host = set(portable["lammps_groups"])
        assert {"se-tensor-three-body", "dpa2-dpa4-zbl"} <= api
        assert host == {
            "lammps",
            "lammps-domain",
            "lammps-lattice",
            "lammps-long-range",
        }
        assert api.isdisjoint(host)
        assert required_clients("lammps", "portable") == {
            "dpplugin.so": 1,
            "test_submission": 2,
        }
        assert set(program_groups("cpu-api", "portable")) == api
        assert set(program_groups("lammps", "portable")) == api | host | {
            "domain",
            "trained",
        }
        assert {"freeze-domain", "mpi-client", "cpu-api"} | {
            f"freeze-{group}" for group in api | host
        } <= set(portable["consumers"])
        clients = plan["targets"]["portable"]["suites"]
        assert {"lammps", "ipi"} <= clients.keys()
        assert clients["lammps"]["required"][0].endswith("test_domain_migration[host]")
        for target in ("cu126", "cu130"):
            assert plan["targets"][target]["source"] == "snapshot"
            host = plan["targets"][target]["suites"]["lammps"]
            assert host["resource"] == "kokkos"
            assert plan["targets"][target]["lammps_groups"] == ["lammps"]
            assert program_groups("lammps", target) == ("lammps",)
            assert required_clients("lammps", target) == {"dpplugin.so": 1}
            assert host["required"][0].endswith("test_domain_migration[cuda]")
            assert {"mpi", "cuda-api"} <= set(plan["targets"][target]["consumers"])
    request = {**event, "name": "pull_request"}
    assert "cu130" not in select_checks(request, None, targets)["targets"]
    request["label"] = "Test CUDA"
    assert "cu130" in select_checks(request, ["doc/howto.md"], targets)["targets"]

    app = select_checks(event, ["src/python/dpa_adapt/cli/main.py"], targets)
    assert app["checks"]["build_docs"]
    assert list(app["targets"]) == ["portable"]

    jobs = yaml.safe_load((REPO_ROOT / ".github/workflows/ci.yml").read_text())["jobs"]
    assert jobs["validate_cu126"]["needs"] == "plan"
    assert set(jobs["validate_portable"]["needs"]) == {"plan", "build_sdist"}
    assert set(jobs["verify"]["needs"]) == {"plan", *plan["checks"]}


def test_cuda_runner_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO_ROOT)
    targets = tomllib.loads((REPO_ROOT / "tools/release/targets.toml").read_text())
    event = {"name": "workflow_dispatch", "ref": "", "repository": REPOSITORY}
    default = select_checks(event, None, targets)
    config = {
        "CU126_RUNNER_LABEL": "first",
        "CU130_RUNNER_LABEL": "second",
        "NCCL_RUNNERS": '["self-hosted","pair"]',
        "MPI_GPU_RUNNERS": '["self-hosted","quad"]',
    }
    plan = select_checks(event, None, targets, runners=config)
    assert plan["slots"] == default["slots"]
    selected = plan["targets"]
    for name, label in (("cu126", "first"), ("cu130", "second")):
        original = default["targets"][name]
        assert original["suites"] == selected[name]["suites"]
        assert original["consumers"] == selected[name]["consumers"]
        assert len(original["consumers"]) == len(set(original["consumers"]))
        base = original["runners"]
        assert base["scientific"] == ["self-hosted", "gpu", "linux-x64"]
        assert base["distributed"] == ["self-hosted", "gpu-2", "linux-x64"]
        assert base["mpi"] == ["self-hosted", "gpu-4", "linux-x64"]
        pools = selected[name]["runners"]
        assert pools["scientific"] == [*base["scientific"], label]
        assert pools["distributed"] == pools["lammps"] == ["self-hosted", "pair", label]
        assert pools["mpi"] == ["self-hosted", "quad", label]

    single = selected["cu130"]["runners"]["scientific"]
    assert selected["cuda-wide"]["runners"]["scientific"] == single
    assert selected["portable"]["runners"]["compiled"] == single
    for name in ("portable", "native-cpu"):
        for suite, labels in selected[name]["runners"].items():
            if suite != "compiled":
                assert labels == ["ubuntu-22.04"]

    constrained = select_checks(
        event, None, targets, runners={**config, "CUDA_WIDE_RUNNER_LABEL": "tile"}
    )["targets"]
    assert constrained["cuda-wide"]["runners"]["scientific"] == [*single, "tile"]
    for name in ("cu126", "cu130", "portable", "native-cpu"):
        assert constrained[name] == selected[name]

    with pytest.raises(ValueError, match="NCCL_RUNNERS"):
        select_checks(event, None, targets, runners={"NCCL_RUNNERS": "[]"})


def test_release_requires_all_targets_and_suites(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(REPO_ROOT)
    event = {"name": "push", "ref": "refs/tags/v4.0.0", "repository": REPOSITORY}
    targets = tomllib.loads((REPO_ROOT / "tools/release/targets.toml").read_text())
    plan = select_checks(event, ["doc/intro.md"], targets)
    assert plan["release"] and all(plan["checks"].values())
    artifacts = {name: {} for name in ["sdist", *plan["targets"]]}
    outcomes = dict.fromkeys(["plan", *plan["checks"]], "success")
    with pytest.raises(ValueError, match="one collection per suite"):
        verify_run(plan, artifacts, [], [], outcomes)
    with pytest.raises(ValueError, match="validate_cu126"):
        verify_run(plan, artifacts, [], [], {**outcomes, "validate_cu126": "skipped"})
    del artifacts["cu126"]
    with pytest.raises(ValueError, match="Expected artifacts"):
        verify_run(plan, artifacts, [], [], outcomes)


def test_release_obligations(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO_ROOT)
    event = {"name": "push", "ref": "refs/tags/v4.0.0", "repository": REPOSITORY}
    targets = tomllib.loads((REPO_ROOT / "tools/release/targets.toml").read_text())
    selected = select_checks(event, None, targets)["targets"]
    compiled = selected["portable"]["suites"]["compiled"]
    assert compiled["resource"] == "gpu"
    assert len(compiled["required"]) == 3
    for name in ("cu126", "cu130"):
        suites = selected[name]["suites"]
        assert {
            node.split("::")[-1] for node in suites["registration"]["required"]
        } == {
            "test_preloaded_sdk",
            "test_native_operator_registration",
        }
        assert "native_ci" in suites["registration"]["include_markers"]
        targets[name]["kernels"].append("unknown")
        with pytest.raises(ValueError, match=name):
            select_checks(event, None, targets)
        targets[name]["kernels"].pop()


def test_sdk_from_checked_source() -> None:
    """Matching client installations cannot replace the SDK producer's record."""
    target = {
        "clients": ["water"],
        "consumers": ["sdk", "install-ubuntu-22.04", "water"],
    }
    plan = {"targets": {"portable": target}}
    artifacts = {
        "sdist": {"sha256": "source"},
        "portable": {"sha256": "wheel", "version": "4.0"},
    }
    common = {"target": "portable", "plan": digest(plan)}
    sdk = {"sdk": "files", "library": "cpu", "build_id": "build"}
    producer = common | sdk | {"consumer": "sdk", "sha256": "source"}
    installed = common | {
        "consumer": "install-ubuntu-22.04",
        "sha256": "wheel",
        "checkpoint": "water",
        "runtime": {"system": "linux", "machine": "x86_64", "version": "4.0"},
    }
    client = (
        installed
        | sdk
        | {
            "consumer": "water",
            "loaded": {
                "clients": {
                    "infer_water_c": 1,
                    "infer_water_hpp": 1,
                    "infer_water_nlist": 1,
                },
                "sha256": "cpu",
            },
            "program": "a" * 64,
        }
    )
    check_consumers(plan, artifacts, [producer, installed, client], [])
    for mismatch in (
        {"library": "other"},
        {"sdk": "other"},
        {"build_id": "other"},
        {"program": None},
        {"loaded": {"clients": {"infer_water_c": 1}, "sha256": "cpu"}},
        {"loaded": client["loaded"] | {"sha256": "other"}},
    ):
        with pytest.raises(ValueError):
            check_consumers(
                plan, artifacts, [producer, installed, client | mismatch], []
            )

    wrong_platform = installed | {
        "runtime": installed["runtime"] | {"machine": "arm64"}
    }
    with pytest.raises(ValueError, match="installed environment"):
        check_consumers(plan, artifacts, [producer, wrong_platform, client], [])


def test_failed_attempt_summary() -> None:
    plan = {"targets": {"cpu": {"suites": {"scientific": {}, "distributed": {}}}}}
    assignment = {"target": "cpu", "suite": "scientific", "shards": [["a"], ["b"]]}
    report = {
        "target": "cpu",
        "suite": "scientific",
        "shard": 1,
        "exitstatus": 1,
        "phases": [{"nodeid": "a", "phase": "call", "outcome": "failed"}],
    }
    assert incomplete(plan, [assignment], [report]) == [
        "cpu/scientific/1 exited with 1",
        "cpu/scientific/1 call failed a",
        "cpu/scientific/2 missing report",
        "cpu/distributed missing collection",
    ]
