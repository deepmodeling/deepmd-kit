# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exercise change selection, independent targets and the global release gate."""

import pytest
import yaml

from tools.ci.gate import (
    _check_consumers,
    verify_run,
)
from tools.ci.plan import (
    REPOSITORY,
    select_checks,
)
from tools.ci.verify import (
    digest,
)

from ...cases.paths import (
    REPO_ROOT,
)


def test_selection_and_dependencies(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO_ROOT)
    targets = {"portable": {}, "cu126": {}, "cu130": {}}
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
        assert "dpa2" in portable["api_groups"]
        assert {"freeze-domain", "mpi-client", "cpu-api"} | {
            f"freeze-{group}" for group in portable["api_groups"]
        } <= set(portable["consumers"])
        clients = plan["targets"]["portable"]["suites"]
        assert {"lammps", "ipi"} <= clients.keys()
        assert clients["lammps"]["required"][0].endswith("test_domain_migration[host]")
        for target in ("cu126", "cu130"):
            assert plan["targets"][target]["source"] == "snapshot"
            host = plan["targets"][target]["suites"]["lammps"]
            assert host["resource"] == "kokkos"
            assert host["required"][0].endswith("test_domain_migration[cuda]")
            assert {"mpi", "cuda-api"} <= set(plan["targets"][target]["consumers"])
    request = {**event, "name": "pull_request"}
    assert "cu130" not in select_checks(request, None, targets)["targets"]
    request["label"] = "Test CUDA"
    assert "cu130" in select_checks(request, ["doc/howto.md"], targets)["targets"]

    jobs = yaml.safe_load((REPO_ROOT / ".github/workflows/ci.yml").read_text())["jobs"]
    assert jobs["validate_cuda"]["needs"] == "plan"
    assert set(jobs["validate_portable"]["needs"]) == {"plan", "build_sdist"}
    assert set(jobs["verify"]["needs"]) == {"plan", *plan["checks"]}


def test_release_requires_all_targets_and_suites(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(REPO_ROOT)
    event = {"name": "push", "ref": "refs/tags/v4.0.0", "repository": REPOSITORY}
    targets = {"portable": {}, "cu126": {}, "cu130": {}}
    plan = select_checks(event, ["doc/intro.md"], targets)
    assert plan["release"] and all(plan["checks"].values())
    artifacts = {name: {} for name in ["sdist", *plan["targets"]]}
    outcomes = dict.fromkeys(["plan", *plan["checks"]], "success")
    with pytest.raises(ValueError, match="one collection per suite"):
        verify_run(plan, artifacts, [], [], outcomes)
    with pytest.raises(ValueError, match="validate_cuda"):
        verify_run(plan, artifacts, [], [], {**outcomes, "validate_cuda": "skipped"})
    del artifacts["cu126"]
    with pytest.raises(ValueError, match="Expected artifacts"):
        verify_run(plan, artifacts, [], [], outcomes)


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
    _check_consumers(plan, artifacts, [producer, installed, client], [])
    for mismatch in (
        {"library": "other"},
        {"sdk": "other"},
        {"build_id": "other"},
        {"program": None},
        {"loaded": {"clients": {"infer_water_c": 1}, "sha256": "cpu"}},
        {"loaded": client["loaded"] | {"sha256": "other"}},
    ):
        with pytest.raises(ValueError):
            _check_consumers(
                plan, artifacts, [producer, installed, client | mismatch], []
            )

    wrong_platform = installed | {
        "runtime": installed["runtime"] | {"machine": "arm64"}
    }
    with pytest.raises(ValueError, match="installed environment"):
        _check_consumers(plan, artifacts, [producer, wrong_platform, client], [])
