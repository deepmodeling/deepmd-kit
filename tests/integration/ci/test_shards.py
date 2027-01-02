# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exercise selection, execution and verification through pytest's public hooks."""

import json
from pathlib import (
    Path,
)

import pytest

from tools.ci.results.receipts import (
    _verify_mpi,
)
from tools.ci.testing.shards import (
    run_suite,
)
from tools.ci.testing.verify_suite import (
    verify_suite,
)

pytest_plugins = ("pytester",)


@pytest.fixture
def suite(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, dict, dict]:
    monkeypatch.setenv("DEVICE", "cpu")
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    for name in ("GITHUB_OUTPUT", "PYTEST_ADDOPTS", "PYTEST_PLUGINS"):
        monkeypatch.delenv(name, raising=False)
    pytester.makeini("[pytest]\nmarkers =\n    cpu_ci\n    cuda_ci\n    shard_group\n")
    tests = pytester.path / "checks"
    tests.mkdir()
    (tests / "test_force.py").write_text(
        "import pytest\n"
        "@pytest.mark.parametrize('width', [8, 64], ids=['8', 'wide::64'])\n"
        "def test_force(width: int) -> None: assert width > 0\n"
    )
    (pytester.path / "test_virial.py").write_text(
        "import pytest\n"
        "def test_virial() -> None: pass\n"
        "@pytest.mark.cuda_ci\n"
        "def test_device() -> None: pytest.fail('excluded')\n"
    )
    spec = {
        "paths": ["checks/test_force.py", "test_virial.py"],
        "exclude_markers": ["cuda_ci"],
        "resource": "cpu",
        "required": ["checks/test_force.py::test_force[wide::64]"],
    }
    plan = {
        "revision": "abc",
        "tree": "123",
        "run_id": "45",
        "attempt": "1",
        "targets": {"portable": {"suites": {"science": spec}}},
    }
    artifact = {
        "target": "portable",
        "revision": plan["revision"],
        "filename": "portable.whl",
        "sha256": "1" * 64,
    }
    return pytester.path, plan, artifact


def test_dependency_search_order(
    tmp_path: Path, suite: tuple[Path, dict, dict], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The report identifies the active installation when a package is shadowed."""
    for version in ("2.0", "1.0"):
        prefix = tmp_path / version
        info = prefix / f"ci_probe-{version}.dist-info"
        info.mkdir(parents=True)
        (info / "METADATA").write_text(f"Name: ci-probe\nVersion: {version}\n")
        monkeypatch.syspath_prepend(prefix)

    output = tmp_path / "evidence"
    assert run_suite(*suite, "science", output) == 0
    report = json.loads((output / "report-1.json").read_bytes())
    assert report["environment"]["dependencies"]["ci-probe"] == "1.0"


def test_shard_evidence(tmp_path: Path, suite: tuple[Path, dict, dict]) -> None:
    """Verify both independent selections and all successful phase reports."""
    root, plan, artifact = suite
    job = (root, plan, artifact, "science")
    (root / "checks/conftest.py").write_text(
        "def pytest_collection_modifyitems(items: list) -> None: items.reverse()\n"
    )
    initial = tmp_path / "initial"
    assert run_suite(*job, initial) == 0
    collection = json.loads((initial / "assignment.json").read_bytes())
    single = json.loads((initial / "report-1.json").read_bytes())
    history = verify_suite(plan, artifact, collection, [single])["history"]
    history["timings"]["seconds"] = dict.fromkeys(single["selected"], 30)
    cache = tmp_path / "history.json"
    cache.write_text(json.dumps(history))

    # A history with two workers can shrink to one file before collection.
    # In that case the first job owns the tests and needs no second worker.
    single_file = tmp_path / "single-file"
    spec = plan["targets"]["portable"]["suites"]["science"]
    paths = spec["paths"]
    spec["paths"] = paths[:1]
    assert run_suite(*job, single_file, history=cache, slots=2) == 0
    inline = json.loads((single_file / "assignment.json").read_bytes())
    assert inline["independent_seconds"] == 0
    assert (single_file / "report-1.json").exists()
    spec["paths"] = paths

    split = tmp_path / "split"
    assert run_suite(*job, split, history=cache, slots=2) == 0
    assignment = json.loads((split / "assignment.json").read_bytes())
    assert assignment["collected"] == collection["collected"]
    assert not list(split.glob("report-*"))
    reports = []
    for shard in (1, 2):
        output = split / str(shard)
        assert run_suite(*job, output, assignment=assignment, shard=shard) == 0
        reports.append(json.loads((output / f"report-{shard}.json").read_bytes()))
    assert verify_suite(plan, artifact, assignment, reports)["passed"] == 3
    first, second = reports
    narrow, wide = sorted(first["selected"])
    assert wide.endswith("[wide::64]")
    phases = first["phases"]
    swapped = [p | {"nodeid": narrow} if p["nodeid"] == wide else p for p in phases]
    for invalid in (
        [first],
        [first, first],
        [first | {"selected": [narrow, narrow]}, second],
        [first | {"phases": swapped}, second],
        [first | {"phases": phases[:-1]}, second],
        [first | {"phases": [*phases, phases[0]]}, second],
        [first | {"attempt": "2"}, second],
        [first | {"elapsed": -1}, second],
        [first | {"sha256": "2" * 64}, second],
        [single, second],
    ):
        with pytest.raises(ValueError):
            verify_suite(plan, artifact, assignment, invalid)

    # A matching total cannot repair a corrupt assignment or reference list.
    missing = {"checks/test_force.py": assignment["discovered"]["checks/test_force.py"]}
    with pytest.raises(ValueError, match="files differ"):
        verify_suite(plan, artifact, assignment | {"discovered": missing}, reports)
    changed = assignment | {"shards": [[narrow, narrow], second["selected"]]}
    with pytest.raises(ValueError, match="partition"):
        verify_suite(plan, artifact, changed, reports)
    with pytest.raises(ValueError, match="different plan"):
        verify_suite(plan | {"attempt": "2"}, artifact, assignment, reports)


def test_missing_required_execution(
    tmp_path: Path, suite: tuple[Path, dict, dict]
) -> None:
    """An ordinary pass cannot compensate for a skipped required test or module."""
    root, plan, artifact = suite
    job = (root, plan, artifact, "science")
    tests = root / "checks"
    (tests / "conftest.py").write_text(
        "import pytest\n"
        "def pytest_runtest_setup(item: pytest.Item) -> None:\n"
        "    if item.nodeid.endswith('[wide::64]'):\n"
        "        pytest.skip('missing device')\n"
    )
    with pytest.raises(ValueError, match="setup skipped"):
        run_suite(*job, tmp_path / "skipped")
    (tests / "test_unavailable.py").write_text(
        "import pytest\npytest.skip('missing dependency', allow_module_level=True)\n"
    )
    plan["targets"]["portable"]["suites"]["science"]["paths"].append(
        "checks/test_unavailable.py"
    )
    output = tmp_path / "incomplete"
    assert run_suite(*job, output) == pytest.ExitCode.USAGE_ERROR
    assert not (output / "assignment.json").exists()


@pytest.mark.parametrize(
    "source",
    [
        "import pytest\n@pytest.mark.cuda_ci\n@pytest.mark.cpu_ci\ndef test_both() -> None: pass\n",
        "def helper() -> None: pass\n",
    ],
    ids=["conflicting-markers", "empty-file"],
)
def test_unassigned_cases(
    tmp_path: Path, suite: tuple[Path, dict, dict], source: str
) -> None:
    root, plan, artifact = suite
    (root / "test_virial.py").write_text(source)
    status = run_suite(root, plan, artifact, "science", tmp_path)
    assert status == pytest.ExitCode.USAGE_ERROR
    assert not (tmp_path / "assignment.json").exists()


def test_collective_reports(tmp_path: Path, suite: tuple[Path, dict, dict]) -> None:
    """Equal node counts cannot compensate for a missing rank."""
    root, plan, artifact = suite
    suites = plan["targets"]["portable"]["suites"]
    suites["mpi"] = suites.pop("science")
    ranks = [tmp_path, *(tmp_path / f"rank-{i}" for i in range(1, 4))]
    for directory in ranks:
        assert run_suite(root, plan, artifact, "mpi", directory) == 0
    _verify_mpi(plan, artifact, tmp_path)
    for name in ("assignment.json", "report-1.json"):
        (ranks[3] / name).write_bytes((ranks[1] / name).read_bytes())
    with pytest.raises(ValueError, match="duplicate reports"):
        _verify_mpi(plan, artifact, tmp_path)


def test_exact_suite(tmp_path: Path, suite: tuple[Path, dict, dict]) -> None:
    root, plan, artifact = suite
    spec = plan["targets"]["portable"]["suites"]["science"]
    spec["exact"] = True
    output = tmp_path / "exact"
    assert run_suite(root, plan, artifact, "science", output) == 0
    report = json.loads((output / "report-1.json").read_bytes())
    assert report["selected"] == spec["required"]
    assignment = json.loads((output / "assignment.json").read_bytes())
    other = ["checks/test_force.py::test_force[8]"]
    assignment["collected"]["checks/test_force.py"] = other
    assignment["shards"] = [other]
    with pytest.raises(ValueError, match="selection"):
        verify_suite(plan, artifact, assignment, [report])


def test_fixture_groups(tmp_path: Path, suite: tuple[Path, dict, dict]) -> None:
    """Share each parameter's setup and reject changes outside a worker's subset."""
    root, plan, artifact = suite
    job = (root, plan, artifact, "science")
    source = root / "checks/test_force.py"
    source.write_text(
        "import pytest\n"
        "@pytest.fixture(scope='module', params=[\n"
        "    pytest.param(8, marks=pytest.mark.shard_group('small')),\n"
        "    pytest.param(64, marks=pytest.mark.shard_group('large'))],\n"
        "    ids=['8', 'wide::64'])\n"
        "def width(request: pytest.FixtureRequest) -> int: return request.param\n"
        "def test_force(width: int) -> None: assert width > 0\n"
        "def test_energy(width: int) -> None: assert width > 0\n"
        "@pytest.mark.shard_group\n"
        "def test_independent() -> None: pass\n"
    )
    plan["targets"]["portable"]["suites"]["science"]["paths"] = ["checks/test_force.py"]
    initial = tmp_path / "initial"
    assert run_suite(*job, initial) == 0
    collection = json.loads((initial / "assignment.json").read_bytes())
    single = json.loads((initial / "report-1.json").read_bytes())
    history = verify_suite(plan, artifact, collection, [single])["history"]
    history["timings"]["seconds"] = dict.fromkeys(single["selected"], 30)
    cache = tmp_path / "history.json"
    cache.write_text(json.dumps(history))
    split = tmp_path / "split"
    assert run_suite(*job, split, history=cache, slots=4) == 0
    assignment = json.loads((split / "assignment.json").read_bytes())
    assert sorted(map(len, assignment["shards"])) == [1, 2, 2]
    reports = []
    for shard, nodes in enumerate(assignment["shards"], 1):
        if len(nodes) == 2:
            assert len({node.partition("[")[2] for node in nodes}) == 1
        output = split / str(shard)
        assert run_suite(*job, output, assignment=assignment, shard=shard) == 0
        reports.append(json.loads((output / f"report-{shard}.json").read_bytes()))
    assert verify_suite(plan, artifact, assignment, reports)["passed"] == 5

    swapped = [nodes.copy() for nodes in assignment["shards"]]
    swapped[0][0], swapped[1][0] = swapped[1][0], swapped[0][0]
    with pytest.raises(ValueError, match="split group"):
        verify_suite(plan, artifact, assignment | {"shards": swapped}, reports)

    # A collection missing a sibling case still describes a complete partition
    # of its own IDs. Each worker must compare it with the file it discovers.
    path = "checks/test_force.py"
    extra = f"{path}::test_independent"
    assignment["discovered"][path] = [
        entry for entry in assignment["discovered"][path] if entry[0] != extra
    ]
    assignment["collected"][path].remove(extra)
    del assignment["groups"][extra]
    assignment["shards"].remove([extra])
    status = run_suite(*job, tmp_path / "changed", assignment=assignment, shard=1)
    assert status == pytest.ExitCode.USAGE_ERROR
