# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check CUDA Python timing reports without launching a GPU workflow."""

import json
import os
import shlex
import shutil
import subprocess
import sys
import zipfile
from pathlib import (
    Path,
)

import pytest
import yaml

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    import tomli as tomllib

ROOT = Path(__file__).parents[2]
SHARDS = {
    "pt_expt-model": ["source/tests/pt_expt/model"],
    "pt_expt-other": ["source/tests/pt_expt", "--ignore=source/tests/pt_expt/model"],
    "other": ["source/tests", "--ignore=source/tests/pt_expt"],
}


@pytest.fixture
def python_job():
    config = yaml.safe_load((ROOT / ".github/workflows/test_cuda.yml").read_text())
    return config["jobs"]["test_python"]


def _test_command(job, shard):
    rows = {row["shard"]: row for row in job["strategy"]["matrix"]["include"]}
    assert set(rows) == set(SHARDS)
    steps = [step for step in job["steps"] if "-m pytest " in step.get("run", "")]
    assert len(steps) == 1  # Reporting must not duplicate the test invocation.
    step = steps[0]
    assert not step.get("continue-on-error", False)
    command = step["run"]
    for key, value in rows[shard].items():
        command = command.replace("${{ matrix." + key + " }}", str(value))
    assert "${{" not in command
    return command


@pytest.mark.parametrize("shard", SHARDS)
def test_python_shards_keep_selection_and_report_all_phases(python_job, shard):
    # pytest's total mode includes setup, call, and teardown in each case time.
    assert shlex.split(_test_command(python_job, shard)) == [
        "python",
        "-m",
        "pytest",
        *SHARDS[shard],
        "--ignore=source/tests/pd",
        f"--junitxml=test-reports/python-{shard}.xml",
        "-o",
        "junit_duration_report=total",
    ]


def test_python_report_upload_runs_after_failure_when_reports_exist(python_job):
    uploads = [
        step
        for step in python_job["steps"]
        if step.get("name") == "Upload Python test reports"
    ]
    assert len(uploads) == 1
    upload = uploads[0]
    assert python_job["steps"][-1] == upload
    assert upload["uses"].startswith("actions/upload-artifact@")
    assert upload["if"] == (
        "${{ always() && hashFiles('test-reports/python-*.xml') != '' }}"
    )
    assert upload["with"]["path"] == "test-reports/python-*.xml"
    assert upload["with"]["if-no-files-found"] == "ignore"
    assert upload["with"]["retention-days"] == 14
    # An artifact-service failure is non-blocking, not an actual test failure.
    assert upload["continue-on-error"] is True
    names = {
        upload["with"]["name"].replace("${{ matrix.shard }}", shard) for shard in SHARDS
    }
    assert len(names) == len(SHARDS)
    assert all(name.startswith("python-cuda-") and "${{" not in name for name in names)


@pytest.mark.skipif(sys.platform != "linux", reason="Requires GNU/Linux shell tools")
@pytest.mark.parametrize("shard", SHARDS)
@pytest.mark.parametrize("status", [0, 17])
def test_python_report_command_preserves_exit_status(
    python_job, tmp_path, shard, status
):
    # Execute the actual workflow command with a lightweight pytest stand-in.
    # Both success and failure write one report from exactly one invocation.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    python = bin_dir / "python"
    python.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        "from pathlib import Path\n"
        "assert sys.argv[1:3] == ['-m', 'pytest']\n"
        "with open('calls.txt', 'a') as stream: stream.write('pytest\\n')\n"
        "report = Path(next(a.split('=', 1)[1] for a in sys.argv if a.startswith('--junitxml=')))\n"
        "report.parent.mkdir(parents=True, exist_ok=True)\n"
        "report.write_text('<testsuites/>')\n"
        "sys.exit(int(os.environ['MOCK_STATUS']))\n"
    )
    python.chmod(0o755)
    result = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", _test_command(python_job, shard)],
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": str(bin_dir) + os.pathsep + os.environ["PATH"],
            "MOCK_STATUS": str(status),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == status, result.stderr
    assert (tmp_path / "calls.txt").read_text() == "pytest\n"
    assert {path.name for path in (tmp_path / "test-reports").iterdir()} == {
        f"python-{shard}.xml"
    }


def _run_compile_install_step(
    tmp_path: Path, compute_cap: str
) -> tuple[dict, list[str], str]:
    """Run the test_compile PyTorch install step with mocks and capture args + manifest."""
    config = yaml.safe_load((ROOT / ".github/workflows/test_cuda.yml").read_text())
    compile_steps = config["jobs"]["test_compile"]["steps"]
    install_step = next(
        step
        for step in compile_steps
        if step.get("name") == "Install a PyTorch wheel compatible with the runner GPU"
    )

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    nvidia_smi = bin_dir / "nvidia-smi"
    nvidia_smi.write_text(f"#!/bin/bash\necho {compute_cap}\n")
    nvidia_smi.chmod(0o755)

    install_dir = tmp_path / "source/install"
    install_dir.mkdir(parents=True)
    mock_uv_wrapper = install_dir / "uv_with_retry.sh"
    mock_uv_wrapper.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "Path('args.json').write_text(json.dumps(args))\n"
        "req_idx = args.index('-r') + 1\n"
        "Path('captured_pyproject.toml').write_text(Path(args[req_idx]).read_text())\n"
    )
    mock_uv_wrapper.chmod(0o755)

    result = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", install_step["run"]],
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": str(bin_dir) + os.pathsep + os.environ["PATH"],
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    args = json.loads((tmp_path / "args.json").read_text())
    manifest_text = (tmp_path / "captured_pyproject.toml").read_text()
    return install_step, args, manifest_text


def _write_minimal_wheel(
    dest_dir: Path, name: str, version: str, requires: tuple[str, ...] = ()
) -> Path:
    """Create a minimal valid wheel for offline PEP 503 index resolution tests."""
    norm = name.replace("-", "_")
    wheel_path = dest_dir / f"{norm}-{version}-py3-none-any.whl"
    dist_info = f"{norm}-{version}.dist-info"
    metadata_lines = [
        "Metadata-Version: 2.1",
        f"Name: {name}",
        f"Version: {version}",
        *(f"Requires-Dist: {req}" for req in requires),
    ]
    with zipfile.ZipFile(wheel_path, "w") as archive:
        archive.writestr(f"{dist_info}/METADATA", "\n".join(metadata_lines) + "\n")
        archive.writestr(
            f"{dist_info}/WHEEL",
            "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        )
        archive.writestr(f"{dist_info}/RECORD", "")
    return wheel_path


def _write_simple_index(root: Path, packages: dict[str, list[Path]]) -> str:
    """Create a local PEP 503 simple repository and return its file:// URI."""
    root.mkdir(parents=True, exist_ok=True)
    for package, wheels in packages.items():
        pkg_dir = root / package
        pkg_dir.mkdir(parents=True, exist_ok=True)
        links = "".join(
            f'<a href="{wheel.resolve().as_uri()}">{wheel.name}</a>\n'
            for wheel in wheels
        )
        (pkg_dir / "index.html").write_text(
            f"<!doctype html><html><body>{links}</body></html>\n"
        )
    return root.resolve().as_uri()


def _parse_compiled_origins(stdout: str) -> dict[str, str]:
    """Parse `uv pip compile --emit-index-annotation` output into {spec: index_url}."""
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    origins: dict[str, str] = {}
    i = 0
    while i < len(lines):
        spec = lines[i]
        assert i + 1 < len(lines) and lines[i + 1].startswith("# from "), lines
        origins[spec] = lines[i + 1].removeprefix("# from ")
        i += 2
    return origins


@pytest.mark.skipif(sys.platform != "linux", reason="Requires GNU/Linux shell tools")
@pytest.mark.parametrize(
    ("compute_cap", "expected_wheel"),
    [("7.5", "cu126"), ("8.0", "cu128"), ("9.0", "cu128")],
)
def test_compile_job_pins_torch_to_explicit_pytorch_index(
    tmp_path, compute_cap, expected_wheel
):
    """Ensure test_compile maps only torch to an explicit PyTorch index and cleans up."""
    install_step, args, manifest_text = _run_compile_install_step(tmp_path, compute_cap)
    assert install_step["env"]["UV_CONCURRENT_DOWNLOADS"] == "4"
    assert args[:-1] == [
        "pip",
        "install",
        "--system",
        "--no-config",
        "--default-index",
        "https://pypi.org/simple",
        "-r",
    ]
    manifest_path = Path(args[-1])
    assert manifest_path.name == "pyproject.toml"
    # The EXIT trap must remove the temporary manifest directory after install.
    assert not manifest_path.exists()

    manifest = tomllib.loads(manifest_text)
    assert manifest["project"]["dependencies"] == [f"torch==2.11.0+{expected_wheel}"]
    assert manifest["tool"]["uv"]["index"] == [
        {
            "name": "pytorch",
            "url": f"https://download.pytorch.org/whl/{expected_wheel}",
            "explicit": True,
        }
    ]
    assert manifest["tool"]["uv"]["sources"] == {"torch": {"index": "pytorch"}}


@pytest.mark.skipif(
    sys.platform != "linux" or shutil.which("uv") is None,
    reason="Requires GNU/Linux shell tools and uv",
)
@pytest.mark.parametrize(
    ("compute_cap", "expected_wheel"),
    [("7.5", "cu126"), ("8.0", "cu128")],
)
def test_compile_job_manifest_resolves_only_torch_from_pytorch_index(
    tmp_path, compute_cap, expected_wheel
):
    """Verify real uv resolution enforces PyTorch-only torch and PyPI-only transitive deps."""
    _, _, manifest_text = _run_compile_install_step(tmp_path, compute_cap)

    wheels_dir = tmp_path / "wheels"
    wheels_dir.mkdir()
    pypi_url = _write_simple_index(
        tmp_path / "pypi",
        {
            "torch": [
                _write_minimal_wheel(
                    wheels_dir, "torch", "2.11.0", ("nvidia-cusolver-cu12>=11.7.0",)
                )
            ],
            "nvidia-cusolver-cu12": [
                _write_minimal_wheel(wheels_dir, "nvidia-cusolver-cu12", "11.7.1.2")
            ],
        },
    )
    # Include a higher-version decoy nvidia-cusolver-cu12 wheel on the PyTorch
    # index: unsafe-best-match would select 99.0.0 from pytorch, whereas an
    # explicit index must still resolve 11.7.1.2 strictly from PyPI.
    pytorch_url = _write_simple_index(
        tmp_path / "pytorch",
        {
            "torch": [
                _write_minimal_wheel(
                    wheels_dir,
                    "torch",
                    f"2.11.0+{expected_wheel}",
                    ("nvidia-cusolver-cu12>=11.7.0",),
                )
            ],
            "nvidia-cusolver-cu12": [
                _write_minimal_wheel(wheels_dir, "nvidia-cusolver-cu12", "99.0.0")
            ],
        },
    )

    expected_pytorch_url = f"https://download.pytorch.org/whl/{expected_wheel}"
    assert expected_pytorch_url in manifest_text
    local_manifest = tmp_path / "local_manifest" / "pyproject.toml"
    local_manifest.parent.mkdir()
    local_manifest.write_text(manifest_text.replace(expected_pytorch_url, pytorch_url))

    # Strip ambient uv index overrides and disable cache so resolution depends
    # solely on the generated manifest and the local PEP 503 test indexes.
    uv_env = {
        key: value
        for key, value in os.environ.items()
        if key
        not in {
            "UV_INDEX",
            "UV_DEFAULT_INDEX",
            "UV_INDEX_URL",
            "UV_EXTRA_INDEX_URL",
            "UV_INDEX_STRATEGY",
        }
    }

    res = subprocess.run(
        [
            "uv",
            "pip",
            "compile",
            str(local_manifest),
            "--no-config",
            "--no-cache",
            "--default-index",
            pypi_url,
            "--emit-index-annotation",
            "--no-header",
            "--no-annotate",
        ],
        cwd=tmp_path,
        env=uv_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert _parse_compiled_origins(res.stdout) == {
        f"torch==2.11.0+{expected_wheel}": pytorch_url,
        "nvidia-cusolver-cu12==11.7.1.2": pypi_url,
    }

    # Negative check: a transitive dependency that exists only on the explicit
    # PyTorch index must be rejected rather than silently resolved from it.
    isolated_wheels = tmp_path / "isolated_wheels"
    isolated_wheels.mkdir()
    pytorch_only_url = _write_simple_index(
        tmp_path / "pytorch_only",
        {
            "torch": [
                _write_minimal_wheel(
                    isolated_wheels,
                    "torch",
                    f"2.11.0+{expected_wheel}",
                    ("pytorch-only-dep==1.0.0",),
                )
            ],
            "pytorch-only-dep": [
                _write_minimal_wheel(isolated_wheels, "pytorch-only-dep", "1.0.0")
            ],
        },
    )
    negative_manifest = tmp_path / "negative_manifest" / "pyproject.toml"
    negative_manifest.parent.mkdir()
    negative_manifest.write_text(
        manifest_text.replace(expected_pytorch_url, pytorch_only_url)
    )
    neg_res = subprocess.run(
        [
            "uv",
            "pip",
            "compile",
            str(negative_manifest),
            "--no-config",
            "--no-cache",
            "--default-index",
            pypi_url,
        ],
        cwd=tmp_path,
        env=uv_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert neg_res.returncode != 0
    assert "pytorch-only-dep" in neg_res.stderr
