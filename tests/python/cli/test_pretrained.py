# SPDX-License-Identifier: LGPL-3.0-or-later
"""Local model selection and explicit pretrained weight downloads."""

import hashlib
import http.client
import urllib.request
import urllib.response
from io import (
    BytesIO,
)
from pathlib import (
    Path,
)
from unittest.mock import (
    patch,
)

import pytest

from deepmd.cli.main import (
    main,
    main_parser,
)
from deepmd.files.models import (
    resolve_model_path,
)
from deepmd.pretrained.registry import (
    DEFAULT_CACHE_PATH,
    EMPTY_REGISTRY_MESSAGE,
    MODEL_REGISTRY,
)

pytestmark = pytest.mark.usefixtures("isolated_logging")


def _response(
    payload: bytes, *, redirect: str | None = None
) -> urllib.response.addinfourl:
    headers = {"location": redirect} if redirect else {}
    response = urllib.response.addinfourl(
        BytesIO(payload), headers, "https://example.org", 302 if redirect else 200
    )
    response.msg = "Moved" if redirect else "OK"
    return response


def test_verified_download_and_offline_reuse(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An invalid response leaves the previous file intact and publishes no path."""
    payload = b"weights"
    entry = {
        "filename": "model.pt",
        "sha256": hashlib.sha256(payload).hexdigest(),
        "urls": ["https://a", "https://b", "https://b", "https://c"],
    }
    target = tmp_path / "model.pt"
    target.write_bytes(b"existing")
    args = [
        "pretrained",
        "-v",
        "DEBUG",
        "download",
        "Example",
        "--cache-dir",
        str(tmp_path),
    ]
    with (
        patch.dict(MODEL_REGISTRY, {"Example": entry}, clear=True),
        patch.object(urllib.request.HTTPSHandler, "https_open") as fetch,
        patch.object(urllib.request.HTTPHandler, "http_open") as insecure,
    ):
        options = main_parser().parse_args([*args, "-l", "run.log"])
        assert (options.log_level, options.log_path) == ("DEBUG", "run.log")
        with pytest.raises(SystemExit):
            main_parser().parse_args(["pretrained", "download", "missing"])
        fetch.side_effect = [
            http.client.IncompleteRead(b"truncated"),
            _response(b"", redirect="http://example.org"),
            _response(b"corrupt"),
            _response(b"corrupt"),
            _response(payload),
        ]
        with pytest.raises(RuntimeError, match="all sources"):
            main(args)
        assert capsys.readouterr().out == ""
        assert target.read_bytes() == b"existing"
        assert list(tmp_path.iterdir()) == [target]
        insecure.assert_not_called()

        main(args)
        assert capsys.readouterr().out == f"{target}\n"
        assert target.read_bytes() == payload
        assert [call.args[0].full_url for call in fetch.call_args_list] == [
            "https://a",
            "https://b",
            "https://c",
            "https://a",
            "https://b",
        ]

        fetch.reset_mock()
        main(args)
        assert capsys.readouterr().out == f"{target}\n"
        with pytest.raises(ValueError, match="conflicts"):
            main([*args, "--log-path", str(target)])
        assert target.read_bytes() == payload
        fetch.assert_not_called()


def test_default_cache_dir_follows_home(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Omitting --cache-dir resolves DEFAULT_CACHE_PATH against the active home."""
    payload = b"weights"
    entry = {
        "filename": "model.pt",
        "sha256": hashlib.sha256(payload).hexdigest(),
        "urls": ["https://a"],
    }
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    expected = tmp_path / ".cache" / "deepmd" / "pretrained" / "models" / "model.pt"
    expected.parent.mkdir(parents=True)
    expected.write_bytes(payload)
    with (
        patch.dict(MODEL_REGISTRY, {"Example": entry}, clear=True),
        patch.object(urllib.request.HTTPSHandler, "https_open") as fetch,
    ):
        main(["pretrained", "download", "Example"])
        assert capsys.readouterr().out == f"{expected}\n"
        fetch.assert_not_called()


def test_empty_registry(capsys: pytest.CaptureFixture[str]) -> None:
    with patch.dict(MODEL_REGISTRY, clear=True):
        assert "pretrained" in main_parser().format_help()
        with pytest.raises(SystemExit) as result:
            main(["pretrained", "download", "--help"])
        assert result.value.code == 0
        help_text = capsys.readouterr().out
        assert EMPTY_REGISTRY_MESSAGE in help_text
        assert DEFAULT_CACHE_PATH in help_text
        assert resolve_model_path("local.pt") == "local.pt"
        with pytest.raises(ValueError, match=r"local \.pt file"):
            main(["pretrained", "download", "unknown"])


def test_local_model_prefix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Strings and paths resolve locally, even when a registry key matches."""
    monkeypatch.chdir(tmp_path)
    source = Path("water.pt")
    source.touch()
    for suffix in (".dp", ".pte", ".yaml", ".yml"):
        other = source.with_suffix(suffix)
        other.touch()
        with pytest.raises(ValueError, match="Unsupported model file"):
            resolve_model_path(other)
    entry = {"filename": "other.pt", "sha256": "", "urls": []}
    with patch.dict(MODEL_REGISTRY, {"water": entry, source.name: entry}, clear=True):
        for name in ("water", Path("water"), source.name, source):
            assert resolve_model_path(name) == source.name

    deployed = Path("water.pt2")
    deployed.touch()
    with pytest.raises(ValueError, match=r"Ambiguous.*water.pt.*water.pt2"):
        resolve_model_path("water")
    assert resolve_model_path("water", suffixes=(".pt",)) == source.name
    with pytest.raises(ValueError, match=r"water\.pt2.*Expected \.pt"):
        resolve_model_path(deployed, suffixes=(".pt",))
