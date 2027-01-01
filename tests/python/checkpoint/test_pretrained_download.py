# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for pretrained download/resolve helpers."""

from __future__ import (
    annotations,
)

import hashlib
import http.client
import tempfile
import unittest
import urllib.error
from contextlib import (
    chdir,
    redirect_stdout,
)
from io import (
    BytesIO,
    StringIO,
)
from pathlib import (
    Path,
)
from unittest.mock import (
    patch,
)

from deepmd.cli.main import (
    main,
    main_parser,
)
from deepmd.pretrained import download as dl
from deepmd.pretrained import (
    resolve_model_path,
)
from deepmd.pretrained.registry import (
    available_model_names,
)


class TestPretrainedDownload(unittest.TestCase):
    """Test download helper behavior."""

    def test_verified_mirror_replacement(self) -> None:
        """A cache entry changes only after a complete, verified response."""
        payload = b"payload"
        entry = {
            "filename": "model.pt",
            "sha256": hashlib.sha256(payload).hexdigest(),
            "urls": ["https://a", "https://b", "https://b", "https://c"],
        }
        with (
            tempfile.TemporaryDirectory() as td,
            patch.dict(dl.MODEL_REGISTRY, {"Example": entry}, clear=True),
            patch("urllib.request.urlopen") as fetch,
        ):
            target = Path(td) / entry["filename"]
            target.write_bytes(b"existing")
            fetch.side_effect = urllib.error.URLError("timeout")
            with self.assertRaisesRegex(RuntimeError, "all sources"):
                dl.download_model("Example", cache_dir=Path(td))
            self.assertEqual(target.read_bytes(), b"existing")
            self.assertEqual(list(Path(td).iterdir()), [target])

            fetch.reset_mock()
            fetch.side_effect = [
                http.client.IncompleteRead(b"truncated"),
                BytesIO(b"corrupt"),
                BytesIO(payload),
            ]
            path = dl.download_model("Example", cache_dir=Path(td))
            self.assertEqual(
                [call.args[0] for call in fetch.call_args_list],
                ["https://a", "https://b", "https://c"],
            )
            self.assertEqual(path.read_bytes(), payload)

    def test_empty_registry(self) -> None:
        with patch.dict(dl.MODEL_REGISTRY, clear=True):
            self.assertNotIn("pretrained", main_parser().format_help())
            self.assertEqual(resolve_model_path("local.pt"), "local.pt")
            with self.assertRaisesRegex(ValueError, "local model path"):
                dl.download_model("unknown")

    def test_resolve_cached_model(self) -> None:
        payload = b"payload"
        entry = {
            "filename": "model.pt",
            "sha256": hashlib.sha256(payload).hexdigest(),
            "urls": ["https://a"],
        }
        with (
            tempfile.TemporaryDirectory() as td,
            patch.dict(dl.MODEL_REGISTRY, {"Example": entry}, clear=True),
            patch.object(dl, "_download_file") as download,
        ):
            target = Path(td) / entry["filename"]
            target.write_bytes(payload)
            self.assertEqual(available_model_names(), ["Example"])
            command = ["pretrained", "download"]
            options = main_parser().parse_args(
                ["pretrained", "-v", "DEBUG", "download", "Example", "-l", "run.log"]
            )
            self.assertEqual(
                (options.log_level, options.log_path), ("DEBUG", "run.log")
            )
            with (
                patch("deepmd.loggers.set_log_handles"),
                patch.object(dl, "DEFAULT_CACHE_DIR", Path(td) / "unused"),
                redirect_stdout(StringIO()) as output,
            ):
                main([*command, "Example", "--cache-dir", td])
            self.assertEqual(output.getvalue().strip(), str(target))
            with self.assertRaises(SystemExit):
                main_parser().parse_args([*command, "unknown"])

            with patch.object(dl, "DEFAULT_CACHE_DIR", Path(td)):
                for alias in ("Example", "example"):
                    self.assertEqual(resolve_model_path(alias), str(target))
                self.assertEqual(resolve_model_path("Example.pt"), "Example.pt")
                for path in ("Example.pretrained", "models/Example"):
                    with self.assertRaises(FileNotFoundError):
                        resolve_model_path(path)
            download.assert_not_called()

    def test_local_selection_survives_a_registered_filename(self) -> None:
        """A resolved prefix remains local even if its filename is a model name."""
        with tempfile.TemporaryDirectory() as td, chdir(td):
            Path("water.pt").touch()
            cached = Path("cache") / "source.pt"
            entry = {"filename": cached.name, "sha256": "", "urls": []}
            with (
                patch.dict(dl.MODEL_REGISTRY, {"water.pt": entry}, clear=True),
                patch.object(dl, "download_model", return_value=cached) as download,
            ):
                for prefix in ("water", "./water"):
                    selected = Path(resolve_model_path(prefix))
                    self.assertEqual(resolve_model_path(selected), "water.pt")
                download.assert_not_called()
                self.assertEqual(resolve_model_path("water.pt"), str(cached))
                download.assert_called_once_with("water.pt")

    def test_local_model_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "model.pt"
            target.touch()
            prefix = str(target.with_suffix(""))
            self.assertEqual(resolve_model_path(prefix), str(target))
            target.with_suffix(".pt2").touch()
            with self.assertRaisesRegex(ValueError, "Ambiguous model prefix"):
                resolve_model_path(prefix)
            self.assertEqual(resolve_model_path(prefix, suffixes=(".pt",)), str(target))
