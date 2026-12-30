# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for offline, version-matched workflow discovery."""

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import (
    Path,
)
from unittest.mock import (
    patch,
)

from deepmd.main import (
    parse_args,
)
from deepmd.skills import (
    read_skill,
    run,
    skill_root,
    workflow_help,
)


class TestSkills(unittest.TestCase):
    def test_list_and_read(self) -> None:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            run(parse_args(["skills", "list"]))
        self.assertIn("deepmd-train", output.getvalue().splitlines())
        expected = (skill_root() / "deepmd-train" / "SKILL.md").read_bytes()
        self.assertEqual(read_skill("deepmd-train").encode(), expected)

    def test_missing_guide_has_no_pointer(self) -> None:
        self.assertEqual(workflow_help("not-a-bundled-skill"), "")
        with patch(
            "deepmd.skills.skill_root", side_effect=ValueError("missing resources")
        ):
            self.assertEqual(workflow_help("deepmd-train"), "")

    def test_invalid_paths(self) -> None:
        for name, path in [
            ("../deepmd-train", "SKILL.md"),
            ("missing", "SKILL.md"),
            ("deepmd-train", "../README.md"),
            ("deepmd-train", "/etc/passwd"),
            ("deepmd-train", "..\\README.md"),
            ("deepmd-train", "C:/file"),
            ("deepmd-train", "SKILL.md\0"),
        ]:
            with self.subTest(name=name, path=path), self.assertRaises(ValueError):
                read_skill(name, path)

    def test_symlink_escape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            skill = root / "skills" / "guide"
            skill.mkdir(parents=True)
            (skill / "SKILL.md").write_text("guide", encoding="utf-8")
            outside = root / "private.txt"
            outside.write_text("private", encoding="utf-8")
            (skill / "escape.md").symlink_to(outside)
            with patch("deepmd.skills.skill_root", return_value=root / "skills"):
                with self.assertRaises(ValueError):
                    read_skill("guide", "escape.md")

    def test_cli_leaves_home_untouched(self) -> None:
        with tempfile.TemporaryDirectory() as home:
            result = subprocess.run(
                [sys.executable, "-m", "deepmd", "skills", "list"],
                env={**os.environ, "HOME": home},
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("deepmd-train", result.stdout)
            self.assertEqual(list(Path(home).iterdir()), [])

    def test_no_backend_import(self) -> None:
        code = (
            "import sys; "
            "sys.modules.update({name: None for name in "
            "('tensorflow', 'torch', 'jax', 'paddle')}); "
            "from deepmd.main import main; main(['skills', 'list'])"
        )
        subprocess.run([sys.executable, "-c", code], check=True, capture_output=True)

    def test_missing_resources_are_cli_errors(self) -> None:
        for command in [["skills", "list"], ["skills", "read", "deepmd-train"]]:
            args = parse_args(command)
            for error in [ValueError("missing guides"), OSError("guides inaccessible")]:
                output, errors = io.StringIO(), io.StringIO()
                with (
                    self.subTest(command=command, error=error),
                    patch("deepmd.skills.skill_root", side_effect=error),
                    contextlib.redirect_stdout(output),
                    contextlib.redirect_stderr(errors),
                    self.assertRaises(SystemExit) as raised,
                ):
                    run(args)
                self.assertEqual(raised.exception.code, 2)
                self.assertEqual(output.getvalue(), "")
                self.assertIn(f"dp skills: {error}", errors.getvalue())
                self.assertNotIn("Traceback", errors.getvalue())

    def test_resource_locations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / "deepmd"
            package.mkdir()
            with patch("deepmd.skills.__file__", str(package / "skills.py")):
                with self.assertRaisesRegex(ValueError, "reinstall"):
                    skill_root()
                (root / "pyproject.toml").touch()
                with self.assertRaisesRegex(ValueError, "reinstall"):
                    skill_root()
                (root / "skills").mkdir()
                self.assertEqual(skill_root(), (root / "skills").resolve())
                bundled = package / "_skills"
                bundled.mkdir()
                self.assertEqual(skill_root(), bundled.resolve())

    def test_resource_locations_through_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            actual, alias = root / "actual", root / "alias"
            actual.mkdir()
            try:
                alias.symlink_to(actual, target_is_directory=True)
            except (OSError, NotImplementedError) as exc:
                self.skipTest(f"Directory symlinks are unavailable: {exc}")
            with patch("tempfile.tempdir", str(alias)):
                self.test_resource_locations()
