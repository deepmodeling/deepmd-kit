# SPDX-License-Identifier: LGPL-3.0-or-later
import logging
from pathlib import (
    Path,
)

import pytest

from deepmd.cli.log_setup import (
    command_logging,
)
from deepmd.files.log_file import (
    log_destinations,
)


@pytest.mark.usefixtures("isolated_logging")
def test_only_global_chief_writes_summaries_and_files(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Both processes lead a node, but only one owns the shared log."""
    log = tmp_path / "train.log"
    logger = logging.getLogger("deepmd.train")
    monkeypatch.setenv("LOCAL_RANK", "0")
    for rank in (0, 2):
        monkeypatch.setenv("RANK", str(rank))
        with command_logging(logging.INFO, log):
            logger.info("Dataset summary")
            logger.debug("Disabled detail")
            logger.info("Compile finished", extra={"rank_scope": "all"})
            logger.error("Device failure", exc_info=RuntimeError("Worker failed"))

    output = capsys.readouterr().err
    assert output.count("Dataset summary") == 1
    assert "[rank=2] Compile finished" in output
    assert "[rank=2] Device failure" in output
    assert output.count("RuntimeError: Worker failed") == 2
    assert "Disabled detail" not in output
    assert list(tmp_path.iterdir()) == [log]
    text = log.read_text()
    assert text.count("Dataset summary") == text.count("Device failure") == 1
    assert "Disabled detail" not in text


@pytest.mark.usefixtures("isolated_logging")
def test_command_owns_only_its_handlers(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    directory = tmp_path / "records"
    (directory / "child").mkdir(parents=True)
    link = tmp_path / "link"
    link.symlink_to(directory / "child", target_is_directory=True)
    log_path = link / ".." / "train.log"
    target = directory / "train.log"
    logger = logging.getLogger("deepmd")
    host = logging.FileHandler(tmp_path / "host.log")
    logger.addHandler(host)
    logger.setLevel(logging.ERROR)
    logger.propagate = True

    with command_logging(logging.INFO, log_path):
        logger.info("Single process")
        assert log_destinations() == [target]
        assert not target.exists()
    with (
        pytest.raises(ValueError, match="conflicts"),
        command_logging(logging.INFO, log_path, target),
    ):
        pytest.fail("The log aliases a protected input.")

    assert logger.handlers == [host]
    assert logger.level == logging.ERROR and logger.propagate
    assert log_destinations() == []
    logger.error("Host message")
    assert "Host message" in (tmp_path / "host.log").read_text()
    assert capsys.readouterr().err.count("DEEPMD INFO    Single process") == 1
    assert "Single process" in target.read_text()
    assert "Host message" not in target.read_text()
    assert not (tmp_path / "train.log").exists()
