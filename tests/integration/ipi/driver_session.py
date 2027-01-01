# SPDX-License-Identifier: LGPL-3.0-or-later
"""Run one dp_ipi process per socket test."""

import json
import socket
import subprocess
import sys
import tempfile
from collections.abc import (
    Iterator,
    Sequence,
)
from contextlib import (
    ExitStack,
    contextmanager,
)
from dataclasses import (
    dataclass,
)
from pathlib import (
    Path,
)

from tests.cases.data.paths import (
    REFERENCE,
)
from tests.support.deployment.artifacts.paths import (
    model_dir,
)

REFERENCE_FRAMES = REFERENCE / "pt_expt" / "trained.npz"


def trained_model() -> Path:
    """Use the trained C-N model shared with the SDK clients."""
    model = model_dir() / "trained.pt2"
    if not model.is_file():
        raise FileNotFoundError(f"Freeze the periodic C-N reference model to {model}")
    return model


def receive(connection: socket.socket, size: int) -> bytes:
    """Read exactly one protocol field, including fragmented socket replies."""
    data = bytearray()
    while len(data) < size:
        part = connection.recv(size - len(data))
        if not part:
            raise EOFError(f"Driver disconnected after {len(data)} of {size} bytes")
        data.extend(part)
    return bytes(data)


@dataclass
class DriverSession:
    """Use the connection inside the context and check the result after exit."""

    connection: socket.socket
    returncode: int | None = None
    stdout: str = ""
    stderr: str = ""

    @property
    def output(self) -> str:
        return f"stdout:\n{self.stdout}\nstderr:\n{self.stderr}"


@contextmanager
def driver_session(
    names: Sequence[str] = ("C", "N"), *, use_unix: bool = True, verbose: bool = False
) -> Iterator[DriverSession]:
    """Close the connection after the test's last message, including deliberate EOF."""
    with ExitStack() as stack:
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        coordinate = root / "coord.xyz"
        coordinate.write_text(
            f"{len(names)}\ndp_ipi socket test\n"
            + "".join(f"{name} 0 0 0\n" for name in names)
        )
        server = stack.enter_context(
            socket.socket(socket.AF_UNIX if use_unix else socket.AF_INET)
        )
        settings = {
            "use_unix": use_unix,
            "graph_file": str(trained_model()),
            "coord_file": str(coordinate),
            "atom_type": {"C": 0, "N": 1},
        }
        if verbose:
            settings["verbose"] = True
        if use_unix:
            settings["host"] = f"dpipi_{root.name}"
            address = Path("/tmp") / f"ipi_{settings['host']}"
            server.bind(str(address))
            stack.callback(address.unlink, missing_ok=True)
        else:
            server.bind(("127.0.0.1", 0))
            settings["host"], settings["port"] = server.getsockname()
        server.listen(1)
        server.settimeout(30)
        config = root / "config.json"
        config.write_text(json.dumps(settings))
        # Keep streams separate for INIT diagnostics without filling a pipe.
        stdout, stderr = root / "stdout", root / "stderr"
        process = subprocess.Popen(
            ["dp_ipi", str(config)],
            stdout=stack.enter_context(stdout.open("w")),
            stderr=stack.enter_context(stderr.open("w")),
        )
        try:
            connection, _ = server.accept()
            with connection:
                connection.settimeout(30)
                session = DriverSession(connection)
                yield session
            session.returncode = process.wait(timeout=60)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            out, err = stdout.read_text(), stderr.read_text()
            if (exc := sys.exception()) is not None:
                exc.add_note(
                    f"dp_ipi exited with {process.returncode}\nstdout:\n{out}\nstderr:\n{err}"
                )
        session.stdout, session.stderr = out, err
