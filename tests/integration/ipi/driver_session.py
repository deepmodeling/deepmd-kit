# SPDX-License-Identifier: LGPL-3.0-or-later
"""Run one dp_ipi process per socket test."""

import json
import os
import signal
import socket
import subprocess
import tempfile
from collections.abc import (
    Iterator,
    Sequence,
)
from contextlib import (
    ExitStack,
    contextmanager,
    suppress,
)
from dataclasses import (
    dataclass,
)
from pathlib import (
    Path,
)

from ...cases.paths import (
    model_dir,
)


def water_model() -> Path:
    """Use the same generated water model as the native API tests."""
    model = model_dir() / "deeppot_sea.pt2"
    if not model.is_file():
        raise FileNotFoundError(f"Build deepmd_test_model_sea to generate {model}")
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
    names: Sequence[str] = ("O",), *, use_unix: bool = True, verbose: bool = False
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
        if use_unix:
            host = f"dpipi_{root.name}"
            address = Path("/tmp") / f"ipi_{host}"
            server.bind(str(address))
            stack.callback(address.unlink, missing_ok=True)
            port = 0
        else:
            server.bind(("127.0.0.1", 0))
            host, port = server.getsockname()
        server.listen(1)
        server.settimeout(30)
        config = root / "config.json"
        config.write_text(
            json.dumps(
                {
                    "verbose": verbose,
                    "use_unix": use_unix,
                    "port": port,
                    "host": host,
                    "graph_file": str(water_model()),
                    "coord_file": str(coordinate),
                    "atom_type": {"O": 0, "H": 1} if "H" in names else {"O": 0},
                }
            )
        )
        # Keep streams separate for INIT diagnostics without filling a pipe.
        stdout, stderr = root / "stdout", root / "stderr"
        process = subprocess.Popen(
            ["dp_ipi", str(config)],
            start_new_session=True,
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
        except (TimeoutError, subprocess.TimeoutExpired) as exc:
            raise AssertionError(
                f"dp_ipi timed out: {exc}\nstdout:\n{stdout.read_text()}\nstderr:\n{stderr.read_text()}"
            ) from exc
        finally:
            if process.poll() is None:
                # The Python entry point can spawn a separate native driver.
                if os.name == "posix":
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
                process.wait()
        session.stdout = stdout.read_text()
        session.stderr = stderr.read_text()
