# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check i-PI protocol state, initialization framing and failure diagnostics."""

import socket
import struct

import pytest

from tests.integration.ipi.driver_session import (
    driver_session,
    receive,
)


def test_initialization_and_clean_exit() -> None:
    with driver_session() as session:
        connection = session.connection
        connection.sendall(b"STATUS      ")
        assert receive(connection, 12) == b"READY       "
        # Empty, ordinary and multi-chunk payloads must preserve the next header.
        for payload in (b"", b'{"temperature": 300}', b"x" * 4097):
            connection.sendall(
                b"INIT        " + struct.pack("=ii", 0, len(payload)) + payload
            )
            connection.sendall(b"STATUS      ")
            assert receive(connection, 12) == b"READY       "
        connection.sendall(b"EXIT        ")
    assert session.returncode == 0, session.output


@pytest.mark.parametrize("header", ["POSDATA", "INIT"])
def test_pending_forces(header: str) -> None:
    """Reject a second frame or initialization before reading its payload."""
    with driver_session() as session:
        connection = session.connection
        cell = struct.pack("=9d", 20, 0, 0, 0, 20, 0, 0, 0, 20)
        inverse = struct.pack("=9d", 0.05, 0, 0, 0, 0.05, 0, 0, 0, 0.05)
        connection.sendall(
            b"POSDATA     " + cell + inverse + struct.pack("=i6d", 2, 0, 0, 0, 2, 0, 0)
        )
        connection.sendall(b"STATUS      ")
        assert receive(connection, 12) == b"HAVEDATA    "
        connection.sendall(header.ljust(12).encode())
        connection.shutdown(socket.SHUT_WR)
    assert session.returncode == 1, session.output
    assert f"GETFORCE before sending {header}." in session.stderr


def test_disconnected_reader() -> None:
    """A failed STATUS reply reports a write error even with default signals."""
    with driver_session() as session:
        session.connection.shutdown(socket.SHUT_RD)
        session.connection.sendall(b"STATUS      ")
    assert session.returncode == 1, session.output
    assert "dp_ipi: Error writing to socket" in session.stderr


@pytest.mark.parametrize(
    "prefix",
    [
        b"INIT        " + struct.pack("=ii", 0, 64),
        b"POSDATA     " + bytes(144) + struct.pack("=i", 2),
    ],
    ids=["init-payload", "positions"],
)
def test_truncated_payload(prefix: bytes) -> None:
    payload = b"partial-payload"
    with driver_session(verbose=True) as session:
        connection = session.connection
        connection.sendall(b"STATUS      ")
        assert receive(connection, 12) == b"READY       "
        connection.sendall(prefix + payload)
        connection.shutdown(socket.SHUT_WR)
    assert session.returncode == 1, session.output
    assert "dp_ipi: Error reading from socket" in session.stderr
    assert payload.decode() not in session.stdout


@pytest.mark.parametrize(
    ("request_bytes", "error"),
    [
        pytest.param(
            b"INIT        " + struct.pack("=ii", 0, -1),
            "INIT payload length must be nonnegative.",
            id="negative-init-length",
        ),
        pytest.param(
            b"POSDATA     "
            + struct.pack("=9d", 1, 0, 0, 0, 1, 0, 0, 0, 1) * 2
            + struct.pack("=i", 1),
            "POSDATA atom count 1 does not match configured atom count 2.",
            id="atom-count-mismatch",
        ),
        pytest.param(
            b"GETFORCE    ",
            "GETFORCE requires pending POSDATA.",
            id="force-before-positions",
        ),
    ],
)
def test_invalid_request(request_bytes: bytes, error: str) -> None:
    with driver_session() as session:
        connection = session.connection
        connection.sendall(b"STATUS      ")
        assert receive(connection, 12) == b"READY       "
        connection.sendall(request_bytes)
        assert connection.recv(1) == b""
    assert session.returncode == 1, session.output
    assert f"dp_ipi: {error}\n" in session.stderr
