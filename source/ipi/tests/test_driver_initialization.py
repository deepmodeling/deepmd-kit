# SPDX-License-Identifier: LGPL-3.0-or-later
"""Validate framing of the standard i-PI initialization message."""

import os
import socket
import struct
import unittest

from driver_session import (
    driver_session,
)


@unittest.skipIf(
    os.environ.get("ENABLE_PYTORCH", "1") != "1",
    reason="Skip test because PyTorch support is not enabled.",
)
class TestDPIPIInitialization(unittest.TestCase):
    def assert_ready(self, connection: socket.socket) -> None:
        connection.sendall(b"STATUS      ")
        response = b""
        while len(response) < 12:
            part = connection.recv(12 - len(response))
            self.assertTrue(part, "driver closed before STATUS reply")
            response += part
        self.assertEqual(response, b"READY       ")

    def exchange(
        self, payload: bytes, length: int | None = None, *, verbose: bool = False
    ) -> None:
        """Check INIT framing, optionally advertising an invalid payload length.

        A complete payload must preserve the following STATUS header. A short
        payload is followed by EOF and must fail before its bytes are logged.
        """
        with driver_session(verbose=verbose) as session:
            connection = session.connection
            self.assert_ready(connection)
            size = len(payload) if length is None else length
            connection.sendall(b"INIT        " + struct.pack("=ii", 0, size))
            connection.sendall(payload)
            if size == len(payload):
                self.assert_ready(connection)
                connection.sendall(b"EXIT        ")
            elif size > len(payload):
                connection.shutdown(socket.SHUT_WR)
        self.assertEqual(
            session.returncode,
            0 if size == len(payload) else (1 if size < 0 else 255),
            msg=session.output,
        )
        if size > len(payload):
            self.assertIn("Error reading from socket", session.stderr)
            self.assertNotIn(payload.decode(), session.stdout)
        if size < 0:
            self.assertIn(
                "dp_ipi: INIT payload length must be nonnegative.", session.stderr
            )

    def test_empty_initialization_preserves_next_header(self) -> None:
        self.exchange(b"")

    def test_initialization_consumes_replica_id_and_payload(self) -> None:
        self.exchange(b'{"temperature": 300}')

    def test_initialization_accepts_payload_larger_than_read_buffer(self) -> None:
        self.exchange(b"x" * 4097)

    def test_negative_initialization_length_is_rejected(self) -> None:
        self.exchange(b"", length=-1)

    def test_truncated_verbose_initialization_is_rejected(self) -> None:
        self.exchange(b"partial-init-marker", length=64, verbose=True)
