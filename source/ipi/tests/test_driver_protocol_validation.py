# SPDX-License-Identifier: LGPL-3.0-or-later
import os
import struct
import unittest

from driver_session import (
    driver_session,
)


@unittest.skipIf(
    os.environ.get("ENABLE_PYTORCH", "1") != "1",
    reason="Skip test because PyTorch support is not enabled.",
)
class TestDPIPIProtocolValidation(unittest.TestCase):
    def test_posdata_atom_count_must_match_configuration(self) -> None:
        with driver_session() as session:
            connection = session.connection
            identity = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
            connection.sendall(b"POSDATA     ")
            connection.sendall(struct.pack("=9d", *identity))
            connection.sendall(struct.pack("=9d", *identity))
            connection.sendall(struct.pack("=i", 2))
        self.assertEqual(session.returncode, 1, msg=session.output)
        self.assertIn(
            "dp_ipi: POSDATA atom count 2 does not match configured atom count 1.\n",
            session.stderr,
        )
