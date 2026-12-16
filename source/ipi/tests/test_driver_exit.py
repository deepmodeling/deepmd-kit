# SPDX-License-Identifier: LGPL-3.0-or-later
import os
import unittest

from driver_session import (
    driver_session,
)


@unittest.skipIf(
    os.environ.get("ENABLE_PYTORCH", "1") != "1",
    reason="Skip test because PyTorch support is not enabled.",
)
class TestDPIPIExit(unittest.TestCase):
    def test_exit_header_stops_driver_cleanly(self) -> None:
        with driver_session() as session:
            session.connection.sendall(b"EXIT        ")
        self.assertEqual(session.returncode, 0, msg=session.output)
