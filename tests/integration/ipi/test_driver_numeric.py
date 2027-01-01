# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exercise the full i-PI wire protocol with two independent replicas."""

import socket
import struct

import numpy as np
from scipy.constants import (
    physical_constants,
)

from tests.integration.ipi.driver_session import (
    driver_session,
    receive,
)

BOHR = physical_constants["Bohr radius"][0] / 1e-10
HARTREE = physical_constants["Hartree energy in eV"][0]


def send_frame(connection: socket.socket, separation: float) -> None:
    # N precedes C. The second lattice vector brings N back to the reference
    # separation along x. Only the cell changes between frames.
    positions = np.array([[6.0, 24.0, 0.0], [0.0, 0.0, 0.0]])
    cell = np.array([[24.0, 0.0, 0.0], [6.0 - separation, 24.0, 0.0], [0.3, 0.7, 23.0]])
    h = cell.T / BOHR
    connection.sendall(b"STATUS      ")
    assert receive(connection, 12) == b"READY       "
    connection.sendall(
        b"POSDATA     "
        + h.tobytes()
        + np.linalg.inv(h).tobytes()
        + struct.pack("=i", len(positions))
        + (positions / BOHR).tobytes()
    )
    connection.sendall(b"STATUS      ")
    assert receive(connection, 12) == b"HAVEDATA    "


def check_reply(
    connection: socket.socket, separation: float, energy: float, nitrogen_force: float
) -> None:
    connection.sendall(b"GETFORCE    ")
    assert receive(connection, 12) == b"FORCEREADY  "
    actual_energy, count = struct.unpack("=di", receive(connection, 12))
    assert count == 2
    actual_force = np.frombuffer(receive(connection, count * 24), dtype="=f8")
    actual_virial = np.frombuffer(receive(connection, 72), dtype="=f8")
    extra_size = struct.unpack("=i", receive(connection, 4))[0]
    assert extra_size >= 0
    receive(connection, extra_size)
    # The dimer has no transverse forces. At fixed fractional coordinates,
    # the xx virial is the separation times the force on N.
    force = np.array([[nitrogen_force, 0, 0], [-nitrogen_force, 0, 0]])
    virial = np.diag([separation * nitrogen_force, 0, 0])
    # Independent CODATA constants include more digits than the driver.
    np.testing.assert_allclose(actual_energy, energy / HARTREE, rtol=2e-7, atol=1e-9)
    np.testing.assert_allclose(
        actual_force.reshape(-1, 3), force * BOHR / HARTREE, rtol=2e-7, atol=1e-9
    )
    np.testing.assert_allclose(
        actual_virial.reshape(3, 3), virial.T / HARTREE, rtol=2e-7, atol=1e-9
    )


def test_interleaved_replicas() -> None:
    # pt_expt at ff78ea256, trained.pt, order N then C in a 24 Å cube.
    # Empty neighbor slots depend on the first atom's type. The C-first
    # reference cannot be reused after simply permuting the forces.
    # Each triple gives the separation in Å, energy in eV and N force in eV/Å.
    near = (1.25, 0.058040315207803284, 0.08765408166214511)
    far = (5.0, -0.7351902708599465, 0.007118605799929633)
    with (
        driver_session(("N", "C")) as local,
        driver_session(("N", "C"), use_unix=False) as remote,
    ):
        # The two pending results differ. Read them in reverse submission order,
        # then exchange the cells without changing either coordinate array.
        for first, second in ((near, far), (far, near)):
            send_frame(local.connection, first[0])
            send_frame(remote.connection, second[0])
            check_reply(remote.connection, *second)
            check_reply(local.connection, *first)
        # EXIT may discard a pending result. A second GETFORCE cannot reuse one.
        send_frame(local.connection, near[0])
        local.connection.sendall(b"EXIT        ")
        remote.connection.sendall(b"GETFORCE    ")
    assert local.returncode == 0, local.output
    assert remote.returncode == 1, remote.output
    assert "GETFORCE requires pending POSDATA." in remote.stderr
