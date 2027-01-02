Simulate and label structures
=============================

Start with a single configuration. Check the cell, element order, energy,
all force components and the virial or stress against a
:doc:`Python prediction </skills/deepmd-predict/references/model-artifacts>` before moving the atoms.
The :doc:`water quick start <../examples/quickstart/README>` provides a
DPA4C Nano potential and a periodic cell. Check the device, neighbor
layout and outputs each host needs before selecting a deployment program.
The two training steps serve only to test the workflow.

See :doc:`dpdata </skills/deepmd-simulation/references/dpdata>` and
:doc:`NVALCHEMI </skills/deepmd-simulation/references/nvalchemi>` for other clients.

.. toctree::
   :maxdepth: 1

   lammps-command
   ase
   ipi
   ../development/external-clients
