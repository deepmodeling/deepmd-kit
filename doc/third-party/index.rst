Simulate and label structures
=============================

Start with a single configuration. Check the cell, element order, energy,
all force components and the virial or stress against a
:doc:`Python prediction <../inference/python>` before moving the atoms. The :doc:`water quick start <../getting-started/quick_start>`
provides a DPA4C Nano potential and a periodic cell. Use the same frozen
``model.pt2`` with LAMMPS, ASE, dpdata, i-PI and nvalchemi. Its two training
steps serve only to test the workflow.

.. toctree::
   :maxdepth: 1

   lammps-command
   ase
   dpdata
   ipi
   nvalchemi
   out-of-deepmd-kit
