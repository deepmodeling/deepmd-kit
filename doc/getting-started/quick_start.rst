.. _water-example:

Train and export a water potential
==================================

Use the two water configurations included with DeePMD-kit to check
training, restart and export on a CPU. You need the
:doc:`Python package <../install/easy-install>` and a C++ compiler for
the export. These two frames are too few to train a potential for
molecular dynamics.

If you already trained the model from the project homepage, stay in
``water/`` and :ref:`resume from step 1 <water-restart>`.

Prepare the water system
------------------------

Start in a writable directory without a ``water/`` subdirectory.
The first command copies the input and data from your installation.
Run all subsequent commands from ``water/`` in the same shell. A copy
of the source tree's ``examples/`` directory has the same relative paths.

.. code-block:: bash

   dp skills example water
   cd water
   export DEVICE=cpu

Each periodic frame in ``datasets/water/tiny/`` contains 64 water molecules.
The integers in ``type.raw`` index the elements in ``type_map.raw`` from zero,
so 0 means oxygen and 1 means hydrogen. The arrays in ``set.000/`` contain
coordinates and cell vectors in Å, total energies in eV and atomic forces
in eV/Å.

Train the potential
-------------------

Train a :doc:`DPA4C <../model/representations/dpa4c>` potential on energies and forces.
The input selects ``dpa4c-nano-v20261111`` with single-precision weights.
Each step uses one frame.

.. code-block:: bash

   dp train quickstart/dpa4c.json

Check that ``lcurve.out`` contains steps 1 and 2. The corresponding
checkpoints are ``model.ckpt-1.pt`` and ``model.ckpt-2.pt``.

.. _water-restart:

Resume from step 1
------------------

Restore the first checkpoint and repeat the last update. This replaces
``model.ckpt-2.pt`` in the example directory.

.. code-block:: bash

   dp train quickstart/dpa4c.json --restart model.ckpt-1.pt
   dp show model.ckpt-2.pt type-map
   dp test -m model.ckpt-2.pt -s datasets/water/tiny -n 1

The step limit in the input is the total for the run. Training stops
again at step 2. Check that the two step-2 rows in ``lcurve.out`` agree,
that the type map is ``['O', 'H']`` and that the test reports one frame.

Compare predictions after export
--------------------------------

Keep the checkpoint for :doc:`further training <../train/index>`.
:doc:`Freeze <../freeze/freeze>` it to a compiled package for the device
on which you will run the simulation.

.. code-block:: bash

   dp freeze -c model.ckpt-2.pt -o model.pt2
   dp test -m model.pt2 -s datasets/water/tiny -n 1

Compare the two test reports. For this frame, a CPU run should give
the following approximate root mean square errors (RMSE).

.. list-table::
   :header-rows: 1

   * - Quantity
     - Expected error
   * - Energy per atom
     - 0.29 eV
   * - Force component
     - 0.89 eV/Å

The dataset has no virial labels. Use the :doc:`Python example
<../inference/python>` to compare total energy, all 576 force components
and all nine virial components directly between the checkpoint and the
export. Agreement checks the export on this frame.

With the DeePMD pair style available, follow the :doc:`LAMMPS guide
<../third-party/lammps-command>` to run ``deployment/lammps/in.lammps``
from ``water/``. This input uses metal units, maps types 1 and 2 to O and H
and evaluates the first frame without moving the atoms. Compare the
potential energy with the Python total energy. Both should be about
−29888.07 eV.

Compare model inputs
--------------------

The example includes two other inputs for the same frames. Use a fresh
copy of the example for each training run.

* ``quickstart/dpa4.5.json`` selects :doc:`DPA4.5 <../model/representations/dpa4>` with
  ``dpa4.5-nano-v20261111``. Compare the training errors in ``dpa4.5.out``.
* ``quickstart/dpa4c_explicit.json`` specifies the DPA4C descriptor and
  energy fitting network directly. Compare its settings with those of
  the preset. This run writes ``dpa4c_explicit.out``.

Use your own structures
-----------------------

:doc:`Convert a labeled trajectory <../data/dpdata>` and reserve independent
structures for :doc:`testing <../test/test>`. Train on configurations that
span the compositions, temperatures and densities of interest. Recheck
the element order, :doc:`interaction cutoff <../model/selection/neighbors>`
and label units before using a different system.
