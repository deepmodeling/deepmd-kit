.. _water-example:

Train and export a water potential
==================================

Use the two water configurations included with DeePMD-kit to check
training, restart and export on a CPU. You need the
:doc:`Python package <../install/easy-install>` and a C++ compiler for
the export. For compiler errors, see :doc:`installation troubleshooting
<../troubleshooting/installation>`. These two frames are too few to
train a potential for molecular dynamics.

If you already trained the model from the project homepage, stay in
``water/`` and :ref:`check the first frame <water-rmse>`. To repeat the
second update, :ref:`resume from step 1 <water-restart>` first.

Prepare the water system
------------------------

Start in a writable directory without a ``water/`` subdirectory.
The first command copies the input and data from your installation.
Run all subsequent commands from ``water/`` in the same shell. A copy
of the source tree's ``examples/`` directory has the same relative paths.

.. include:: ../../examples/quickstart/README.md
   :parser: myst
   :start-after: <!-- water-get -->
   :end-before: <!-- /water-get -->

Train the potential
-------------------

Train a :doc:`DPA4C <../model/representations/dpa4c>` model on energies and forces.

.. include:: ../../examples/quickstart/README.md
   :parser: myst
   :start-after: ## Train the potential
   :end-before: ## Resume from step 1

.. _water-restart:

Resume from step 1
------------------

.. include:: ../../examples/quickstart/README.md
   :parser: myst
   :start-after: ## Resume from step 1
   :end-before: ## Check the checkpoint

.. _water-rmse:

Check the first frame against the labels
----------------------------------------

.. include:: ../../examples/quickstart/README.md
   :parser: myst
   :start-after: ## Check the checkpoint
   :end-before: ## Predict one frame in Python

Predict one frame in Python
---------------------------

.. include:: ../../examples/quickstart/README.md
   :parser: myst
   :start-after: ## Predict one frame in Python
   :end-before: ## Export and check the first frame

.. _water-export:

Compare predictions after export
--------------------------------

Keep the checkpoint for :doc:`further training <../train/index>`.
:doc:`Freeze <../freeze/freeze>` it for the device on which you will
run the simulation.

.. include:: ../../examples/quickstart/README.md
   :parser: myst
   :start-after: <!-- water-freeze -->
   :end-before: <!-- /water-freeze -->

Check the errors against the :ref:`same table <water-rmse>`. The dataset
has no virial labels. In the same Python session as above, compare total
energy, all 576 force components and all nine virial components between
``model.pt2`` and ``model.ckpt-2.pt`` (see also :doc:`Python inference
<../inference/python>`).

.. include:: ../../examples/quickstart/README.md
   :parser: myst
   :start-after: <!-- water-check -->
   :end-before: <!-- /water-check -->

With the DeePMD pair style available, follow the :doc:`LAMMPS guide
<../third-party/lammps-command>` to run ``deployment/lammps/in.lammps``
from ``water/`` with ``-var tag cpu -log cpu.log``. This input uses metal
units, maps types 1 and 2 to O and H and evaluates the first frame at
zero velocity. Use the packaged ``check_water.py`` script shown there to
verify the cell, atom order, potential energy, all 576 force components
and the six global pressure-derived virial components against
``DeepPot("model.pt2")``.

.. _water-inputs:

Compare model inputs
--------------------

.. include:: ../../examples/quickstart/README.md
   :parser: myst
   :start-after: ## Compare model inputs

Use your own structures
-----------------------

:doc:`Convert a labeled trajectory <../data/dpdata>` and reserve independent
structures for :doc:`testing <../test/test>`. Train on configurations that
span the compositions, temperatures and densities of interest. Recheck
the element order, :doc:`interaction cutoff <../model/selection/neighbors>`
and label units before using a different system.
