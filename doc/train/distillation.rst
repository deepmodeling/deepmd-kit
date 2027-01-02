Distill a potential from model predictions
==========================================

In distillation, a teacher potential predicts labels for a set of
structures. A student potential learns to reproduce those predictions.
The student can use a different descriptor and a smaller network.
Use :doc:`fine-tuning <../train/finetuning>` if you want to initialize
the model with the teacher's weights instead.

Prepare a teacher
-----------------

Use a fresh copy of the :doc:`water example </examples/quickstart/README>` with
:doc:`dpdata </skills/deepmd-simulation/references/dpdata>` installed. Train a :doc:`DPA4.5
<../model/representations/dpa4>` teacher for two steps and check that its type map is
``['O', 'H']``.

.. code-block:: bash

   dp skills example water &&
   cd water &&
   export DEVICE=cpu &&
   dp train quickstart/dpa4.5.json &&
   dp show model.ckpt-2.pt type-map

This short run checks the procedure. For a scientific calculation,
use a validated teacher that covers the structures of interest.

Generate labels
---------------

Run this code once from ``water/``. It copies the DPA4C training input
to ``student/quickstart/`` and writes the teacher's predictions to
``student/datasets/water/tiny/``.

.. code-block:: python

   from pathlib import Path
   from shutil import copyfile

   import dpdata

   frames = dpdata.System("datasets/water/tiny", fmt="deepmd/npy")
   labels = frames.predict("model.ckpt-2.pt", driver="dp")
   print(labels["energies"].shape, labels["forces"].shape, labels["virials"].shape)
   Path("student/quickstart").mkdir(parents=True)
   labels.to("deepmd/npy", "student/datasets/water/tiny")
   copyfile("quickstart/dpa4c.json", "student/quickstart/dpa4c.json")

The teacher supplies energies ``(2,)``, forces ``(2, 192, 3)`` and virials
``(2, 3, 3)``. The student fits energies and forces. The test also reports
virial and stress errors.

Train and assess the student
----------------------------

.. code-block:: bash

   cd student &&
   dp train quickstart/dpa4c.json &&
   dp test -m model.ckpt-2.pt -s datasets/water/tiny

The errors measure agreement with the teacher on the two training frames.
For a production dataset, collect representative structures from several
trajectories, for example with :doc:`ASE <../third-party/ase>`.
A short trajectory confined to one conformation cannot establish accuracy
for transitions to other conformations.

Keep separate trajectories for validation. Compare the student with
the teacher on those trajectories and with independent reference
calculations to detect errors shared by both models. Check the exported
student on the same structures before using it in a simulation.

This exercise draws on the cyclohexane distillation tutorial from the
*Artificial Intelligence and Molecular Science* course at the University
of Science and Technology of China.
