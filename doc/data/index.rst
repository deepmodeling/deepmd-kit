Prepare training data
=====================

A frame is one atomic configuration. A system groups frames that share
a data layout and boundary conditions. Choose the labels for the quantities
you want to fit, then keep separate systems for training and validation.

Start with :doc:`a VASP calculation <dpdata>` to convert a labeled frame
and verify it. If you already have arrays, check their
:doc:`units, atom order and shapes <system>` and choose a
:doc:`storage format <storage>`. For HDF5 systems or other LMDB schemas,
:doc:`convert the selected data </skills/deepmd-data/references/conversion>` first.
Once the data pass these checks, :doc:`choose a model </model/index>` and
:doc:`train it </train/training>`.

.. toctree::
   :maxdepth: 1

   dpdata
   system
   storage
