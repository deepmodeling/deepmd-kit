Adapt a DPA model
=================

Use DPA-ADAPT to predict a property from a trained descriptor. Start with
a small regression problem, then decide whether to train a neural head or
update the descriptor itself. The QM9 example in ``examples/training/adaptation/``
provides a training recipe and labeled molecules for an offline run
from the source checkout. For the installed water example, run
``dp skills read deepmd-properties references/dpa-adapt.md``.

.. toctree::
   :maxdepth: 2

   overview
   input_formats
   cli
