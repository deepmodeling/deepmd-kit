Prepare a model for deployment
==============================

Freeze one task for the intended device and application. Keep the training
checkpoint for future exports. If the descriptor supports tabulation, check
the compressed model against the same structures before deploying it.

Follow the :doc:`compression guide </skills/deepmd-freeze/references/compression>`
and :doc:`verify the tabulated embeddings <../development/execution>`.

.. toctree::
   :maxdepth: 1

   freeze
