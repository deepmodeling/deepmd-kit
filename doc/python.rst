Python API
==========

Start with the :doc:`water prediction example </skills/deepmd-predict/references/model-artifacts>`.
Read the selected task, element order and available result names from
the session. Use the same units, conditions and atom order for a
checkpoint and a deployment program.

Predictions and features
------------------------

.. autofunction:: deepmd.infer.open_session

.. autoclass:: deepmd.infer.Session
   :members: prepare, predict, iter_batches, type_embeddings, close

.. autoclass:: deepmd.atomistic.frames.AtomicFrames

.. autoclass:: deepmd.atomistic.quantities.ModelOutputs
   :members: valid

Use :doc:`model deviation <test/model-deviation>` to compare energy
models on the same frames. Use :doc:`feature extraction </skills/deepmd-predict/references/features>`
to save representations from a source checkpoint.

.. autofunction:: deepmd.infer.model_deviation

.. autofunction:: deepmd.infer.write_model_deviation

.. autofunction:: deepmd.infer.write_embeddings

Building and evaluating a model
-------------------------------

For a component or compiler change, use the
:doc:`live model example <development/create-a-model>` to compare
the requested outputs and gradients.

.. autofunction:: deepmd.dpmodel.build

.. autoclass:: deepmd.execution.Request

.. autoclass:: deepmd.execution.Target

.. autofunction:: deepmd.execution.bind

Training and evaluation
-----------------------

Use the same :doc:`training input <train/training>` in Python and
``dp train``. To :doc:`evaluate a checkpoint </skills/deepmd-predict/references/held-out-evaluation>`, pass the
model and labeled systems to ``evaluate_dataset``.

.. autofunction:: deepmd.train.run

.. autoclass:: deepmd.train.TrainingResult

   ``batches_consumed`` counts training batches across restarts.
   ``updates_applied`` counts successful optimizer updates. A skipped
   update consumes a batch and leaves the update count unchanged.
   ``tasks`` lists the target task names in model order. For an unnamed
   model it is ``(None,)``.

   Use ``final_checkpoint`` to find the numbered online weights from this
   call, even when periodic checkpointing is disabled. If the call
   consumes no new batches, ``final_checkpoint`` is ``None``.

.. autoclass:: deepmd.train.PublishedCheckpoint
   :members: open

.. autoclass:: deepmd.infer.DatasetSplit

.. autofunction:: deepmd.infer.evaluate_dataset

.. autofunction:: deepmd.infer.iter_predictions

Deployment
----------

For a named checkpoint, pass a task name or alias as ``task``.
A :doc:`deployment program <freeze/freeze>` contains one selected task.

.. autofunction:: deepmd.deploy.freeze

.. autofunction:: deepmd.deploy.load

Simulation and data tools
-------------------------

See :doc:`ASE <third-party/ase>` and :doc:`dpdata </skills/deepmd-simulation/references/dpdata>`
for setup and examples. For batches of simulations on one device, see
:doc:`deepmd.integrations.nvalchemi.DeePMDModelWrapper </skills/deepmd-simulation/references/nvalchemi>`.

.. autoclass:: deepmd.integrations.ase.DP
   :members: calculate

.. autoclass:: deepmd.integrations.ase.SpinFilter

.. autoclass:: deepmd.integrations.dpdata.driver.DPDriver
   :members: label
