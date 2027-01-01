Python API
==========

Start with the :doc:`water prediction example <inference/python>`.
Open a model with :class:`~deepmd.infer.DeepEval` to select the evaluator
from its recorded output type. Use :class:`~deepmd.infer.DeepPot` directly
for an energy model. Check the element order with
:meth:`~deepmd.infer.DeepEval.get_type_map` before passing type indices.
Use :meth:`~deepmd.infer.DeepEval.predict` for named outputs or
:meth:`~deepmd.infer.DeepPot.eval` for an ordered tuple. With
:ref:`portable NumPy weights <portable-weights>`,
unavailable forces and virials in the tuple are ``NaN``.

Predictions and features
------------------------

.. autoclass:: deepmd.infer.DeepEval
   :members:
   :inherited-members:

.. autoclass:: deepmd.infer.DeepPot
   :members: eval

For an ensemble of energy models, use the :doc:`model deviation example <test/model-deviation>`
to compare predictions on the same frames.

.. autofunction:: deepmd.evaluation.model_devi.calc_model_devi

Other observables
-----------------

.. autoclass:: deepmd.infer.DeepTensor
   :members: eval, eval_full

.. autoclass:: deepmd.infer.DeepDOS
   :members: eval, numb_dos

.. autoclass:: deepmd.infer.DeepPopulation
   :members: eval

.. autoclass:: deepmd.infer.DeepDensity
   :members: eval

For named density outputs, call :meth:`~deepmd.infer.DeepEval.predict` on
the density model with ``grid`` and optionally ``grid_batch_size``. Request
``output=("density", "mask")`` to include the point validity mask. See the
:doc:`grid example <model/outputs/density>` for the point order and units.

.. autoclass:: deepmd.infer.DeepProperty
   :members: eval, task_dim

Training and evaluation
-----------------------

Use the same :doc:`training input <train/training>` in Python and
``dp train``. To :doc:`evaluate a checkpoint <test/test>`, pass the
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

.. autofunction:: deepmd.evaluation.compare.evaluate_dataset

Models and checkpoints
----------------------

For a multi-task checkpoint, pass the task name or alias as ``head``
when opening a model. A :doc:`frozen model <freeze/freeze>` contains
one selected task. The NumPy interface reads the model definition and
weights from a portable ``.dp`` file.

.. autofunction:: deepmd.export.checkpoint.export_checkpoint

.. autofunction:: deepmd.dpmodel.serialization.load_dp_model

.. autofunction:: deepmd.dpmodel.serialization.serialize_model

.. autofunction:: deepmd.export.serialization.serialize_from_file

.. autofunction:: deepmd.dpmodel.serialization.save_dp_model

Simulation and data tools
-------------------------

See :doc:`ASE <third-party/ase>` and :doc:`dpdata <third-party/dpdata>`
for setup and examples. For batches of simulations on one device, see
:doc:`deepmd.integrations.nvalchemi.DeePMDModelWrapper <third-party/nvalchemi>`.

.. autoclass:: deepmd.integrations.ase.DP
   :members: calculate

.. autoclass:: deepmd.integrations.ase.SpinFilter

.. autoclass:: deepmd.integrations.dpdata.DPDriver
   :members: label
