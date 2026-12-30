Train and adapt a model
=======================

Start with :doc:`the offline water example <training>` to produce and
check a training checkpoint. For a research run, prepare the
:doc:`systems </data/system>` and choose a :doc:`model </model/index>`
that predicts the quantities in your data.

If you already have a checkpoint, :doc:`resume the run <training-advanced>`
to keep its optimizer and step, or :doc:`fine-tune the weights <finetuning>`
on a different dataset. A single checkpoint can contain several
:doc:`tasks <multi-task-training>`.

.. toctree::
   :maxdepth: 1

   training
   training-advanced
   finetuning
   multi-task-training
   learning-rate
   parallel-training
   tensorboard
   train-input
