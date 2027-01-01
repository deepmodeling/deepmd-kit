Training input reference
========================

Use a JSON file with :doc:`dp train </cli>`. This page lists the
fields of a single-task input. For the task dictionaries and sharing options,
see :doc:`multi-task-training`.

.. _json_vscode:

Validate an input in an editor
------------------------------

Generate the JSON schema with the same installation that will train the
model. Run these commands in the workspace containing the input files.

.. code-block:: bash

   dp doc-train-input --out-type json_schema > deepmd.json
   dp doc-train-input --multi-task --out-type json_schema > deepmd-multi.json

For example, to check the quickstart and multi-task inputs in Visual Studio
Code, add the following mapping to ``.vscode/settings.json``.

.. code-block:: json

   {
     "json.schemas": [
       {"fileMatch": ["/quickstart/*.json"], "url": "./deepmd.json"},
       {"fileMatch": ["/training/multitask/input.json"], "url": "./deepmd-multi.json"}
     ]
   }

The schema checks the structure of the original input, including model
presets, overrides and the fields in each loss definition. Regenerate
it after changing installations. Run ``dp train`` to check shared references,
match task names, resolve data paths and check any checkpoint used to
start the run. The trainer checks explicitly supplied model fields even
when ``--use-pretrain-script`` takes the network definition from a checkpoint.

Set the optimizer in ``optimizer``, warmup in ``learning_rate`` and training
precision in ``training.enable_amp``. Use one spelling per field. If two
spellings specify different values, the trainer reports both paths.
Inspect ``out.json`` for the effective settings and shared components.

.. _model-presets:

Model presets
-------------

|MODEL_PRESETS|

To start from trained weights, see :doc:`finetuning`.

Single-task fields
------------------

.. dargs::
   :module: deepmd.cli.doc
   :func: gen_args
