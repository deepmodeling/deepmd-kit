Training input reference
========================

Use a JSON or YAML file with :doc:`dp train </cli>`. This page lists the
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

The schema supports model presets and their overrides. Regenerate it when
you change installations. In the multi-task schema, a task with a local or
inherited preset validates its overrides and accepts string references for
shareable entries without checking that the referenced key exists in
``model.shared_dict``. Without a local or inherited preset, an explicit
``type: "linear_ener"`` task still checks its composition fields, while
other task entries check only that they are objects. The schema checks
each loss in ``loss_dict``. Run ``dp train`` to verify shared components and
match task names across the model, loss, data and sampling settings. Inspect ``out.json`` after training resolves presets, shared
references and inherited settings. A schema check cannot verify dataset
paths, available labels or compatibility with a checkpoint.

For an interactive editor, install the optional ``dpgui`` package and run
``dp gui``.

.. _model-presets:

Model presets
-------------

|MODEL_PRESETS|

To start from trained weights, see :doc:`finetuning`.

Single-task fields
------------------

.. dargs::
   :module: deepmd.config.input
   :func: gen_args
