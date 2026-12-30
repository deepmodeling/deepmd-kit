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
you change installations. A schema check cannot verify the dataset paths,
available labels or compatibility with a checkpoint. Inspect ``out.json``
after starting a run to check the resolved settings. For an interactive
editor, install the optional ``dpgui`` package and run ``dp gui``.

.. _model-presets:

Model presets
-------------

Set ``model.preset`` to a name below to select an architecture. A preset
supplies model settings only. Use :doc:`finetuning` to start from trained
weights. An explicit ``type_map`` replaces the whole list. Fields in
``descriptor`` and ``fitting_net`` override the corresponding preset fields.
Changing a component's type replaces its entire definition.

In a multi-task input, a preset beside ``model_dict`` supplies defaults for
all branches. A branch can select its own preset. On restart the recorded
architecture supplies the defaults for each task.

|MODEL_PRESETS|

Single-task fields
------------------

.. dargs::
   :module: deepmd.utils.argcheck
   :func: gen_args
