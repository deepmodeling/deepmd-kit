Training Parameters
===================

Use ``dp gui`` to launch the configuration editor with the optional ``dpgui`` package installed. For editor completion and input validation, :ref:`generate a JSON schema <json_vscode>` from the installed version of DeePMD-kit.

.. dargs::
   :module: deepmd.utils.argcheck
   :func: gen_args

.. _json_vscode:

Writing JSON files using Visual Studio Code
-------------------------------------------

When writing JSON files using `Visual Studio Code <https://code.visualstudio.com/>`_, one can benefit from IntelliSense and
validation by adding a `JSON schema <https://json-schema.org/>`_.
To do so, in a VS Code workspace, one can generate a JSON schema file for the input file by running the following command:

.. code-block:: bash

   dp doc-train-input --out-type json_schema > deepmd.json

The schema recognizes named model presets. When ``model.preset`` is present,
the preset supplies the model, descriptor, and fitting types, so only the
overrides need to be written:

.. code-block:: json

   {
      "model": {
         "preset": "dpa4-ultra-v20260911",
         "descriptor": {"use_amp": true, "seed": 42},
         "fitting_net": {"seed": 42}
      }
   }

The editor validates the override fields and offers preset names and
model-specific completions. Regenerate the schema after updating DeePMD-kit
to include additional presets or input options. Multi-task schemas also
recognize the top-level default preset and presets inside ``model_dict``.

Then one can `map the schema <https://code.visualstudio.com/docs/languages/json#_mapping-to-a-schema-in-the-workspace>`_
by updating the workspace settings in the `.vscode/settings.json` file as follows:

.. code-block:: json

   {
      "json.schemas": [
         {
               "fileMatch": [
                  "/**/*.json"
               ],
               "url": "./deepmd.json"
         }
      ]
   }
