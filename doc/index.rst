DeePMD-kit
==========

DeePMD-kit fits interatomic potentials to reference calculations. Use a
potential to predict the energy, atomic forces and virial of a structure
or to run molecular dynamics.

Install DeePMD-kit
------------------

Start with a fresh Python 3.13 environment. For a published
general-purpose wheel, run

.. code-block:: bash

   python -m pip install --only-binary=deepmd-kit 'deepmd-kit>=4,<5' &&
   python -m pip check &&
   dp --version &&
   python -m deepmd --version &&
   dp skills list

See :doc:`installation <install/index>` for device-specific packages,
source builds, offline installation and simulation software.

Check an existing potential
---------------------------

Start with a single-task energy checkpoint named ``model.pt`` and a
:doc:`system <data/system>` in ``data/`` with energy and force labels.

.. code-block:: bash

   dp show model.pt --json

Check the :doc:`element mapping <data/system>`. The model must cover
every element used in the data. When the data omit element names,
the type indices must already follow the model's element order.

.. code-block:: bash

   dp test -m model.pt -s data

Check the reported frame count and errors for each system. To assess accuracy,
:doc:`test on independent structures </skills/deepmd-predict/references/held-out-evaluation>` that cover
the conditions of interest. For unlabeled structures, use
:doc:`Python prediction </skills/deepmd-predict/references/model-artifacts>`.
For a :doc:`pretrained model <model/selection/pretrained>`
with multiple tasks, :doc:`select the task <model/selection/inspect>` before
evaluation.

Train from reference data
-------------------------

Try the packaged example in a writable directory where ``water/`` does
not exist. It runs offline.

.. code-block:: bash

   dp skills example water &&
   cd water

Follow the :doc:`water example <examples/quickstart/README>` in
``quickstart/README.md``. Train for two CPU updates and compare the
checkpoint predictions with both 192-atom training frames. The example
also covers restart and deployment. Use independent configurations to
assess accuracy.

Use the :doc:`operating guides <agent-skills>` to match an existing
model or dataset to a command. The :doc:`example index <examples/README>`
distinguishes the packaged water workflow from examples that require
a source checkout.

Plan a calculation
------------------

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card:: Train a potential
      :link: train/index
      :link-type: doc

      Prepare labeled structures, choose a model and track validation errors.

   .. grid-item-card:: Fine-tune a checkpoint
      :link: train/finetuning
      :link-type: doc

      Adapt a pretrained model to a new dataset or prediction task.

   .. grid-item-card:: Predict in Python
      :link: skills/deepmd-predict/references/model-artifacts
      :link-type: doc

      Pass coordinates, cell vectors and atom types to an energy model.

   .. grid-item-card:: Run a simulation
      :link: third-party/index
      :link-type: doc

      Use a trained model with LAMMPS, ASE or i-PI.

See the :doc:`model guide <model/index>` for magnetic systems, long-range
interactions, electronic properties and tensor observables. Follow the
:doc:`citation guide <credits>` when reporting your results.

Set up a checkout and contribute
--------------------------------

Read the :download:`contributing guide <../CONTRIBUTING.md>` for this
version to prepare a development environment, test changes and submit
a pull request. Follow its repository links from the root of your checkout.

.. toctree::
   :maxdepth: 2
   :caption: Getting started
   :hidden:

   install/index

.. toctree::
   :maxdepth: 2
   :caption: Training and simulation
   :hidden:

   data/index
   model/index
   train/index
   test/index
   freeze/index
   inference/index
   third-party/index
   dpa_adapt/index

.. toctree::
   :maxdepth: 2
   :caption: Reference
   :hidden:

   cli
   env
   agent-skills

.. toctree::
   :maxdepth: 1
   :caption: Operating guides
   :glob:
   :hidden:

   skills/*/SKILL

.. toctree::
   :maxdepth: 1
   :caption: Worked examples
   :glob:
   :hidden:

   examples/README
   examples/*/README
   examples/*/*/README
   examples/*/*/*/README

.. toctree::
   :maxdepth: 1
   :caption: Troubleshooting and APIs
   :hidden:

   troubleshooting/index
   python
   native

.. toctree::
   :maxdepth: 2
   :caption: Development
   :hidden:

   development/cmake
   development/create-a-model
   development/execution
   development/type-embedding
   development/cicd

.. toctree::
   :maxdepth: 1
   :caption: Project
   :hidden:

   credits
   license
   logo
   Tutorials <https://tutorials.deepmodeling.com/>
   Publications <https://blogs.deepmodeling.com/papers/deepmd-kit/>
