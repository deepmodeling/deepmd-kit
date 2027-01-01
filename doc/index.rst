DeePMD-kit
==========

DeePMD-kit fits interatomic potentials to reference calculations. Use a
potential to predict the energy, atomic forces and virial of a structure
or to run molecular dynamics.

Install DeePMD-kit
------------------

Use Python 3.13 or later with PyTorch 2.13.x or 2.14.x. For a released
wheel, start with a fresh Python 3.13 environment. Pip installs the
PyTorch version that matches the wheel.

.. code-block:: bash

   python -m pip install --only-binary=deepmd-kit 'deepmd-kit>=4,<5'
   dp --version

If no 4.x wheel matches your platform, check out the source and run
``python -m pip install .`` from the repository root.
See :doc:`installation <install/index>` for build requirements, GPU support
and simulation software. For a supplied wheel, see
:doc:`local and offline installation <install/easy-install>`.

Check an existing potential
---------------------------

Start with a single-task energy checkpoint named ``model.pt`` and a
:doc:`system <data/system>` in ``data/`` with energy and force labels.

.. code-block:: bash

   dp show model.pt type-map

Check the :doc:`element mapping <data/system>`. The model must cover
every name in ``type_map.raw``, in any order. Without that file, the
data must use the model's type indices.

.. code-block:: bash

   dp test -m model.pt -s data -n 1

Check the errors on the first frame. To assess accuracy,
:doc:`test on independent structures <test/test>` that cover
the conditions of interest. For a :doc:`pretrained model <model/selection/pretrained>`
with multiple tasks, :doc:`select the task <model/selection/inspect>` before
evaluation.

Train from reference data
-------------------------

Try the packaged example in a writable directory where ``water/`` does
not exist. It runs offline.

.. include:: ../examples/quickstart/README.md
   :parser: myst
   :start-after: <!-- water-get -->
   :end-before: <!-- /water-get -->

.. include:: ../examples/quickstart/README.md
   :parser: myst
   :start-after: <!-- water-train -->
   :end-before: <!-- /water-train -->

After two DPA4C Nano updates, check the element order and test the
second checkpoint on the first training frame.

.. include:: ../examples/quickstart/README.md
   :parser: myst
   :start-after: <!-- water-test -->
   :end-before: <!-- /water-test -->

Expect ``['O', 'H']``, one 192-atom frame and the following approximate
root mean square errors on the CPU.

.. include:: ../examples/quickstart/README.md
   :parser: myst
   :start-after: <!-- water-rmse -->
   :end-before: <!-- /water-rmse -->

Stay in ``water/`` to :ref:`repeat step 2 <water-restart>` and
:ref:`compare predictions before and after export <water-export>`.
Use independent structures to assess accuracy.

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
      :link: inference/python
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
   getting-started/quick_start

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
   getting-started/distillation
   dpa_adapt/index

.. toctree::
   :maxdepth: 2
   :caption: Reference
   :hidden:

   cli
   env
   agent-skills
   troubleshooting/index
   python
   native

.. toctree::
   :maxdepth: 2
   :caption: Development
   :hidden:

   development/cmake
   development/create-a-model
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
