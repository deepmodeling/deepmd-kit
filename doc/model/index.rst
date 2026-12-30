Choose and inspect a model
==========================

Start with the :doc:`observable and labels <selection/overview>`. The water
example uses :doc:`DPA4C <representations/dpa4c>` and includes a
:doc:`DPA4.5 input <representations/dpa4>` for the same system. For a
trained model, :doc:`inspect the task and element order <selection/inspect>`
before preparing inputs or changing the energy reference.

.. toctree::
   :maxdepth: 1
   :caption: Model selection

   selection/overview
   selection/pretrained
   selection/inspect
   selection/neighbors
   selection/precision

.. toctree::
   :maxdepth: 1
   :caption: Physical outputs and labels

   outputs/energy
   outputs/spin
   outputs/hessian
   outputs/tensor
   outputs/dos
   outputs/property
   outputs/population
   outputs/density

.. toctree::
   :maxdepth: 1
   :caption: Local environments and molecular representations

   representations/se-e2-a
   representations/se-e2-r
   representations/se-e3
   representations/type-embeddings
   representations/se-e3-tebd
   representations/hybrid
   representations/dpa1
   representations/dpa2
   representations/dpa3
   representations/dpa4
   representations/dpa4c
   representations/unimol

.. toctree::
   :maxdepth: 1
   :caption: Interactions and energy references

   interactions/long-range
   interactions/linear
   interactions/pairtab
   interactions/dprc
   interactions/change-bias
