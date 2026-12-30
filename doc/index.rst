===========
DeePMD-kit
===========

.. rst-class:: lead

   Start from a pretrained Deep Potential model, fine-tune it for your system,
   and deploy it at simulation scale.

DeePMD-kit turns quantum-mechanical reference data into fast, scalable
interatomic potentials. Use it across molecular and materials science—from
finite molecules and covalent systems to periodic solids and metals—and scale
from laptop fine-tuning to distributed training and MPI-parallel molecular
dynamics.

.. figure:: _static/dpa4-cps-throughput.webp
   :alt: DPA4 model family Pareto frontier for Matbench Discovery CPS and saturated inference throughput
   :width: 100%
   :align: center

   The DPA4 model family traces a Pareto frontier across Matbench Discovery CPS
   and saturated inference throughput.

Get started
===========

DeePMD-kit 4 uses PyTorch for training, inference and export. The
:doc:`NumPy reference implementation <install/install-from-source>` can
evaluate portable models independently of PyTorch.

.. grid:: 1 2 3 3
   :gutter: 3

   .. grid-item-card:: Install DeePMD-kit
      :link: install/index
      :link-type: doc

      Set up Python, build the C and C++ interfaces or connect LAMMPS.

   .. grid-item-card:: Run the quick start
      :link: getting-started/quick_start
      :link-type: doc

      Prepare a dataset, train a potential and run molecular dynamics.

   .. grid-item-card:: Use an existing checkpoint
      :link: model/pretrained
      :link-type: doc

      Check compatibility and select the weights for your system.

Train and deploy a potential
============================

Prepare your :doc:`reference data <data/index>` and choose a
:doc:`model <model/index>`. You can :doc:`train from scratch <train/index>`
or :doc:`fine-tune <train/finetuning>` a compatible checkpoint.
This example uses the default checkpoint name ``model.ckpt.pt`` and a
validation dataset named ``system``.

.. code-block:: bash

   dp train input.json
   dp test -m model.ckpt.pt -s system
   dp freeze -c model.ckpt.pt -o model.pt2

:doc:`Test <test/index>` the deployed model against the same data before
using it in a simulation. See :doc:`model compatibility
<troubleshooting/model-compatability>` for checkpoint and deployment formats,
and :doc:`model compression <freeze/compress>` for supported descriptors.

Choose a model family
=====================

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Family
     - A strong starting point when you need
   * - :doc:`DeepPot-SE <model/train-se-e2-a>`
     - An efficient local descriptor with support for model compression.
   * - :doc:`DPA-1 <model/train-se-atten>`
     - Attention-based local representations and type embedding.
   * - :doc:`DPA-2 <model/dpa2>`
     - Multi-task pretraining, shared representations, and smooth conservative
       potentials.
   * - :doc:`DPA-3 <model/dpa3>`
     - Message passing over line-graph representations and broad chemical
       coverage.
   * - :doc:`DPA4 and DPA4.5 <model/dpa4>`
     - Equivariant message passing with full cutoff neighborhoods and
       optional short-range repulsion.
   * - :doc:`DPA4C <model/dpa4c>`
     - Compact one- and two-block presets with compressed CUDA inference.

.. figure:: _static/dpa4-performance.webp
   :alt: DPA4 energy and force accuracy versus saturated throughput
   :width: 100%
   :align: center

   DPA4 provides a family of accuracy–throughput trade-offs for different
   deployment budgets.

More than conventional force fields
===================================

.. grid:: 1 2 2 3
   :gutter: 3

   .. grid-item-card:: 🧲 Spin and magnetism
      :link: model/train-energy-spin
      :link-type: doc

      Train spin-aware potentials with atomic and magnetic force targets.

   .. grid-item-card:: ⚛️ Long- and short-range physics
      :link: model/long-range
      :link-type: doc

      Combine local interactions with learned long-range interactions,
      DPRc range correction, pair tables or analytical ZBL bridging.

   .. grid-item-card:: 📊 Properties and embeddings
      :link: inference/embedding
      :link-type: doc

      Predict :doc:`atomic populations <model/train-fitting-population>` or
      :doc:`electron density on a grid <model/train-fitting-density>` and
      export learned representations for downstream models.

Documentation map
=================

* **Getting Started:** :doc:`Installation and first model
  <getting-started/index>`.
* **User Guide:** :doc:`Installation
  <install/index>` · :doc:`Data <data/index>` · :doc:`Models <model/index>` ·
  :doc:`Training <train/index>` · :doc:`Freeze <freeze/index>` · :doc:`Test
  <test/index>` · :doc:`Inference <inference/index>` · :doc:`DPA-ADAPT
  <dpa_adapt/index>` · :doc:`CLI <cli>` · :doc:`Integrations
  <third-party/index>` · :doc:`Agent Skills <agent-skills>` · :doc:`Environment
  <env>` · :doc:`Troubleshooting <troubleshooting/index>`.
* **Tutorials and Publications:** `Tutorials
  <https://tutorials.deepmodeling.com/>`_ · `Publications
  <https://blogs.deepmodeling.com/papers/deepmd-kit/>`_.
* **Developer Guide:** :doc:`CMake <development/cmake>` · :doc:`Model development
  <development/create-a-model>` · :doc:`Type embedding
  <development/type-embedding>` · :doc:`Coding conventions
  <development/coding-conventions>` · :doc:`CI/CD <development/cicd>` ·
  :doc:`Python API <autoapi/deepmd/index>` ·
  :doc:`C++ API <API_CC/api_cc>` · :doc:`C API <api_c/api_c>` · :doc:`Core API
  <api_core/api_core>`.
* **Project Details:** :doc:`License <license>` · :doc:`Authors and credits
  <credits>` · :doc:`Logo <logo>`.

Citation
========

If you use DeePMD-kit in published work, cite the general software publication
that matches the version used:

* Han Wang, Linfeng Zhang, Jiequn Han, and Weinan E. "DeePMD-kit: A deep
  learning package for many-body potential energy representation and molecular
  dynamics." *Computer Physics Communications* 228 (2018): 178–184.
  `DOI: 10.1016/j.cpc.2018.03.016
  <https://doi.org/10.1016/j.cpc.2018.03.016>`_.
* Jinzhe Zeng, Duo Zhang, Denghui Lu, Pinghui Mo, Zeyu Li, Yixiao Chen,
  Marián Rynik, Li'ang Huang, Ziyao Li, Shaochen Shi, Yingze Wang, Haotian Ye,
  Ping Tuo, Jiabin Yang, Ye Ding, Yifan Li, Davide Tisi, Qiyu Zeng, Han Bao,
  Yu Xia, Jiameng Huang, Koki Muraoka, Yibo Wang, Junhan Chang, Fengbo Yuan,
  Sigbjørn Løland Bore, Chun Cai, Yinnian Lin, Bo Wang, Jiayan Xu, Jia-Xin Zhu,
  Chenxing Luo, Yuzhi Zhang, Rhys E. A. Goodall, Wenshuo Liang, Anurag Kumar
  Singh, Sikai Yao, Jingchao Zhang, Renata Wentzcovitch, Jiequn Han, Jie Liu,
  Weile Jia, Darrin M. York, Weinan E, Roberto Car, Linfeng Zhang, and Han
  Wang. "DeePMD-kit v2: A software package for Deep Potential models."
  *The Journal of Chemical Physics* 159 (2023): 054801.
  `DOI: 10.1063/5.0155600 <https://doi.org/10.1063/5.0155600>`_.
* Jinzhe Zeng, Duo Zhang, Anyang Peng, Xiangyu Zhang, Sensen He, Yan Wang,
  Xinzijian Liu, Hangrui Bi, Yifan Li, Chun Cai, Chengqian Zhang, Yiming Du,
  Jia-Xin Zhu, Pinghui Mo, Zhengtao Huang, Qiyu Zeng, Shaochen Shi, Xuejian
  Qin, Zhaoxi Yu, Chenxing Luo, Ye Ding, Yun-Pei Liu, Ruosong Shi, Zhenyu Wang,
  Sigbjørn Løland Bore, Junhan Chang, Zhe Deng, Zhaohan Ding, Siyuan Han,
  Wanrun Jiang, Guolin Ke, Zhaoqing Liu, Denghui Lu, Koki Muraoka, Hananeh
  Oliaei, Anurag Kumar Singh, Haohui Que, Weihong Xu, Zhangmancang Xu,
  Yong-Bin Zhuang, Jiayu Dai, Timothy J. Giese, Weile Jia, Ben Xu, Darrin M.
  York, Linfeng Zhang, and Han Wang. "DeePMD-kit v3: A Multiple-Backend
  Framework for Machine Learning Potentials." *Journal of Chemical Theory and
  Computation* 21 (2025): 4375–4385.
  `DOI: 10.1021/acs.jctc.5c00340
  <https://doi.org/10.1021/acs.jctc.5c00340>`_.

Follow the :doc:`citation guide <credits>` for the method-specific publications
required by the models and features used in your work.

.. note::

   DeePMD-kit is licensed under the :doc:`GNU LGPL-3.0-or-later <license>`.

.. _getting-started:

.. toctree::
   :maxdepth: 3
   :caption: Getting Started
   :hidden:

   getting-started/index

.. _advanced:

.. toctree::
   :maxdepth: 3
   :numbered:
   :caption: User Guide
   :hidden:

   install/index
   data/index
   model/index
   train/index
   freeze/index
   test/index
   inference/index
   dpa_adapt/index
   cli
   third-party/index
   agent-skills
   env
   troubleshooting/index

.. _tutorial:

.. toctree::
   :maxdepth: 2
   :caption: Tutorials and Publications
   :hidden:

   Tutorials <https://tutorials.deepmodeling.com/>
   Publications <https://blogs.deepmodeling.com/papers/deepmd-kit/>

.. _developer-guide:

.. toctree::
   :maxdepth: 5
   :caption: Developer Guide
   :hidden:

   development/cmake
   development/create-a-model
   development/type-embedding
   development/coding-conventions
   development/cicd
   Python API <autoapi/deepmd/index>
   API_CC/api_cc
   api_c/api_c
   api_core/api_core

.. _project-details:

.. toctree::
   :maxdepth: 3
   :caption: Project Details
   :hidden:

   license
   credits
   logo

Indices
-------

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`

.. _feedback:
.. _affiliated packages:
