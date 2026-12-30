Citations and credits
=====================

.. _cite:

Citing DeePMD-kit
-----------------

Report the software version, model and methods used in your calculation.
The software papers describe the initial release
:cite:p:`Wang_ComputPhysCommun_2018_v228_p178`, version 2
:cite:p:`Zeng_JChemPhys_2023_v159_p054801` and version 3
:cite:p:`Zeng_JChemTheoryComput_2025_v21_p4375`. Select the relevant
software and method papers from the :download:`BibTeX file <../CITATIONS.bib>`.
When using pretrained weights or a published dataset, cite the source of
those assets as well.

Models and descriptors
----------------------

.. _cite-deep-potential:

* Deep Potential :cite:p:`Han_CommunComputPhys_2018_v23_p629` and the
  local frame formulation :cite:p:`Zhang_PhysRevLett_2018_v120_p143001`.

.. _cite-deepcg:

* DeePCG coarse graining :cite:p:`Zhang_JChemPhys_2018_v149_p34101`.
* DeepPot-SE :cite:p:`Zhang_BookChap_NIPS_2018_v31_p4436`, including
  three-body embeddings :cite:p:`Wang_NuclFusion_2022_v62_p126013`
  and hybrid descriptors with ``se_e2_r``
  :cite:p:`Zhang_JChemPhys_2022_v156_p124107`.
* DPA-1 attention :cite:p:`Zhang_NpjComputMater_2024_v10_p94` and
  DPA-2 multi-task learning :cite:p:`Zhang_npjComputMater_2024_v10_p293`.

.. _cite-dpa3:

* DPA-3 :cite:p:`Zhang_npjComputMater_2026_DPA3`.

.. _cite-dpa4:

* DPA4 :cite:p:`Li_2026_DPA4`.

.. _cite-dpa4c:

* DPA4C :cite:p:`Li_2026_DPA4C`.
* Uni-Mol molecular representations :cite:p:`Zhou_ICLR_2023_UniMol`.

Interactions and physical properties
------------------------------------

* Short-range repulsion from pair tables
  :cite:p:`Wang_ApplPhysLett_2019_v114_p244101` and the NLH screening
  function :cite:p:`Nordlund_PhysRevA_2025_v111_p32818,Nordlund_PhysRevA_2025_v112_p59901`.
  DeePMD-kit fits its own coefficients to the reference data
  :cite:p:`Nordlund_Zenodo_2024_v1`. See :doc:`model/representations/dpa4` for attribution
  and modifications.
* DPRc range correction :cite:p:`Zeng_JChemTheoryComput_2021_v17_p6993`.
* DeepSPIN with virtual atoms :cite:p:`Yang_PhysRevB_2024_v110_p64427`.
* Frame parameters :cite:p:`Zhang_PhysPlasmas_2020_v27_p122704` and
  atomic parameters :cite:p:`Zeng_2023_TTMDPMD`.
* Dipoles :cite:p:`Zhang_PhysRevB_2020_v102_p41121` and polarizability
  :cite:p:`Sommers_PhysChemChemPhys_2020_v22_p10592`.

.. _cite-deeppopulation:

* DeepPopulation atomic charge populations :cite:p:`Ahart_2026_DeepPolaron`.
* Electronic density of states :cite:p:`Zeng_PhysRevB_2022_v105_p174109`
  and relative energies :cite:p:`Zeng_JChemTheoryComput_2023_v19_p1261`.

Training, evaluation and simulation
-----------------------------------

* Property prediction and multi-task fine-tuning
  :cite:p:`Zhang_2026_multitaskfinetuning`.
* Model deviation :cite:p:`Zhang_PhysRevMater_2019_v3_p23804`, relative
  and atomic model deviation :cite:p:`Zeng_EnergyFuels_2021_v35_p762`
  and concurrent learning with DP-GEN
  :cite:p:`Zhang_ComputPhysCommun_2020_v253_p107206`.
* GPU acceleration :cite:p:`Lu_CompPhysCommun_2021_v259_p107624` and
  model compression :cite:p:`Lu_JChemTheoryComput_2022_v18_p5555`.
* Heat flux :cite:p:`Tisi_PhysRevB_2021_v104_p224202`.

References
----------

.. bibliography::
   :all:

Contributors
------------

.. git-shortlog-authors::

Acknowledgments
---------------

Zhang ZiXuan designed the DeepModeling logo. Members of the DeepModeling
mailing list contributed to discussions and project decisions.

The methane teaching materials credit the authors of the
`Bohrium Getting Started Guide <https://nb.bohrium.dp.tech/detail/52879961357>`_
(© 2024, `CC BY-NC-SA 4.0 <https://creativecommons.org/licenses/by-nc-sa/4.0/>`_).
The :doc:`distillation exercise <getting-started/distillation>` adapts
course material from the University of Science and Technology of China.
