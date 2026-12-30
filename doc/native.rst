C and C++ API
=============

Use the :doc:`C and C++ examples <inference/cxx>` to compile a client and
run a prediction. Include ``deepmd/c_api.h`` for the C interface or
``deepmd/deepmd.hpp`` for its header-only C++ interface. Both link to
``libdeepmd_c``. For the compiled C++ interface, include the corresponding
class header, such as ``deepmd/DeepPot.h``, and link to ``libdeepmd_cc``.

.. list-table::
   :header-rows: 1

   * - Task
     - C constructor
     - Header-only C++
     - Compiled C++
   * - Energy and forces
     - :c:func:`DP_NewDeepPot`
     - :cpp:class:`deepmd::hpp::DeepPot`
     - :cpp:class:`deepmd::DeepPot`
   * - Spin
     - :c:func:`DP_NewDeepSpin`
     - :cpp:class:`deepmd::hpp::DeepSpin`
     - :cpp:class:`deepmd::DeepSpin`
   * - Dipole or polarizability
     - :c:func:`DP_NewDeepTensor`
     - :cpp:class:`deepmd::hpp::DeepTensor`
     - :cpp:class:`deepmd::DeepTensor`
   * - Model deviation
     - :c:func:`DP_NewDeepPotModelDevi`
     - :cpp:class:`deepmd::hpp::DeepPotModelDevi`
     - :cpp:class:`deepmd::DeepPotModelDevi`
   * - Spin model deviation
     - :c:func:`DP_NewDeepSpinModelDevi`
     - :cpp:class:`deepmd::hpp::DeepSpinModelDevi`
     - :cpp:class:`deepmd::DeepSpinModelDevi`

In C, call the matching status function after creating a model and after
each computation. For example, :c:func:`DP_DeepPotCheckOK` returns an
empty string on success. Release the string with :c:func:`DP_DeleteChar`
even on success. Release the model with :c:func:`DP_DeleteDeepPot`.

.. autodoxygenindex::
