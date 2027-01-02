C and C++ API
=============

The :doc:`water clients <inference/cxx>` use the installed public headers
and the CMake target ``DeePMD::c``. Include ``deepmd/c_api.h`` for C or
``deepmd/deepmd.hpp`` for the C++ wrapper. Check the ABI and build
identity before binding an entry.

.. list-table::
   :header-rows: 1

   * - Lifetime
     - C handle
     - C++ owner
   * - Deployment program and its declarations
     - ``DP_Program``
     - ``deepmd::Program``
   * - One entry on a selected device
     - ``DP_Session``
     - ``deepmd::Session``
   * - One submission and its output views
     - ``DP_Result``
     - ``deepmd::Result``

A successful submission yields a result. Wait before reading its
values and release it after the last consumer finishes. The
:doc:`client guide </skills/deepmd-simulation/references/sdk>` explains input and output ownership.

.. autodoxygenindex::
