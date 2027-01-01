# SPDX-License-Identifier: LGPL-3.0-or-later

if(DEEPMD_PT_CUDA)
  set(_dpa1_compress)
  foreach(_width IN ITEMS 8 16 32 64 128 256)
    list(APPEND _dpa1_compress "dpa1/graph_compress_c${_width}.cu")
  endforeach()
  target_sources(
    deepmd_op_pt PRIVATE dpa1/graph_descriptor.cu dpa1/graph_compress.cu
                         ${_dpa1_compress} dpa1/graph_energy_force.cu)
  if(DEEPMD_ENABLE_DPA1_HIGH_LMAX)
    set_property(
      SOURCE dpa1/graph_descriptor.cu dpa1/graph_compress.cu ${_dpa1_compress}
      APPEND
      PROPERTY COMPILE_DEFINITIONS DEEPMD_ENABLE_DPA1_HIGH_LMAX=1)
  endif()
  set_property(
    SOURCE dpa1/graph_descriptor.cu
    APPEND
    PROPERTY COMPILE_OPTIONS "--threads=2")
  set_property(
    SOURCE ${_dpa1_compress}
    APPEND
    PROPERTY COMPILE_OPTIONS "--use_fast_math")
endif()
