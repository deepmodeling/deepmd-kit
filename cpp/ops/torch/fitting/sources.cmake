# SPDX-License-Identifier: LGPL-3.0-or-later

target_sources(deepmd_op_pt PRIVATE fitting/ops.cc fitting/cpu/graph_fitting.cc)
if(DEEPMD_PT_CUDA)
  target_sources(deepmd_op_pt PRIVATE fitting/gpu/nv/graph_fitting.cu)
endif()
