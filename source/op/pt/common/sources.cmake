# SPDX-License-Identifier: LGPL-3.0-or-later

# Tabulation also supports a CPU PyTorch build paired with the GPU core.
target_sources(deepmd_op_pt PRIVATE common/tabulate_multi_device.cc)
if(DEEPMD_PT_CUDA)
  target_sources(deepmd_op_pt PRIVATE common/frozen_weights.cu)
endif()
