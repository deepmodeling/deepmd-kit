# SPDX-License-Identifier: LGPL-3.0-or-later
#
# Build rules for the DPA4 / SeZM CUDA operators compiled into deepmd_op_pt.
# Each template grid is emitted as one generated translation unit per grid point
# so Ninja compiles the heavy nvcc instantiations in parallel.

function(_deepmd_dpa4_generate_train_shards out_var)
  set(_dtypes f32 bf16)
  if(DEEPMD_ENABLE_DPA4_FP64)
    list(APPEND _dtypes f64)
  endif()
  set(_type_f32 float)
  set(_type_bf16 c10::BFloat16)
  set(_type_f64 double)

  set(_generated)

  # Rotation / degree-mixing training shards: degree x radial rank x dtype.
  set(_rmt_dir "${CMAKE_CURRENT_BINARY_DIR}/dpa4/rotate_mix_train")
  set(DPA4_RMT_INSTANTIATE_HEADER
      "${CMAKE_CURRENT_SOURCE_DIR}/dpa4/rotate_mix_train/instantiate.cuh")
  file(MAKE_DIRECTORY "${_rmt_dir}")
  foreach(DPA4_RMT_L RANGE 1 6)
    foreach(DPA4_RMT_RANK RANGE 0 4)
      foreach(_dt IN LISTS _dtypes)
        set(DPA4_RMT_TYPE "${_type_${_dt}}")
        set(_shard "${_rmt_dir}/l${DPA4_RMT_L}_r${DPA4_RMT_RANK}_${_dt}.cu")
        configure_file(dpa4/rotate_mix_train/shard.cu.in "${_shard}" @ONLY)
        list(APPEND _generated "${_shard}")
      endforeach()
    endforeach()
  endforeach()

  # SO(2) convolution training forward shards: degree x dtype.
  set(_sct_dir "${CMAKE_CURRENT_BINARY_DIR}/dpa4/so2_conv_train")
  set(DPA4_SCT_INSTANTIATE_HEADER
      "${CMAKE_CURRENT_SOURCE_DIR}/dpa4/so2_conv_train/instantiate.cuh")
  file(MAKE_DIRECTORY "${_sct_dir}")
  foreach(DPA4_SCT_L RANGE 1 6)
    foreach(_dt IN LISTS _dtypes)
      set(DPA4_SCT_TYPE "${_type_${_dt}}")
      set(_shard "${_sct_dir}/l${DPA4_SCT_L}_${_dt}.cu")
      configure_file(dpa4/so2_conv_train/shard.cu.in "${_shard}" @ONLY)
      list(APPEND _generated "${_shard}")
    endforeach()
  endforeach()

  set(${out_var}
      "${_generated}"
      PARENT_SCOPE)
endfunction()

function(deepmd_add_dpa4_cuda_sources out_var)
  # One translation unit per (direction, focus width, degree) so the 24 fused
  # SO(2) convolution specializations compile in parallel.
  set(_so2_conv_shards)
  foreach(_dir IN ITEMS fwd bwd)
    foreach(_cf IN ITEMS 32 64)
      foreach(_deg RANGE 1 6)
        list(APPEND _so2_conv_shards
             "dpa4/so2_conv_${_dir}_c${_cf}_l${_deg}.cu")
      endforeach()
    endforeach()
  endforeach()
  # Run per-architecture nvcc device passes concurrently on the longest units.
  set_property(
    SOURCE ${_so2_conv_shards}
    APPEND
    PROPERTY COMPILE_OPTIONS "--threads=2")

  _deepmd_dpa4_generate_train_shards(_train_shards)

  set(_srcs "${${out_var}}")
  list(
    APPEND
    _srcs
    dpa4/so2_conv.cu
    ${_so2_conv_shards}
    dpa4/mixing_train.cu
    dpa4/rotate_mix_train.cu
    dpa4/so2_conv_train.cu
    ${_train_shards}
    dpa4/grid_pair.cu
    dpa4/zonal_scatter.cu
    dpa4/edge_radial.cu
    dpa4/wigner_dense.cu)
  set(${out_var}
      "${_srcs}"
      PARENT_SCOPE)
endfunction()
