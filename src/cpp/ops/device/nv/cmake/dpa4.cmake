# SPDX-License-Identifier: LGPL-3.0-or-later

# Forward and backward groups can be scheduled independently. List the widest,
# highest-degree kernels first and allow two concurrent device passes when
# targeting multiple architectures.
function(deepmd_dpa4_so2_sources direction)
  set(_specs "${CMAKE_CURRENT_SOURCE_DIR}/device/nv/dpa4/so2_conv/shapes.def")
  set_property(
    DIRECTORY
    APPEND
    PROPERTY CMAKE_CONFIGURE_DEPENDS "${_specs}")
  file(STRINGS "${_specs}" _shapes REGEX "^DPA4_CONV")
  set(_backward 0)
  if(direction STREQUAL "bwd")
    set(_backward 1)
  endif()
  set(_shards)
  foreach(_shape IN LISTS _shapes)
    if(NOT _shape MATCHES "^DPA4_CONV\\(([0-9]+),[ \t]*([0-9]+)\\)$")
      message(FATAL_ERROR "Invalid shape in ${_specs}: ${_shape}")
    endif()
    set(_degree "${CMAKE_MATCH_1}")
    set(_width "${CMAKE_MATCH_2}")
    set(_name "so2_conv_${direction}_c${_width}_l${_degree}.cu")
    set(_shard "${CMAKE_CURRENT_BINARY_DIR}/device/nv/dpa4/so2_conv/${_name}")
    configure_file(device/nv/dpa4/so2_conv/shard.cu.in "${_shard}" @ONLY)
    list(APPEND _shards "${_shard}")
  endforeach()
  target_sources(deepmd_torch PRIVATE ${_shards})
  set_property(
    SOURCE ${_shards} TARGET_DIRECTORY deepmd_torch
    APPEND
    PROPERTY COMPILE_OPTIONS "--threads=2")
endfunction()

function(deepmd_dpa4_sources)
  target_sources(
    deepmd_torch
    PRIVATE device/nv/dpa4/so2_conv/so2_conv.cu
            device/nv/dpa4/rows/channel_projection.cu
            device/nv/dpa4/grid/pair.cu
            device/nv/dpa4/geometry/zonal_scatter.cu
            device/nv/dpa4/geometry/edge_radial.cu
            device/nv/dpa4/geometry/wigner_dense.cu
            device/nv/dpa4/geometry/wigner_runs.cu)

  # Each training translation unit instantiates one degree and scalar type.
  # Rotation mixing also specializes on the radial rank.
  set(_dispatchers
      device/nv/dpa4/rows/segment_sum.cu device/nv/dpa4/so2_value/mixing.cu
      device/nv/dpa4/rotate_mix/dispatch.cu
      device/nv/dpa4/so2_value/dispatch.cu)
  set(_degrees 1 2 3 4 5 6)
  set(_ranks 0 1 2 3 4)
  set(_dtypes f32 bf16)
  if(DEEPMD_ENABLE_DPA4_FP64)
    list(APPEND _dtypes f64)
    # Dispatchers enumerate every compiled type. Each generated shard selects
    # its own explicit type independently of the dispatcher macro.
    set_property(
      SOURCE ${_dispatchers} TARGET_DIRECTORY deepmd_torch
      APPEND
      PROPERTY COMPILE_DEFINITIONS DEEPMD_ENABLE_DPA4_FP64=1)
  endif()
  set(_type_f32 float)
  set(_type_bf16 c10::BFloat16)
  set(_type_f64 double)
  set(_scalar_f32 Float)
  set(_scalar_bf16 BFloat16)
  set(_scalar_f64 Double)

  set(_dir "${CMAKE_CURRENT_BINARY_DIR}/device/nv/dpa4")
  set(_dispatch_cases)
  foreach(_dtype IN LISTS _dtypes)
    string(
      APPEND _dispatch_cases
      " AT_DISPATCH_CASE(at::ScalarType::${_scalar_${_dtype}}, __VA_ARGS__)")
  endforeach()
  configure_file(device/nv/dpa4/rows/dispatch_types.h.in
                 "${_dir}/rows/dispatch_types.h" @ONLY)

  # Keep the host switches and extern declarations in step with the shards.
  set(_degree_cases)
  set(_rank_cases)
  set(_rotation)
  set(_value)
  set(_shards)
  foreach(_rank IN LISTS _ranks)
    string(APPEND _rank_cases "DPA4_RANK(${_rank})\n")
  endforeach()
  foreach(_degree IN LISTS _degrees)
    string(APPEND _degree_cases "DPA4_DEGREE(${_degree})\n")
    foreach(_dtype IN LISTS _dtypes)
      set(_type "${_type_${_dtype}}")
      string(APPEND _value "DPA4_SCT_ONE(${_type}, ${_degree})\n")
      foreach(_rank IN LISTS _ranks)
        string(APPEND _rotation
               "DPA4_RMT_ONE(${_type}, ${_degree}, ${_rank})\n")
        set(_shard "${_dir}/rotate_mix/l${_degree}_r${_rank}_${_dtype}.cu")
        configure_file(device/nv/dpa4/rotate_mix/shard.cu.in "${_shard}" @ONLY)
        list(APPEND _shards "${_shard}")
      endforeach()
      set(_shard "${_dir}/so2_value/l${_degree}_${_dtype}.cu")
      configure_file(device/nv/dpa4/so2_value/shard.cu.in "${_shard}" @ONLY)
      list(APPEND _shards "${_shard}")
    endforeach()
  endforeach()
  file(CONFIGURE OUTPUT "${_dir}/rows/degrees.def" CONTENT "@_degree_cases@")
  file(CONFIGURE OUTPUT "${_dir}/rows/ranks.def" CONTENT "@_rank_cases@")
  file(CONFIGURE OUTPUT "${_dir}/rotate_mix/instances.def" CONTENT
       "@_rotation@")
  file(CONFIGURE OUTPUT "${_dir}/so2_value/instances.def" CONTENT "@_value@")
  set_property(
    SOURCE ${_dispatchers} ${_shards} device/nv/dpa4/geometry/zonal_scatter.cu
           TARGET_DIRECTORY deepmd_torch
    APPEND
    PROPERTY INCLUDE_DIRECTORIES "${CMAKE_CURRENT_BINARY_DIR}")
  target_sources(deepmd_torch PRIVATE ${_dispatchers} ${_shards})
endfunction()
