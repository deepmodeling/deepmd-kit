# SPDX-License-Identifier: LGPL-3.0-or-later

# The shape registry selects instantiations for both the dispatcher and the CUDA
# shards. The compiler tracks each shard's actual header dependencies.
function(_deepmd_dpa4c_cuda_sources)
  set(_shapes
      "${CMAKE_CURRENT_SOURCE_DIR}/device/nv/dpa4c/descriptor/kernel_shapes.def"
  )
  set_property(
    DIRECTORY
    APPEND
    PROPERTY CMAKE_CONFIGURE_DEPENDS "${_shapes}")
  file(STRINGS "${_shapes}" _lines REGEX "^[^#]")
  set(_keys)
  set(_dispatch "")
  foreach(_line IN LISTS _lines)
    if(NOT _line MATCHES "^(FIRST|BLOCK) ([0-9]+) ([0-9]+) (preset|extended)$")
      message(FATAL_ERROR "Invalid shape in ${_shapes}: ${_line}")
    endif()
    set(_stage "${CMAKE_MATCH_1}")
    set(_width "${CMAKE_MATCH_2}")
    set(_lmax "${CMAKE_MATCH_3}")
    if(CMAKE_MATCH_4 STREQUAL "extended" AND NOT DEEPMD_ENABLE_DPA4_ALL_SHAPES)
      continue()
    endif()
    if(_stage STREQUAL "FIRST")
      set(_layouts None Inline)
      set(_header "device/nv/dpa4c/first/edge_scan.cuh")
    else()
      set(_layouts Block)
      set(_header "device/nv/dpa4c/attention/edge_scan.cuh")
    endif()

    foreach(_layout IN LISTS _layouts)
      if(_layout STREQUAL "Block")
        set(_suffix "_block")
        string(APPEND _dispatch "DPA4C_BISPECTRUM_BLOCK(${_width}, ${_lmax})\n")
        string(
          CONCAT _declarations
                 "template void launch_block<${_width}, ${_lmax}>(\n"
                 "    BlockStage stage, const BlockArguments& arguments,\n"
                 "    cudaStream_t stream);\n")
      else()
        set(_suffix "")
        if(_layout STREQUAL "Inline")
          set(_suffix "_spin_inline")
        endif()
        set(_shape "${_width}, ${_lmax}, SpinLayout::${_layout}")
        string(APPEND _dispatch "DPA4C_BISPECTRUM_FIRST(${_shape})\n")
        set(_declarations "")
        foreach(_dir IN ITEMS forward backward)
          string(APPEND _declarations
                 "template void launch_${_dir}<${_shape}>(\n"
                 "    const Arguments& arguments, cudaStream_t stream);\n")
        endforeach()
        string(
          APPEND _declarations "template void launch_first_stage<${_shape}>(\n"
          "    FirstStage stage, const Arguments& arguments,\n"
          "    cudaStream_t stream);\n")
      endif()

      # Narrow kernels share code across degrees. Wider kernels compile one
      # degree per translation unit to distribute the cost of instantiation.
      set(_key "c${_width}${_suffix}")
      if(_width GREATER_EQUAL 64)
        string(APPEND _key "_l${_lmax}")
      endif()
      if(NOT DEFINED _degrees_${_key})
        list(APPEND _keys "${_key}")
        set(_header_${_key} "${_header}")
      endif()
      string(APPEND _degrees_${_key} "${_lmax}")
      string(APPEND _instances_${_key} "${_declarations}")
      set(_name_${_key} "c${_width}_l${_degrees_${_key}}${_suffix}.cu")
    endforeach()
  endforeach()

  set(_generated "${CMAKE_CURRENT_BINARY_DIR}/device/nv/dpa4c")
  file(
    GENERATE
    OUTPUT "${_generated}/compiled_shapes.inc"
    CONTENT
      "#ifndef DPA4C_BISPECTRUM_FIRST
#define DPA4C_BISPECTRUM_FIRST(C, L, Layout)
#endif
#ifndef DPA4C_BISPECTRUM_BLOCK
#define DPA4C_BISPECTRUM_BLOCK(C, L)
#endif
${_dispatch}
#undef DPA4C_BISPECTRUM_FIRST
#undef DPA4C_BISPECTRUM_BLOCK
")
  set_property(
    SOURCE device/nv/dpa4c/descriptor/graph.cu
           device/nv/dpa4c/attention/blocks.cu TARGET_DIRECTORY deepmd_torch
    APPEND
    PROPERTY INCLUDE_DIRECTORIES "${_generated}")

  # Schedule the widest specializations first without changing the registry.
  list(
    SORT _keys
    COMPARE NATURAL
    ORDER DESCENDING)
  set(_sources)
  foreach(_key IN LISTS _keys)
    set(_shard "${_generated}/${_name_${_key}}")
    set(_header "${_header_${_key}}")
    set(_instances "${_instances_${_key}}")
    configure_file(device/nv/dpa4c/descriptor/shard.cu.in "${_shard}" @ONLY)
    list(APPEND _sources "${_shard}")
  endforeach()

  list(APPEND _sources device/nv/dpa4c/descriptor/graph.cu
       device/nv/dpa4c/attention/blocks.cu device/nv/dpa4c/frames/results.cu
       device/nv/dpa4c/frames/energy_force.cu)
  target_sources(deepmd_torch PRIVATE ${_sources})
  set_property(
    SOURCE ${_sources} TARGET_DIRECTORY deepmd_torch
    APPEND
    PROPERTY COMPILE_OPTIONS "--use_fast_math")
  if(DEEPMD_ENABLE_DPA4_ALL_SHAPES)
    set_property(
      SOURCE device/nv/dpa4c/descriptor/graph.cu TARGET_DIRECTORY deepmd_torch
      APPEND
      PROPERTY COMPILE_DEFINITIONS DEEPMD_ENABLE_DPA4_ALL_SHAPES=1)
  endif()
endfunction()

_deepmd_dpa4c_cuda_sources()
