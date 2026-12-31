# SPDX-License-Identifier: LGPL-3.0-or-later

# The shape registry selects instantiations for both the dispatcher and the CUDA
# shards. The compiler tracks each shard's actual header dependencies.
function(_deepmd_dpa4c_cuda_sources)
  set(_shapes
      "${CMAKE_CURRENT_SOURCE_DIR}/dpa4c/infer/gpu/nv/kernel_shapes.def")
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
      set(_header "dpa4c/infer/gpu/nv/graph_compress_kernel.cuh")
    else()
      set(_layouts Block)
      set(_header "dpa4c/infer/gpu/nv/block_kernel.cuh")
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

  set(_generated "${CMAKE_CURRENT_BINARY_DIR}/dpa4c/infer/gpu/nv")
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
    SOURCE dpa4c/infer/gpu/nv/graph_compress.cu
           dpa4c/infer/gpu/nv/block_scans.cu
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
    configure_file(dpa4c/infer/gpu/nv/shard.cu.in "${_shard}" @ONLY)
    list(APPEND _sources "${_shard}")
  endforeach()

  list(APPEND _sources dpa4c/infer/gpu/nv/graph_compress.cu
       dpa4c/infer/gpu/nv/block_scans.cu dpa4c/infer/gpu/nv/frame_results.cu)
  target_sources(deepmd_op_pt PRIVATE ${_sources})
  set_property(
    SOURCE ${_sources}
    APPEND
    PROPERTY COMPILE_OPTIONS "--use_fast_math")
  if(DEEPMD_ENABLE_DPA4_ALL_SHAPES)
    set_property(
      SOURCE dpa4c/infer/gpu/nv/graph_compress.cu
      APPEND
      PROPERTY COMPILE_DEFINITIONS DEEPMD_ENABLE_DPA4_ALL_SHAPES=1)
  endif()
endfunction()

if(DEEPMD_PT_CUDA)
  _deepmd_dpa4c_cuda_sources()
endif()

target_sources(
  deepmd_op_pt PRIVATE dpa4c/infer/ops.cc dpa4c/infer/cpu/graph_compress.cc
                       dpa4c/infer/cpu/scalar.cc)

# Each CPUID dispatch unit must parse its headers at its own ISA level. The
# target's native optimization flags and PCH may enable instructions that are
# unavailable on the host selected for the scalar fallback.
if(NOT MSVC
   AND CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$"
   AND ((CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$"
         AND NOT CMAKE_OSX_ARCHITECTURES) OR CMAKE_OSX_ARCHITECTURES STREQUAL
                                             "x86_64"))
  target_sources(deepmd_op_pt PRIVATE dpa4c/infer/cpu/avx2.cc
                                      dpa4c/infer/cpu/avx512.cc)
  set_property(
    SOURCE dpa4c/infer/cpu/graph_compress.cc
    APPEND
    PROPERTY COMPILE_DEFINITIONS DEEPMD_DPA4C_AVX=1)
  set_source_files_properties(
    dpa4c/infer/cpu/scalar.cc dpa4c/infer/cpu/avx2.cc dpa4c/infer/cpu/avx512.cc
    PROPERTIES SKIP_PRECOMPILE_HEADERS ON)
  set_property(
    SOURCE dpa4c/infer/cpu/scalar.cc
    APPEND
    PROPERTY COMPILE_OPTIONS "-march=x86-64")
  set_property(
    SOURCE dpa4c/infer/cpu/avx2.cc
    APPEND
    PROPERTY COMPILE_OPTIONS "-march=x86-64" "-mavx2" "-mfma")
  set_property(
    SOURCE dpa4c/infer/cpu/avx512.cc
    APPEND
    PROPERTY COMPILE_OPTIONS
             "-march=x86-64"
             "-mavx2"
             "-mfma"
             "-mavx512f"
             "-mavx512dq"
             "-mavx512bw"
             "-mavx512vl"
             "-mprefer-vector-width=512"
             "-mtune=native")
endif()
