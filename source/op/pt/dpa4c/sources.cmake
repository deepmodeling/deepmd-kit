# SPDX-License-Identifier: LGPL-3.0-or-later

# The shape registry selects instantiations for both the dispatcher and the CUDA
# shards. The compiler tracks each shard's actual header dependencies.
function(_deepmd_dpa4c_cuda_sources)
  set(_shapes "${CMAKE_CURRENT_SOURCE_DIR}/dpa4c/kernel_shapes.def")
  set_property(
    DIRECTORY
    APPEND
    PROPERTY CMAKE_CONFIGURE_DEPENDS "${_shapes}")
  file(STRINGS "${_shapes}" _lines)
  set(_in_extended FALSE)
  set(_keys)
  foreach(_line IN LISTS _lines)
    string(REGEX REPLACE "//.*$" "" _line "${_line}")
    string(STRIP "${_line}" _line)
    if(_line MATCHES "^#if[ \t]+DEEPMD_ENABLE_DPA4_ALL_SHAPES$"
       AND NOT _in_extended)
      set(_in_extended TRUE)
      continue()
    elseif(_line MATCHES "^#(else|elif|if[ \t])" OR (_in_extended
                                                     AND _line MATCHES "^#if"))
      message(
        FATAL_ERROR
          "${_shapes} supports only flat #if DEEPMD_ENABLE_DPA4_ALL_SHAPES blocks"
      )
    elseif(_line STREQUAL "#endif")
      set(_in_extended FALSE)
      continue()
    elseif(_in_extended AND NOT DEEPMD_ENABLE_DPA4_ALL_SHAPES)
      continue()
    endif()

    if(_line
       MATCHES
       "^DPA4C_BISPECTRUM_FIRST\\(([0-9]+),[ \t]*([0-9]+),[ \t]*([a-z]+),[ \t]*([A-Za-z0-9_:]+)\\)$"
    )
      set(_width "${CMAKE_MATCH_1}")
      set(_lmax "${CMAKE_MATCH_2}")
      set(_tag "${CMAKE_MATCH_3}")
      set(_layout "${CMAKE_MATCH_4}")
      set(_header "dpa4c/infer/graph_compress_kernel.cuh")
      set(_suffix "")
      if(NOT _tag STREQUAL "none")
        set(_suffix "_spin_${_tag}")
      endif()
      set(_declarations "")
      foreach(_dir IN ITEMS forward backward)
        string(
          APPEND _declarations
          "template void launch_${_dir}<${_width}, ${_lmax}, ${_layout}>(\n"
          "    const Arguments& arguments, cudaStream_t stream);\n")
      endforeach()
      string(
        APPEND
        _declarations
        "template void launch_first_stage<${_width}, ${_lmax}, ${_layout}>(\n"
        "    FirstStage stage, const Arguments& arguments,\n"
        "    cudaStream_t stream);\n")
    elseif(_line MATCHES
           "^DPA4C_BISPECTRUM_BLOCK\\(([0-9]+),[ \t]*([0-9]+)\\)$")
      set(_width "${CMAKE_MATCH_1}")
      set(_lmax "${CMAKE_MATCH_2}")
      set(_header "dpa4c/infer/block_kernel.cuh")
      set(_suffix "_block")
      string(
        CONCAT _declarations
               "template void launch_block<${_width}, ${_lmax}>(\n"
               "    BlockStage stage, const BlockArguments& arguments,\n"
               "    cudaStream_t stream);\n")
    elseif(_line MATCHES "^DPA4C_BISPECTRUM_")
      message(FATAL_ERROR "Invalid shape in ${_shapes}: ${_line}")
    else()
      continue()
    endif()

    # Narrow kernels share code across degrees. Wider kernels compile one degree
    # per translation unit to distribute the cost of instantiation.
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

  # Schedule the widest specializations first without changing the registry.
  list(
    SORT _keys
    COMPARE NATURAL
    ORDER DESCENDING)
  set(_sources)
  foreach(_key IN LISTS _keys)
    set(_shard "${CMAKE_CURRENT_BINARY_DIR}/dpa4c/${_name_${_key}}")
    deepmd_cuda_shard(
      "${_shard}"
      "${_header_${_key}}"
      "namespace deepmd_dpa4c {\n${_instances_${_key}}}  // namespace deepmd_dpa4c"
    )
    list(APPEND _sources "${_shard}")
  endforeach()

  list(APPEND _sources dpa4c/infer/graph_compress.cu)
  target_sources(deepmd_op_pt PRIVATE ${_sources})
  set_property(
    SOURCE ${_sources}
    APPEND
    PROPERTY COMPILE_OPTIONS "--use_fast_math")
  if(DEEPMD_ENABLE_DPA4_ALL_SHAPES)
    set_property(
      SOURCE dpa4c/infer/graph_compress.cu
      APPEND
      PROPERTY COMPILE_DEFINITIONS DEEPMD_ENABLE_DPA4_ALL_SHAPES=1)
  endif()
endfunction()

if(DEEPMD_PT_CUDA)
  _deepmd_dpa4c_cuda_sources()
endif()

set(_dpa4c_isa_sources
    dpa4c/infer/graph_compress_cpu_scalar.cc
    dpa4c/infer/graph_compress_cpu_avx2.cc
    dpa4c/infer/graph_compress_cpu_avx512.cc)
target_sources(
  deepmd_op_pt PRIVATE dpa4c/infer/ops.cc dpa4c/infer/graph_compress_cpu.cc
                       ${_dpa4c_isa_sources})

# Each CPUID dispatch unit must parse its headers at its own ISA level. The
# target's native optimization flags and PCH may enable instructions that are
# unavailable on the host selected for the scalar fallback.
if(NOT MSVC
   AND CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$"
   AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$"
   AND NOT CMAKE_OSX_ARCHITECTURES MATCHES "arm64")
  set_source_files_properties(${_dpa4c_isa_sources}
                              PROPERTIES SKIP_PRECOMPILE_HEADERS ON)
  set_property(
    SOURCE dpa4c/infer/graph_compress_cpu_scalar.cc
    APPEND
    PROPERTY COMPILE_OPTIONS "-march=x86-64")
  set_property(
    SOURCE dpa4c/infer/graph_compress_cpu_avx2.cc
    APPEND
    PROPERTY COMPILE_OPTIONS "-march=x86-64-v3")
  set_property(
    SOURCE dpa4c/infer/graph_compress_cpu_avx512.cc
    APPEND
    PROPERTY COMPILE_OPTIONS "-march=x86-64-v4" "-mprefer-vector-width=512"
             "-mtune=native")
endif()
unset(_dpa4c_isa_sources)
