# SPDX-License-Identifier: LGPL-3.0-or-later
#
# Build rules for the compressed DPA4C CPU and CUDA inference operators. The
# active CUDA shape matrix is parsed from dpa4c/kernel_shapes.def (single source
# of truth shared with graph_compress.cu) and emitted into parallel compilation
# shards.

function(deepmd_add_dpa4c_cpu_sources out_var)
  set(_isa_srcs
      dpa4c/graph_compress_cpu_scalar.cc dpa4c/graph_compress_cpu_avx2.cc
      dpa4c/graph_compress_cpu_avx512.cc)
  # Pin the architecture level per unit rather than globally so a trailing
  # -march from ENABLE_NATIVE_OPTIMIZATION cannot leak AVX instructions into the
  # scalar fallback selected via CPUID at run time.
  if(NOT MSVC
     AND CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$"
     AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$"
     AND NOT CMAKE_OSX_ARCHITECTURES MATCHES "arm64")
    # The target's precompiled header carries the host ISA flags. Each dispatch
    # unit must parse its headers under its own feature set.
    set_source_files_properties(${_isa_srcs} PROPERTIES SKIP_PRECOMPILE_HEADERS
                                                        ON)
    set_property(
      SOURCE dpa4c/graph_compress_cpu_scalar.cc
      APPEND
      PROPERTY COMPILE_OPTIONS "-march=x86-64")
    set_property(
      SOURCE dpa4c/graph_compress_cpu_avx2.cc
      APPEND
      PROPERTY COMPILE_OPTIONS "-march=x86-64-v3")
    set_property(
      SOURCE dpa4c/graph_compress_cpu_avx512.cc
      APPEND
      PROPERTY COMPILE_OPTIONS "-march=x86-64-v4" "-mprefer-vector-width=512"
               "-mtune=native")
  endif()

  set(_srcs "${${out_var}}")
  list(APPEND _srcs dpa4c/ops.cc dpa4c/graph_compress_cpu.cc ${_isa_srcs})
  set(${out_var}
      "${_srcs}"
      PARENT_SCOPE)
endfunction()

function(_deepmd_dpa4c_parse_shapes def_file first_specs_out block_specs_out)
  file(STRINGS "${def_file}" _lines)
  set(_in_extended FALSE)
  set(_first_keys)
  set(_block_keys)

  foreach(_line IN LISTS _lines)
    string(STRIP "${_line}" _line)
    if(_line MATCHES "^#else")
      message(
        FATAL_ERROR "dpa4c/kernel_shapes.def does not support #else; use flat "
                    "#if DEEPMD_ENABLE_DPA4_ALL_SHAPES ... #endif blocks")
    elseif(_line MATCHES "^#if[ \t]+DEEPMD_ENABLE_DPA4_ALL_SHAPES")
      if(_in_extended)
        message(
          FATAL_ERROR
            "dpa4c/kernel_shapes.def does not support nested #if blocks")
      endif()
      set(_in_extended TRUE)
      continue()
    elseif(_in_extended AND _line MATCHES "^#if")
      message(
        FATAL_ERROR "dpa4c/kernel_shapes.def does not support nested #if blocks"
      )
    elseif(_in_extended AND _line MATCHES "^#endif")
      set(_in_extended FALSE)
      continue()
    elseif(_in_extended AND NOT DEEPMD_ENABLE_DPA4_ALL_SHAPES)
      continue()
    endif()

    if(_line
       MATCHES
       "^DPA4C_BISPECTRUM_FIRST\\(([0-9]+),[ \t]*([0-9]+),[ \t]*([a-z]+),[ \t]*([A-Za-z0-9_:]+)\\)$"
    )
      set(_c "${CMAKE_MATCH_1}")
      set(_l "${CMAKE_MATCH_2}")
      set(_tag "${CMAKE_MATCH_3}")
      set(_enum "${CMAKE_MATCH_4}")
      if(_c GREATER_EQUAL 64)
        set(_key "${_c}_${_l}_${_tag}")
      else()
        set(_key "${_c}_all_${_tag}")
      endif()
      if(NOT DEFINED _fg_width_${_key})
        list(APPEND _first_keys "${_key}")
        set(_fg_width_${_key} "${_c}")
        set(_fg_tag_${_key} "${_tag}")
        set(_fg_enum_${_key} "${_enum}")
        set(_fg_degs_${_key})
      endif()
      list(APPEND _fg_degs_${_key} "${_l}")
    elseif(_line MATCHES
           "^DPA4C_BISPECTRUM_BLOCK\\(([0-9]+),[ \t]*([0-9]+)\\)$")
      set(_c "${CMAKE_MATCH_1}")
      set(_l "${CMAKE_MATCH_2}")
      if(_c GREATER_EQUAL 64)
        set(_key "${_c}_${_l}")
      else()
        set(_key "${_c}_all")
      endif()
      if(NOT DEFINED _bg_width_${_key})
        list(APPEND _block_keys "${_key}")
        set(_bg_width_${_key} "${_c}")
        set(_bg_degs_${_key})
      endif()
      list(APPEND _bg_degs_${_key} "${_l}")
    endif()
  endforeach()

  # Serialize grouped shard specs as pipe-delimited records so callers receive
  # clean lists without dynamic variable families.
  set(_first_specs)
  foreach(_key IN LISTS _first_keys)
    string(JOIN "," _degs_csv ${_fg_degs_${_key}})
    list(
      APPEND _first_specs
      "${_fg_width_${_key}}|${_fg_tag_${_key}}|${_fg_enum_${_key}}|${_degs_csv}"
    )
  endforeach()

  set(_block_specs)
  foreach(_key IN LISTS _block_keys)
    string(JOIN "," _degs_csv ${_bg_degs_${_key}})
    list(APPEND _block_specs "${_bg_width_${_key}}|${_degs_csv}")
  endforeach()

  set(${first_specs_out}
      "${_first_specs}"
      PARENT_SCOPE)
  set(${block_specs_out}
      "${_block_specs}"
      PARENT_SCOPE)
endfunction()

function(_deepmd_dpa4c_generate_first_shards gen_dir common_headers first_specs
         out_var)
  set(DPA4C_KERNEL_HEADER
      "${CMAKE_CURRENT_SOURCE_DIR}/dpa4c/graph_compress_kernel.cuh")
  set(_shards)
  foreach(_spec IN LISTS first_specs)
    string(REPLACE "|" ";" _parts "${_spec}")
    list(GET _parts 0 _width)
    list(GET _parts 1 _tag)
    list(GET _parts 2 _layout)
    list(GET _parts 3 _degs_csv)
    string(REPLACE "," ";" _degs "${_degs_csv}")
    if("${_tag}" STREQUAL "none")
      set(_suffix "")
    else()
      set(_suffix "_spin_${_tag}")
    endif()
    set(_group "")
    set(DPA4C_SHARD_INSTANTIATIONS "")
    foreach(_lmax IN LISTS _degs)
      string(APPEND _group "${_lmax}")
      foreach(_dir IN ITEMS forward backward)
        string(
          APPEND DPA4C_SHARD_INSTANTIATIONS
          "template void launch_${_dir}<${_width}, ${_lmax}, ${_layout}>(\n"
          "    const Arguments& arguments, cudaStream_t stream);\n")
      endforeach()
      string(
        APPEND
        DPA4C_SHARD_INSTANTIATIONS
        "template void launch_first_stage<${_width}, ${_lmax}, ${_layout}>(\n"
        "    FirstStage stage, const Arguments& arguments,\n"
        "    cudaStream_t stream);\n")
    endforeach()
    set(_shard "${gen_dir}/c${_width}_l${_group}${_suffix}.cu")
    deepmd_cuda_shard(
      "${_shard}"
      "${DPA4C_KERNEL_HEADER}"
      "namespace deepmd_dpa4c {\n${DPA4C_SHARD_INSTANTIATIONS}}  // namespace deepmd_dpa4c"
    )
    set_property(
      SOURCE "${_shard}"
      APPEND
      PROPERTY OBJECT_DEPENDS ${common_headers} "${DPA4C_KERNEL_HEADER}"
               "${CMAKE_CURRENT_SOURCE_DIR}/dpa4c/row_scan.cuh")
    list(APPEND _shards "${_shard}")
  endforeach()
  set(${out_var}
      "${_shards}"
      PARENT_SCOPE)
endfunction()

function(_deepmd_dpa4c_generate_block_shards gen_dir common_headers block_specs
         out_var)
  set(DPA4C_KERNEL_HEADER "${CMAKE_CURRENT_SOURCE_DIR}/dpa4c/block_kernel.cuh")
  set(_shards)
  foreach(_spec IN LISTS block_specs)
    string(REPLACE "|" ";" _parts "${_spec}")
    list(GET _parts 0 _width)
    list(GET _parts 1 _degs_csv)
    string(REPLACE "," ";" _degs "${_degs_csv}")
    set(_group "")
    set(DPA4C_SHARD_INSTANTIATIONS "")
    foreach(_lmax IN LISTS _degs)
      string(APPEND _group "${_lmax}")
      string(
        APPEND
        DPA4C_SHARD_INSTANTIATIONS
        "template void launch_block<${_width}, ${_lmax}>(\n"
        "    BlockStage stage, const BlockArguments& arguments,\n"
        "    cudaStream_t stream);\n")
    endforeach()
    set(_shard "${gen_dir}/c${_width}_l${_group}_block.cu")
    deepmd_cuda_shard(
      "${_shard}"
      "${DPA4C_KERNEL_HEADER}"
      "namespace deepmd_dpa4c {\n${DPA4C_SHARD_INSTANTIATIONS}}  // namespace deepmd_dpa4c"
    )
    set_property(
      SOURCE "${_shard}"
      APPEND
      PROPERTY OBJECT_DEPENDS ${common_headers} "${DPA4C_KERNEL_HEADER}"
               "${CMAKE_CURRENT_SOURCE_DIR}/simt_gemm.cuh")
    list(APPEND _shards "${_shard}")
  endforeach()
  set(${out_var}
      "${_shards}"
      PARENT_SCOPE)
endfunction()

function(deepmd_add_dpa4c_cuda_sources out_var)
  set(_shapes_def "${CMAKE_CURRENT_SOURCE_DIR}/dpa4c/kernel_shapes.def")
  set_property(
    DIRECTORY
    APPEND
    PROPERTY CMAKE_CONFIGURE_DEPENDS "${_shapes_def}")

  set(_common_headers
      "${_shapes_def}"
      "${CMAKE_CURRENT_SOURCE_DIR}/dpa4c/graph_compress.cuh"
      "${CMAKE_CURRENT_SOURCE_DIR}/pair_potential.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/dpa4c/graph_compress_launch.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/dpa4c/block_launch.h")
  set_property(
    SOURCE dpa4c/graph_compress.cu
    APPEND
    PROPERTY OBJECT_DEPENDS
             ${_common_headers}
             "${CMAKE_SOURCE_DIR}/lib/include/local_node_extent.h"
             "${CMAKE_CURRENT_SOURCE_DIR}/node_type_summary.h"
             "${CMAKE_CURRENT_SOURCE_DIR}/border_exchange.h"
             "${CMAKE_CURRENT_SOURCE_DIR}/canonical_index.h"
             "${CMAKE_CURRENT_SOURCE_DIR}/communicator.h"
             "${CMAKE_CURRENT_SOURCE_DIR}/graph_ops.h"
             "${CMAKE_CURRENT_SOURCE_DIR}/fitting_plan.h"
             "${CMAKE_CURRENT_SOURCE_DIR}/long_range/charge_sum.h"
             "${CMAKE_CURRENT_SOURCE_DIR}/long_range/domain_exchange.h")

  set(_gen_dir "${CMAKE_CURRENT_BINARY_DIR}/dpa4c")
  file(MAKE_DIRECTORY "${_gen_dir}")

  _deepmd_dpa4c_parse_shapes("${_shapes_def}" _first_specs _block_specs)
  _deepmd_dpa4c_generate_first_shards("${_gen_dir}" "${_common_headers}"
                                      "${_first_specs}" _first_shards)
  _deepmd_dpa4c_generate_block_shards("${_gen_dir}" "${_common_headers}"
                                      "${_block_specs}" _block_shards)
  set(_dpa4c_cuda_srcs dpa4c/graph_compress.cu ${_first_shards}
                       ${_block_shards})
  # Compressed DPA4C inference kernels use --use_fast_math; double-precision
  # reductions and fmaxf bounds in the host/driver bindings remain unaffected.
  set_property(
    SOURCE ${_dpa4c_cuda_srcs}
    APPEND
    PROPERTY COMPILE_OPTIONS "--use_fast_math")

  set(_srcs "${${out_var}}")
  list(APPEND _srcs ${_dpa4c_cuda_srcs})
  set(${out_var}
      "${_srcs}"
      PARENT_SCOPE)
endfunction()
