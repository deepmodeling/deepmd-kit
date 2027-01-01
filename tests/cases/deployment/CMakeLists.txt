# Deployments are inputs to the test executables, never to the SDK itself. A
# generated archive and its reference arrays belong to a single command.
find_package(Python ${DEEPMD_PYTHON_VERSION} REQUIRED COMPONENTS Interpreter)
set(model_env
    "PYTHONOPTIMIZE=0"
    "DP_INTERFACE_PREC=high"
    "DEEPMD_TEST_MODEL_DIR=${DEEPMD_TEST_MODEL_DIR}"
    "DEEPMD_TEST_OP_LIBRARY=$<TARGET_FILE:deepmd_op_pt>"
    "DP_VARIANT=${DP_VARIANT}"
    "CXX=${CMAKE_CXX_COMPILER}")
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  list(APPEND model_env --modify
       "LD_LIBRARY_PATH=path_list_prepend:$<TARGET_FILE_DIR:deepmd>")
endif()
if(DEEPMD_TEST_LSAN)
  execute_process(
    COMMAND "${CMAKE_CXX_COMPILER}" -print-file-name=liblsan.so
    OUTPUT_VARIABLE lsan
    OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
  if(NOT IS_ABSOLUTE "${lsan}" OR NOT EXISTS "${lsan}")
    message(FATAL_ERROR "Cannot locate liblsan.so for ${CMAKE_CXX_COMPILER}")
  endif()
  list(APPEND model_env "LD_PRELOAD=${lsan}" LSAN_OPTIONS=detect_leaks=0
       DP_GEN_UNDER_SANITIZER=lsan)
endif()

# CTest may select either API alone or an individual host client. Serialize
# invocations of the build tool, leaving independent exports parallel within it.
function(deepmd_model_fixture target)
  add_test(NAME generate_models_${target}
           COMMAND "${CMAKE_COMMAND}" --build "${PROJECT_BINARY_DIR}" --config
                   "$<CONFIG>" --target ${target})
  set_tests_properties(
    generate_models_${target} PROPERTIES FIXTURES_SETUP ${target} RESOURCE_LOCK
                                         model_generation)
endfunction()

add_custom_target(deepmd_test_models)
add_custom_target(runUnitTests_c_models)
add_custom_target(runUnitTests_cc_models)
if(DEEPMD_PT_CUDA)
  add_custom_target(deepmd_test_models_kokkos)
endif()

# Each export loads Torch and launches its own compiler processes. Limit
# concurrent exports independently of native compilation parallelism.
if(CMAKE_GENERATOR MATCHES "Ninja")
  set_property(GLOBAL APPEND PROPERTY JOB_POOLS deepmd_generators=3)
  set(generator_pool JOB_POOL deepmd_generators)
endif()

set(package "${DEEPMD_PYTHON_SOURCE_DIR}/deepmd")
file(
  GLOB_RECURSE
  generator_sources
  CONFIGURE_DEPENDS
  "${package}/config/*.py"
  "${package}/data/*.py"
  "${package}/dpmodel/*.py"
  "${package}/execution/*.py"
  "${package}/export/*.py"
  "${package}/files/*.py"
  "${package}/infer/*.py"
  "${package}/pretrained/*.py")
list(
  APPEND
  generator_sources
  "${package}/__init__.py"
  "${package}/__about__.py"
  "${package}/build_info.py"
  "${package}/cache.py"
  "${package}/citation.py"
  "${package}/components.py"
  "${package}/resources.py"
  "${test_cases}/paths.py"
  "${test_cases}/data/water.py"
  expected.py
  generators/gen_common.py)

set(dpa4_quadrature "${package}/dpmodel/math/lebedev_rules.npz"
                    "${package}/dpmodel/math/sphere_product_rules.npz")

function(deepmd_test_model name)
  cmake_parse_arguments(PARSE_ARGV 1 model "" "SCRIPT"
                        "ARGS;INPUTS;REQUIRES;OUTPUTS;PAIRS;SUITES")
  if(NOT model_SCRIPT)
    set(model_SCRIPT "${name}")
  endif()
  set(outputs ${model_OUTPUTS})
  foreach(stem IN LISTS model_PAIRS)
    list(APPEND outputs "${stem}.pt2" "${stem}.expected")
  endforeach()
  if(NOT model_SUITES STREQUAL "kokkos")
    set(test_files
        ${test_files} ${outputs}
        PARENT_SCOPE)
  endif()
  list(TRANSFORM outputs PREPEND "${DEEPMD_TEST_MODEL_DIR}/")
  set(${name}_outputs
      ${outputs}
      PARENT_SCOPE)
  foreach(producer IN LISTS model_REQUIRES)
    list(APPEND model_INPUTS ${${producer}_outputs})
  endforeach()

  # A failed numerical comparison must invalidate files already written by the
  # generator. The completion stamp is created only after all checks pass.
  set(stamp "${CMAKE_CURRENT_BINARY_DIR}/${name}.stamp")
  add_custom_command(
    OUTPUT "${stamp}" ${outputs}
    COMMAND "${CMAKE_COMMAND}" -E rm -f "${stamp}"
    COMMAND
      "${CMAKE_COMMAND}" -E env ${model_env} -- "${Python_EXECUTABLE}" -B -u -m
      tests.cases.deployment.generators.gen_${model_SCRIPT} ${model_ARGS}
    COMMAND "${CMAKE_COMMAND}" -E touch "${stamp}"
    DEPENDS deepmd_op_pt deepmd generators/gen_${model_SCRIPT}.py
            ${generator_sources} ${model_INPUTS}
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
    COMMENT "Generating native test models: ${name}" ${generator_pool}
    VERBATIM)
  set(target deepmd_test_model_${name})
  add_custom_target(${target} DEPENDS "${stamp}" ${outputs})
  foreach(producer IN LISTS model_REQUIRES)
    add_dependencies(${target} deepmd_test_model_${producer})
  endforeach()
  foreach(suite IN LISTS model_SUITES)
    if(suite STREQUAL "kokkos")
      if(DEEPMD_PT_CUDA)
        add_dependencies(deepmd_test_models_kokkos ${target})
      endif()
    elseif(suite STREQUAL "lammps")
      add_dependencies(deepmd_test_models ${target})
    else()
      add_dependencies(runUnitTests_${suite}_models ${target})
    endif()
  endforeach()
endfunction()

deepmd_test_model(
  sea
  SUITES
  c
  cc
  INPUTS
  case.py
  inputs/deeppot_sea.json
  expected/deeppot-testcase.json
  OUTPUTS
  deeppot_sea.expected
  deeppot_sea.pt2
  deeppot_sea_no_atomic_virial.pt2)
deepmd_test_model(
  tensor
  SUITES
  c
  cc
  INPUTS
  "${test_cases}/reference/tensor/dipole.json"
  "${test_cases}/reference/tensor/polar.json"
  OUTPUTS
  deeptensor_dipole.pt2
  deeptensor_polar.pt2)
deepmd_test_model(
  fparam_aparam
  SUITES
  c
  cc
  INPUTS
  inputs/fparam_aparam.json
  expected/inference_reference.json
  OUTPUTS
  fparam_aparam.pt2
  PAIRS
  fparam_aparam_default)
deepmd_test_model(
  model_devi
  SUITES
  c
  cc
  INPUTS
  "${test_cases}/data/deviation.py"
  OUTPUTS
  model_devi_md0.pt2
  model_devi_md1.pt2
  model_devi.expected)
deepmd_test_model(
  dpa1
  SUITES
  c
  cc
  INPUTS
  "${test_cases}/models/dpa1.py"
  expected/inference_reference.json
  OUTPUTS
  deeppot_dpa1_graph_bounded_ref.pt2
  PAIRS
  deeppot_dpa1
  deeppot_dpa1_graph
  deeppot_dpa1_graph_aparam)
deepmd_test_model(
  dpa1_pairexcl
  SUITES
  cc
  REQUIRES
  dpa1
  INPUTS
  generators/gen_dpa1.py
  expected/inference_reference.json
  OUTPUTS
  deeppot_dpa1_pairexcl_bounded.pt2
  PAIRS
  deeppot_dpa1_pairexcl_graph)

# AOTInductor's backward kernels for these two graphs cannot run under LSAN.
if(DEEPMD_TEST_LSAN)
  set(dpa2_args --base-only)
else()
  set(dpa2_graph deeppot_dpa2_graph)
  set(dpa2_archives deeppot_dpa2_graph_bounded_ref.pt2
                    deeppot_dpa2_graph_aparam.pt2)
  deepmd_test_model(
    dpa4
    SUITES
    cc
    kokkos
    INPUTS
    ${dpa4_quadrature}
    "${test_cases}/data/nio.py"
    "${test_cases}/models/dpa4.py"
    PAIRS
    deeppot_dpa4_graph)
endif()
deepmd_test_model(
  dpa2
  ARGS
  ${dpa2_args}
  SUITES
  cc
  INPUTS
  expected/inference_reference.json
  OUTPUTS
  ${dpa2_archives}
  PAIRS
  deeppot_dpa2
  ${dpa2_graph})
deepmd_test_model(
  dpa3
  SUITES
  cc
  INPUTS
  "${test_cases}/models/dpa3.py"
  expected/inference_reference.json
  OUTPUTS
  deeppot_dpa3_mpi.pt2
  deeppot_dpa3_mpi_fp32.pt2
  deeppot_dpa3_pairexcl_mpi.pt2
  PAIRS
  deeppot_dpa3)
deepmd_test_model(
  chg_spin
  SUITES
  c
  cc
  INPUTS
  "${test_cases}/models/dpa3.py"
  expected/inference_reference.json
  PAIRS
  chg_spin)
deepmd_test_model(
  spin_model_devi
  SCRIPT
  spin
  ARGS
  --task
  deviation
  SUITES
  c
  cc
  INPUTS
  inputs/deeppot_dpa_spin_md1.json
  OUTPUTS
  deeppot_dpa_spin_md1.pt2)
deepmd_test_model(
  spin_dpa3
  SUITES
  cc
  SCRIPT
  spin
  ARGS
  --task
  dpa3
  INPUTS
  inputs/deeppot_dpa3_spin.json
  OUTPUTS
  deeppot_dpa3_spin.pt2
  deeppot_dpa3_spin_mpi.pt2)
deepmd_test_model(
  spin
  SUITES
  c
  cc
  ARGS
  --task
  base
  INPUTS
  inputs/deeppot_dpa_spin.json
  expected/inference_reference.json
  PAIRS
  deeppot_dpa_spin)
deepmd_test_model(
  corrupt_with_comm
  SUITES
  cc
  REQUIRES
  dpa3
  spin_dpa3
  OUTPUTS
  deeppot_dpa3_mpi_corrupt_with_comm.pt2
  deeppot_dpa3_spin_mpi_corrupt_with_comm.pt2)

deepmd_test_model(
  dpa4_spin
  SUITES
  cc
  INPUTS
  ${dpa4_quadrature}
  "${test_cases}/data/nio.py"
  generators/native_spin.py
  "${test_cases}/models/dpa4.py"
  PAIRS
  deeppot_dpa4_spin_graph
  deeppot_dpa4_spin_pairexcl)
deepmd_test_model(
  dpa4_spin_chgspin
  SUITES
  cc
  INPUTS
  ${dpa4_quadrature}
  "${test_cases}/data/nio.py"
  generators/native_spin.py
  "${test_cases}/models/dpa4.py"
  PAIRS
  deeppot_dpa4_spin_chgspin)
deepmd_test_model(
  dpa4_zbl
  SUITES
  cc
  INPUTS
  ${dpa4_quadrature}
  "${test_cases}/reference/zbl.py"
  "${test_cases}/data/nio.py"
  "${test_cases}/models/dpa4.py"
  PAIRS
  deeppot_dpa4_zbl_graph)
deepmd_test_model(
  dpa4_spin_zbl
  SUITES
  cc
  INPUTS
  ${dpa4_quadrature}
  generators/gen_dpa4_zbl.py
  "${test_cases}/data/nio.py"
  generators/native_spin.py
  "${test_cases}/models/dpa4.py"
  "${test_cases}/reference/zbl.py"
  PAIRS
  deeppot_dpa4_spin_zbl_graph)
deepmd_test_model(
  dpa4c_spin_lmp
  SUITES
  lammps
  INPUTS
  ${dpa4_quadrature}
  "${test_cases}/models/dpa4c.py"
  "${test_cases}/data/nio.py"
  generators/native_spin.py
  OUTPUTS
  deeppot_dpa4c_spin_lmp.pt2
  deeppot_dpa4c_spin_lmp_params.pt2)
deepmd_test_model(
  dpa4c_long_range
  SUITES
  c
  cc
  INPUTS
  ${dpa4_quadrature}
  "${test_cases}/models/dpa4.py"
  ARGS
  --task
  graph
  OUTPUTS
  deeppot_dpa4c_long_range_periodic_mesh.expected
  PAIRS
  deeppot_dpa4c_long_range
  deeppot_dpa4_long_range
  deeppot_dpa4c_long_range_periodic
  deeppot_dpa4c_long_range_periodic_bridged
  deeppot_dpa4_long_range_periodic)
if(DEEPMD_PT_CUDA)
  deepmd_test_model(
    dpa4c_long_range_compressed
    SUITES
    cc
    kokkos
    SCRIPT
    dpa4c_long_range
    INPUTS
    ${dpa4_quadrature}
    "${test_cases}/models/dpa4.py"
    ARGS
    --task
    compressed
    PAIRS
    deeppot_dpa4c_long_range_compressed
    deeppot_dpa4c_long_range_periodic_compressed
    deeppot_dpa4c_long_range_periodic_bridged_compressed)
  deepmd_test_model(
    dpa4c_canonical
    SUITES
    c
    cc
    kokkos
    INPUTS
    ${dpa4_quadrature}
    "${test_cases}/models/parameters.py"
    PAIRS
    deeppot_dpa4c_canonical
    deeppot_dpa4c_canonical_spin
    deeppot_dpa4c_canonical_multiblock
    deeppot_dpa4c_canonical_spin_multiblock
    deeppot_dpa4_canonical
    deeppot_dpa4_canonical_spin)
  deepmd_test_model(
    dpa4c_spin
    SUITES
    cc
    INPUTS
    ${dpa4_quadrature}
    "${test_cases}/data/nio.py"
    generators/native_spin.py
    "${test_cases}/models/dpa4c.py"
    PAIRS
    deeppot_dpa4c_spin_graph)
  deepmd_test_model(
    dpa4c_spin_lmp_kokkos
    SUITES
    kokkos
    INPUTS
    ${dpa4_quadrature}
    "${test_cases}/models/dpa4c.py"
    OUTPUTS
    deeppot_dpa4c_spin_lmp_kokkos.pt2)
endif()

add_dependencies(deepmd_test_models runUnitTests_c_models
                 runUnitTests_cc_models)
if(TARGET deepmd_nodejs)
  add_custom_target(deepmd_nodejs_fixture)
  add_dependencies(
    deepmd_nodejs_fixture deepmd_nodejs deepmd_runtime deepmd_test_model_sea
    deepmd_test_model_tensor deepmd_test_model_spin)
  deepmd_model_fixture(deepmd_nodejs_fixture)
endif()
deepmd_model_fixture(runUnitTests_c_models)
deepmd_model_fixture(runUnitTests_cc_models)
list(SORT test_files)
list(JOIN test_files "\n" manifest)
file(
  GENERATE
  OUTPUT "${PROJECT_BINARY_DIR}/tests/models.txt"
  CONTENT "${manifest}\n")
file(
  GENERATE
  OUTPUT "${PROJECT_BINARY_DIR}/tests/model_dir.txt"
  CONTENT "${DEEPMD_TEST_MODEL_DIR}\n")
