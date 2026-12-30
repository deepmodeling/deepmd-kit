add_library(
  ${LIB_DEEPMD_OP} MODULE
  custom_op.cc
  descrpt.cc
  descrpt_se_a_ef.cc
  descrpt_se_a_ef_para.cc
  descrpt_se_a_ef_vert.cc
  descrpt_se_a_mask.cc
  ewald_recp.cc
  gelu_multi_device.cc
  map_aparam.cc
  pair_tab.cc
  pairwise.cc
  prod_env_mat_multi_device.cc
  prod_force.cc
  prod_force_multi_device.cc
  prod_force_se_a_mask.cc
  prod_virial.cc
  prod_virial_multi_device.cc
  soft_min.cc
  soft_min_force.cc
  soft_min_virial.cc
  tabulate_multi_device.cc
  unaggregated_grad.cc
  optimizer/parallel.cc
  add_flt_nvnmd.cc
  copy_flt_nvnmd.cc
  dotmul_flt_nvnmd.cc
  flt_nvnmd.cc
  map_flt_nvnmd.cc
  matmul_fitnet_nvnmd.cc
  matmul_flt2fix_nvnmd.cc
  matmul_flt_nvnmd.cc
  mul_flt_nvnmd.cc
  prod_env_mat_multi_device_nvnmd.cc
  quantize_nvnmd.cc
  tanh4_flt_nvnmd.cc)

set(_tf_ops ${LIB_DEEPMD_OP})
if(BUILD_PY_IF)
  add_library(
    op_grads MODULE
    custom_op.cc
    prod_force_grad.cc
    prod_force_grad_multi_device.cc
    prod_force_se_a_mask_grad.cc
    prod_virial_grad.cc
    prod_virial_grad_multi_device.cc
    soft_min_force_grad.cc
    soft_min_virial_grad.cc)
  list(APPEND _tf_ops op_grads)
endif()

if(APPLE)
  set(_tf_rpath "@loader_path")
else()
  set(_tf_rpath "$ORIGIN")
endif()
if(SKBUILD)
  list(APPEND _tf_rpath "${_tf_rpath}/../../tensorflow")
endif()
foreach(target IN LISTS _tf_ops)
  deepmd_target_defaults(${target} OPENMP)
  target_link_libraries(${target} PRIVATE ${LIB_DEEPMD}
                                          TensorFlow::tensorflow_framework)
  target_precompile_headers(${target} PRIVATE custom_op.h)
  set_target_properties(${target} PROPERTIES INSTALL_RPATH "${_tf_rpath}")
endforeach()

if(NOT SKBUILD OR DEEPMD_INSTALL_SDK)
  set_property(
    TARGET ${LIB_DEEPMD_OP}
    APPEND
    PROPERTY INSTALL_RPATH "${TensorFlowFramework_LIBRARY_PATH}")
endif()
deepmd_install_runtime(${LIB_DEEPMD_OP})
if(BUILD_PY_IF)
  install(
    TARGETS op_grads
    DESTINATION deepmd/lib
    COMPONENT python)
endif()
