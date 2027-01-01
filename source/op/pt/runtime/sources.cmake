# SPDX-License-Identifier: LGPL-3.0-or-later

target_sources(deepmd_op_pt PRIVATE runtime/allocator_policy.cc)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  # The SDK and wheel can install separate copies of this MODULE. A stable
  # SONAME allows either loader to find a copy already open with RTLD_LOCAL.
  target_sources(deepmd_op_pt PRIVATE runtime/library_identity.cc)
  target_link_options(
    deepmd_op_pt PRIVATE "LINKER:-soname,$<TARGET_FILE_NAME:deepmd_op_pt>"
    "LINKER:--build-id=sha1")
endif()
if(DEEPMD_PT_CUDA)
  target_sources(
    deepmd_op_pt PRIVATE runtime/cuda_graph_workspace.cc
                         runtime/graph_session.cc runtime/species_tables.cc)
endif()
