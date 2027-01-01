# SPDX-License-Identifier: LGPL-3.0-or-later

find_package(DeePMD CONFIG REQUIRED)
if(DEEPMD_NATIVE STREQUAL "nv")
  find_package(CUDAToolkit REQUIRED)
endif()
