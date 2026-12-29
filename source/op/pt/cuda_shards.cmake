# SPDX-License-Identifier: LGPL-3.0-or-later

# A declaration group forms one independent nvcc translation unit.
function(deepmd_cuda_shard output header declarations)
  file(
    CONFIGURE
    OUTPUT
    "${output}"
    CONTENT
    "// SPDX-License-Identifier: LGPL-3.0-or-later\n#include \"@header@\"\n\n@declarations@\n"
    @ONLY)
endfunction()
