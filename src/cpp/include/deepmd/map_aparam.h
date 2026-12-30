// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

namespace deepmd {

/// Gather aparam[nall, numb_aparam] by nlist[nloc, nnei] into
/// output[nloc, nnei, numb_aparam]. Negative neighbor indices produce zeros.
template <typename FPTYPE>
void map_aparam_cpu(FPTYPE* output,
                    const FPTYPE* aparam,
                    const int* nlist,
                    const int& nloc,
                    const int& nnei,
                    const int& numb_aparam);

}  // namespace deepmd
