// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/core/Tensor.h>

#include <functional>

namespace deepmd::long_range::pme {

// Track the meshes of a scalar charge projection. The callback binds the
// current transforms and reports whether the preceding launches still fit.
std::function<bool(const at::Tensor&)> charge_meshes(double spacing,
                                                     int64_t order);

}  // namespace deepmd::long_range::pme
