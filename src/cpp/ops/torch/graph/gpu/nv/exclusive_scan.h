// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/ATen.h>

namespace deepmd::graph {

// Scan contiguous integer counts into offsets with a terminal total.
// Batch offsets use int32. Edge offsets and optional statistics use int64.
// The caller selects the CUDA device and owns the output tensors.
void exclusive_scan(const at::Tensor& counts,
                    const at::Tensor& offsets,
                    const at::Tensor& total = {},
                    const at::Tensor& maximum = {});

}  // namespace deepmd::graph
