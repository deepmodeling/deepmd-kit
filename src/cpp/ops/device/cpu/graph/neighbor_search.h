// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <torch/types.h>

#include <tuple>

namespace deepmd {

std::tuple<torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor>
neighbor_graph(torch::Tensor coord,
               torch::Tensor cell,
               bool periodic,
               double rcut,
               at::ScalarType edge_dtype);

}  // namespace deepmd
