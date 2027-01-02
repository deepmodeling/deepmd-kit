// SPDX-License-Identifier: LGPL-3.0-or-later

#include <torch/library.h>

#include "ops/registration/operators.h"

// Device-specific implementations register against these shared schemas.
void deepmd::define_fitting(torch::Library& library) {
  library.def(
      "graph_fitting(Tensor x, Tensor atype, Tensor[] ws, Tensor[] bs, "
      "int[] resnets, Tensor w_head, Tensor b_head, Tensor bias_atom_e, "
      "int act) -> (Tensor e, Tensor saved)");
  library.def(
      "graph_fitting_backward(Tensor d_e, Tensor saved, Tensor[] ws, "
      "Tensor[] bs, int[] resnets, Tensor w_head, int act) -> Tensor");
  library.def(
      "graph_fitting_energy_gradient(Tensor(a!) x, Tensor atype, "
      "Tensor[] ws, Tensor[] bs, int[] resnets, Tensor w_head, "
      "Tensor b_head, Tensor bias_atom_e, int act, Tensor seed, int tile) "
      "-> Tensor");
}
