// SPDX-License-Identifier: LGPL-3.0-or-later

#include <torch/library.h>

// Device-specific implementations register against these shared schemas.
TORCH_LIBRARY_FRAGMENT(deepmd, library) {
  library.def(
      "graph_fitting(Tensor x, Tensor atype, Tensor[] ws, Tensor[] bs, "
      "int[] resnets, Tensor w_head, Tensor b_head, Tensor bias_atom_e, "
      "int act) -> (Tensor e, Tensor saved)");
  library.def(
      "graph_fitting_backward(Tensor d_e, Tensor saved, Tensor[] ws, "
      "Tensor[] bs, int[] resnets, Tensor w_head, int act) -> Tensor");
  library.def(
      "graph_fitting_prepare(Tensor[] weights, int products, bool gated=False) "
      "-> Tensor");
  library.def(
      "graph_fitting_energy_gradient(Tensor(a!) x, Tensor atype, "
      "Tensor[] ws, Tensor[] bs, int[] resnets, Tensor w_head, "
      "Tensor b_head, Tensor bias_atom_e, int act, Tensor seed, int tile, "
      "int products=0, Tensor? packed_weights=None) -> Tensor");
}
