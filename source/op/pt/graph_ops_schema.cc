// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Operator schemas of the descriptor-agnostic graph-lower operators.
//
// The schemas are declared here, unconditionally, while each device registers
// its own kernels: the CUDA half compiles only against a CUDA-enabled PyTorch
// (graph_fitting.cu, edge_force_virial.cu), the CPU half always
// (graph_fitting_cpu.cc, edge_force_virial_cpu.cc). Declaring a schema beside
// one of the two would make the operator disappear entirely whenever that
// half is absent, and the Python front end could no longer distinguish
// "library not loaded" from "this device has no kernel".

#include <torch/library.h>

TORCH_LIBRARY_FRAGMENT(deepmd, library) {
  library.def(
      "nv_matrix_to_canonical_into(Tensor positions, Tensor batch_idx, "
      "Tensor matrix, Tensor counts, Tensor? shifts, Tensor? cell, Tensor? "
      "pbc, "
      "Tensor types, Tensor? keep, float cutoff, Tensor(a!) row, Tensor(b!) "
      "source, "
      "Tensor(c!) vectors, Tensor(d!) total, Tensor(e!)? dst, Tensor(f!)? "
      "mask, "
      "Tensor(g!)? src_row, Tensor(h!)? order) -> ()");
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
  library.def(
      "build_graph_csr(Tensor edge_index, SymInt node_count, "
      "SymInt valid_edge_count) -> "
      "(Tensor destination_order, Tensor destination_row_ptr, "
      "Tensor source_order, Tensor source_row_ptr)");
  library.def(
      "edge_force_virial(Tensor edge_gradient, Tensor edge_vec, "
      "Tensor edge_index, Tensor edge_mask, Tensor destination_order, "
      "Tensor destination_row_ptr, Tensor source_order, Tensor source_row_ptr, "
      "Tensor n_node_per_frame, Tensor edge_spin_gradient, "
      "SymInt node_capacity, bool want_atom_virial) -> "
      "(Tensor force, Tensor atom_virial, Tensor virial, "
      "Tensor magnetic_force)");
  library.def(
      "canonical_edge_force_virial(Tensor edge_gradient, Tensor edge_vec, "
      "Tensor destination_row_ptr, Tensor source_row_ptr, "
      "Tensor source_order, Tensor n_node_per_frame, "
      "Tensor edge_spin_gradient, SymInt node_capacity, "
      "bool want_atom_virial) -> "
      "(Tensor force, Tensor atom_virial, Tensor virial, "
      "Tensor magnetic_force)");
  library.def(
      "frame_scalar_sum(Tensor node_scalar, Tensor n_node_per_frame) "
      "-> Tensor");
  library.def(
      "contact_record(Tensor distance, Tensor center, Tensor neighbor, "
      "Tensor mask, Tensor frame, Tensor start, Tensor contacts, "
      "float bin_scale) -> Tensor");
  library.def(
      "contact_record.graph(Tensor edge_vec, Tensor edge_index, Tensor atype, "
      "Tensor mask, Tensor node_frame, Tensor start, Tensor contacts, "
      "float bin_scale) -> Tensor");
  library.def(
      "verlet_displacements(Tensor coord, Tensor? cell, Tensor center, "
      "Tensor source, Tensor shift, Tensor ptr, float cutoff, ScalarType "
      "dtype) -> "
      "(Tensor vectors, Tensor keep)");
  library.def(
      "ragged_nv_prep_and_count(Tensor coord, Tensor atype, Tensor n_node, "
      "Tensor? cell, float rcut, bool write_wrap, int cell_list_threshold=0) "
      "-> "
      "(Tensor meta, Tensor batch_idx, Tensor batch_ptr, Tensor coord_norm, "
      "Tensor wrap_shift, Tensor shift_range, Tensor num_half_shifts, "
      "Tensor cell_bound, Tensor row_ptr)");
  library.def(
      "ragged_nv_fill_native(Tensor coord_norm, Tensor batch_idx, "
      "Tensor batch_ptr, Tensor? cell, Tensor? shift_range, "
      "Tensor? cell_bound, Tensor row_ptr, float rcut, int e_valid, "
      "bool write_grad_meta, bool square_in_double=False) -> "
      "(Tensor edge_index, Tensor edge_vec, Tensor edge_mask, "
      "Tensor shift, Tensor edge_frame)");
  library.def(
      "ragged_nv_scan_num_neighbors(Tensor num_neighbors) -> "
      "(Tensor row_ptr, int max_found, int e_valid)");
  library.def(
      "ragged_nv_decode_matrix(Tensor neighbor_matrix, Tensor num_neighbors, "
      "Tensor? shifts, Tensor row_ptr, Tensor coord_norm, Tensor? cell, "
      "Tensor batch_idx, int e_valid, bool write_grad_meta) -> "
      "(Tensor edge_index, Tensor edge_vec, Tensor edge_mask, "
      "Tensor shift, Tensor edge_frame)");
}

// The force and virial assembly runs downstream of the energy backward and
// carries no gradient of its own, on either device. The ragged NV neighbor
// search runs on detached coordinates and reconstructs differentiable edge
// vectors in PyTorch when gradients are required.
TORCH_LIBRARY_IMPL(deepmd, Autograd, library) {
  library.impl("edge_force_virial", torch::CppFunction::makeFallthrough());
  library.impl("canonical_edge_force_virial",
               torch::CppFunction::makeFallthrough());
  library.impl("frame_scalar_sum", torch::CppFunction::makeFallthrough());
  library.impl("nv_matrix_to_canonical_into",
               torch::CppFunction::makeFallthrough());
  library.impl("verlet_displacements", torch::CppFunction::makeFallthrough());
  library.impl("ragged_nv_prep_and_count",
               torch::CppFunction::makeFallthrough());
  library.impl("ragged_nv_fill_native", torch::CppFunction::makeFallthrough());
  library.impl("ragged_nv_scan_num_neighbors",
               torch::CppFunction::makeFallthrough());
  library.impl("ragged_nv_decode_matrix",
               torch::CppFunction::makeFallthrough());
}
