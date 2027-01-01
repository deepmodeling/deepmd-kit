// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Operator schemas of the compressed degree-wise DPA4C descriptor.
//
// The schemas are available on every build. The CPU and CUDA kernels
// register independently so callers can distinguish a missing operator
// library from a device without an implementation.
//
// Two schema families serve two graph forms. The generic one accepts a
// masked NeighborGraph in arbitrary edge order and takes the destination
// permutation alongside the row pointers. The canonical one is the compact
// deployment ABI: destination-major payload, identity permutation, no mask,
// and source indices only.
//
// The operators that close an energy-force evaluation -- the generic backward,
// the fused canonical energy-force, and the fused long-range energy-force --
// also evaluate an analytical pair potential when `pair_table` is not empty. It
// has one row of 16 floats per ordered type pair, as defined in
// pair_potential.h. The pair energy is the cubic Taylor remainder below the end
// radius, and zero from it on. Energy and radial slope need no saved state, so
// the edge scan that differentiates the descriptor produces both: it adds
// `pair_seed_i * dphi/dr / 2` to the radial cotangent of every edge of node
// `i` and accumulates `phi / 2` into the node energy (`pair_energy`, or the
// node energy of the fused operator, whose pair seed is its ownership mask).
//
// The fused canonical operator derives the ownership mask from `n_node` and
// `n_local` -- a node contributes energy when its type is real and it is among
// the leading `n_local` nodes of its frame -- and returns the frame energy, the
// masked node energy, the force, the frame virial, the per-atom virial, the
// magnetic force of a spin-conditioned descriptor (empty otherwise) and the
// mask itself. It computes the per-atom virial when it receives the source
// CSR; a two-entry placeholder in place of `source_row_ptr` and
// `source_order` declines it, which leaves it zero.
//
// A descriptor of several message-passing blocks passes the records of its
// further blocks as `blocks`, one row per block in the layout of
// deepmd.execution.kernels.dpa4c.attention, and may pass their cutoffs in Å
// as `block_rcut`, one per record, none above the one before or above `rcut`:
// a further block of a smaller cutoff than the block before then scans the
// edges inside it alone, and without them every further block scans the edges
// of the first. A descriptor of one block passes none or an empty matrix, and
// no cutoffs. A node set of a decomposed domain that holds halo
// rows after its owned rows passes their border plan, `halo_send`,
// `halo_swaps` and `communicator` (comm/border_exchange.h), with
// which the operator refreshes the features of the halo rows that the
// further blocks read; it then evaluates the owned rows alone.
//
// The long-range operator predicts one latent charge per owned real atom.
// It accepts spin-free descriptors and omits the magnetic-force output.
// The charge network uses the energy fitting layout with a per-type
// charge_bias. Its field inputs follow deepmd::latent_charge_sum.
//
// Single-type and eligible slotted scans use the low-rank table and expansion
// together. Both tensors are empty when the descriptor has no such basis.

// Every schema carries the contact clamp of a bridged descriptor as the data
// edge of every ordered type pair in Å, `contact_edges`, flattened from the
// ((T + 1), (T + 1)) table in row `center * (T + 1) + neighbor`, together with
// the inner fraction `contact_inner` of the clamp, in (0, 1). Below its edge a
// pair is read at a separation that is frozen at and below `contact_inner`
// times the edge. An empty `contact_edges` denotes a descriptor without a
// clamp, and `contact_inner` is then unused.

#include <torch/library.h>

#include <string>

#include "ops/registration.h"

void deepmd::define_dpa4c(torch::Library& library) {
  library.def(
      "dpa4c_frames(Tensor[] inputs, Tensor[] state, str[] names) -> Tensor[]");
  const std::string model =
      "Tensor table, Tensor basis_table, Tensor basis_matrix, Tensor "
      "pair_film, "
      "Tensor pair_mixing, Tensor type_embedding, Tensor readout_matrices, "
      "Tensor coupling_meta, Tensor coupling_entry, Tensor coupling_value, "
      "Tensor output_mean, Tensor output_inv_std, Tensor spin, Tensor "
      "spin_pair, "
      "Tensor spin_type, Tensor contact_edges, ";
  const std::string parameters =
      "int lmax, float table_stride, float table_max, float rcut, float eps, "
      "float degree_floor, float contact_inner, ";
  const std::string graph =
      "Tensor edge_vec, Tensor edge_index, Tensor edge_mask, "
      "Tensor destination_order, Tensor destination_row_ptr, Tensor atype, " +
      model + "bool canonical, " + parameters;
  const std::string canonical =
      "Tensor edge_vec, Tensor source, Tensor destination_row_ptr, Tensor "
      "atype, " +
      model + parameters;
  const std::string fitting =
      "Tensor edge_vec, Tensor source, Tensor destination_row_ptr, "
      "Tensor source_row_ptr, Tensor source_order, Tensor n_node, Tensor "
      "n_local, "
      "Tensor atype, " +
      model + parameters +
      "Tensor[] ws, Tensor[] bs, int[] resnets, Tensor w_head, Tensor b_head, "
      "Tensor bias_atom_e, int act, int tile, ";

  library.def(
      ("dpa4c_graph_compress(" + graph +
       "Tensor[]? split_tensors=None) -> (Tensor descriptor, Tensor state)")
          .c_str());
  library.def(
      ("dpa4c_graph_compress_backward(Tensor descriptor_gradient, Tensor "
       "state, " +
       graph +
       "Tensor pair_table, Tensor pair_seed, Tensor[]? split_tensors=None) "
       "-> (Tensor edge_gradient, Tensor spin_gradient, Tensor "
       "edge_spin_gradient, "
       "Tensor pair_energy)")
          .c_str());
  library.def(
      ("dpa4c_canonical_compress(" + canonical +
       "Tensor[]? split_tensors=None) -> (Tensor descriptor, Tensor state)")
          .c_str());
  library.def(("dpa4c_canonical_compress_backward(Tensor descriptor_gradient, "
               "Tensor state, " +
               canonical +
               "Tensor[]? split_tensors=None) "
               "-> (Tensor edge_gradient, Tensor spin_gradient, Tensor "
               "edge_spin_gradient)")
                  .c_str());
  library.def(("dpa4c_canonical_compress_backward_inplace("
               "Tensor descriptor_gradient, Tensor(a!) state, " +
               canonical +
               "Tensor[]? split_tensors=None) "
               "-> (Tensor edge_gradient, Tensor spin_gradient, Tensor "
               "edge_spin_gradient)")
                  .c_str());
  library.def(
      ("dpa4c_canonical_compress_energy_force(" + fitting +
       "Tensor pair_table, int[]? fitting_routes=None, Tensor? blocks=None, "
       "Tensor? halo_send=None, Tensor? halo_swaps=None, Tensor? "
       "communicator=None, "
       "float[]? block_rcut=None, Tensor[]? split_tensors=None) "
       "-> (Tensor energy, Tensor atom_energy, Tensor force, Tensor virial, "
       "Tensor atom_virial, Tensor force_mag, Tensor mask)")
          .c_str());
  library.def(
      ("dpa4c_canonical_compress_long_range_energy_force(" + fitting +
       "Tensor[] charge_ws, Tensor[] charge_bs, int[] charge_resnets, "
       "Tensor charge_w_head, Tensor charge_b_head, Tensor charge_bias, "
       "int charge_act, Tensor coord, Tensor total_charge, Tensor? box, "
       "Tensor coefficient, Tensor communicator, int kernel, int channel, "
       "float prefactor, int order, float spacing, int[]? fitting_routes=None, "
       "int[]? charge_fitting_routes=None, Tensor? blocks=None, Tensor? "
       "halo_send=None, "
       "Tensor? halo_swaps=None, float[]? block_rcut=None, Tensor? "
       "pair_table=None, "
       "Tensor[]? split_tensors=None) "
       "-> (Tensor energy, Tensor atom_energy, Tensor force, Tensor virial, "
       "Tensor atom_virial, Tensor mask)")
          .c_str());
}
