// SPDX-License-Identifier: LGPL-3.0-or-later
#include "model/VirtualSpinModel.h"

#include "graph/ranked.h"
#include "host/batch.h"
#include "host/frame.h"

namespace deepmd::runtime {

VirtualSpinModel::VirtualSpinModel(ModelPackage& package)
    : SpinModel(package),
      virtual_scale_(
          torch::tensor(session_.program.virtual_scale, torch::kFloat64)
              .to(session_.device)) {}

// The multihop site virial uses independently wrapped centers. Translating
// each source by the same lattice vector as its center leaves the selected
// edge vectors and the fixed-spin strain displacements unchanged.
template <typename T>
static void wrap_site_centers(RankedGraphTensorPack& graph,
                              const std::vector<T>& box,
                              int owned) {
  const auto options = graph.centers.options();
  const auto cell = torch::tensor(box, options).reshape({3, 3});
  // Antisymmetric face normals retain exact zeros even when the cross
  // product uses fused multiply-add. The common factor cancels.
  const auto left = at::roll(cell, {-1}, {0});
  const auto right = at::roll(cell, {1}, {0});
  const auto normals =
      at::linalg_cross(left, right) - at::linalg_cross(right, left);
  const auto inverse = normals.t() / cell[0].dot(normals[0]);
  const auto centers = graph.centers.narrow(0, owned, owned);
  const auto fractional = centers.matmul(inverse);
  const auto nearest = fractional.round();
  const double eps = centers.scalar_type() == at::kFloat
                         ? std::numeric_limits<float>::epsilon()
                         : std::numeric_limits<double>::epsilon();
  const auto scale = centers.abs().matmul(inverse.abs());
  const auto error = (8 * eps * scale).clamp_max(std::sqrt(eps));
  const auto shift = at::where((fractional - nearest).abs() <= error, nearest,
                               fractional.floor())
                         .matmul(cell);
  centers.sub_(shift);
  if (graph.sources.defined()) {
    const auto delta = torch::cat({at::zeros_like(shift), shift});
    graph.sources.sub_(delta.index_select(0, graph.edge_index.select(0, 1)));
  }
}

template <typename Frame, typename T>
Program& VirtualSpinModel::prepare_graph(
    std::vector<at::Tensor>& inputs,
    std::vector<T>& moments,
    Frame& frame,
    int count,
    const std::vector<int>& image_rows,
    const at::Tensor& index,
    const at::Tensor& source_ext,
    const at::Tensor& owners,
    const FrameInputs<T>& input,
    const std::vector<T>& aparam,
    const std::vector<at::Tensor>& comm,
    const std::vector<std::int64_t>* shift_rank) {
  const auto& program = session_.program;
  const auto device = index.device();
  const auto dtype = program.coord_dtype();
  // Selection uses displaced image coordinates in double precision. The
  // graph carries paired sites, while conditions and exchange use atoms.
  moments = gather_rows(input.spin, image_rows, image_rows.size(), 3);
  const auto extended_spin = cartesian_tensor(moments, device);
  const RankedGraph model{program, session_.pair_keep_table};
  auto graph = model.assemble(
      index, source_ext, cartesian_tensor(frame.coord, device),
      type_tensor(frame.types, frame.types.size(), device), count, frame.owned,
      shift_rank, extended_spin, virtual_scale_);
  if (program.virtual_site_wrap && !input.box.empty() && frame.owned > 0) {
    wrap_site_centers(graph, input.box, frame.owned);
  }
  graph.owner_index = owners;
  inputs = graph_inputs(
      graph, {extended_spin.narrow(0, 0, count).to(dtype),
              make_fparam_tensor(input.fparam, session_.default_fparam,
                                 session_.dfparam, device, dtype),
              make_aparam_tensor(aparam, frame.owned, count, session_.daparam,
                                 device, dtype),
              session_.condition_tensor(input.charge_spin)});
  return session_.prepare_graph(inputs, comm);
}

template <typename T>
void VirtualSpinModel::prepare_external(ExternalDomain<T>& domain,
                                        const FrameInputs<T>& input,
                                        bool) {
  auto& frame = domain.frame;
  domain.selected = &prepare_graph(
      domain.inputs, domain.moments, frame, domain.nodes, frame.original,
      topology_.index, topology_.images, topology_.owners, input, frame.aparam,
      domain.exchange.inputs(), nullptr);
}

template <typename T>
void VirtualSpinModel::compute_frame(FrameResults<T> output,
                                     const FrameInputs<T>& input) {
  const auto& [coord, atype, box, fparam, aparam, charge_spin, spin] = input;
  const auto& program = session_.program;
  const auto& device = session_.device;
  StandaloneFrame frame(coord, atype, box, program.ntypes, program.rcut,
                        program.bounded, spin.data(),
                        program.virtual_scale.data());
  std::vector<T> local_aparam;
  const auto& params =
      frame.local_field("aparam", aparam, session_.daparam, local_aparam);
  if (!frame.owned) {
    check_fparam_size(fparam, session_.default_fparam, session_.dfparam);
    return FrameOutputs::zero(atype.size(), output);
  }

  const auto [index, source_ext] = RankedGraph::upload(
      frame.skin(), device, frame.owned, frame.types.size());
  const auto owners = program.reads_owner
                          ? torch::arange(frame.owned, index.options())
                          : at::Tensor();
  std::vector<at::Tensor> inputs;
  std::vector<T> moments;
  auto& prog =
      prepare_graph(inputs, moments, frame, frame.owned, frame.mapping, index,
                    source_ext, owners, input, params, {}, &frame.shift_rank);
  const auto values = session_.run_prepared(prog, inputs);
  const FrameOutputs outputs{values, frame.owned, frame.owned};
  outputs.copy({frame.mapping, atype.size()}, output);
}

template class SpinModel<VirtualSpinModel>;

}  // namespace deepmd::runtime
