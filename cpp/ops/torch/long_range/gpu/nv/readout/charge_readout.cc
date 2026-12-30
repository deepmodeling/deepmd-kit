// SPDX-License-Identifier: LGPL-3.0-or-later
#include "charge_readout.h"

#include <tuple>
#include <utility>

#include "fitting/gpu/nv/fitting_runs.h"
#include "long_range/gpu/nv/charge_sum.h"

namespace deepmd::long_range {
namespace {

using Index = std::int64_t;
using Derivative = FittingRuns::Derivative;

DescriptorLayout checked_layout(DescriptorLayout layout,
                                const FittingNetwork& network) {
  TORCH_CHECK(layout.stride >= layout.width && layout.run > 0 &&
                  !network.ws.empty() &&
                  network.ws.front().size(0) == layout.width &&
                  network.w_head.numel() * network.plan.columns_per_channel ==
                      network.ws.back().size(1) &&
                  network.resnets.size() == network.ws.size(),
              "Expected a scalar charge network matching the descriptor rows");
  return layout;
}

// A scalar charge head borrows the frame and network for one evaluation.
// The descriptor rows are needed only by project(). The field and the
// projection Jacobian remain live through the last gradient accumulation.
class ChargeReadout {
 public:
  ChargeReadout(const FrameInputs& frame,
                DescriptorLayout layout,
                const FittingNetwork& network,
                std::optional<std::vector<std::int64_t>> routes);

  // The tile consists of whole fitting runs and an optional short tail.
  void project(const FeatureTile<const float>& tile) const;

  // Solve once after all owners have been projected, including on empty
  // ranks. Independent local work can consume or overwrite the descriptor.
  InteractionTerms solve(const ChargeInteraction& interaction,
                         const std::function<void()>& local = {});

  // Consume consecutive gradient tiles in owner order. The first
  // row corresponds to owner first. The range and stride are independent
  // of the projection runs and the destination may alias the descriptor.
  void accumulate(const FeatureTile<float>& gradient);

 private:
  const FrameInputs& frame_;
  DescriptorLayout layout_;
  at::Tensor raw_, unit_, jacobian_, derivative_;
  std::optional<FittingRuns> runs_;
};

ChargeReadout::ChargeReadout(const FrameInputs& frame,
                             DescriptorLayout layout,
                             const FittingNetwork& network,
                             std::optional<std::vector<Index>> routes)
    : frame_(frame),
      layout_(checked_layout(layout, network)),
      raw_(at::empty({frame.types.numel()}, frame.coord.options())),
      unit_(frame.owned && LocalNodeExtent::forces(frame.tally)
                ? at::ones({layout.run}, raw_.options())
                : at::Tensor()),
      jacobian_(unit_.defined() ? at::empty({frame.owned, layout.stride},
                                            raw_.options().dtype(at::kFloat))
                                : at::Tensor()),
      runs_(std::in_place,
            frame.stream,
            network,
            layout.run,
            frame.owned,
            std::move(routes),
            raw_.options().dtype(at::kFloat),
            unit_.defined() ? Derivative::Deferred : Derivative::None) {}

void ChargeReadout::project(const FeatureTile<const float>& tile) const {
  const auto first = tile.first, count = tile.count;
  TORCH_INTERNAL_ASSERT(
      first >= 0 && count >= 0 && first % layout_.run == 0 &&
      first + count <= frame_.owned &&
      (first + count == frame_.owned || count % layout_.run == 0) &&
      tile.stride == layout_.stride);
  // A unit seed gives the entire per-row Jacobian of a scalar head.
  // Fused runs form it here. Per-layer runs retain their pre-activations.
  const auto* types = frame_.types.data_ptr<Index>();
  auto* raw = raw_.data_ptr<double>();
  const auto* seed = unit_.defined() ? unit_.data_ptr<double>() : nullptr;
  auto* rows = seed ? jacobian_.data_ptr<float>() : nullptr;
  layout_.for_each_run(count, [&](Index offset, Index size) {
    const auto begin = first + offset;
    runs_->forward(
        frame_.stream, begin, size, tile.descriptor + offset * tile.stride,
        rows ? rows + begin * layout_.stride : nullptr, layout_.width,
        types + begin, seed, raw + begin, layout_.stride);
  });
}

InteractionTerms ChargeReadout::solve(const ChargeInteraction& interaction,
                                      const std::function<void()>& local) {
  const auto solve_field = [&](CanonicalWorkspace* workspace) {
    // The descriptor prologue supplies ownership bits on the projection
    // stream. The field stream waits for that projection before reading them.
    const auto mask = frame_.node_mask.to(at::kBool);
    // The interaction reads the extended domain, even on ghost-only ranks.
    raw_.slice(0, frame_.owned).zero_();
    FieldResponse response;
    auto& terms = response.terms;
    std::tie(terms.atom_energy, response.derivative, terms.force,
             terms.atom_virial, terms.frame_virial) =
        latent_charge_sum(frame_.coord, raw_.to(at::kFloat).unsqueeze(1), mask,
                          frame_.n_node, interaction.total_charge, frame_.box,
                          interaction.coefficient, frame_.communicator,
                          interaction.kernel, interaction.channel,
                          interaction.prefactor, interaction.order,
                          interaction.spacing, frame_.tally, workspace);
    return response;
  };
  const auto local_work = [&] {
    if (local) {
      local();
    }
    if (unit_.defined()) {
      const auto* seed = unit_.data_ptr<double>();
      auto* rows = jacobian_.data_ptr<float>();
      layout_.for_each_run(frame_.owned, [&](Index first, Index count) {
        runs_->backward(frame_.stream, first, count, seed,
                        rows + first * layout_.stride, layout_.stride);
      });
    }
  };
  auto response = evaluate_interaction(frame_, std::cref(solve_field),
                                       std::cref(local_work));
  runs_.reset();
  raw_.reset();
  unit_.reset();
  derivative_ = std::move(response.derivative);
  return std::move(response.terms);
}

void ChargeReadout::accumulate(const FeatureTile<float>& tile) {
  if (!jacobian_.defined()) {
    return;
  }
  const auto first = tile.first, count = tile.count;
  auto gradient = workspace_view(tile.descriptor, {count, tile.stride},
                                 jacobian_.options());
  gradient.narrow(1, 0, layout_.width)
      .addcmul_(jacobian_.narrow(0, first, count).narrow(1, 0, layout_.width),
                derivative_.narrow(0, first, count));
  if (first + count == frame_.owned) {
    jacobian_.reset();
    derivative_.reset();
  }
}

}  // namespace

void ChargeHead::evaluate(
    const FrameInputs& frame,
    DescriptorLayout layout,
    const ChargeInteraction& interaction,
    InteractionTerms& terms,
    std::optional<std::vector<Index>> routes,
    const std::function<void(const FeatureReadout&)>& apply) {
  const auto transpose = take_transposed_weights(ws, bs.size());
  const auto layers = fitting_layer_plan(ws, act);
  const auto offsets = bias.to(at::kDouble).contiguous();
  const FittingNetwork network{layers, ws,     transpose, bs, resnets,
                               w_head, b_head, offsets,   act};
  ChargeReadout charge(frame, layout, network, std::move(routes));
  apply({[&](const auto& tile) { charge.project(tile); },
         [&](const auto& local) { terms = charge.solve(interaction, local); },
         [&](const auto&, const auto& tile) { charge.accumulate(tile); },
         {}});
}

}  // namespace deepmd::long_range
