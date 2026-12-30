// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <functional>

#include "readout.h"

namespace deepmd::long_range {

// A resident scalar head projects the frame once. With the projection
// Jacobian saved, each local fitting run can overwrite its input rows.
// Every domain participates in the solve, including empty domains.
template <class Fit>
void evaluate_frame(const FeatureReadout& response,
                    long owned,
                    long run,
                    bool gradients,
                    const Fit& fit,
                    float* rows,
                    long stride) {
  response.project({0, owned, rows, stride});
  const auto local = [&] {
    for (long first = 0; first < owned; first += run) {
      auto* tile = rows + first * stride;
      fit(first, std::min(run, owned - first), tile, tile);
    }
  };
  response.solve(std::cref(local));
  if (gradients) {
    response.accumulate({0, owned, nullptr, stride}, {0, owned, rows, stride});
  }
}

// A scalar head with a saved Jacobian can retire the descriptor in place.
// A head that needs the original features projects all owners first and
// replays the final block one tile at a time after the solve.
class ReadoutTiles {
 public:
  enum class Storage { Tile, Frame };
  enum class Pass { Complete, Project, Replay, Pullback };

  ReadoutTiles(const FeatureReadout* response,
               long owned,
               long run,
               bool gradients,
               Storage storage = Storage::Tile)
      : response_(response),
        owned_(owned),
        run_(run),
        gradients_(gradients),
        resident_(storage == Storage::Frame && gradients && response &&
                  owned > run && !response->request.retain_input &&
                  !response->request.vectors) {}

  bool vectors() const { return response_ && response_->request.vectors; }
  bool separate() const {
    return gradients_ && response_ && response_->request.retain_input;
  }
  bool resident() const { return resident_; }

  // Projection and replay touch only the terminal state. Every domain
  // participates in one solve, including a domain without owned rows.
  template <class Sweep>
  void evaluate(const Sweep& sweep) const {
    TORCH_CHECK(!resident_,
                "A resident readout requires the frame buffer and fitting "
                "function in evaluate().");
    if (response_ && gradients_ && owned_ > run_) {
      sweep(Pass::Project);
      response_->solve({});
      sweep(Pass::Replay);
      return;
    }
    sweep(Pass::Complete);
    if (response_ && (!owned_ || owned_ > run_)) {
      response_->solve({});
    }
  }

  // A resident frame overlaps the field solve with all local fitting
  // runs and accumulates into one contiguous matrix.
  template <class Sweep, class Fit>
  void evaluate(const Sweep& sweep,
                const Fit& fit,
                float* rows,
                long stride) const {
    if (!resident_) {
      evaluate(sweep);
      return;
    }
    sweep(Pass::Project);
    evaluate_frame(*response_, owned_, run_, gradients_, fit, rows, stride);
    sweep(Pass::Pullback);
  }

  // A replay supplies a fresh feature tile to the pullback, never another
  // projection. The scalar gradient is complete before the node VJP.
  template <class Fit>
  void complete(Pass pass,
                FeatureReadout::Features tile,
                float* gradient,
                const Fit& fit) const {
    if (pass == Pass::Pullback) {
      return;
    }
    if (response_ && pass != Pass::Replay && !resident()) {
      response_->project(tile);
    }
    if (pass == Pass::Project) {
      return;
    }
    const auto local = [&] {
      fit(tile.first, tile.count, tile.descriptor, gradient);
    };
    if (response_ && pass == Pass::Complete && owned_ <= run_) {
      response_->solve(std::cref(local));
    } else {
      local();
    }
    if (response_ && gradients_) {
      if (!separate()) {
        tile.descriptor = nullptr;
      }
      response_->accumulate(tile,
                            {tile.first, tile.count, gradient, tile.stride});
    }
  }

  // Vector gradients join the normalized moments after the node VJP and
  // before the edge or transport VJP differentiates the normalization.
  void inject(const FeatureReadout::Gradient& tile) const {
    if (vectors()) {
      response_->inject_vector(tile);
    }
  }

 private:
  const FeatureReadout* response_;
  long owned_, run_;
  bool gradients_, resident_;
};

}  // namespace deepmd::long_range
