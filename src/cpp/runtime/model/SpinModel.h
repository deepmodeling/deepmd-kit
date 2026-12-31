// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "DeepSpin.h"
#include "model/EnergyModel.h"

namespace deepmd::runtime {

// Both spin schemes read and return physical atom rows. The model builds
// either one node per atom or paired real and virtual sites.
template <class Model>
class SpinModel : public EnergyModel<DeepSpinBackend> {
 public:
  using EnergyModel::EnergyModel;

  const std::vector<double>& virtual_scale() const noexcept override {
    return session_.program.virtual_scale;
  }
  std::vector<bool> get_use_spin() const override { return session_.use_spin; }

  void computew(std::vector<double>& ener,
                std::vector<double>& force,
                std::vector<double>& force_mag,
                std::vector<double>& virial,
                AtomicOutputs<double> atomic,
                const std::vector<double>& coord,
                const std::vector<double>& spin,
                const std::vector<int>& atype,
                const std::vector<double>& box,
                const std::vector<double>& fparam,
                const std::vector<double>& aparam,
                const std::vector<double>& charge_spin) final {
    evaluate_batch<double>(
        {ener, force, virial, atomic, &force_mag},
        {coord, atype, box, fparam, aparam, charge_spin, spin});
  }
  void computew(std::vector<double>& ener,
                std::vector<float>& force,
                std::vector<float>& force_mag,
                std::vector<float>& virial,
                AtomicOutputs<float> atomic,
                const std::vector<float>& coord,
                const std::vector<float>& spin,
                const std::vector<int>& atype,
                const std::vector<float>& box,
                const std::vector<float>& fparam,
                const std::vector<float>& aparam,
                const std::vector<double>& charge_spin) final {
    evaluate_batch<float>(
        {ener, force, virial, atomic, &force_mag},
        {coord, atype, box, fparam, aparam, charge_spin, spin});
  }
  void computew(std::vector<double>& ener,
                std::vector<double>& force,
                std::vector<double>& force_mag,
                std::vector<double>& virial,
                AtomicOutputs<double> atomic,
                const std::vector<double>& coord,
                const std::vector<double>& spin,
                const std::vector<int>& atype,
                const std::vector<double>& box,
                const int nghost,
                const InputNlist& inlist,
                const int& ago,
                const std::vector<double>& fparam,
                const std::vector<double>& aparam,
                const std::vector<double>& charge_spin) final {
    evaluate_external<double>(
        {ener, force, virial, atomic, &force_mag},
        {coord, atype, box, fparam, aparam, charge_spin, spin}, nghost, inlist,
        ago);
  }
  void computew(std::vector<double>& ener,
                std::vector<float>& force,
                std::vector<float>& force_mag,
                std::vector<float>& virial,
                AtomicOutputs<float> atomic,
                const std::vector<float>& coord,
                const std::vector<float>& spin,
                const std::vector<int>& atype,
                const std::vector<float>& box,
                const int nghost,
                const InputNlist& inlist,
                const int& ago,
                const std::vector<float>& fparam,
                const std::vector<float>& aparam,
                const std::vector<double>& charge_spin) final {
    evaluate_external<float>(
        {ener, force, virial, atomic, &force_mag},
        {coord, atype, box, fparam, aparam, charge_spin, spin}, nghost, inlist,
        ago);
  }

 private:
  template <typename T>
  void evaluate_batch(FrameResults<T> output, const FrameInputs<T>& input) {
    session_.run_synchronous([&] {
      const int frames = frame_count(input.coord, input.atype.size());
      check_inputs(input, output, frames);
      check_frame_size("spin", input.spin.size(), input.coord.size());
      compute_frames(*this, frames, input, output,
                     [&](auto out, const auto& in) {
                       static_cast<Model&>(*this).compute_frame(out, in);
                     });
    });
  }

  template <typename T>
  void evaluate_external(FrameResults<T> output,
                         const FrameInputs<T>& input,
                         int nghost,
                         const InputNlist& list,
                         int ago) {
    session_.run_synchronous([&] {
      ExternalDomain domain(
          session_, topology_, input, list, nghost, ago, output,
          [&](const auto& frame, int nodes) {
            check_inputs(input, output, 1);
            check_frame_size("spin", input.spin.size(), input.coord.size());
            if (session_.program.virtual_site_wrap && !input.box.empty()) {
              checked_cell_volume({input.box.begin(), input.box.end()});
            }
            for (int i = 0; i < nodes; ++i) {
              const auto atom = static_cast<std::size_t>(frame.original[i]);
              check_moment(input.spin.data() + 3 * atom, atom);
            }
          },
          [&](auto& ready) {
            if (!ready.empty()) {
              static_cast<Model&>(*this).prepare_external(
                  ready, input, output.atomic.virial != nullptr);
            }
          });
      if (domain.empty()) {
        return FrameOutputs::zero(input.atype.size(), output);
      }
      domain.copy(domain.evaluate(session_, output.atomic.virial), output);
    });
  }
};

}  // namespace deepmd::runtime
