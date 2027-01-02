// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "device/nv/long_range/train/electrostatics/field.h"

namespace deepmd::long_range::training {

// Node scalars produce raw charges. A shared linear weight or one vector
// of weights per node projects the Cartesian channels onto a dipole.
struct SourceProjection {
  const FieldBatch& field;
  at::Tensor type, bias;
  bool weighted, parameters;
};

struct SiteRows {
  int64_t count, species;
  const bool* mask;
  const int64_t* type;
  bool weighted;

  explicit SiteRows(const SourceProjection& sites)
      : count(sites.field.mask.numel()),
        species(sites.bias.numel()),
        mask(sites.field.mask.data_ptr<bool>()),
        type(sites.type.data_ptr<int64_t>()),
        weighted(sites.weighted) {}

  __device__ bool active(int64_t i) const {
    return mask[i] && type[i] >= 0 && type[i] < species;
  }
};

Jet initial_state(const SourceProjection& sites,
                  const Jet& charge,
                  const Jet& vectors,
                  const Jet& dipole);
void initial_backward(const SourceProjection& sites,
                      const Jet& adjoint,
                      const Jet& vectors,
                      const Jet& dipole,
                      Jet& charge_grad,
                      Jet& vector_grad,
                      Jet& dipole_grad);

}  // namespace deepmd::long_range::training
