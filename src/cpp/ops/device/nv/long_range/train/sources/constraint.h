// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "device/nv/long_range/train/electrostatics/field.h"

namespace deepmd::long_range::training {

struct Constraint {
  // An absent weight selects unit weights on the active rows. The pullback
  // replaces explicit weights with their adjoints.
  Jet weight;
  // Forward (sum(q), sum(w)) pairs followed by the reverse sum(w g) per
  // frame. Each scalar is followed by its tangent when present.
  at::Tensor sums;
};

// Only the charge component is projected. An absent target disables both
// the projection and its pullback.
void constrain(const FieldBatch& field,
               const at::Tensor& target,
               Jet& state,
               Constraint& constraint);
void constrain_backward(const FieldBatch& field,
                        const at::Tensor& target,
                        Jet& adjoint,
                        Constraint& constraint);

}  // namespace deepmd::long_range::training
