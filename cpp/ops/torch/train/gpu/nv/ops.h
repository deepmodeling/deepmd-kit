// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <torch/library.h>

namespace deepmd::training {
class Program;
void register_model(torch::Library& library, void (*build)(Program&));
}  // namespace deepmd::training
