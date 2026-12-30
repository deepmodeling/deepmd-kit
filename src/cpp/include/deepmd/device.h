// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
#include <stdio.h>

#include <climits>
#include <iostream>
#include <vector>

#define TPB 256
// sqrt(2/pi) in the tanh approximation of GELU.
#define SQRT_2_PI 0.7978845608028654
typedef long long int_64;
typedef unsigned long long uint_64;

#if DEEPMD_USE_CUDA
#include "gpu_cuda.h"
#elif DEEPMD_USE_ROCM
#include "gpu_rocm.h"
#endif
