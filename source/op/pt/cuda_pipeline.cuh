// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#include <cuda_pipeline.h>
#else
// The CUDA primitives supply synchronous copies for portable PTX.
#include <cuda_pipeline_primitives.h>
#endif
