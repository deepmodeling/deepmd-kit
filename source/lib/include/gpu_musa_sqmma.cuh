// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <sqmma.h>

namespace dp_gpu {
namespace sq = mtmusa::sqmma;

// All four warps consume the same shared-memory descriptors. Wait before
// reading the accumulator or reusing either input tile.
using SquadTile = sq::fragment<sq::accumulator, 32, 32, 16, float>;
__device__ __forceinline__ void sqmma_m32n32k16_f16_f32(
    SquadTile& d,
    const sq::sqmmadesc<sq::desc_a, __half>& a,
    const sq::sqmmadesc<sq::desc_b, __half>& b) {
  sq::mma_sync(d, a, b, d, sq::mem_row_major, sq::mem_col_major, sq::positive,
               sq::positive, sq::init_none);
  __musa_sqmma_wait();
}
}  // namespace dp_gpu
