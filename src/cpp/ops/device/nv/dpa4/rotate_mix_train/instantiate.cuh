// SPDX-License-Identifier: LGPL-3.0-or-later

#include <c10/util/BFloat16.h>

#include "kernels.cuh"

namespace dpa4_sezm_kernels {

#define DPA4_RMT_ONE(T, L, R)                                               \
  DPA4_EXTERN template void launch_rotate_mix_fwd<T, L, R>(                 \
      RotationRows<T>, const T*, const T*, const T*, T*, int64_t, int, int, \
      int, cudaStream_t);                                                   \
  DPA4_EXTERN template void launch_rotate_mix_fwd_pair<T, L, R>(            \
      RotationRows<T>, RotationRows<T>, const T*, const T*, const T*,       \
      const T*, const T*, T*, T*, int64_t, int, int, int, cudaStream_t);    \
  DPA4_EXTERN template void launch_rotate_mix_bwd<T, L, R>(                 \
      const T*, RotationRows<T>, const T*, const T*, const T*, T*, T*, T*,  \
      typename acc_type<T>::type*, int64_t, int, int, int, cudaStream_t);   \
  DPA4_EXTERN template void launch_rotate_mix_bwd2<T, L, R>(                \
      const T*, const T*, RotationRows<T>, RotationRows<T>, const T*,       \
      const T*, const T*, const T*, const T*, T*, T*, T*,                   \
      typename acc_type<T>::type*, int64_t, int, int, int, cudaStream_t);

#ifdef DPA4_TYPE
#define DPA4_EXTERN
DPA4_RMT_ONE(DPA4_TYPE, DPA4_DEGREE, DPA4_RANK)
#else
#define DPA4_EXTERN extern
#include "device/nv/dpa4/rotate_mix_train/instances.def"
#endif
#undef DPA4_EXTERN
#undef DPA4_RMT_ONE

}  // namespace dpa4_sezm_kernels
