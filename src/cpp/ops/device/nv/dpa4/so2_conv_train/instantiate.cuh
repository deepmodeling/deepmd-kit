// SPDX-License-Identifier: LGPL-3.0-or-later

#include <c10/util/BFloat16.h>

#include "kernels.cuh"

namespace dpa4_sezm_kernels {

#define DPA4_SCT_ONE(T, L)                                                    \
  DPA4_EXTERN template cudaError_t launch_so2_value_fwd<T, L>(                \
      RotationRows<T>, const T*, const T*, const T*, const T*, const T*,      \
      const T*, const T*, const T*, const T*, T*, T*, T*, acc_type<T>::type*, \
      acc_type<T>::type*, int64_t, int, int, int, bool, bool, bool,           \
      acc_type<T>::type, acc_type<T>::type, acc_type<T>::type, int, int,      \
      int64_t, size_t, cudaStream_t);

#ifdef DPA4_TYPE
#define DPA4_EXTERN
DPA4_SCT_ONE(DPA4_TYPE, DPA4_DEGREE)
#else
#define DPA4_EXTERN extern
#include "device/nv/dpa4/so2_conv_train/instances.def"
#endif
#undef DPA4_EXTERN
#undef DPA4_SCT_ONE

}  // namespace dpa4_sezm_kernels
