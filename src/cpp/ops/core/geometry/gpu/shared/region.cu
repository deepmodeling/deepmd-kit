// SPDX-License-Identifier: LGPL-3.0-or-later
#include "device.h"
#include "region.h"
#include "utilities.h"

template <typename FPTYPE>
__global__ void _phys2Inter(FPTYPE* inter,
                            const FPTYPE* phys,
                            const FPTYPE* rec_boxt) {
  deepmd::dotmv3(inter, rec_boxt, phys);
}

template <typename FPTYPE>
__global__ void _inter2Phys(FPTYPE* phys,
                            const FPTYPE* inter,
                            const FPTYPE* boxt) {
  deepmd::dotmtv3(phys, boxt, inter);
}

template <typename FPTYPE>
__global__ void _compute_volume(FPTYPE* volume, const FPTYPE* boxt) {
  volume[0] = fabs(deepmd::detail::cell_determinant(boxt));
}

namespace deepmd {
template <typename FPTYPE>
void convert_to_inter_gpu(FPTYPE* ri,
                          const Region<FPTYPE>& region,
                          const FPTYPE* rp) {
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
  _phys2Inter<<<1, 1>>>(ri, rp, region.rec_boxt);
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
}

template <typename FPTYPE>
void convert_to_phys_gpu(FPTYPE* rp,
                         const Region<FPTYPE>& region,
                         const FPTYPE* ri) {
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
  _inter2Phys<<<1, 1>>>(rp, ri, region.boxt);
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
}

template <typename FPTYPE>
void volume_gpu(FPTYPE* volume, const Region<FPTYPE>& region) {
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
  _compute_volume<<<1, 1>>>(volume, region.boxt);
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
}

template void convert_to_inter_gpu<float>(float* ri,
                                          const Region<float>& region,
                                          const float* rp);
template void convert_to_inter_gpu<double>(double* ri,
                                           const Region<double>& region,
                                           const double* rp);
template void convert_to_phys_gpu<float>(float* rp,
                                         const Region<float>& region,
                                         const float* ri);
template void convert_to_phys_gpu<double>(double* rp,
                                          const Region<double>& region,
                                          const double* ri);
template void volume_gpu<float>(float* volume, const Region<float>& region);
template void volume_gpu<double>(double* volume, const Region<double>& region);
}  // namespace deepmd
