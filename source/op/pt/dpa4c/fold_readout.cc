// SPDX-License-Identifier: LGPL-3.0-or-later
// The same projection is compiled at export and on the first invocation
// of an archive that contains only the original parameters.
#include "fold_readout.h"

#include <torch/library.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <limits>

namespace deepmd_dpa4c {
torch::Tensor fold_readout(const torch::Tensor& matrices,
                           const torch::Tensor& mean,
                           const torch::Tensor& inv_std,
                           const torch::Tensor& embedding,
                           const torch::Tensor& first,
                           const torch::Tensor& bias) {
  TORCH_CHECK(first.dim() == 2 && first.size(1) > 0 && embedding.dim() == 2 &&
                  embedding.size(1) > 0 && embedding.size(1) <= INT_MAX,
              "dpa4c: incompatible projection parameters");
  const int channels = static_cast<int>(embedding.size(1));
  const int c1 = degree_one_width(channels), c2 = degree_two_width(channels);
  const long rows = first.size(0) - channels;
  const long calibrated = rows - 2;  // The edge scan calibrates the divisors.
  const long tensor_start = static_cast<long>(channels) + triangular(c1);
  const auto h = first.size(1);
  TORCH_CHECK(calibrated >= tensor_start + triangular(c2) &&
                  matrices.numel() == 8L * c1 * c1 &&
                  mean.numel() == first.size(0) &&
                  inv_std.numel() == first.size(0) &&
                  (bias.numel() == 0 || bias.numel() == h ||
                   (bias.dim() == 2 && bias.size(0) == 2 && bias.size(1) == h)),
              "dpa4c: incompatible projection parameters");
  // Work on the host once, in double, independent of the target GPU's
  // matmul precision. No parameters or timestep multipliers are modified.
  const auto fp64 =
      torch::TensorOptions().device(torch::kCPU).dtype(torch::kFloat64);
  const auto mat = matrices.to(fp64).reshape({8, c1, c1});
  const auto mu = mean.to(fp64).flatten();
  const auto inv = inv_std.to(fp64).flatten();
  const auto w = first.to(fp64);
  auto weight = w.narrow(0, 0, rows).clone();
  auto features = weight.narrow(0, 0, calibrated);
  features.mul_(inv.narrow(0, 0, calibrated).unsqueeze(1));
  auto offset = bias.numel() ? bias.flatten().narrow(0, 0, h).to(fp64)
                             : torch::zeros({h}, fp64);
  offset = offset - mu.narrow(0, 0, calibrated).matmul(features);
  const auto types = (embedding.to(fp64) - mu.narrow(0, rows, channels)) *
                     inv.narrow(0, rows, channels);
  const auto table = offset + types.matmul(w.narrow(0, rows, channels));

  // In the orthonormal basis for symmetric matrices,
  // svec(A^T G A) = svec(G) R. Move R into W and A into the probes.
  const auto project = [&](int p, int n, int k, long start) {
    const auto a = mat[p].narrow(0, 0, n).narrow(1, 0, n);
    const auto upper = torch::triu_indices(n, n);
    const auto i = upper[0], j = upper[1];
    const int count = triangular(n);
    const auto norm = torch::where(i == j, torch::ones({count}, fp64),
                                   torch::full({count}, std::sqrt(2.), fp64));
    auto basis = torch::zeros({count, n, n}, fp64);
    const auto index = torch::arange(count);
    basis.index_put_({index, i, j}, norm.reciprocal());
    basis.index_put_({index, j, i}, norm.reciprocal());
    const auto transformed = a.t().matmul(basis).matmul(a);
    const auto transform =
        transformed.index({torch::indexing::Slice(), i, j}) * norm;
    auto block = weight.narrow(0, start, count);
    block.copy_(transform.matmul(block));
    return a.matmul(mat[p + 4].narrow(0, 0, n).narrow(1, 0, k));
  };
  const auto vector = project(0, c1, c2, channels);
  const auto tensor = project(2, c2, 2, tensor_start);
  // Scaling a row by a power of two preserves its binary significand.
  const auto peak = weight.abs().amax(1);
  auto gain = torch::ones_like(peak);
  using FP32 = std::numeric_limits<float>;
  for (long k = 0; k < rows; ++k) {
    const double a = peak.data_ptr<double>()[k];
    if (a > 0 && std::isfinite(a)) {
      // Balance the leading coefficient in [1/4, 1/2) subject to a
      // normal gain on the device, including when CUDA flushes denormals.
      const int e = std::clamp(std::ilogb(a) + 2, FP32::min_exponent - 1,
                               FP32::max_exponent - 1);
      gain.data_ptr<double>()[k] = std::ldexp(1., e);
    }
  }
  const auto nonzero = weight.to(torch::kFloat32).ne(0);
  weight.div_(gain.unsqueeze(1));
  if ((nonzero & weight.to(torch::kFloat32).eq(0)).any().item<bool>()) {
    return torch::empty({0}, first.options());
  }
  std::vector<torch::Tensor> parts{weight.flatten(), table.flatten(), gain,
                                   tensor.flatten()};
  if (c1 != c2 || !vector.equal(torch::eye(c1, fp64))) {
    parts.push_back(vector.flatten());
  }
  const auto folded = torch::cat(parts).to(torch::kFloat32);
  if (!folded.isfinite().all().item<bool>() ||
      weight.abs().amax().item<double>() > 65504.) {
    return torch::empty({0}, first.options());
  }
  return folded.to(first.device());
}
}  // namespace deepmd_dpa4c

TORCH_LIBRARY_FRAGMENT(deepmd, library) {
  library.def(
      "dpa4c_fold_readout(Tensor matrices, Tensor mean, Tensor inv_std, "
      "Tensor embedding, Tensor first, Tensor bias) -> Tensor",
      deepmd_dpa4c::fold_readout);
}
