// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <algorithm>
#include <numeric>
#include <vector>

#include "components.h"
#include "device_buffer.h"
#include "tabulate.h"
#include "tabulation_test.h"

namespace {

using deepmd_test::expect_components;
using deepmd_test::Quintic;
using deepmd_test::read_output;
using deepmd_test::Values;
#if DEEPMD_USE_CUDA || DEEPMD_USE_ROCM
using deepmd_test::DeviceBuffer;
#endif

class TestTabulateSeA : public ::testing::Test {
 protected:
  static constexpr int components = 4;
  static constexpr int nloc = 2;
  static constexpr int nnei = 5;
  static constexpr int last_layer_size = 8;
  static constexpr int width = components * last_layer_size;
  const Values& info = deepmd_test::radial_info;
  const Values table =
      Quintic::coefficients(deepmd_test::radial_knots, last_layer_size);

  template <class Buffer, class Forward, class Grad>
  void check_moments(Forward forward, Grad grad) const {
    const Values x = {0.125, 0.625, 1., 2.25, 0.75, 1.5, 0.25, 1.75, 2.5, 0.5};
    Values em(x.size() * components), gate(x.size() * last_layer_size),
        dy(nloc * width);
    for (int i = 0; i < em.size(); ++i) {
      em[i] = (i % 13 + 1) / 16.;
    }
    for (int i = 0; i < gate.size(); ++i) {
      gate[i] = (i % 17 - 8) / 16.;
    }
    for (int i = 0; i < dy.size(); ++i) {
      dy[i] = (i % 19 - 9) / 8.;
    }
    const Buffer coefficients(table), points(x), environment(em),
        embedding(gate), upstream(dy);
    Buffer result(dy.size()), dx(x.size()), dem(em.size()), dtwo(gate.size());
    for (bool embedded : {false, true}) {
      SCOPED_TRACE(embedded);
      Values y(dy.size()), gx(x.size()), ge(em.size()), gt(gate.size());
      for (int p = 0; p < x.size(); ++p) {
        for (int c = 0; c < last_layer_size; ++c) {
          const int k = p * last_layer_size + c;
          const double factor = embedded ? 1 + gate[k] : 1.;
          const double v = Quintic::value(x[p], c);
          const double slope = Quintic::slope(x[p], c);
          for (int j = 0; j < components; ++j) {
            const int a = p * components + j;
            const int b = (p / nnei * components + j) * last_layer_size + c;
            y[b] += em[a] * factor * v;
            gx[p] += em[a] * dy[b] * factor * slope;
            ge[a] += dy[b] * factor * v;
            gt[k] += em[a] * dy[b] * v;
          }
        }
      }
      const auto* two = embedded ? embedding.data() : nullptr;
      forward(result.data(), coefficients.data(), info.data(), points.data(),
              environment.data(), two, nloc, nnei, last_layer_size, true,
              components);
      grad(dx.data(), dem.data(), embedded ? dtwo.data() : nullptr,
           coefficients.data(), info.data(), points.data(), environment.data(),
           two, upstream.data(), nloc, nnei, last_layer_size, true, components);
      expect_components(read_output(result, y.size()), y, 1e-10, width);
      expect_components(read_output(dx, gx.size()), gx, 1e-10, nnei);
      expect_components(read_output(dem, ge.size()), ge, 1e-10, components);
      if (embedded) {
        expect_components(read_output(dtwo, gt.size()), gt, 1e-10,
                          last_layer_size);
      }
    }
  }
};

TEST_F(TestTabulateSeA, moments_cpu) {
  check_moments<Values>(deepmd::tabulate_fusion_se_a_cpu<double>,
                        deepmd::tabulate_fusion_se_a_grad_cpu<double>);
}

TEST_F(TestTabulateSeA, empty_neighbors_cpu) {
  constexpr int empty_nnei = 0;
  std::vector<double> descriptor(nloc * width, 1.0);

  deepmd::tabulate_fusion_se_a_cpu<double>(
      descriptor.data(), table.data(), info.data(), nullptr, nullptr, nullptr,
      nloc, empty_nnei, last_layer_size);
  for (const double value : descriptor) {
    EXPECT_EQ(value, 0.0);
  }

  // First-order outputs all carry the empty neighbor dimension, so null data
  // pointers are valid and must not be dereferenced.
  deepmd::tabulate_fusion_se_a_grad_cpu<double>(
      nullptr, nullptr, nullptr, table.data(), info.data(), nullptr, nullptr,
      nullptr, nullptr, nloc, empty_nnei, last_layer_size);

  std::fill(descriptor.begin(), descriptor.end(), 1.0);
  deepmd::tabulate_fusion_se_a_grad_grad_cpu<double>(
      descriptor.data(), table.data(), info.data(), nullptr, nullptr, nullptr,
      nullptr, nullptr, nullptr, nloc, empty_nnei, last_layer_size);
  for (const double value : descriptor) {
    EXPECT_EQ(value, 0.0);
  }
}

#if DEEPMD_USE_CUDA || DEEPMD_USE_ROCM
TEST_F(TestTabulateSeA, moments_gpu) {
  check_moments<DeviceBuffer<double>>(
      deepmd::tabulate_fusion_se_a_gpu<double>,
      deepmd::tabulate_fusion_se_a_grad_gpu<double>);
}

TEST_F(TestTabulateSeA, empty_neighbors_gpu) {
  constexpr int empty_nnei = 0;
  std::vector<double> descriptor(nloc * width, 1.0);
  DeviceBuffer<double> output(descriptor);

  deepmd::tabulate_fusion_se_a_gpu<double>(output.data(), nullptr, info.data(),
                                           nullptr, nullptr, nullptr, nloc,
                                           empty_nnei, last_layer_size);
  deepmd::memcpy_device_to_host(output.data(), descriptor);
  for (const double value : descriptor) {
    EXPECT_EQ(value, 0.0);
  }

  // First-order outputs are all empty, and the entry point must return before
  // launching a kernel or touching their null pointers.
  deepmd::tabulate_fusion_se_a_grad_gpu<double>(
      nullptr, nullptr, nullptr, nullptr, info.data(), nullptr, nullptr,
      nullptr, nullptr, nloc, empty_nnei, last_layer_size);

  std::fill(descriptor.begin(), descriptor.end(), 1.0);
  deepmd::memcpy_host_to_device(output.data(), descriptor);
  deepmd::tabulate_fusion_se_a_grad_grad_gpu<double>(
      output.data(), nullptr, info.data(), nullptr, nullptr, nullptr, nullptr,
      nullptr, nullptr, nloc, empty_nnei, last_layer_size);
  deepmd::memcpy_device_to_host(output.data(), descriptor);
  for (const double value : descriptor) {
    EXPECT_EQ(value, 0.0);
  }
}

TEST_F(TestTabulateSeA, tabulate_fusion_se_a_grad_gpu_padding_modes) {
  constexpr int test_nloc = 1;
  constexpr int test_nnei = 12;
  constexpr int padding_begin = 4;
  std::vector<double> test_em_x = {0.04, 0.07, 0.11, 0.14};
  test_em_x.resize(test_nnei, 0.19);
  std::vector<double> test_em(test_nnei * components, 0.0);
  for (int ii = 0; ii < padding_begin; ++ii) {
    test_em[ii * components + 0] = test_em_x[ii];
    test_em[ii * components + 1] = 0.1 * (ii + 1);
    test_em[ii * components + 2] = -0.05 * (ii + 1);
    test_em[ii * components + 3] = 0.025 * (ii + 1);
  }
  for (int ii = padding_begin; ii < test_nnei; ++ii) {
    test_em[ii * components] = test_em_x[ii];
  }
  std::vector<double> test_dy(width);
  for (int ii = 0; ii < test_dy.size(); ++ii) {
    test_dy[ii] = 0.01 * (ii + 1);
  }
  std::vector<double> test_two_embed(test_nnei * last_layer_size);
  for (int ii = 0; ii < test_two_embed.size(); ++ii) {
    test_two_embed[ii] = 0.001 * (ii + 1);
  }

  DeviceBuffer<double> coefficients(table), points(test_em_x),
      environment(test_em), upstream(test_dy), embedding(test_two_embed);
  for (bool sorted : {false, true}) {
    for (bool embedded : {false, true}) {
      SCOPED_TRACE(::testing::Message()
                   << "sorted=" << sorted << ", two_embed=" << embedded);
      std::vector<double> ref_x(test_nnei), ref_em(test_nnei * components),
          ref_two(test_nnei * last_layer_size);
      deepmd::tabulate_fusion_se_a_grad_cpu(
          ref_x.data(), ref_em.data(), embedded ? ref_two.data() : nullptr,
          table.data(), info.data(), test_em_x.data(), test_em.data(),
          embedded ? test_two_embed.data() : nullptr, test_dy.data(), test_nloc,
          test_nnei, last_layer_size, sorted);

      // Nonzero storage distinguishes cleared padding from skipped writes.
      std::vector<double> x(ref_x.size(), 7.), env(ref_em.size(), 7.),
          two(ref_two.size(), 7.);
      DeviceBuffer<double> dx(x), dem(env), dtwo(two);
      deepmd::tabulate_fusion_se_a_grad_gpu(
          dx.data(), dem.data(), embedded ? dtwo.data() : nullptr,
          coefficients.data(), info.data(), points.data(), environment.data(),
          embedded ? embedding.data() : nullptr, upstream.data(), test_nloc,
          test_nnei, last_layer_size, sorted);
      deepmd::memcpy_device_to_host(dx.data(), x);
      deepmd::memcpy_device_to_host(dem.data(), env);
      expect_components(x, ref_x, 1e-10);
      expect_components(env, ref_em, 1e-10);
      if (embedded) {
        deepmd::memcpy_device_to_host(dtwo.data(), two);
        expect_components(two, ref_two, 1e-10);
      }
      if (!sorted) {
        continue;
      }
      // The first sentinel owns the entire sorted suffix.
      for (int i = padding_begin + 1; i < test_nnei; ++i) {
        EXPECT_EQ(x[i], 0.);
        for (int j = 0; j < components; ++j) {
          EXPECT_EQ(env[i * components + j], 0.);
        }
        if (embedded) {
          for (int j = 0; j < last_layer_size; ++j) {
            EXPECT_EQ(two[i * last_layer_size + j], 0.);
          }
        }
      }
    }
  }
}
#endif

template <typename Evaluate>
void expect_projection(const std::vector<double>& actual,
                       const std::vector<double>& input,
                       const std::vector<double>& weights,
                       Evaluate evaluate) {
  constexpr double step = 1e-6;
  ASSERT_EQ(actual.size(), input.size());
  for (size_t i = 0; i < input.size(); ++i) {
    auto point = input;
    point[i] += step;
    const auto plus = evaluate(point);
    point[i] = input[i] - step;
    const auto minus = evaluate(point);
    ASSERT_EQ(plus.size(), weights.size());
    ASSERT_EQ(minus.size(), weights.size());
    const double upper =
        std::inner_product(plus.begin(), plus.end(), weights.begin(), 0.);
    const double lower =
        std::inner_product(minus.begin(), minus.end(), weights.begin(), 0.);
    EXPECT_NEAR(actual[i], (upper - lower) / (2 * step), 1e-9) << i;
  }
}

class TestTabulateSeASortedPaddingTwoEmbed : public ::testing::Test {
 protected:
  static constexpr int nloc = 1;
  static constexpr int nnei = 6;
  static constexpr int last_layer_size = 1;

  // The last five neighbors form a sorted padding tail. Its length exceeds the
  // GPU kernel's four-warp tile so the test also covers tail entries that no
  // warp writes after encountering an earlier sentinel. The constant table
  // polynomial keeps the expected Jacobian focused on the folding contract.
  const std::vector<double> info = {0.0, 1.0, 1.0, 1.0, 1.0, -1.0};
  const std::vector<double> table = {2.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  const std::vector<double> em_x = {0.25, 0.5, 0.5, 0.5, 0.5, 0.5};
  const std::vector<double> em = {
      1.0, 0.3, 0.2, 0.1, 0.1, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0,
      0.1, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0,
  };
  const std::vector<double> two_embed = {0.1, 0.2, 0.3, 0.4, 0.5, 0.9};
  const std::vector<double> dy = {1.0, -0.5, 0.25, 2.0};

  // Distinct coefficients detect a contribution from any trailing sentinel.
  const std::vector<double> direction = {0., 1., 2., 4., 8., 16.};
  const std::vector<double> zero_x = std::vector<double>(nloc * nnei, 0.);
  const std::vector<double> zero_em = std::vector<double>(nloc * nnei * 4, 0.);

  std::vector<double> forward_cpu(const std::vector<double>& embedding) const {
    std::vector<double> result(dy.size());
    deepmd::tabulate_fusion_se_a_cpu(result.data(), table.data(), info.data(),
                                     em_x.data(), em.data(), embedding.data(),
                                     nloc, nnei, last_layer_size, true);
    return result;
  }

  std::vector<double> grad_two_cpu(const std::vector<double>& upstream) const {
    std::vector<double> dx(em_x.size()), dem(em.size()), dtwo(two_embed.size());
    deepmd::tabulate_fusion_se_a_grad_cpu(
        dx.data(), dem.data(), dtwo.data(), table.data(), info.data(),
        em_x.data(), em.data(), two_embed.data(), upstream.data(), nloc, nnei,
        last_layer_size, true);
    return dtwo;
  }

  void check_first(const std::vector<double>& gradient) const {
    expect_projection(gradient, two_embed, dy, [this](const auto& embedding) {
      return forward_cpu(embedding);
    });
    ASSERT_EQ(gradient.size(), two_embed.size());
    EXPECT_NEAR(gradient[1], 1., 1e-12);
    for (size_t i = 2; i < gradient.size(); ++i) {
      EXPECT_EQ(gradient[i], 0.);
    }
  }

  template <typename Backward>
  void check_second(const std::vector<double>& actual,
                    Backward backward) const {
    expect_projection(actual, dy, direction, backward);
    EXPECT_NEAR(actual.at(0), 1., 1e-12);
  }
};

TEST_F(TestTabulateSeASortedPaddingTwoEmbed, two_embed_gradient_cpu) {
  check_first(grad_two_cpu(dy));
}

TEST_F(TestTabulateSeASortedPaddingTwoEmbed, two_embed_grad_grad_cpu) {
  std::vector<double> result(dy.size());
  deepmd::tabulate_fusion_se_a_grad_grad_cpu(
      result.data(), table.data(), info.data(), em_x.data(), em.data(),
      two_embed.data(), zero_x.data(), zero_em.data(), direction.data(), nloc,
      nnei, last_layer_size, true);
  check_second(result,
               [this](const auto& upstream) { return grad_two_cpu(upstream); });
}

#if DEEPMD_USE_CUDA || DEEPMD_USE_ROCM
TEST_F(TestTabulateSeASortedPaddingTwoEmbed, two_embed_gradient_gpu) {
  DeviceBuffer<double> coefficients(table), points(em_x), environment(em),
      embedding(two_embed), upstream(dy), descriptor(dy.size());
  deepmd::tabulate_fusion_se_a_gpu(
      descriptor.data(), coefficients.data(), info.data(), points.data(),
      environment.data(), embedding.data(), nloc, nnei, last_layer_size, true);
  std::vector<double> result(dy.size());
  deepmd::memcpy_device_to_host(descriptor.data(), result);
  expect_components(result, forward_cpu(two_embed), 1e-10);

  std::vector<double> gradient(two_embed.size(), 7.);
  DeviceBuffer<double> dx(em_x.size()), dem(em.size()), dtwo(gradient);
  deepmd::tabulate_fusion_se_a_grad_gpu(
      dx.data(), dem.data(), dtwo.data(), coefficients.data(), info.data(),
      points.data(), environment.data(), embedding.data(), upstream.data(),
      nloc, nnei, last_layer_size, true);
  deepmd::memcpy_device_to_host(dtwo.data(), gradient);
  check_first(gradient);
}

TEST_F(TestTabulateSeASortedPaddingTwoEmbed, two_embed_grad_grad_gpu) {
  DeviceBuffer<double> coefficients(table), points(em_x), environment(em),
      embedding(two_embed), output(dy.size()), vx(zero_x), vem(zero_em),
      vtwo(direction);
  deepmd::tabulate_fusion_se_a_grad_grad_gpu(
      output.data(), coefficients.data(), info.data(), points.data(),
      environment.data(), embedding.data(), vx.data(), vem.data(), vtwo.data(),
      nloc, nnei, last_layer_size, true);
  std::vector<double> result(dy.size());
  deepmd::memcpy_device_to_host(output.data(), result);

  DeviceBuffer<double> dx(em_x.size()), dem(em.size()), dtwo(two_embed.size());
  check_second(result, [&](const auto& upstream) {
    DeviceBuffer<double> weights(upstream);
    deepmd::tabulate_fusion_se_a_grad_gpu(
        dx.data(), dem.data(), dtwo.data(), coefficients.data(), info.data(),
        points.data(), environment.data(), embedding.data(), weights.data(),
        nloc, nnei, last_layer_size, true);
    std::vector<double> gradient(two_embed.size());
    deepmd::memcpy_device_to_host(dtwo.data(), gradient);
    return gradient;
  });
}
#endif

}  // namespace
