// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace deepmd {
namespace detail {

template <class Error>
void check_model_count(std::size_t rows, std::size_t count) {
  if (!count) {
    throw Error("Initialize the ensemble with at least one model first.");
  }
  if (rows != count) {
    throw Error("Expected one row per ensemble member (" +
                std::to_string(count) + "), got " + std::to_string(rows) + ".");
  }
}

template <class Error, class T>
bool check_model_rows(const std::vector<std::vector<T>>& rows,
                      std::size_t count,
                      std::size_t width,
                      const std::vector<T>& output) {
  bool aliases = false;
  check_model_count<Error>(rows.size(), count);
  for (const auto& row : rows) {
    aliases |= &row == &output;
    if (row.size() != width) {
      throw Error("Expected " + std::to_string(width) +
                  " components per model, got " + std::to_string(row.size()) +
                  ".");
    }
  }
  return aliases;
}

template <class Error>
std::size_t group_count(std::size_t width, int stride) {
  if (stride <= 0 || width % stride != 0) {
    throw Error("Expected a positive stride dividing " + std::to_string(width) +
                " components, got " + std::to_string(stride) + ".");
  }
  return width / stride;
}

// Each model contributes one equally weighted row in the same component order.
template <class Error, class T>
void ensemble_mean(std::vector<T>& mean,
                   const std::vector<std::vector<T>>& rows,
                   std::size_t count) {
  const auto width = rows.empty() ? 0 : rows.front().size();
  const bool aliases = check_model_rows<Error>(rows, count, width, mean);
  std::vector<T> temporary;
  auto& result = aliases ? temporary : mean;
  result.assign(width, T{});
  for (const auto& row : rows) {
    for (std::size_t i = 0; i < width; ++i) {
      result[i] += row[i];
    }
  }
  for (auto& value : result) {
    value /= static_cast<T>(count);
  }
  if (aliases) {
    mean.swap(temporary);
  }
}

// One RMS Euclidean distance per group, normalized by the number of models.
template <class Error, class T>
void ensemble_deviation(std::vector<T>& deviation,
                        const std::vector<T>& mean,
                        const std::vector<std::vector<T>>& rows,
                        std::size_t count,
                        int stride) {
  const bool aliases =
      check_model_rows<Error>(rows, count, mean.size(), deviation) ||
      &deviation == &mean;
  std::vector<T> temporary;
  auto& result = aliases ? temporary : deviation;
  result.assign(group_count<Error>(mean.size(), stride), T{});
  for (const auto& row : rows) {
    std::size_t i = 0;
    for (auto& value : result) {
      for (int j = 0; j < stride; ++j, ++i) {
        const T delta = row[i] - mean[i];
        value += delta * delta;
      }
    }
  }
  for (auto& value : result) {
    value = std::sqrt(value / static_cast<T>(count));
  }
  if (aliases) {
    deviation.swap(temporary);
  }
}

// Normalize the deviations in place using the corresponding group means.
template <class Error, class T>
void relative_deviation(std::vector<T>& deviation,
                        const std::vector<T>& mean,
                        T eps,
                        int stride) {
  const auto groups = group_count<Error>(mean.size(), stride);
  if (deviation.size() != groups) {
    throw Error("Expected " + std::to_string(groups) + " deviations, got " +
                std::to_string(deviation.size()) + ".");
  }
  std::size_t i = 0;
  for (auto& value : deviation) {
    T norm2 = 0;
    for (int j = 0; j < stride; ++j, ++i) {
      norm2 += mean[i] * mean[i];
    }
    value /= std::sqrt(norm2) + eps;
  }
}

}  // namespace detail
}  // namespace deepmd
