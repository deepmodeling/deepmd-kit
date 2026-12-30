// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <vector>

#include "periodic_neighbors.h"

namespace deepmd_test {

struct CopyCase {
  std::vector<double> coordinates;
  std::vector<int> types;
  std::vector<double> box;
  float cutoff;
  std::vector<double> expected_coordinates;
  std::vector<int> expected_types;
  std::vector<int> expected_owners;
};

// A fixed image order lets neighbor tests use stable indices independently
// of the order in which a coordinate kernel emits periodic copies.
inline const CopyCase two_cells{
    deeppot_coord(),
    deeppot_atype(),
    deeppot_box(),
    6,
    {
        12.83, 2.56,  2.18,  12.09, 2.87,  2.74,  0.25,  3.32,  1.68,  3.36,
        3.00,  1.81,  3.51,  2.51,  2.60,  4.27,  3.22,  1.56,  -0.17, 2.56,
        2.18,  -0.91, 2.87,  2.74,  -0.17, 2.56,  15.18, -0.91, 2.87,  15.74,
        -0.17, 15.56, 2.18,  -0.91, 15.87, 2.74,  -0.17, 15.56, 15.18, -0.91,
        15.87, 15.74, 0.25,  3.32,  14.68, 3.36,  3.00,  14.81, 3.51,  2.51,
        15.60, 4.27,  3.22,  14.56, 0.25,  16.32, 1.68,  3.36,  16.00, 1.81,
        3.51,  15.51, 2.60,  4.27,  16.22, 1.56,  0.25,  16.32, 14.68, 3.36,
        16.00, 14.81, 3.51,  15.51, 15.60, 4.27,  16.22, 14.56, 12.83, 2.56,
        15.18, 12.09, 2.87,  15.74, 12.83, 15.56, 2.18,  12.09, 15.87, 2.74,
        12.83, 15.56, 15.18, 12.09, 15.87, 15.74, 13.25, 3.32,  1.68,  16.36,
        3.00,  1.81,  16.51, 2.51,  2.60,  17.27, 3.22,  1.56,  13.25, 3.32,
        14.68, 16.36, 3.00,  14.81, 16.51, 2.51,  15.60, 17.27, 3.22,  14.56,
        13.25, 16.32, 1.68,  16.36, 16.00, 1.81,  16.51, 15.51, 2.60,  17.27,
        16.22, 1.56,  13.25, 16.32, 14.68, 16.36, 16.00, 14.81, 16.51, 15.51,
        15.60, 17.27, 16.22, 14.56,
    },
    {
        0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0,
        1, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1,
    },
    {
        0, 1, 2, 3, 4, 5, 0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 2, 3,
        4, 5, 0, 1, 0, 1, 0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 2, 3, 4, 5, 2, 3, 4, 5,
    },
};

inline const std::vector<std::vector<int>> image_neighbors = {
    {1, 32, 33, 34, 35}, {0, 32, 33, 34, 35}, {3, 4, 5, 6, 7},
    {2, 4, 5, 6, 7},     {2, 3, 5, 6, 7},     {2, 3, 4, 6, 7}};

}  // namespace deepmd_test
