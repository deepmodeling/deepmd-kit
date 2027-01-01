# SPDX-License-Identifier: LGPL-3.0-or-later

target_sources(
  deepmd_torch
  PRIVATE registration/operators.cc
          dpa4c/ops.cc
          exchange/border_exchange.cc
          exchange/border_plan.cc
          fitting/ops.cc
          graph/ops.cc
          long_range/ops.cc
          tabulation/ops.cc)
