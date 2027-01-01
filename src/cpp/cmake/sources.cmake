# SPDX-License-Identifier: LGPL-3.0-or-later

target_sources(
  deepmd_torch
  PRIVATE api/c_api.cc
          api/deviation.cc
          runtime/exchange/domain.cc
          runtime/program/program.cc
          runtime/program/binding.cc
          runtime/session/session.cc
          runtime/session/frames.cc
          runtime/session/result.cc)
