// SPDX-License-Identifier: LGPL-3.0-or-later
#include "DeepBaseModel.h"

#include <numeric>

#include "DomainFailure.h"
#include "ensemble_statistics.h"

using namespace deepmd;

DeepBaseModel::DeepBaseModel() = default;

DeepBaseModel& DeepBaseModel::operator=(const DeepBaseModel&) = default;

DeepBaseModelBackend& DeepBaseModel::backend() const {
  if (!dpbase) {
    throw deepmd_exception("Initialize the model with a .pt2 file first.");
  }
  return *dpbase;
}

DeepBaseModel::~DeepBaseModel() = default;

void DeepBaseModel::print_summary(const std::string& pre) const {
  deepmd::print_summary(pre);
}

double DeepBaseModel::cutoff() const { return backend().cutoff(); }

int DeepBaseModel::numb_types() const { return backend().numb_types(); }

int DeepBaseModel::numb_types_spin() const {
  return backend().numb_types_spin();
}

bool DeepBaseModel::requires_global_natoms() const {
  return backend().requires_global_natoms();
}

void DeepBaseModel::set_global_natoms(std::int64_t count) {
  backend().set_global_natoms(count);
}

int DeepBaseModel::dim_fparam() const { return backend().dim_fparam(); }

int DeepBaseModel::dim_aparam() const { return backend().dim_aparam(); }

void DeepBaseModel::get_type_map(std::string& type_map) {
  backend().get_type_map(type_map);
}

const std::vector<std::string>& DeepBaseModel::get_citation_keys() const {
  static const std::vector<std::string> empty;
  return dpbase ? backend().get_citation_keys() : empty;
}

bool DeepBaseModel::is_aparam_nall() const {
  return backend().is_aparam_nall();
}

bool DeepBaseModel::has_default_fparam() const {
  return backend().has_default_fparam();
}

DeepBaseModelDevi::DeepBaseModelDevi() = default;

DeepBaseModelDevi& DeepBaseModelDevi::operator=(const DeepBaseModelDevi&) =
    default;

DeepBaseModelDevi::~DeepBaseModelDevi() = default;

void DeepBaseModelDevi::reject_input(const InputNlist& list,
                                     std::size_t submitted) const {
  detail::DomainFailure{list, false}.report(*this, submitted);
}

template <typename VALUETYPE>
void DeepBaseModelDevi::compute_avg(VALUETYPE& dener,
                                    const std::vector<VALUETYPE>& all_energy) {
  detail::check_model_count<deepmd_exception>(all_energy.size(),
                                              dpbases.size());
  dener = std::accumulate(all_energy.begin(), all_energy.end(), VALUETYPE{}) /
          static_cast<VALUETYPE>(all_energy.size());
}

template void DeepBaseModelDevi::compute_avg<double>(
    double& dener, const std::vector<double>& all_energy);

template void DeepBaseModelDevi::compute_avg<float>(
    float& dener, const std::vector<float>& all_energy);

template <typename VALUETYPE>
void DeepBaseModelDevi::compute_avg(
    std::vector<VALUETYPE>& avg,
    const std::vector<std::vector<VALUETYPE>>& xx) {
  deepmd::detail::ensemble_mean<deepmd_exception>(avg, xx, dpbases.size());
}

template void DeepBaseModelDevi::compute_avg<double>(
    std::vector<double>& avg, const std::vector<std::vector<double>>& xx);

template void DeepBaseModelDevi::compute_avg<float>(
    std::vector<float>& avg, const std::vector<std::vector<float>>& xx);

template <typename VALUETYPE>
void DeepBaseModelDevi::compute_std(
    std::vector<VALUETYPE>& std,
    const std::vector<VALUETYPE>& avg,
    const std::vector<std::vector<VALUETYPE>>& xx,
    const int& stride) {
  deepmd::detail::ensemble_deviation<deepmd_exception>(std, avg, xx,
                                                       dpbases.size(), stride);
}

template void DeepBaseModelDevi::compute_std<double>(
    std::vector<double>& std,
    const std::vector<double>& avg,
    const std::vector<std::vector<double>>& xx,
    const int& stride);

template void DeepBaseModelDevi::compute_std<float>(
    std::vector<float>& std,
    const std::vector<float>& avg,
    const std::vector<std::vector<float>>& xx,
    const int& stride);

template <typename VALUETYPE>
void DeepBaseModelDevi::compute_std_e(
    std::vector<VALUETYPE>& std,
    const std::vector<VALUETYPE>& avg,
    const std::vector<std::vector<VALUETYPE>>& xx) {
  compute_std(std, avg, xx, 1);
}

template void DeepBaseModelDevi::compute_std_e<double>(
    std::vector<double>& std,
    const std::vector<double>& avg,
    const std::vector<std::vector<double>>& xx);

template void DeepBaseModelDevi::compute_std_e<float>(
    std::vector<float>& std,
    const std::vector<float>& avg,
    const std::vector<std::vector<float>>& xx);

template <typename VALUETYPE>
void DeepBaseModelDevi::compute_std_f(
    std::vector<VALUETYPE>& std,
    const std::vector<VALUETYPE>& avg,
    const std::vector<std::vector<VALUETYPE>>& xx) {
  compute_std(std, avg, xx, 3);
}

template void DeepBaseModelDevi::compute_std_f<double>(
    std::vector<double>& std,
    const std::vector<double>& avg,
    const std::vector<std::vector<double>>& xx);

template void DeepBaseModelDevi::compute_std_f<float>(
    std::vector<float>& std,
    const std::vector<float>& avg,
    const std::vector<std::vector<float>>& xx);

template <typename VALUETYPE>
void DeepBaseModelDevi::compute_relative_std(std::vector<VALUETYPE>& std,
                                             const std::vector<VALUETYPE>& avg,
                                             const VALUETYPE eps,
                                             const int& stride) {
  deepmd::detail::relative_deviation<deepmd_exception>(std, avg, eps, stride);
}

template void DeepBaseModelDevi::compute_relative_std<double>(
    std::vector<double>& std,
    const std::vector<double>& avg,
    const double eps,
    const int& stride);

template void DeepBaseModelDevi::compute_relative_std<float>(
    std::vector<float>& std,
    const std::vector<float>& avg,
    const float eps,
    const int& stride);

template <typename VALUETYPE>
void DeepBaseModelDevi::compute_relative_std_f(
    std::vector<VALUETYPE>& std,
    const std::vector<VALUETYPE>& avg,
    const VALUETYPE eps) {
  compute_relative_std(std, avg, eps, 3);
}

template void DeepBaseModelDevi::compute_relative_std_f<double>(
    std::vector<double>& std, const std::vector<double>& avg, const double eps);

template void DeepBaseModelDevi::compute_relative_std_f<float>(
    std::vector<float>& std, const std::vector<float>& avg, const float eps);
