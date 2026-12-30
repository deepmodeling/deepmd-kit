// SPDX-License-Identifier: LGPL-3.0-or-later
#include "commonTF.h"

#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <type_traits>

#include "select_map.h"

using namespace tensorflow;

void deepmd::check_status(const tensorflow::Status& status) {
  if (!status.ok()) {
    std::cout << status.ToString() << std::endl;
    throw deepmd::tf_exception(status.ToString());
  }
}

template <typename MODELTYPE, typename VALUETYPE>
int deepmd::session_input_tensors(
    std::vector<std::pair<std::string, Tensor>>& input_tensors,
    const std::vector<VALUETYPE>& dcoord_,
    const int& ntypes,
    const std::vector<int>& datype_,
    const std::vector<VALUETYPE>& dbox,
    const double& cell_size,
    const std::vector<VALUETYPE>& fparam_,
    const std::vector<VALUETYPE>& aparam__,
    const deepmd::AtomMap& atommap,
    const std::string scope,
    const bool aparam_nall) {
  // if datype.size is 0, not clear nframes; but 1 is just ok
  int nframes = datype_.size() > 0 ? (dcoord_.size() / 3 / datype_.size()) : 1;
  int nall = datype_.size();
  int nloc = nall;
  assert(nall * 3 * nframes == dcoord_.size());
  bool b_pbc = (dbox.size() == nframes * 9);

  std::vector<int> datype = atommap.get_type();
  std::vector<int> type_count(ntypes, 0);
  for (unsigned ii = 0; ii < datype.size(); ++ii) {
    type_count[datype[ii]]++;
  }
  datype.insert(datype.end(), datype_.begin() + nloc, datype_.end());

  TensorShape coord_shape;
  coord_shape.AddDim(nframes);
  coord_shape.AddDim(static_cast<int64_t>(nall) * 3);
  TensorShape type_shape;
  type_shape.AddDim(nframes);
  type_shape.AddDim(nall);
  TensorShape box_shape;
  box_shape.AddDim(nframes);
  box_shape.AddDim(9);
  TensorShape mesh_shape;
  if (b_pbc) {
    mesh_shape.AddDim(6);
  } else {
    mesh_shape.AddDim(0);
  }
  TensorShape natoms_shape;
  natoms_shape.AddDim(2 + ntypes);
  TensorShape fparam_shape;
  fparam_shape.AddDim(nframes);
  fparam_shape.AddDim(fparam_.size() / nframes);
  TensorShape aparam_shape;
  aparam_shape.AddDim(nframes);
  aparam_shape.AddDim(aparam__.size() / nframes);

  tensorflow::DataType model_type;
  if (std::is_same<MODELTYPE, double>::value) {
    model_type = tensorflow::DT_DOUBLE;
  } else if (std::is_same<MODELTYPE, float>::value) {
    model_type = tensorflow::DT_FLOAT;
  } else {
    throw deepmd::deepmd_exception("unsupported data type");
  }
  Tensor coord_tensor(model_type, coord_shape);
  Tensor box_tensor(model_type, box_shape);
  Tensor fparam_tensor(model_type, fparam_shape);
  Tensor aparam_tensor(model_type, aparam_shape);

  Tensor type_tensor(DT_INT32, type_shape);
  Tensor mesh_tensor(DT_INT32, mesh_shape);
  Tensor natoms_tensor(DT_INT32, natoms_shape);

  auto coord = coord_tensor.matrix<MODELTYPE>();
  auto type = type_tensor.matrix<int>();
  auto box = box_tensor.matrix<MODELTYPE>();
  auto mesh = mesh_tensor.flat<int>();
  auto natoms = natoms_tensor.flat<int>();
  auto fparam = fparam_tensor.matrix<MODELTYPE>();
  auto aparam = aparam_tensor.matrix<MODELTYPE>();

  std::vector<VALUETYPE> dcoord(dcoord_);
  atommap.forward<VALUETYPE>(dcoord.begin(), dcoord_.begin(), 3, nframes, nall);
  std::vector<VALUETYPE> aparam_(aparam__);
  if ((aparam_nall ? nall : nloc) > 0) {
    atommap.forward<VALUETYPE>(
        aparam_.begin(), aparam__.begin(),
        aparam__.size() / nframes / (aparam_nall ? nall : nloc), nframes,
        (aparam_nall ? nall : nloc));
  }
  // if == 0, aparam__.size should also be 0, so no need to forward

  for (int ii = 0; ii < nframes; ++ii) {
    for (int jj = 0; jj < nall * 3; ++jj) {
      coord(ii, jj) = dcoord[ii * nall * 3 + jj];
    }
    if (b_pbc) {
      for (int jj = 0; jj < 9; ++jj) {
        box(ii, jj) = dbox[ii * 9 + jj];
      }
    } else {
      for (int jj = 0; jj < 9; ++jj) {
        box(ii, jj) = 0.;
      }
    }
    for (int jj = 0; jj < nall; ++jj) {
      type(ii, jj) = datype[jj];
    }
    for (int jj = 0; jj < fparam_.size() / nframes; ++jj) {
      fparam(ii, jj) = fparam_[ii * fparam_.size() / nframes + jj];
    }
    for (int jj = 0; jj < aparam_.size() / nframes; ++jj) {
      aparam(ii, jj) = aparam_[ii * aparam_.size() / nframes + jj];
    }
  }
  if (b_pbc) {
    mesh(1 - 1) = 0;
    mesh(2 - 1) = 0;
    mesh(3 - 1) = 0;
    mesh(4 - 1) = 0;
    mesh(5 - 1) = 0;
    mesh(6 - 1) = 0;
  }
  natoms(0) = nloc;
  natoms(1) = nall;
  for (int ii = 0; ii < ntypes; ++ii) {
    natoms(ii + 2) = type_count[ii];
  }

  std::string prefix = "";
  if (scope != "") {
    prefix = scope + "/";
  }
  input_tensors = {
      {prefix + "t_coord", coord_tensor},   {prefix + "t_type", type_tensor},
      {prefix + "t_box", box_tensor},       {prefix + "t_mesh", mesh_tensor},
      {prefix + "t_natoms", natoms_tensor},
  };
  if (fparam_.size() > 0) {
    input_tensors.push_back({prefix + "t_fparam", fparam_tensor});
  }
  if (aparam_.size() > 0) {
    input_tensors.push_back({prefix + "t_aparam", aparam_tensor});
  }
  return nloc;
}

template <typename MODELTYPE, typename VALUETYPE>
int deepmd::session_input_tensors(
    std::vector<std::pair<std::string, Tensor>>& input_tensors,
    const std::vector<VALUETYPE>& dcoord_,
    const int& ntypes,
    const std::vector<int>& datype_,
    const std::vector<VALUETYPE>& dbox,
    InputNlist& dlist,
    const std::vector<VALUETYPE>& fparam_,
    const std::vector<VALUETYPE>& aparam__,
    const deepmd::AtomMap& atommap,
    const int nghost,
    const int ago,
    const std::string scope,
    const bool aparam_nall) {
  // if datype.size is 0, not clear nframes; but 1 is just ok
  int nframes = datype_.size() > 0 ? (dcoord_.size() / 3 / datype_.size()) : 1;
  int nall = datype_.size();
  int nloc = nall - nghost;
  assert(nall * 3 * nframes == dcoord_.size());
  assert(dbox.size() == nframes * 9);

  std::vector<int> datype = atommap.get_type();
  std::vector<int> type_count(ntypes, 0);
  for (unsigned ii = 0; ii < datype.size(); ++ii) {
    type_count[datype[ii]]++;
  }
  datype.insert(datype.end(), datype_.begin() + nloc, datype_.end());

  TensorShape coord_shape;
  coord_shape.AddDim(nframes);
  coord_shape.AddDim(static_cast<int64_t>(nall) * 3);
  TensorShape type_shape;
  type_shape.AddDim(nframes);
  type_shape.AddDim(nall);
  TensorShape box_shape;
  box_shape.AddDim(nframes);
  box_shape.AddDim(9);
  TensorShape mesh_shape;
  mesh_shape.AddDim(16);
  TensorShape natoms_shape;
  natoms_shape.AddDim(2 + ntypes);
  TensorShape fparam_shape;
  fparam_shape.AddDim(nframes);
  fparam_shape.AddDim(fparam_.size() / nframes);
  TensorShape aparam_shape;
  aparam_shape.AddDim(nframes);
  aparam_shape.AddDim(aparam__.size() / nframes);

  tensorflow::DataType model_type;
  if (std::is_same<MODELTYPE, double>::value) {
    model_type = tensorflow::DT_DOUBLE;
  } else if (std::is_same<MODELTYPE, float>::value) {
    model_type = tensorflow::DT_FLOAT;
  } else {
    throw deepmd::deepmd_exception("unsupported data type");
  }
  Tensor coord_tensor(model_type, coord_shape);
  Tensor box_tensor(model_type, box_shape);
  Tensor fparam_tensor(model_type, fparam_shape);
  Tensor aparam_tensor(model_type, aparam_shape);

  Tensor type_tensor(DT_INT32, type_shape);
  Tensor mesh_tensor(DT_INT32, mesh_shape);
  Tensor natoms_tensor(DT_INT32, natoms_shape);

  auto coord = coord_tensor.matrix<MODELTYPE>();
  auto type = type_tensor.matrix<int>();
  auto box = box_tensor.matrix<MODELTYPE>();
  auto mesh = mesh_tensor.flat<int>();
  auto natoms = natoms_tensor.flat<int>();
  auto fparam = fparam_tensor.matrix<MODELTYPE>();
  auto aparam = aparam_tensor.matrix<MODELTYPE>();

  std::vector<VALUETYPE> dcoord(dcoord_);
  atommap.forward<VALUETYPE>(dcoord.begin(), dcoord_.begin(), 3, nframes, nall);
  std::vector<VALUETYPE> aparam_(aparam__);
  if ((aparam_nall ? nall : nloc) > 0) {
    atommap.forward<VALUETYPE>(
        aparam_.begin(), aparam__.begin(),
        aparam__.size() / nframes / (aparam_nall ? nall : nloc), nframes,
        (aparam_nall ? nall : nloc));
  }
  // if == 0, aparam__.size should also be 0, so no need to forward

  for (int ii = 0; ii < nframes; ++ii) {
    for (int jj = 0; jj < nall * 3; ++jj) {
      coord(ii, jj) = dcoord[ii * nall * 3 + jj];
    }
    for (int jj = 0; jj < 9; ++jj) {
      box(ii, jj) = dbox[ii * 9 + jj];
    }
    for (int jj = 0; jj < nall; ++jj) {
      type(ii, jj) = datype[jj];
    }
    for (int jj = 0; jj < fparam_.size() / nframes; ++jj) {
      fparam(ii, jj) = fparam_[ii * fparam_.size() / nframes + jj];
    }
    for (int jj = 0; jj < aparam_.size() / nframes; ++jj) {
      aparam(ii, jj) = aparam_[ii * aparam_.size() / nframes + jj];
    }
  }

  for (int ii = 0; ii < 16; ++ii) {
    mesh(ii) = 0;
  }

  const int stride = sizeof(int*) / sizeof(int);
  assert(stride * sizeof(int) == sizeof(int*));
  assert(stride <= 4);
  mesh(0) = ago;
  mesh(1) = dlist.inum;
  mesh(2) = 0;
  mesh(3) = 0;
  memcpy(&mesh(4), &(dlist.ilist), sizeof(int*));
  memcpy(&mesh(8), &(dlist.numneigh), sizeof(int*));
  memcpy(&mesh(12), &(dlist.firstneigh), sizeof(int**));

  natoms(0) = nloc;
  natoms(1) = nall;
  for (int ii = 0; ii < ntypes; ++ii) {
    natoms(ii + 2) = type_count[ii];
  }

  std::string prefix = "";
  if (scope != "") {
    prefix = scope + "/";
  }
  input_tensors = {
      {prefix + "t_coord", coord_tensor},   {prefix + "t_type", type_tensor},
      {prefix + "t_box", box_tensor},       {prefix + "t_mesh", mesh_tensor},
      {prefix + "t_natoms", natoms_tensor},
  };
  if (fparam_.size() > 0) {
    input_tensors.push_back({prefix + "t_fparam", fparam_tensor});
  }
  if (aparam_.size() > 0) {
    input_tensors.push_back({prefix + "t_aparam", aparam_tensor});
  }
  return nloc;
}

template <typename MODELTYPE, typename VALUETYPE>
int deepmd::session_input_tensors_mixed_type(
    std::vector<std::pair<std::string, Tensor>>& input_tensors,
    const int& nframes,
    const std::vector<VALUETYPE>& dcoord_,
    const int& ntypes,
    const std::vector<int>& datype_,
    const std::vector<VALUETYPE>& dbox,
    const double& cell_size,
    const std::vector<VALUETYPE>& fparam_,
    const std::vector<VALUETYPE>& aparam__,
    const deepmd::AtomMap& atommap,
    const std::string scope,
    const bool aparam_nall) {
  int nall = datype_.size() / nframes;
  int nloc = nall;
  assert(nall * 3 * nframes == dcoord_.size());
  bool b_pbc = (dbox.size() == nframes * 9);

  std::vector<int> datype(datype_);
  atommap.forward<int>(datype.begin(), datype_.begin(), 1, nframes, nall);

  TensorShape coord_shape;
  coord_shape.AddDim(nframes);
  coord_shape.AddDim(static_cast<int64_t>(nall) * 3);
  TensorShape type_shape;
  type_shape.AddDim(nframes);
  type_shape.AddDim(nall);
  TensorShape box_shape;
  box_shape.AddDim(nframes);
  box_shape.AddDim(9);
  TensorShape mesh_shape;
  if (b_pbc) {
    mesh_shape.AddDim(7);
  } else {
    mesh_shape.AddDim(1);
  }
  TensorShape natoms_shape;
  natoms_shape.AddDim(2 + ntypes);
  TensorShape fparam_shape;
  fparam_shape.AddDim(nframes);
  fparam_shape.AddDim(fparam_.size() / nframes);
  TensorShape aparam_shape;
  aparam_shape.AddDim(nframes);
  aparam_shape.AddDim(aparam__.size() / nframes);

  tensorflow::DataType model_type;
  if (std::is_same<MODELTYPE, double>::value) {
    model_type = tensorflow::DT_DOUBLE;
  } else if (std::is_same<MODELTYPE, float>::value) {
    model_type = tensorflow::DT_FLOAT;
  } else {
    throw deepmd::deepmd_exception("unsupported data type");
  }
  Tensor coord_tensor(model_type, coord_shape);
  Tensor box_tensor(model_type, box_shape);
  Tensor fparam_tensor(model_type, fparam_shape);
  Tensor aparam_tensor(model_type, aparam_shape);

  Tensor type_tensor(DT_INT32, type_shape);
  Tensor mesh_tensor(DT_INT32, mesh_shape);
  Tensor natoms_tensor(DT_INT32, natoms_shape);

  auto coord = coord_tensor.matrix<MODELTYPE>();
  auto type = type_tensor.matrix<int>();
  auto box = box_tensor.matrix<MODELTYPE>();
  auto mesh = mesh_tensor.flat<int>();
  auto natoms = natoms_tensor.flat<int>();
  auto fparam = fparam_tensor.matrix<MODELTYPE>();
  auto aparam = aparam_tensor.matrix<MODELTYPE>();

  std::vector<VALUETYPE> dcoord(dcoord_);
  atommap.forward<VALUETYPE>(dcoord.begin(), dcoord_.begin(), 3, nframes, nall);
  std::vector<VALUETYPE> aparam_(aparam__);
  if ((aparam_nall ? nall : nloc) > 0) {
    atommap.forward<VALUETYPE>(
        aparam_.begin(), aparam__.begin(),
        aparam__.size() / nframes / (aparam_nall ? nall : nloc), nframes,
        (aparam_nall ? nall : nloc));
  }
  // if == 0, aparam__.size should also be 0, so no need to forward

  for (int ii = 0; ii < nframes; ++ii) {
    for (int jj = 0; jj < nall * 3; ++jj) {
      coord(ii, jj) = dcoord[ii * nall * 3 + jj];
    }
    if (b_pbc) {
      for (int jj = 0; jj < 9; ++jj) {
        box(ii, jj) = dbox[ii * 9 + jj];
      }
    } else {
      for (int jj = 0; jj < 9; ++jj) {
        box(ii, jj) = 0.;
      }
    }
    for (int jj = 0; jj < nall; ++jj) {
      type(ii, jj) = datype[ii * nall + jj];
    }
    for (int jj = 0; jj < fparam_.size() / nframes; ++jj) {
      fparam(ii, jj) = fparam_[ii * fparam_.size() / nframes + jj];
    }
    for (int jj = 0; jj < aparam_.size() / nframes; ++jj) {
      aparam(ii, jj) = aparam_[ii * aparam_.size() / nframes + jj];
    }
  }
  if (b_pbc) {
    mesh(1 - 1) = 0;
    mesh(2 - 1) = 0;
    mesh(3 - 1) = 0;
    mesh(4 - 1) = 0;
    mesh(5 - 1) = 0;
    mesh(6 - 1) = 0;
    mesh(7 - 1) = 0;
  } else {
    mesh(1 - 1) = 0;
  }
  natoms(0) = nloc;
  natoms(1) = nall;
  natoms(2) = nall;
  if (ntypes > 1) {
    for (int ii = 1; ii < ntypes; ++ii) {
      natoms(ii + 2) = 0;
    }
  }

  std::string prefix = "";
  if (scope != "") {
    prefix = scope + "/";
  }
  input_tensors = {
      {prefix + "t_coord", coord_tensor},   {prefix + "t_type", type_tensor},
      {prefix + "t_box", box_tensor},       {prefix + "t_mesh", mesh_tensor},
      {prefix + "t_natoms", natoms_tensor},
  };
  if (fparam_.size() > 0) {
    input_tensors.push_back({prefix + "t_fparam", fparam_tensor});
  }
  if (aparam_.size() > 0) {
    input_tensors.push_back({prefix + "t_aparam", aparam_tensor});
  }
  return nloc;
}

template <typename VT>
VT deepmd::session_get_scalar(Session* session,
                              const std::string name_,
                              const std::string scope) {
  std::string name = name_;
  if (scope != "") {
    name = scope + "/" + name;
  }
  std::vector<Tensor> output_tensors;
  deepmd::check_status(
      session->Run(std::vector<std::pair<std::string, Tensor>>({}),
                   {name.c_str()}, {}, &output_tensors));
  Tensor output_rc = output_tensors[0];
  auto orc = output_rc.flat<VT>();
  return orc(0);
}

template <typename VT>
void deepmd::session_get_vector(std::vector<VT>& o_vec,
                                Session* session,
                                const std::string name_,
                                const std::string scope) {
  std::string name = name_;
  if (scope != "") {
    name = scope + "/" + name;
  }
  std::vector<Tensor> output_tensors;
  deepmd::check_status(
      session->Run(std::vector<std::pair<std::string, Tensor>>({}),
                   {name.c_str()}, {}, &output_tensors));
  Tensor output_rc = output_tensors[0];
  assert(1 == output_rc.shape().dims());
  int dof = output_rc.shape().dim_size(0);
  o_vec.resize(dof);
  auto orc = output_rc.flat<VT>();
  for (int ii = 0; ii < dof; ++ii) {
    o_vec[ii] = orc(ii);
  }
}

int deepmd::session_get_dtype(tensorflow::Session* session,
                              const std::string name_,
                              const std::string scope) {
  std::string name = name_;
  if (scope != "") {
    name = scope + "/" + name;
  }
  std::vector<Tensor> output_tensors;
  deepmd::check_status(
      session->Run(std::vector<std::pair<std::string, Tensor>>({}),
                   {name.c_str()}, {}, &output_tensors));
  Tensor output_rc = output_tensors[0];
  // cast enum to int
  return (int)output_rc.dtype();
}

template int deepmd::session_get_scalar<int>(Session*,
                                             const std::string,
                                             const std::string);

template bool deepmd::session_get_scalar<bool>(Session*,
                                               const std::string,
                                               const std::string);

template void deepmd::session_get_vector<int>(std::vector<int>&,
                                              Session*,
                                              const std::string,
                                              const std::string);

template float deepmd::session_get_scalar<float>(Session*,
                                                 const std::string,
                                                 const std::string);

template void deepmd::session_get_vector<float>(std::vector<float>&,
                                                Session*,
                                                const std::string,
                                                const std::string);

template double deepmd::session_get_scalar<double>(Session*,
                                                   const std::string,
                                                   const std::string);

template void deepmd::session_get_vector<double>(std::vector<double>&,
                                                 Session*,
                                                 const std::string,
                                                 const std::string);

template deepmd::STRINGTYPE deepmd::session_get_scalar<deepmd::STRINGTYPE>(
    Session*, const std::string, const std::string);

template void deepmd::session_get_vector<deepmd::STRINGTYPE>(
    std::vector<deepmd::STRINGTYPE>&,
    Session*,
    const std::string,
    const std::string);

template void deepmd::select_map<deepmd::STRINGTYPE>(
    std::vector<deepmd::STRINGTYPE>& out,
    const std::vector<deepmd::STRINGTYPE>& in,
    const std::vector<int>& idx_map,
    const int& stride,
    const int& nframes,
    const int& nall1,
    const int& nall2);

template void deepmd::select_map<deepmd::STRINGTYPE>(
    typename std::vector<deepmd::STRINGTYPE>::iterator out,
    const typename std::vector<deepmd::STRINGTYPE>::const_iterator in,
    const std::vector<int>& idx_map,
    const int& stride,
    const int& nframes,
    const int& nall1,
    const int& nall2);

template void deepmd::select_map_inv<deepmd::STRINGTYPE>(
    std::vector<deepmd::STRINGTYPE>& out,
    const std::vector<deepmd::STRINGTYPE>& in,
    const std::vector<int>& idx_map,
    const int& stride);

template void deepmd::select_map_inv<deepmd::STRINGTYPE>(
    typename std::vector<deepmd::STRINGTYPE>::iterator out,
    const typename std::vector<deepmd::STRINGTYPE>::const_iterator in,
    const std::vector<int>& idx_map,
    const int& stride);

template int deepmd::session_input_tensors<double, double>(
    std::vector<std::pair<std::string, tensorflow::Tensor>>& input_tensors,
    const std::vector<double>& dcoord_,
    const int& ntypes,
    const std::vector<int>& datype_,
    const std::vector<double>& dbox,
    const double& cell_size,
    const std::vector<double>& fparam_,
    const std::vector<double>& aparam_,
    const deepmd::AtomMap& atommap,
    const std::string scope,
    const bool aparam_nall);
template int deepmd::session_input_tensors<float, double>(
    std::vector<std::pair<std::string, tensorflow::Tensor>>& input_tensors,
    const std::vector<double>& dcoord_,
    const int& ntypes,
    const std::vector<int>& datype_,
    const std::vector<double>& dbox,
    const double& cell_size,
    const std::vector<double>& fparam_,
    const std::vector<double>& aparam_,
    const deepmd::AtomMap& atommap,
    const std::string scope,
    const bool aparam_nall);

template int deepmd::session_input_tensors<double, float>(
    std::vector<std::pair<std::string, tensorflow::Tensor>>& input_tensors,
    const std::vector<float>& dcoord_,
    const int& ntypes,
    const std::vector<int>& datype_,
    const std::vector<float>& dbox,
    const double& cell_size,
    const std::vector<float>& fparam_,
    const std::vector<float>& aparam_,
    const deepmd::AtomMap& atommap,
    const std::string scope,
    const bool aparam_nall);
template int deepmd::session_input_tensors<float, float>(
    std::vector<std::pair<std::string, tensorflow::Tensor>>& input_tensors,
    const std::vector<float>& dcoord_,
    const int& ntypes,
    const std::vector<int>& datype_,
    const std::vector<float>& dbox,
    const double& cell_size,
    const std::vector<float>& fparam_,
    const std::vector<float>& aparam_,
    const deepmd::AtomMap& atommap,
    const std::string scope,
    const bool aparam_nall);

template int deepmd::session_input_tensors<double, double>(
    std::vector<std::pair<std::string, tensorflow::Tensor>>& input_tensors,
    const std::vector<double>& dcoord_,
    const int& ntypes,
    const std::vector<int>& datype_,
    const std::vector<double>& dbox,
    InputNlist& dlist,
    const std::vector<double>& fparam_,
    const std::vector<double>& aparam_,
    const deepmd::AtomMap& atommap,
    const int nghost,
    const int ago,
    const std::string scope,
    const bool aparam_nall);
template int deepmd::session_input_tensors<float, double>(
    std::vector<std::pair<std::string, tensorflow::Tensor>>& input_tensors,
    const std::vector<double>& dcoord_,
    const int& ntypes,
    const std::vector<int>& datype_,
    const std::vector<double>& dbox,
    InputNlist& dlist,
    const std::vector<double>& fparam_,
    const std::vector<double>& aparam_,
    const deepmd::AtomMap& atommap,
    const int nghost,
    const int ago,
    const std::string scope,
    const bool aparam_nall);

template int deepmd::session_input_tensors<double, float>(
    std::vector<std::pair<std::string, tensorflow::Tensor>>& input_tensors,
    const std::vector<float>& dcoord_,
    const int& ntypes,
    const std::vector<int>& datype_,
    const std::vector<float>& dbox,
    InputNlist& dlist,
    const std::vector<float>& fparam_,
    const std::vector<float>& aparam_,
    const deepmd::AtomMap& atommap,
    const int nghost,
    const int ago,
    const std::string scope,
    const bool aparam_nall);
template int deepmd::session_input_tensors<float, float>(
    std::vector<std::pair<std::string, tensorflow::Tensor>>& input_tensors,
    const std::vector<float>& dcoord_,
    const int& ntypes,
    const std::vector<int>& datype_,
    const std::vector<float>& dbox,
    InputNlist& dlist,
    const std::vector<float>& fparam_,
    const std::vector<float>& aparam_,
    const deepmd::AtomMap& atommap,
    const int nghost,
    const int ago,
    const std::string scope,
    const bool aparam_nall);

template int deepmd::session_input_tensors_mixed_type<double, double>(
    std::vector<std::pair<std::string, tensorflow::Tensor>>& input_tensors,
    const int& nframes,
    const std::vector<double>& dcoord_,
    const int& ntypes,
    const std::vector<int>& datype_,
    const std::vector<double>& dbox,
    const double& cell_size,
    const std::vector<double>& fparam_,
    const std::vector<double>& aparam_,
    const deepmd::AtomMap& atommap,
    const std::string scope,
    const bool aparam_nall);
template int deepmd::session_input_tensors_mixed_type<float, double>(
    std::vector<std::pair<std::string, tensorflow::Tensor>>& input_tensors,
    const int& nframes,
    const std::vector<double>& dcoord_,
    const int& ntypes,
    const std::vector<int>& datype_,
    const std::vector<double>& dbox,
    const double& cell_size,
    const std::vector<double>& fparam_,
    const std::vector<double>& aparam_,
    const deepmd::AtomMap& atommap,
    const std::string scope,
    const bool aparam_nall);

template int deepmd::session_input_tensors_mixed_type<double, float>(
    std::vector<std::pair<std::string, tensorflow::Tensor>>& input_tensors,
    const int& nframes,
    const std::vector<float>& dcoord_,
    const int& ntypes,
    const std::vector<int>& datype_,
    const std::vector<float>& dbox,
    const double& cell_size,
    const std::vector<float>& fparam_,
    const std::vector<float>& aparam_,
    const deepmd::AtomMap& atommap,
    const std::string scope,
    const bool aparam_nall);
template int deepmd::session_input_tensors_mixed_type<float, float>(
    std::vector<std::pair<std::string, tensorflow::Tensor>>& input_tensors,
    const int& nframes,
    const std::vector<float>& dcoord_,
    const int& ntypes,
    const std::vector<int>& datype_,
    const std::vector<float>& dbox,
    const double& cell_size,
    const std::vector<float>& fparam_,
    const std::vector<float>& aparam_,
    const deepmd::AtomMap& atommap,
    const std::string scope,
    const bool aparam_nall);
