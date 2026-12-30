%module deepmd

%{
#include <deepmd/deepmd.hpp>
using namespace deepmd::hpp;
%}

%include "std_string.i"
%include "std_vector.i"
%include "std_except.i"
%include "typemaps.i"

%exception {
  try {
    $action
  } catch (const std::exception& e) {
    // Overload dispatch treats SWIG_exception as an argument mismatch.
    // A selected overload's error must reach the JavaScript caller.
    SWIG_V8_Raise(e.what());
    SWIG_fail;
  }
}

namespace std {
   %template(vectori) vector<int>;
   %template(vectord) vector<double>;
   %template(vectorb) vector<bool>;
   %template(vectorstr) vector<string>;
   %template(vectorvectord) vector<vector<double>>;
};

%apply double& INOUT { double& ener };

%typemap(in, numinputs=0) std::string& type_map (std::string temp) {
  $1 = &temp;
}
%typemap(argout) std::string& type_map {
  $result = SWIG_From_std_string(*$1);
}

%ignore deepmd::hpp::detail;
%ignore deepmd::hpp::InputNlist::operator=;
%ignore deepmd::detail::TensorOutputs;
%ignore deepmd::detail::TensorCompute::evaluate;
%nodefaultctor deepmd::detail::TensorCompute;

namespace deepmd {
namespace hpp {
struct InputNlist;
class DeepTensor;
}  // namespace hpp
}  // namespace deepmd

%include "deepmd/tensor.h"
%template(DeepTensorCompute) deepmd::detail::TensorCompute<deepmd::hpp::DeepTensor, deepmd::hpp::InputNlist>;
%extend deepmd::detail::TensorCompute<deepmd::hpp::DeepTensor, deepmd::hpp::InputNlist> {
   %template(compute) compute<double>;
};

%include "deepmd/deepmd.hpp"

%extend deepmd::hpp::DeepPot {
   %template(compute) compute<double, double>;
   %template(compute) compute<double, std::vector<double>>;
   %template(compute_mixed_type) compute_mixed_type<double, double>;
   %template(compute_mixed_type) compute_mixed_type<double, std::vector<double>>;
};
%extend deepmd::hpp::DeepSpin {
   %template(compute) compute<double, double>;
   %template(compute) compute<double, std::vector<double>>;
};
%extend deepmd::hpp::DeepBaseModelDevi {
   %template(compute_avg) compute_avg<double>;
   %template(compute_std) compute_std<double>;
   %template(compute_relative_std) compute_relative_std<double>;
   %template(compute_std_f) compute_std_f<double>;
   %template(compute_relative_std_f) compute_relative_std_f<double>;
};
%extend deepmd::hpp::DeepPotModelDevi {
   %template(compute) compute<double>;
};
%extend deepmd::hpp::DeepSpinModelDevi {
   %template(compute) compute<double>;
};
