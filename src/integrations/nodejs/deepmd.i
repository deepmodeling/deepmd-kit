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
  } catch (const deepmd::hpp::deepmd_exception& e) {
    // Overload dispatch treats SWIG_exception as an argument mismatch.
    // A selected overload's model error must reach the JavaScript caller.
    SWIG_V8_Raise(e.what());
    SWIG_fail;
  }
}

namespace std {
   %template(vectori) vector<int>;
   %template(vectord) vector<double>;
};

%apply double& INOUT { double& ener };

%include "deepmd/deepmd.hpp"

%extend deepmd::hpp::DeepPot {
   %template(compute) compute<double,double>;
   %template(compute_mixed_type) compute_mixed_type<double,double>;
};
%extend deepmd::hpp::DeepPotModelDevi {
   %template(compute) compute<double>;
};
