// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <stdexcept>
#include <vector>

namespace deepmd {
namespace detail {

/// Initialize TensorOutputs<T> output{} and set only requested pointers.
template <typename T>
struct TensorOutputs {
  std::vector<T>* global;
  std::vector<T>* force;
  std::vector<T>* virial;
  std::vector<T>* atomic;
  std::vector<T>* atom_virial;
};

/**
 * @brief Evaluate a dipole or polarizability model for one frame.
 *
 * The frame contains N Cartesian coordinates in angstroms, N type indices
 * and either an empty cell or three lattice vectors in row-major order.
 * An external neighbor list addresses N sites including the last nghost
 * images. Only local sites contribute to the global tensor. Message-passing
 * models require one MPI rank with an external list. Full-graph message
 * passing also requires a complete frame without retained ghosts. A complete
 * frame can instead be passed without a list so the model builds its own.
 *
 * The output width D is 3 for a vector and 9 for a row-major matrix.
 * Atomic values have shape (N, D), with zero rows for ghosts and excluded
 * atoms. Global values have shape (D). For differentiable models the negative
 * coordinate and deformation derivatives have shapes (D, N, 3) and (D, 9).
 * Atomic virials have shape (D, N, 9). Derivatives retain ghost contributions
 * for the caller's reverse communication.
 */
template <class Model, class InputNlist>
class TensorCompute {
 public:
  /// Evaluate atomic values.
  template <typename T>
  void compute(std::vector<T>& atomic,
               const std::vector<T>& coord,
               const std::vector<int>& atype,
               const std::vector<T>& box) {
    evaluate<T>({nullptr, nullptr, nullptr, &atomic, nullptr}, coord, atype,
                box);
  }

  template <typename T>
  void compute(std::vector<T>& atomic,
               const std::vector<T>& coord,
               const std::vector<int>& atype,
               const std::vector<T>& box,
               int nghost,
               const InputNlist& list) {
    evaluate<T>({nullptr, nullptr, nullptr, &atomic, nullptr}, coord, atype,
                box, nghost, &list);
  }

  /// Evaluate global and atomic values without requesting derivatives.
  template <typename T>
  void compute(std::vector<T>& global,
               std::vector<T>& atomic,
               const std::vector<T>& coord,
               const std::vector<int>& atype,
               const std::vector<T>& box) {
    evaluate<T>({&global, nullptr, nullptr, &atomic, nullptr}, coord, atype,
                box);
  }

  template <typename T>
  void compute(std::vector<T>& global,
               std::vector<T>& atomic,
               const std::vector<T>& coord,
               const std::vector<int>& atype,
               const std::vector<T>& box,
               int nghost,
               const InputNlist& list) {
    evaluate<T>({&global, nullptr, nullptr, &atomic, nullptr}, coord, atype,
                box, nghost, &list);
  }

  /// Evaluate the global tensor and its component-wise derivatives.
  template <typename T>
  void compute(std::vector<T>& global,
               std::vector<T>& force,
               std::vector<T>& virial,
               const std::vector<T>& coord,
               const std::vector<int>& atype,
               const std::vector<T>& box) {
    evaluate<T>({&global, &force, &virial, nullptr, nullptr}, coord, atype,
                box);
  }

  template <typename T>
  void compute(std::vector<T>& global,
               std::vector<T>& force,
               std::vector<T>& virial,
               const std::vector<T>& coord,
               const std::vector<int>& atype,
               const std::vector<T>& box,
               int nghost,
               const InputNlist& list) {
    evaluate<T>({&global, &force, &virial, nullptr, nullptr}, coord, atype, box,
                nghost, &list);
  }

  /// Evaluate all values and component-wise derivatives.
  template <typename T>
  void compute(std::vector<T>& global,
               std::vector<T>& force,
               std::vector<T>& virial,
               std::vector<T>& atomic,
               std::vector<T>& atom_virial,
               const std::vector<T>& coord,
               const std::vector<int>& atype,
               const std::vector<T>& box) {
    evaluate<T>({&global, &force, &virial, &atomic, &atom_virial}, coord, atype,
                box);
  }

  template <typename T>
  void compute(std::vector<T>& global,
               std::vector<T>& force,
               std::vector<T>& virial,
               std::vector<T>& atomic,
               std::vector<T>& atom_virial,
               const std::vector<T>& coord,
               const std::vector<int>& atype,
               const std::vector<T>& box,
               int nghost,
               const InputNlist& list) {
    evaluate<T>({&global, &force, &virial, &atomic, &atom_virial}, coord, atype,
                box, nghost, &list);
  }

  /// Evaluate a subset of the tensor outputs. Null pointers omit fields.
  /// Invalid ghost counts or a missing neighbor list for ghost atoms raise
  /// std::invalid_argument.
  template <typename T>
  void evaluate(TensorOutputs<T> output,
                const std::vector<T>& coord,
                const std::vector<int>& atype,
                const std::vector<T>& box,
                int nghost = 0,
                const InputNlist* list = nullptr) {
    if (nghost < 0 || static_cast<std::size_t>(nghost) > atype.size() ||
        (nghost != 0 && !list)) {
      throw std::invalid_argument(
          "Expected 0 <= nghost <= natoms and a neighbor list for ghost "
          "atoms.");
    }
    static_cast<Model&>(*this).evaluate_frame(output, coord, atype, box, nghost,
                                              list);
  }
};
}  // namespace detail
}  // namespace deepmd
