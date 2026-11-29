#pragma once
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

#include "Generator.hpp"
#include "Tensor.hpp"
#include "Type.hpp"
#include "UniTensor.hpp"
#include "backend/lapack_wrapper.hpp"
#include "cytnx_error.hpp"

namespace cytnx {
  namespace linalg {

    // Happy-breakdown threshold shared by Lanczos_Gnd and Lanczos_Gnd_Ut. A residual norm beta_i
    // that is not larger than this value times the size of the Lanczos coefficients is roundoff:
    // the Krylov space is then an invariant subspace of the operator, and dividing by beta_i would
    // turn that roundoff into a spurious Krylov vector. The factor of 100 matches the one
    // Lanczos_Exp uses.
    //
    // working_dtype is the precision in which the residual is actually computed; see
    // lanczos_gnd_working_dtype().
    inline double lanczos_gnd_breakdown_tolerance(unsigned int working_dtype) {
      constexpr double roundoff_factor = 100.0;
      if (working_dtype == Type.Float || working_dtype == Type.ComplexFloat) {
        return roundoff_factor * std::numeric_limits<float>::epsilon();
      }
      return roundoff_factor * std::numeric_limits<double>::epsilon();
    }

    // Dtype of the Krylov vectors for an input vector of the given floating dtype: Double or
    // ComplexDouble, whatever the precision of the operator.
    inline unsigned int lanczos_gnd_vector_dtype(unsigned int dtype) {
      return Type.is_complex(dtype) ? Type.ComplexDouble : Type.Double;
    }

    // Real dtype in which a Lanczos residual H v - alpha v is computed: the less precise of the
    // Krylov vector v and of the operator's result H v. A Float operator whose matvec promotes to
    // the Double Krylov vectors works in Double; one that returns Float results works in Float.
    inline unsigned int lanczos_gnd_working_dtype(unsigned int krylov_dtype,
                                                  unsigned int matvec_dtype) {
      const auto is_single = [](unsigned int dtype) {
        return dtype == Type.Float || dtype == Type.ComplexFloat;
      };
      return (is_single(krylov_dtype) || is_single(matvec_dtype)) ? Type.Float : Type.Double;
    }

    // Lowest eigenpair of the symmetric tridiagonal Lanczos matrix T_k.
    struct LanczosTridiagGround {
      double energy = 0.0;
      // Components of the lowest eigenvector of T_k in the Krylov basis; empty unless requested.
      std::vector<double> vec;
    };

    // Solves the projected eigenproblem of T_k = tridiag(beta, alpha, beta) on the host with
    // LAPACKE_dstev. alpha holds the k diagonal entries and beta at least k - 1 off-diagonal
    // entries (only the first k - 1 are used). Keeping T_k on the host avoids allocating device
    // tensors for k numbers and the device synchronization a device-to-host read implies.
    inline LanczosTridiagGround lanczos_tridiag_ground(const std::vector<double> &alpha,
                                                       const std::vector<double> &beta,
                                                       bool want_vec) {
      const std::int64_t k = std::ssize(alpha);
      cytnx_error_msg(k < 1, "[ERROR][Lanczos] the Krylov matrix is empty.%s", "\n");
      cytnx_error_msg(std::ssize(beta) < k - 1,
                      "[ERROR][Lanczos] the Krylov matrix needs %lld off-diagonal entries but "
                      "%lld are given.\n",
                      static_cast<long long>(k - 1), static_cast<long long>(std::ssize(beta)));

      // LAPACK overwrites both arrays, so work on copies.
      std::vector<double> diag(alpha);
      std::vector<double> sub_diag(beta.begin(), beta.begin() + (k - 1));
      // dstev never reads E when N = 1, but give it a valid pointer anyway.
      if (sub_diag.empty()) sub_diag.push_back(0.0);
      std::vector<double> z;
      lapack_int ldz = 1;
      if (want_vec) {
        z.resize(static_cast<std::size_t>(k * k));
        ldz = static_cast<lapack_int>(k);
      } else {
        z.resize(1);
      }
      const lapack_int info =
        LAPACKE_dstev(LAPACK_COL_MAJOR, want_vec ? 'V' : 'N', static_cast<lapack_int>(k),
                      diag.data(), sub_diag.data(), z.data(), ldz);
      cytnx_error_msg(info != 0, "Error in Lapack function 'dstev': Lapack INFO = %d\n", info);

      LanczosTridiagGround out;
      // dstev returns the eigenvalues in ascending order; in column-major storage the first
      // eigenvector is the first k entries of z.
      out.energy = diag[0];
      if (want_vec) out.vec.assign(z.begin(), z.begin() + k);
      return out;
    }

    // Lowest eigenvalue of T_k in the form Lanczos_Gnd and Lanczos_Gnd_Ut return it: a rank-0
    // Tensor of the given dtype on the given device. The element is selected on the host, so the
    // only device work is the single host-to-device copy.
    inline Tensor lanczos_energy_tensor(double energy, unsigned int dtype, int device) {
      Tensor energies = zeros({1}, Type.Double);
      energies.at<cytnx_double>({0}) = energy;
      Tensor energy_scalar = energies.astype(dtype)(0);
      return energy_scalar.to(device);
    }

    // Structure of a Krylov vector that every LinOp::matvec result must share. It holds only
    // metadata (the bonds are cloned), so keeping it for the whole iteration does not keep a
    // tensor's element buffer alive.
    struct LanczosKrylovStructure {
      int uten_type = 0;
      std::string uten_type_str;
      std::vector<std::string> labels;
      std::vector<Bond> bonds;

      static LanczosKrylovStructure of(const UniTensor &v) {
        LanczosKrylovStructure out;
        out.uten_type = v.uten_type();
        out.uten_type_str = v.uten_type_str();
        out.labels = v.labels();
        out.bonds.reserve(v.bonds().size());
        for (const Bond &bond : v.bonds()) out.bonds.push_back(bond.clone());
        return out;
      }
    };

    // Checks that a LinOp::matvec result has the structure of the reference Krylov vector:
    // the same UniTensor type, labels and bonds (number, types/directions, dimensions, quantum
    // numbers and degeneracies). When check_diag is true, the diagonal-storage flag must also
    // match expect_diag. step is the Lanczos step, used in the error message only.
    inline void lanczos_check_matvec_structure(const LanczosKrylovStructure &ref,
                                               const UniTensor &out, bool check_diag,
                                               bool expect_diag, std::int64_t step) {
      cytnx_error_msg(out.uten_type() != ref.uten_type,
                      "[ERROR][Lanczos] LinOp.matvec(UniTensor) at step %lld returned a UniTensor "
                      "of type %s, but the Krylov vectors are of type %s.\n",
                      static_cast<long long>(step), out.uten_type_str().c_str(),
                      ref.uten_type_str.c_str());
      if (check_diag) {
        cytnx_error_msg(out.is_diag() != expect_diag,
                        "[ERROR][Lanczos] LinOp.matvec(UniTensor) at step %lld returned a "
                        "UniTensor with is_diag() = %d, but earlier results have is_diag() = %d; "
                        "the operator must return the same storage form at every step.\n",
                        static_cast<long long>(step), static_cast<int>(out.is_diag()),
                        static_cast<int>(expect_diag));
      }
      cytnx_error_msg(out.labels() != ref.labels,
                      "[ERROR][Lanczos] LinOp.matvec(UniTensor) at step %lld returned a UniTensor "
                      "whose labels differ from those of the input vector.\n",
                      static_cast<long long>(step));
      const std::vector<Bond> &out_bonds = out.bonds();
      const std::vector<Bond> &ref_bonds = ref.bonds;
      cytnx_error_msg(out_bonds.size() != ref_bonds.size(),
                      "[ERROR][Lanczos] LinOp.matvec(UniTensor) at step %lld returned a UniTensor "
                      "with %lld bonds, but the input vector has %lld.\n",
                      static_cast<long long>(step), static_cast<long long>(out_bonds.size()),
                      static_cast<long long>(ref_bonds.size()));
      for (std::size_t b = 0; b < ref_bonds.size(); b++) {
        cytnx_error_msg(out_bonds[b] != ref_bonds[b],
                        "[ERROR][Lanczos] LinOp.matvec(UniTensor) at step %lld returned a "
                        "UniTensor whose bond %lld (type, dimension or quantum numbers) differs "
                        "from that of the input vector.\n",
                        static_cast<long long>(step), static_cast<long long>(b));
      }
    }

  }  // namespace linalg
}  // namespace cytnx
