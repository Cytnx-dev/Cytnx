#include "linalg.hpp"
#include "Generator.hpp"
#include "random.hpp"
#include "Tensor.hpp"
#include "LinOp.hpp"

#include <algorithm>
#include <cfloat>
#include <vector>
#include <cmath>
#include "UniTensor.hpp"
#include "utils/vec_print.hpp"
#include <iomanip>

#include "Lanczos_Gnd_breakdown.hpp"

namespace cytnx {
  namespace linalg {
    typedef Accessor ac;

    // <A|B>
    static Scalar _Dot(const UniTensor &A, const UniTensor &B) {
      // For a fermionic tensor the bra-ket contraction carries sign flips; applying
      // fermion_twists() to the dagger (bra) operand cancels them so the result is the true scalar
      // product. For bosonic/dense tensors fermion_twists() is not defined, so use the plain
      // contraction.
      if (A.uten_type() == UTenType.BlockFermionic)
        return Contract(A.Dagger().fermion_twists(), B).item();
      return Contract(A.Dagger(), B).item();
    }

    // Removes from v its components along the orthonormal vectors in basis (one classical
    // Gram-Schmidt pass).
    static void reorthogonalize_krylov(UniTensor &v, const std::vector<const UniTensor *> &basis) {
      for (const UniTensor *q : basis) {
        const Scalar overlap = _Dot(*q, v);
        v -= overlap * (*q);
      }
    }

    void _Lanczos_Gnd_general_Ut(std::vector<UniTensor> &out, LinOp *Hop, const UniTensor &Tin,
                                 const bool &is_V, const double &CvgCrit,
                                 const unsigned int &Maxiter, const bool &verbose) {
      out.clear();
      std::vector<UniTensor> psi_s;
      //[require] Tin should be provided!

      // The Krylov vectors are Double/ComplexDouble. Convert Tin before taking its norm, so the
      // start vector is normalized in that precision rather than in the dtype of Tin.
      const unsigned int vector_dtype = lanczos_gnd_vector_dtype(Tin.dtype());
      UniTensor psi_1 = Tin.dtype() == vector_dtype ? Tin.clone() : Tin.astype(vector_dtype);
      psi_1.contiguous_();
      // Pin the Krylov vectors to the sign frame with all signflips applied and the vector
      // arithmetic below stay consistent; no-op for bosonic/dense tensors.
      psi_1.apply_();
      // Frobenius norm is sign-flip independent, so it is the correct vector norm for fermionic
      // tensors too (and equals sqrt(<Tin|Tin>) for bosonic).
      const double tin_norm = double(psi_1.norm());
      cytnx_error_msg(!(tin_norm > 0), "[ERROR][Lanczos] the initial vector Tin must be nonzero.%s",
                      "\n");
      psi_1 /= tin_norm;
      if (is_V) {
        psi_s.push_back(psi_1);
      }

      UniTensor psi_0;
      UniTensor new_psi;
      bool cvg_fin = false;

      // The eigenvalue keeps the real dtype of the operator. The Lanczos coefficients of a
      // Hermitian operator are real and are kept on the host in double precision.
      const unsigned int energy_dtype = Type.to_real(Hop->dtype());
      std::vector<double> alpha_vec;
      std::vector<double> beta_vec;

      // i=0
      //-------------------------------------------------
      new_psi = Hop->matvec(psi_1);
      new_psi.apply_();  // resolve pending fermionic signflip; no-op for bosonic/dense
      // Roundoff in the residual is set by the precision in which it is actually computed.
      const double breakdown_tol =
        lanczos_gnd_breakdown_tolerance(lanczos_gnd_working_dtype(psi_1.dtype(), new_psi.dtype()));
      // The result must live in the same space as the input. A diagonal input may be mapped to a
      // dense result (is_diag() is not compared here); the storage form of this first result is
      // the one every later result must have.
      lanczos_check_matvec_structure(LanczosKrylovStructure::of(psi_1), new_psi, false, false, 0);
      const bool matvec_is_diag = new_psi.is_diag();

      double alpha = double(_Dot(new_psi, psi_1).real());
      alpha_vec.push_back(alpha);
      new_psi -= alpha * psi_1;

      // v_1 = H v_0 - alpha_0 v_0 lives in the space spanned by both the start vector and the
      // operator's results (a diagonal start vector with dense results gives a dense v_1). At
      // most dim linearly independent Krylov vectors exist in that space. dim is fixed here.
      const cytnx_uint64 dim = new_psi.flattened_dimension();
      // Structure every later matvec result must match.
      const LanczosKrylovStructure krylov_ref = LanczosKrylovStructure::of(new_psi);

      double beta = double(new_psi.norm());
      // Size of the Lanczos coefficients seen so far, the scale a residual norm is compared to.
      double coeff_scale = std::abs(alpha);
      if (dim > 1 && beta <= breakdown_tol * coeff_scale) {
        std::vector<const UniTensor *> basis = {&psi_1};
        reorthogonalize_krylov(new_psi, basis);
        beta = double(new_psi.norm());
      }

      if (dim == 1 || beta <= breakdown_tol * coeff_scale) {
        // The start vector spans an invariant subspace: the Krylov matrix is [alpha_0], with
        // eigenvalue alpha_0 (the Rayleigh quotient) and eigenvector psi_1.
        out.push_back(
          UniTensor(lanczos_energy_tensor(alpha, energy_dtype, Tin.device()), false, 0));
        if (is_V) out.push_back(psi_1);
        return;
      }

      beta_vec.push_back(beta);
      psi_0 = psi_1;
      psi_1 = new_psi / beta;
      if (is_V) {
        psi_s.push_back(psi_1);
      }
      double E = alpha;
      LanczosTridiagGround ground;
      ground.energy = alpha;

      ///---------------------------

      // iteration LZ:
      for (unsigned int i = 1; i < Maxiter; i++) {
        new_psi = Hop->matvec(psi_1);
        new_psi.apply_();  // resolve pending fermionic signflip; no-op for bosonic/dense
        lanczos_check_matvec_structure(krylov_ref, new_psi, true, matvec_is_diag, i);
        alpha = double(_Dot(new_psi, psi_1).real());
        alpha_vec.push_back(alpha);
        new_psi -= (alpha * psi_1 + beta * psi_0);

        // diagonalize:
        ground = lanczos_tridiag_ground(alpha_vec, beta_vec, false);

        coeff_scale = std::max(coeff_scale, std::abs(alpha) + beta);
        beta = double(new_psi.norm());

        // The Krylov space has become the whole vector space.
        if (i + 1 >= dim) {
          cvg_fin = true;
          break;
        }

        // A residual at roundoff level may still hide a direction lost to cancellation:
        // orthogonalize it against the Krylov vectors at hand before accepting it as breakdown.
        if (beta <= breakdown_tol * coeff_scale) {
          std::vector<const UniTensor *> basis;
          if (is_V) {
            for (const UniTensor &q : psi_s) basis.push_back(&q);
          } else {
            basis = {&psi_1, &psi_0};
          }
          reorthogonalize_krylov(new_psi, basis);
          beta = double(new_psi.norm());
          // The residual is at roundoff level: the Krylov space is invariant.
          if (beta <= breakdown_tol * coeff_scale) {
            cvg_fin = true;
            break;
          }
        }
        beta_vec.push_back(beta);

        psi_0 = psi_1;
        psi_1 = new_psi / beta;
        if (is_V) {
          psi_s.push_back(psi_1);
        }
        const double Ediff = std::abs(E - ground.energy);
        if (verbose) {
          printf("iter[%d] Enr: %11.14f, diff from last iter: %11.14f\n", i, E, Ediff);
        }

        if (Ediff < CvgCrit) {
          cvg_fin = true;
          break;
        }
        E = ground.energy;

      }  // iteration

      if (cvg_fin == false && verbose) {
        cytnx_warning_msg(true,
                          "[WARNING] iteration not converge after Maxiter!.\n :: Note :: ignore if "
                          " this is intended %s",
                          "\n");
      }

      // T_k covers the alpha_vec.size() Krylov vectors built so far.
      ground = lanczos_tridiag_ground(alpha_vec, beta_vec, is_V);
      out.push_back(
        UniTensor(lanczos_energy_tensor(ground.energy, energy_dtype, Tin.device()), false, 0));

      if (is_V) {
        UniTensor eV = ground.vec[0] * psi_s.at(0);
        for (std::size_t n = 1; n < ground.vec.size(); n++) {
          eV += ground.vec[n] * psi_s.at(n);
        }
        out.push_back(eV);
      }
    }

    // Lanczos
    std::vector<UniTensor> Lanczos_Gnd_Ut(LinOp *Hop, const UniTensor &Tin, const double &CvgCrit,
                                          const bool &is_V, const bool &verbose,
                                          const unsigned int &Maxiter) {
      // check type:
      cytnx_error_msg(
        !Type.is_float(Hop->dtype()),
        "[ERROR][Lanczos] Lanczos can only accept operator with floating types (complex/real)%s",
        "\n");

      // check criteria and maxiter:
      cytnx_error_msg(CvgCrit <= 0, "[ERROR][Lanczos] converge criteria must >0%s", "\n");
      cytnx_error_msg(Maxiter < 2, "[ERROR][Lanczos] Maxiter must >1%s", "\n");

      UniTensor v0;
      v0 = Tin.astype(Hop->dtype());

      std::vector<UniTensor> out;

      double _cvgcrit = CvgCrit;

      if (Hop->dtype() == Type.Float || Hop->dtype() == Type.ComplexFloat) {
        if (_cvgcrit < 1.0e-7) {
          _cvgcrit = 1.0e-7;
          cytnx_warning_msg(true,
                            "[WARNING][CvgCrit] for float precision type, CvgCrit cannot be "
                            "smaller than 1e-7, and is automatically raised to 1e-7.%s",
                            "\n");
        }
      }

      _Lanczos_Gnd_general_Ut(out, Hop, v0, is_V, _cvgcrit, Maxiter, verbose);

      return out;

    }  // Lanczos_Gnd entry point

  }  // namespace linalg
}  // namespace cytnx
