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

    // Number of elements the UniTensor represents, i.e. the dimension of the vector space it lives
    // in. A tensor in diagonal storage keeps n numbers per block for an n x n block, and an
    // operator may map it to a tensor with off-diagonal elements, so each such block counts n * n.
    static cytnx_uint64 represented_elements(const UniTensor &v) {
      const auto block_elements = [&v](const Tensor &block) {
        const cytnx_uint64 stored = block.storage().size();
        return v.is_diag() ? stored * stored : stored;
      };
      if (!v.is_blockform()) return block_elements(v.get_block_());
      cytnx_uint64 count = 0;
      for (const Tensor &block : v.get_blocks_()) count += block_elements(block);
      return count;
    }

    // Lowest eigenvalue of T_k as the one-element Tensor Lanczos_Gnd_Ut returns.
    static Tensor make_energy_tensor(double energy, unsigned int dtype, int device) {
      Tensor energies = zeros({1}, Type.Double);
      energies.at<cytnx_double>({0}) = energy;
      Tensor on_device = energies.astype(dtype).to(device);
      return on_device(0);
    }

    void _Lanczos_Gnd_general_Ut(std::vector<UniTensor> &out, LinOp *Hop, const UniTensor &Tin,
                                 const bool &is_V, const double &CvgCrit,
                                 const unsigned int &Maxiter, const bool &verbose) {
      out.clear();
      std::vector<UniTensor> psi_s;
      //[require] Tin should be provided!

      // Frobenius norm is sign-flip independent, so it is the correct vector norm for fermionic
      // tensors too (and equals sqrt(<Tin|Tin>) for bosonic).
      const double tin_norm = double(Tin.norm());
      cytnx_error_msg(!(tin_norm > 0), "[ERROR][Lanczos] the initial vector Tin must be nonzero.%s",
                      "\n");

      UniTensor psi_1 = Tin / tin_norm;
      psi_1.contiguous_();
      // Pin the Krylov vectors to the sign frame with all signflips applied and the vector
      // arithmetic below stay consistent; no-op for bosonic/dense tensors.
      psi_1.apply_();
      if (is_V) {
        psi_s.push_back(psi_1);
      }

      UniTensor psi_0;
      UniTensor new_psi;
      bool cvg_fin = false;

      // The eigenvalue keeps the real dtype of the operator. The Lanczos coefficients of a
      // Hermitian operator are real and are kept on the host in double precision.
      const unsigned int energy_dtype = Type.to_real(Hop->dtype());
      const double breakdown_tol = lanczos_gnd_breakdown_tolerance(energy_dtype);
      std::vector<double> alpha_vec;
      std::vector<double> beta_vec;

      // i=0
      //-------------------------------------------------
      new_psi = Hop->matvec(psi_1);
      new_psi.apply_();  // resolve pending fermionic signflip; no-op for bosonic/dense

      /*
         checking if the output match input:
      */
      cytnx_error_msg(new_psi.labels().size() != psi_1.labels().size(),
                      "[ERROR] LinOp.matvec(UniTensor) -> UniTensor the output should have same "
                      "labels and shape as input!%s",
                      "\n");
      cytnx_error_msg(new_psi.labels() != psi_1.labels(),
                      "[ERROR] LinOp.matvec(UniTensor) -> UniTensor the output should have same "
                      "labels and shape as input!%s",
                      "\n");

      // At most dim linearly independent Krylov vectors exist. The dimension is taken from the
      // vectors themselves rather than from the user-supplied LinOp::nx(), and is raised whenever
      // a later matvec result represents more elements.
      cytnx_uint64 dim = std::max(represented_elements(psi_1), represented_elements(new_psi));

      double alpha = double(_Dot(new_psi, psi_1).real());
      alpha_vec.push_back(alpha);
      new_psi -= alpha * psi_1;

      double beta = double(new_psi.norm());
      // Size of the Lanczos coefficients seen so far, the scale a residual norm is compared to.
      double coeff_scale = std::abs(alpha);

      if (dim == 1 || beta <= breakdown_tol * coeff_scale) {
        // The start vector spans an invariant subspace: the Krylov matrix is [alpha_0], with
        // eigenvalue alpha_0 (the Rayleigh quotient) and eigenvector psi_1.
        out.push_back(UniTensor(make_energy_tensor(alpha, energy_dtype, Tin.device()), false, 0));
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
        dim = std::max(dim, represented_elements(new_psi));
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

        // The residual is at roundoff level: the Krylov space is invariant.
        if (beta <= breakdown_tol * coeff_scale) {
          cvg_fin = true;
          break;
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
        UniTensor(make_energy_tensor(ground.energy, energy_dtype, Tin.device()), false, 0));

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
