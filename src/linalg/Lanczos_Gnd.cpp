#include "linalg.hpp"
#include "Generator.hpp"
#include "random.hpp"
#include "Tensor.hpp"
#include "LinOp.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <vector>
#include "Tensor.hpp"
#include <iomanip>

#include "Lanczos_Gnd_breakdown.hpp"

namespace cytnx {
  namespace linalg {
    typedef Accessor ac;

    // Removes from v its components along the orthonormal vectors in basis (one classical
    // Gram-Schmidt pass).
    static void reorthogonalize_krylov(Tensor &v, const std::vector<const Tensor *> &basis) {
      for (const Tensor *q : basis) {
        const Scalar overlap = linalg::Vectordot(*q, v, true).item();
        v -= overlap * (*q);
      }
    }

    void _Lanczos_Gnd_general(std::vector<Tensor> &out, LinOp *Hop, const Tensor &Tin,
                              const bool &is_V, const double &CvgCrit, const unsigned int &Maxiter,
                              const bool &verbose) {
      out.clear();
      //[require] Tin should be provided!

      // At most dim linearly independent Krylov vectors exist.
      const cytnx_uint64 dim = Tin.shape()[0];

      // The Krylov vectors are Double/ComplexDouble. Convert Tin before taking its norm, so the
      // start vector is normalized in that precision rather than in the dtype of Tin.
      const unsigned int vector_dtype = lanczos_gnd_vector_dtype(Tin.dtype());
      const auto start_copy = [&Tin, vector_dtype]() {
        return Tin.dtype() == vector_dtype ? Tin.clone() : Tin.astype(vector_dtype);
      };
      Tensor psi_1 = start_copy();
      const double tin_norm = double(psi_1.norm());
      cytnx_error_msg(!(tin_norm > 0), "[ERROR][Lanczos] the initial vector Tin must be nonzero.%s",
                      "\n");
      psi_1 /= tin_norm;

      Tensor psi_0;
      Tensor new_psi;
      bool cvg_fin = false;

      // The eigenvalue keeps the real dtype of the operator. The Lanczos coefficients of a
      // Hermitian operator are real and are kept on the host in double precision.
      const unsigned int energy_dtype = Type.to_real(Hop->dtype());
      std::vector<double> alpha_vec;
      std::vector<double> beta_vec;
      // reorthogonalized[n] records whether Krylov vector n was reorthogonalized, so that the
      // eigenvector rebuild below repeats the same arithmetic.
      std::vector<bool> reorthogonalized = {false};

      // i=0
      //-------------------------------------------------
      new_psi = Hop->matvec(psi_1);
      // Roundoff in the residual is set by the precision in which it is actually computed.
      const double breakdown_tol =
        lanczos_gnd_breakdown_tolerance(lanczos_gnd_working_dtype(psi_1.dtype(), new_psi.dtype()));

      double alpha = double(linalg::Vectordot(new_psi, psi_1, true).item().real());
      alpha_vec.push_back(alpha);
      new_psi -= alpha * psi_1;

      double beta = double(new_psi.norm());
      // Size of the Lanczos coefficients seen so far, the scale a residual norm is compared to.
      double coeff_scale = std::abs(alpha);
      if (dim > 1 && beta <= breakdown_tol * coeff_scale) {
        std::vector<const Tensor *> basis = {&psi_1};
        reorthogonalize_krylov(new_psi, basis);
        beta = double(new_psi.norm());
        reorthogonalized.push_back(true);
      } else {
        reorthogonalized.push_back(false);
      }

      if (dim == 1 || beta <= breakdown_tol * coeff_scale) {
        // The start vector spans an invariant subspace: the Krylov matrix is [alpha_0], with
        // eigenvalue alpha_0 (the Rayleigh quotient) and eigenvector psi_1.
        out.push_back(lanczos_energy_tensor(alpha, energy_dtype, Tin.device()));
        if (is_V) out.push_back(psi_1);
        return;
      }

      beta_vec.push_back(beta);
      psi_0 = psi_1;
      new_psi /= beta;
      psi_1 = new_psi;

      double E = alpha;
      LanczosTridiagGround ground;
      ground.energy = alpha;

      ///---------------------------

      const unsigned int max_krylov_dim =
        static_cast<unsigned int>(std::min<cytnx_uint64>(Maxiter, dim));

      // iteration LZ:
      for (unsigned int i = 1; i < max_krylov_dim; i++) {
        new_psi = Hop->matvec(psi_1);

        alpha = double(linalg::Vectordot(new_psi, psi_1, true).item().real());
        alpha_vec.push_back(alpha);

        new_psi -= alpha * psi_1;
        new_psi -= beta * psi_0;

        // diagonalize:
        ground = lanczos_tridiag_ground(alpha_vec, beta_vec, false);

        coeff_scale = std::max(coeff_scale, std::abs(alpha) + beta);
        beta = double(new_psi.norm());

        // The Krylov space has become the whole vector space.
        if (i + 1 == dim) {
          cvg_fin = true;
          break;
        }

        // A residual at roundoff level may still hide a direction lost to cancellation:
        // orthogonalize it against the two Krylov vectors at hand before accepting it as
        // breakdown.
        const bool reorthogonalize = beta <= breakdown_tol * coeff_scale;
        reorthogonalized.push_back(reorthogonalize);
        if (reorthogonalize) {
          std::vector<const Tensor *> basis = {&psi_1, &psi_0};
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
        new_psi /= beta;

        psi_1 = new_psi;

        const double Ediff = std::abs(E - ground.energy);
        if (verbose) printf("iter[%d] Enr: %11.14f, diff from last iter: %11.14f\n", i, E, Ediff);

        if (Ediff < CvgCrit) {
          cvg_fin = true;
          break;
        }
        E = ground.energy;

      }  // iteration

      if (cvg_fin == false) {
        cytnx_warning_msg(true,
                          "[WARNING] iteration not converge after Maxiter!.\n :: Note :: ignore if "
                          "this is intended%s",
                          "\n");
      }

      // T_k covers the alpha_vec.size() Krylov vectors built so far.
      ground = lanczos_tridiag_ground(alpha_vec, beta_vec, is_V);
      out.push_back(lanczos_energy_tensor(ground.energy, energy_dtype, Tin.device()));

      if (is_V) {
        // restarted again, and evaluate the vectors on the fly:
        psi_1 = start_copy();
        psi_1 /= tin_norm;
        Tensor eV = ground.vec[0] * psi_1;

        for (std::size_t n = 1; n < ground.vec.size(); n++) {
          if (n == 1) {
            new_psi = Hop->matvec(psi_1) - alpha_vec[0] * psi_1;
          } else {
            new_psi = Hop->matvec(psi_1) - beta_vec[n - 2] * psi_0;
            new_psi -= alpha_vec[n - 1] * psi_1;
          }
          if (reorthogonalized[n]) {
            std::vector<const Tensor *> basis = {&psi_1};
            if (n >= 2) basis.push_back(&psi_0);
            reorthogonalize_krylov(new_psi, basis);
          }

          psi_0 = psi_1;
          psi_1 = new_psi / beta_vec[n - 1];
          eV += ground.vec[n] * psi_1;
        }

        out.push_back(eV);
      }
    }
    /*
    void _Lanczos_Gnd_d(std::vector<Tensor> &out, LinOp *Hop, const Tensor &Tin, const bool &is_V,
    const double &CvgCrit, const unsigned int &Maxiter, const bool &verbose){ out.clear();
        //[require] Tin should be provided!


        Tensor psi_1 = Tin.clone()/Tin.Norm();

        Tensor psi_0;// = cytnx::zeros({psi_1.shape()[0]},psi_1.dtype(),Tin.device());
        Tensor new_psi;
        bool cvg_fin=false;

        //declare variables:
        Tensor As = zeros({1},Tin.dtype(),Tin.device());
        Tensor Bs = As.clone();

        double E=DBL_MAX;


        //temporary:
        std::vector<Tensor> tmpEsVs;


        // i=0
        //-------------------------------------------------
        new_psi = Hop->matvec(psi_1);
        As(0) = linalg::Vectordot(new_psi,psi_1).item<double>();
        new_psi -= As(0)*psi_1;

        Bs(0) = new_psi.Norm();
        psi_0 = psi_1;
        new_psi /= Bs(0);


        psi_1 = new_psi;

        E = As(0).item<double>();
        double Ediff;

        ///---------------------------


        //iteration LZ:
        for(unsigned int i=1;i<Maxiter;i++){

            new_psi = Hop->matvec(psi_1) - Bs(i-1)*psi_0;
            As.append(linalg::Vectordot(new_psi,psi_1).item<double>());
            new_psi -= As(i)*psi_1;

            //diagonalize:
            tmpEsVs = linalg::Tridiag(As,Bs,true,true);


            Bs.append(new_psi.Norm().item<double>());
            psi_0 = psi_1;
            new_psi /= Bs(i);

            psi_1 = new_psi;

            Ediff = std::abs(E - tmpEsVs[0].storage().at<double>(0));
            if(verbose) printf("iter[%d] Enr: %11.14f, diff from last iter: %11.14f\n",i,E,Ediff);

            //chkf = true;
            if(Ediff < CvgCrit){
                cvg_fin=true;
                break;
            }
            E = tmpEsVs[0].storage().at<double>(0);

        }//iteration

        if(cvg_fin==false){
            cytnx_warning_msg(true,"[WARNING] iteration not converge after Maxiter!.\n :: Note ::
    ignore if this is intended","\n");
        }


        out.push_back(tmpEsVs[0](0));

        if(is_V){
            Tensor eV;
            Tensor kryVg = tmpEsVs[1](0);
            tmpEsVs.pop_back();

            //restarted again, and evaluate the vectors on the fly:
            psi_1 = Tin.clone()/Tin.Norm();
            eV = kryVg(0)*psi_1;
            new_psi = Hop->matvec(psi_1) - As(0)*psi_1;

            psi_0 = psi_1;
            psi_1 = new_psi/Bs(0);

            for(unsigned int n=1;n<tmpEsVs[0].shape()[0];n++){
                eV += kryVg(n)*psi_1;
                new_psi = Hop->matvec(psi_1) - Bs(n-1)*psi_0;
                new_psi -= As(n)*psi_1;

                psi_0 = psi_1;
                psi_1 = new_psi/Bs(n);

            }

            out.push_back(eV);
        }





    }
    void _Lanczos_Gnd_f(std::vector<Tensor> &out, LinOp *Hop, const Tensor &Tin, const bool &is_V,
    const double &CvgCrit, const unsigned int &Maxiter, const bool &verbose){ out.clear();
        //[require] Tin should be provided!


        Tensor psi_1 = Tin.clone();
        psi_1 /= psi_1.Norm();

        Tensor psi_0;// = cytnx::zeros({psi_1.shape()[0]},psi_1.dtype(),Tin.device());
        Tensor new_psi;
        bool cvg_fin=false;

        //declare variables:
        Tensor As = zeros({1},Tin.dtype(),Tin.device());
        Tensor Bs = As.clone();

        float E=std::numeric_limits<float>::max();


        //temporary:
        std::vector<Tensor> tmpEsVs;


        // i=0
        //-------------------------------------------------
        new_psi = Hop->matvec(psi_1).astype(Type.Float);
        As(0) = linalg::Vectordot(new_psi,psi_1).item();
        new_psi -= As(0)*psi_1;

        Bs(0) = new_psi.Norm();
        psi_0 = psi_1;
        new_psi /= Bs(0);


        psi_1 = new_psi;

        E = As(0).item<float>();
        float Ediff;

        ///---------------------------


        //iteration LZ:
        for(unsigned int i=1;i<Maxiter;i++){

            new_psi = Hop->matvec(psi_1).astype(Type.Float) - Bs(i-1)*psi_0;
            As.append(linalg::Vectordot(new_psi,psi_1).item<float>());
            new_psi -= As(i)*psi_1;

            //diagonalize:
            tmpEsVs = linalg::Tridiag(As,Bs,true,true);


            Bs.append(float(Scalar(new_psi.Norm().item())));
            psi_0 = psi_1;
            new_psi /= Bs(i);

            psi_1 = new_psi;

            Ediff = std::abs(E - tmpEsVs[0].storage().at<float>(0));
            if(verbose) printf("iter[%d] Enr: %11.14f, diff from last iter: %11.14f\n",i,E,Ediff);

            //chkf = true;
            if(Ediff < CvgCrit){
                cvg_fin=true;
                break;
            }
            E = tmpEsVs[0].storage().at<float>(0);

        }//iteration

        if(cvg_fin==false){
            cytnx_warning_msg(true,"[WARNING] iteration not converge after Maxiter!.\n :: Note ::
    ignore if this is intended","\n");
        }


        out.push_back(tmpEsVs[0](0));

        if(is_V){
            Tensor eV;
            Tensor kryVg = tmpEsVs[1](0);
            tmpEsVs.pop_back();

            //restarted again, and evaluate the vectors on the fly:
            psi_1 = Tin.clone();
            psi_1/=Tin.Norm().item();
            eV = kryVg(0)*psi_1;
            new_psi = Hop->matvec(psi_1) - As(0)*psi_1;

            psi_0 = psi_1;
            psi_1 = new_psi/Bs(0);

            for(unsigned int n=1;n<tmpEsVs[0].shape()[0];n++){
                eV += kryVg(n)*psi_1;
                new_psi = Hop->matvec(psi_1).astype(Type.Float) - Bs(n-1)*psi_0;
                new_psi -= As(n)*psi_1;

                psi_0 = psi_1;
                psi_1 = new_psi/Bs(n);

            }

            out.push_back(eV);
        }


    }
    void _Lanczos_Gnd_cf(std::vector<Tensor> &out, LinOp *Hop, const Tensor &Tin, const bool &is_V,
    const double &CvgCrit, const unsigned int &Maxiter, const bool &verbose){
        cytnx_error_msg(true,"[Developing]%s","\n");
    }
    void _Lanczos_Gnd_cd(std::vector<Tensor> &out, LinOp *Hop, const Tensor &Tin, const bool &is_V,
    const double &CvgCrit, const unsigned int &Maxiter, const bool &verbose){
        cytnx_error_msg(true,"[Developing]%s","\n");
    }
    */

    // Lanczos
    std::vector<Tensor> Lanczos_Gnd(LinOp *Hop, const double &CvgCrit, const bool &is_V,
                                    const Tensor &Tin, const bool &verbose,
                                    const unsigned int &Maxiter) {
      // check type:
      cytnx_error_msg(
        !Type.is_float(Hop->dtype()),
        "[ERROR][Lanczos] Lanczos can only accept operator with floating types (complex/real)%s",
        "\n");

      // check criteria and maxiter:
      cytnx_error_msg(CvgCrit <= 0, "[ERROR][Lanczos] converge criteria must >0%s", "\n");
      cytnx_error_msg(Maxiter < 2, "[ERROR][Lanczos] Maxiter must >1%s", "\n");

      // check Tin should be rank-1:
      Tensor v0;
      if (Tin.dtype() == Type.Void) {
        v0 = cytnx::random::normal({Hop->nx()}, 0, 1, Hop->device())
               .astype(Hop->dtype());  // randomly initialize.
      } else {
        cytnx_error_msg(Tin.shape().size() != 1, "[ERROR][Lanczos] Tin should be rank-1%s", "\n");
        cytnx_error_msg(Tin.shape()[0] != Hop->nx(),
                        "[ERROR][Lanczos] Tin should have dimension consistent with Hop: [%d] %s",
                        Hop->nx(), "\n");
        v0 = Tin.astype(Hop->dtype());
      }

      std::vector<Tensor> out;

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

      _Lanczos_Gnd_general(out, Hop, v0, is_V, _cvgcrit, Maxiter, verbose);

      /*
      if(Hop->dtype()==Type.ComplexDouble){
          _Lanczos_Gnd_cd(out,Hop,v0,is_V,CvgCrit,Maxiter,verbose);
      }else if(Hop->dtype()==Type.Double){
          _Lanczos_Gnd_d(out,Hop,v0,is_V,CvgCrit,Maxiter,verbose);
      }else if(Hop->dtype()==Type.ComplexFloat){
          cytnx_warning_msg(CvgCrit<1.0e-7,"[WARNING][CvgCrit] for float precision type, CvgCrit
      cannot exceed it's own type precision limit 1e-7, and it's auto capped to 1.0e-7.%s","\n");
          if(CvgCrit<1.0e-7)
              _Lanczos_Gnd_cf(out,Hop,v0,is_V,1.0e-7,Maxiter,verbose);
          else
              _Lanczos_Gnd_cf(out,Hop,v0,is_V,CvgCrit,Maxiter,verbose);
      }else{
          cytnx_warning_msg(CvgCrit<1.0e-7,"[WARNING][CvgCrit] for float precision type, CvgCrit
      cannot exceed it's own type precision limit 1e-7, and it's auto capped to 1.0e-7.%s","\n");
          if(CvgCrit<1.0e-7)
              _Lanczos_Gnd_f(out,Hop,v0,is_V,1.0e-7,Maxiter,verbose);
          else
              _Lanczos_Gnd_f(out,Hop,v0,is_V,CvgCrit,Maxiter,verbose);
      }
      */

      return out;

    }  // Lanczos_Gnd entry point

  }  // namespace linalg
}  // namespace cytnx
