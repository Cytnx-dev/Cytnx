#include "Norm_internal.hpp"
#include "backend/utils_internal_interface.hpp"
#include "utils/checked_cast.hpp"
#include "utils/utils.hpp"
#include "backend/lapack_wrapper.hpp"

namespace cytnx {

  namespace linalg_internal {

    /// Norm
    void Norm_internal_cd(void *out, const boost::intrusive_ptr<Storage_base> &Rin) {
      *static_cast<double *>(out) =
        blocked_nrm2(dznrm2, static_cast<const cytnx_complex128 *>(Rin->data()),
                     internal::CheckedCastToInt64(Rin->size(), "Rin->size()"));
    }
    void Norm_internal_cf(void *out, const boost::intrusive_ptr<Storage_base> &Rin) {
      *static_cast<float *>(out) =
        blocked_nrm2(scnrm2, static_cast<const cytnx_complex64 *>(Rin->data()),
                     internal::CheckedCastToInt64(Rin->size(), "Rin->size()"));
    }
    void Norm_internal_d(void *out, const boost::intrusive_ptr<Storage_base> &Rin) {
      *static_cast<double *>(out) =
        blocked_nrm2(dnrm2, static_cast<const cytnx_double *>(Rin->data()),
                     internal::CheckedCastToInt64(Rin->size(), "Rin->size()"));
    }
    void Norm_internal_f(void *out, const boost::intrusive_ptr<Storage_base> &Rin) {
      *static_cast<float *>(out) =
        blocked_nrm2(snrm2, static_cast<const cytnx_float *>(Rin->data()),
                     internal::CheckedCastToInt64(Rin->size(), "Rin->size()"));
    }

  }  // namespace linalg_internal
}  // namespace cytnx
