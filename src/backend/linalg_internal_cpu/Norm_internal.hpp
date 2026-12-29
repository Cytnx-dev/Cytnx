#ifndef CYTNX_BACKEND_LINALG_INTERNAL_CPU_NORM_INTERNAL_H_
#define CYTNX_BACKEND_LINALG_INTERNAL_CPU_NORM_INTERNAL_H_

#include <assert.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <iomanip>
#include <limits>
#include <vector>
#include "backend/Storage.hpp"
#include "Type.hpp"

namespace cytnx {

  namespace linalg_internal {

    /// @brief 2-norm of a contiguous vector whose length may exceed the range of @c blas_int.
    /// @details Calls @p nrm2 on consecutive blocks and combines the block norms with
    /// @c std::hypot, which neither overflows nor underflows in the intermediate squares.
    /// @param nrm2 A BLAS nrm2 routine: <tt>Real(const blas_int *n, const T *x, const blas_int
    /// *incx)</tt>.
    /// @param data The first element of the vector.
    /// @param length Number of elements in the vector.
    /// @param max_block_length Upper bound on the length passed to one @p nrm2 call; positive.
    template <class Real, class T>
    Real blocked_nrm2(Real (*nrm2)(const blas_int*, const T*, const blas_int*), const T* data,
                      int64_t length,
                      blas_int max_block_length = std::numeric_limits<blas_int>::max()) {
      const blas_int increment = 1;
      Real norm = 0;
      for (int64_t offset = 0; offset < length;) {
        const blas_int block_length =
          static_cast<blas_int>(std::min<int64_t>(length - offset, max_block_length));
        const Real block_norm = nrm2(&block_length, data + offset, &increment);
        // The first block is taken as is, so a vector that fits in one block gives exactly the
        // result of nrm2.
        norm = offset == 0 ? block_norm : std::hypot(norm, block_norm);
        offset += block_length;
      }
      return norm;
    }

    /// Norm
    void Norm_internal_cd(void* out, const boost::intrusive_ptr<Storage_base>& in);
    void Norm_internal_cf(void* out, const boost::intrusive_ptr<Storage_base>& in);
    void Norm_internal_d(void* out, const boost::intrusive_ptr<Storage_base>& in);
    void Norm_internal_f(void* out, const boost::intrusive_ptr<Storage_base>& in);

  }  // namespace linalg_internal
}  // namespace cytnx

#endif  // CYTNX_BACKEND_LINALG_INTERNAL_CPU_NORM_INTERNAL_H_
