#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#ifdef __linux__
  #include <sys/mman.h>
  #include <unistd.h>
#endif

#include "backend/lapack_wrapper.hpp"
#include "backend/linalg_internal_cpu/Norm_internal.hpp"
#include "cytnx.hpp"

namespace cytnx {
  namespace test {
    namespace {

      using linalg_internal::blocked_nrm2;

      // 1^2 + ... + 7^2 = 140; blocks that do and do not divide the length, and a single block.
      TEST(BlockedNrm2Test, RealVectorIsIndependentOfBlockLength) {
        const std::vector<double> values_d = {1, -2, 3, -4, 5, -6, 7};
        const std::vector<float> values_f(values_d.begin(), values_d.end());
        for (blas_int block_length : {1, 2, 3, 6, 7, 8}) {
          EXPECT_DOUBLE_EQ(blocked_nrm2(dnrm2, values_d.data(), 7, block_length), std::sqrt(140.0));
          EXPECT_FLOAT_EQ(blocked_nrm2(snrm2, values_f.data(), 7, block_length), std::sqrt(140.0f));
        }
      }

      // |1+2i|^2 + |3-4i|^2 + |-5+6i|^2 = 5 + 25 + 61 = 91.
      TEST(BlockedNrm2Test, ComplexVectorIsIndependentOfBlockLength) {
        const std::vector<std::complex<double>> values_cd = {{1, 2}, {3, -4}, {-5, 6}};
        const std::vector<std::complex<float>> values_cf = {{1, 2}, {3, -4}, {-5, 6}};
        for (blas_int block_length : {1, 2, 3, 4}) {
          EXPECT_DOUBLE_EQ(blocked_nrm2(dznrm2, values_cd.data(), 3, block_length),
                           std::sqrt(91.0));
          EXPECT_FLOAT_EQ(blocked_nrm2(scnrm2, values_cf.data(), 3, block_length),
                          std::sqrt(91.0f));
        }
      }

      TEST(BlockedNrm2Test, CombiningBlocksDoesNotOverflow) {
        const std::vector<double> values = {3e300, 4e300};
        EXPECT_DOUBLE_EQ(blocked_nrm2(dnrm2, values.data(), 2, 1), 5e300);
      }

      TEST(BlockedNrm2Test, EmptyVectorHasZeroNorm) {
        const double unused = 1;
        EXPECT_EQ(blocked_nrm2(dnrm2, &unused, 0), 0.0);
      }

      // Records the blocks it is given instead of reading them, so the lengths can exceed any real
      // buffer.
      struct Block {
        const char *data;
        int64_t length;
      };
      std::vector<Block> recorded_blocks;
      double record_block(const blas_int *n, const char *x, const blas_int *) {
        recorded_blocks.push_back({x, *n});
        return 1;
      }

      TEST(BlockedNrm2Test, BlocksCoverLengthsBeyondInt32) {
        const char *const data = reinterpret_cast<const char *>(std::uintptr_t{1} << 20);
        for (int64_t length : {(int64_t{1} << 31) - 1, int64_t{1} << 31, (int64_t{1} << 32) + 4}) {
          recorded_blocks.clear();
          const double norm = blocked_nrm2(record_block, data, length);
          int64_t covered = 0;
          for (const Block &block : recorded_blocks) {
            EXPECT_EQ(block.data, data + covered);
            EXPECT_GT(block.length, 0);
            covered += block.length;
          }
          EXPECT_EQ(covered, length);
          EXPECT_DOUBLE_EQ(norm, std::sqrt(static_cast<double>(recorded_blocks.size())));
        }
      }

#ifdef __linux__
      // A read-only storage of ones that maps one 64 MiB file over and over, so a vector of 2^32
      // elements costs address space but only 64 MiB of memory.
      template <class T>
      class RepeatedOnesStorage : public Storage_base {
       public:
        explicit RepeatedOnesStorage(int64_t length) : element_count(length) {
          const std::size_t bytes = static_cast<std::size_t>(length) * sizeof(T);
          mapped_bytes = (bytes + kChunkBytes - 1) / kChunkBytes * kChunkBytes;
          const int file = memfd_create("cytnx_repeated_ones", 0);
          if (file < 0) return;
          if (ftruncate(file, kChunkBytes) == 0) {
            void *chunk =
              mmap(nullptr, kChunkBytes, PROT_READ | PROT_WRITE, MAP_SHARED, file, /*offset=*/0);
            void *base = mmap(nullptr, mapped_bytes, PROT_NONE,
                              MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, /*offset=*/0);
            if (chunk != MAP_FAILED) {
              std::fill_n(static_cast<T *>(chunk), kChunkBytes / sizeof(T), T(1));
              munmap(chunk, kChunkBytes);
            }
            if (base != MAP_FAILED) {
              mapping = static_cast<char *>(base);
              mapping_succeeded = chunk != MAP_FAILED;
              for (std::size_t at = 0; mapping_succeeded && at < mapped_bytes; at += kChunkBytes) {
                mapping_succeeded =
                  mmap(mapping + at, kChunkBytes, PROT_READ, MAP_SHARED | MAP_FIXED, file,
                       /*offset=*/0) != MAP_FAILED;
              }
            }
          }
          close(file);
        }
        ~RepeatedOnesStorage() override {
          if (mapping != nullptr) munmap(mapping, mapped_bytes);
        }

        bool is_mapped() const { return mapping_succeeded; }
        const unsigned long long size() const override { return element_count; }
        void *data() const override { return mapping; }
        int dtype() const override { return Type.cy_typeid(T()); }

       private:
        static constexpr std::size_t kChunkBytes = std::size_t{1} << 26;
        int64_t element_count;
        std::size_t mapped_bytes = 0;
        char *mapping = nullptr;
        bool mapping_succeeded = false;
      };

      template <class T>
      void expect_norm_of_ones(int64_t length) {
        auto *ones = new RepeatedOnesStorage<T>(length);
        const boost::intrusive_ptr<Storage_base> owner(ones);
        const Storage storage(owner);
        if (!ones->is_mapped()) GTEST_SKIP() << "cannot map " << length << " elements";
        const double expected = std::sqrt(static_cast<double>(length));
        const Scalar norm = Tensor::from_storage(storage).norm();
        EXPECT_EQ(norm.dtype(), Type_class::norm_result_dtype(Type.cy_typeid(T())));
        EXPECT_NEAR(static_cast<double>(norm), expected, expected * 1e-5) << "length " << length;
      }

      // The first length that does not fit in a 32-bit BLAS integer (#1294). One dtype is enough
      // here: every dtype goes through blocked_nrm2, whose block lengths are tested above.
      TEST(LongVectorNormTest, Float) { expect_norm_of_ones<cytnx_float>(int64_t{1} << 31); }
#endif  // __linux__

    }  // namespace
  }  // namespace test
}  // namespace cytnx
