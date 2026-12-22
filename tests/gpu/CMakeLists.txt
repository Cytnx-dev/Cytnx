add_executable(
  gpu_test_main
  gpu_test_tools.cpp
  common_data_generator.cpp
  Bond_test.cpp
  Network_test.cpp
  UniTensor_base_test.cpp
  ncon_test.cpp
  Contract_test.cpp
  BlockUniTensor_test.cpp
  DenseUniTensor_test.cpp
  Accessor_test.cpp
  Tensor_test.cpp
  Storage_test.cpp
  arange_test.cpp
  utils_test/vec_concatenate.cpp
  utils_test/vec_unique.cpp
  utils/getNconParameter.cpp
  linalg_test/Abs_test.cpp
  linalg_test/UnaryExpPowConj_test.cpp
  linalg_test/Add_test.cpp
  linalg_test/Kron_test.cpp
  linalg_test/Cpr_test.cpp
  linalg_test/Div_test.cpp
  linalg_test/Mod_test.cpp
  linalg_test/Mul_test.cpp
  linalg_test/Sub_test.cpp
  linalg_test/InplacePromote_test.cpp
  linalg_test/NonContigElementwise_test.cpp
  linalg_test/Outer_test.cpp
  linalg_test/CuLibraryHandle_test.cpp
  linalg_test/CusolverResourceLeak_test.cpp
  linalg_test/Det_test.cpp
  linalg_test/Directsum_test.cpp
  linalg_test/Eigh_test.cpp
  linalg_test/ExpH_test.cpp
  linalg_test/ExpM_test.cpp
  linalg_test/IntegerMatmul_test.cpp
  linalg_test/Lanczos_test.cpp
  linalg_test/MaxMin_test.cpp
  linalg_test/Lanczos_Gnd_test.cpp
  linalg_test/Arnoldi_test.cpp
  linalg_test/Arnoldi_Ut_test.cpp
  linalg_test/Arpack_block_order_test.cpp
  linalg_test/Svd_test.cpp
  linalg_test/GeSvd_test.cpp
  linalg_test/Qr_test.cpp
  linalg_test/Rsvd_test.cpp
  linalg_test/truncate_test.cpp
  linalg_test/TruncatedSvdValues_test.cpp
  linalg_test/Trace_test.cpp
  linalg_test/linalg_test.cpp
  linalg_test/sum_test.cpp
  linalg_test/Zero_extent_test.cpp
  linalg_test/IntegerInputSvd_test.cpp
  algo_test/Hsplit_test.cpp
  algo_test/Hstack_test.cpp
  algo_test/Sort_test.cpp
  algo_test/Vsplit_test.cpp
  algo_test/Vstack_test.cpp
  random_test/uniform_test.cpp
)

target_include_directories(
  gpu_test_main
  PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  # Internal backend headers (e.g. utils_internal_gpu/cuLibraryHandle_gpu.hpp) live under src/
  # and are PRIVATE to the cytnx target; expose them to the test binary so internal utilities
  # can be unit-tested directly. Mirrors what tests/CMakeLists.txt does for test_main.
  ${CMAKE_SOURCE_DIR}/src
)
target_link_libraries(
  gpu_test_main
  GTest::gmock_main
)
target_link_libraries(gpu_test_main cytnx)
#target_link_libraries(test_main PUBLIC "-lgcov --coverage")

# gpu_test_main's .cpp TUs are host-compiled (g++) but include cytnx public
# headers (Type.hpp) that pull <cuda/std/complex>. cytnx adds the CUDA toolkit
# and CCCL include dirs PRIVATEly, so they do not propagate here through
# linking; add them explicitly, otherwise the host compile fails with
# "fatal error: cuda/std/complex: No such file or directory".
if(CUDAToolkit_INCLUDE_DIRS)
  target_include_directories(gpu_test_main PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
endif()
if(CYTNX_CCCL_INCLUDE_DIR)
  target_include_directories(gpu_test_main PRIVATE ${CYTNX_CCCL_INCLUDE_DIR})
endif()

include(GoogleTest)
cmake_path(APPEND CMAKE_CURRENT_SOURCE_DIR ".." OUTPUT_VARIABLE test_dir)
gtest_discover_tests(gpu_test_main
                     WORKING_DIRECTORY ${test_dir}
                     # See tests/CMakeLists.txt's DISCOVERY_MODE comment:
                     # avoids requiring a GPU driver merely to compile/link
                     # this target.
                     DISCOVERY_MODE PRE_TEST
                     # Lets `ctest -L '^gpu$'` scope a run to just this
                     # binary's tests when a CUDA preset's shared build dir
                     # also has test_main's tests registered.
                     PROPERTIES LABELS gpu)

file(COPY "${CMAKE_CURRENT_SOURCE_DIR}/testNet.net"
      DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
file(COPY "${CMAKE_CURRENT_SOURCE_DIR}/testNet.net"
      DESTINATION ${CMAKE_BINARY_DIR})

file(COPY "${CMAKE_CURRENT_SOURCE_DIR}/utils/output.txt"
      DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
file(COPY "${CMAKE_CURRENT_SOURCE_DIR}/utils/output.txt"
      DESTINATION ${CMAKE_BINARY_DIR})

file(COPY "${CMAKE_CURRENT_SOURCE_DIR}/utils/answer.txt"
      DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
file(COPY "${CMAKE_CURRENT_SOURCE_DIR}/utils/answer.txt"
      DESTINATION ${CMAKE_BINARY_DIR})
