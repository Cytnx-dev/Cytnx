
# GoogleTest (gtest + gmock) is a required prerequisite for the test suite and
# must be provided by the toolchain / a config-mode install. It is deliberately
# NOT fetched here so the CMake configuration stays free of network access
# (see #944, which moved the other optional deps to submodules/finders).
# find_package(GTest) can succeed with only gtest -- the GTest::gmock target
# needs a config-mode install or CMake's FindGTest from 3.23+ -- so require the
# gmock target explicitly and fail with actionable guidance when it is missing.
find_package(GTest REQUIRED)
if(NOT TARGET GTest::gmock_main)
  message(FATAL_ERROR
    "GoogleTest was found but the GTest::gmock_main target is missing, which the test "
    "suite links against. Install a GoogleTest that also provides GMock (it is not "
    "fetched automatically):\n"
    "  macOS:         brew install googletest\n"
    "  Ubuntu/Debian: apt install libgtest-dev libgmock-dev\n"
    "  conda:         conda install -c conda-forge gtest gmock\n"
    "or point CMake at such an install with -DCMAKE_PREFIX_PATH=<gtest-prefix>.")
endif()

# Define the path to the test data directory
set(CYTNX_TEST_DATA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/test_data_base")

# Add the preprocessor definition for CYTNX_TEST_DATA_DIR
add_compile_definitions(CYTNX_TEST_DATA_DIR="${CYTNX_TEST_DATA_DIR}")

add_executable(
  test_main
  test_tools.cpp
  common_data_generator.cpp
  Symmetry_test.cpp
  Bond_test.cpp
  Network_test.cpp
  UniTensor_base_test.cpp
  ncon_test.cpp
  Contract_test.cpp
  BlockUniTensor_test.cpp
  BlockFermionicUniTensor_test.cpp
  DenseUniTensor_test.cpp
  UniTensor_flattened_dimension_test.cpp
  Accessor_test.cpp
  Tensor_test.cpp
  arange_test.cpp
  Type_test.cpp
  cytnx_error_test.cpp
  overload_hygiene_test.cpp
  Physics_test.cpp
  include_order_canary_test.cpp
  operator_constraint_test.cpp
  Tensor_strides_test.cpp
  Storage_test.cpp
  Scalar_test.cpp
  search_tree_test.cpp
  utils_test/vec_concatenate.cpp
  utils_test/vec_unique.cpp
  utils/getNconParameter.cpp
  linalg_test/Det_test.cpp
  linalg_test/Directsum_test.cpp
  linalg_test/Eigh_test.cpp
  linalg_test/Eigh_truncate_test.cpp
  linalg_test/ExpH_test.cpp
  linalg_test/ExpM_test.cpp
  linalg_test/IntegerMatmul_test.cpp
  linalg_test/Lanczos_test.cpp
  linalg_test/MaxMin_test.cpp
  linalg_test/Lanczos_Exp_test.cpp
  linalg_test/Lanczos_Gnd_test.cpp
  linalg_test/Lanczos_Gnd_breakdown_test.cpp
  linalg_test/Arnoldi_test.cpp
  linalg_test/Arnoldi_Ut_test.cpp
  linalg_test/Arpack_block_order_test.cpp
  linalg_test/Svd_test.cpp
  linalg_test/GeSvd_test.cpp
  linalg_test/Svd_truncate_test.cpp
  linalg_test/Gesvd_truncate_test.cpp
  linalg_test/Rsvd_test.cpp
  linalg_test/DtypePromotion_test.cpp
  linalg_test/Kron_test.cpp
  linalg_test/Outer_test.cpp
  linalg_test/TypedArithmeticCoverage_test.cpp
  linalg_test/Gemm_Batch_test.cpp
  linalg_test/Trace_test.cpp
  linalg_test/linalg_test.cpp
  linalg_test/stride_view_test.cpp
  linalg_test/sum_test.cpp
  linalg_test/Vectordot_test.cpp
  linalg_test/Zero_extent_test.cpp
  algo_test/Hsplit_test.cpp
  algo_test/Hstack_test.cpp
  algo_test/Vsplit_test.cpp
  algo_test/Vstack_test.cpp
  random_test/uniform_test.cpp
)

if(USE_CUDA)
      add_subdirectory(gpu)
endif()

target_include_directories(
  test_main
  PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  # Internal backend headers (e.g. linalg_internal_cpu/stride_view.hpp) live
  # under src/ and are PRIVATE to the cytnx target; expose them to the test
  # binary so internal utilities can be unit-tested directly.
  ${CMAKE_SOURCE_DIR}/src
)
target_link_libraries(
  test_main
  GTest::gmock_main
)
target_link_libraries(test_main cytnx)

if(USE_DEBUG)
  if(MSVC)
    target_compile_options(test_main PRIVATE /fsanitize=address)
  else()
    target_compile_options(test_main PRIVATE -fsanitize=address)
    target_link_options(test_main PRIVATE -fsanitize=address)
  endif()
endif()

#target_link_libraries(test_main PUBLIC "-lgcov --coverage")
include(GoogleTest)
gtest_discover_tests(test_main
                     WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                     # The test binary takes longer to enumerate than the
                     # default 5s under MKL + ASAN on slower runners.
                     DISCOVERY_TIMEOUT 120
                     # PRE_TEST (rather than the default POST_BUILD) defers
                     # running the binary to enumerate tests until ctest is
                     # invoked, instead of doing it as part of the build
                     # itself. Needed when this target links a CUDA-enabled
                     # cytnx (USE_CUDA=ON) on a machine with no GPU driver:
                     # POST_BUILD would abort the whole build the moment it
                     # tries to list tests, even though the binary compiled
                     # and linked correctly. No effect on non-CUDA builds
                     # beyond moving discovery from build time to ctest time.
                     DISCOVERY_MODE PRE_TEST
                     # Lets `ctest -L '^cpu$'` scope a run to just this
                     # binary's tests when a CUDA preset's shared build dir
                     # also has gpu_test_main's tests registered.
                     PROPERTIES LABELS cpu)

# Reproduce #673 in a separate process with its own translation unit.
# Unlike test_main, this executable does not reference Storage.cpp symbols
# (such as operator<<) that would force the static library's initializer object
# to be linked, masking the original missing-initializer bug.
add_executable(storage_init_link_test storage_init_link_test.cpp)
target_link_libraries(storage_init_link_test PRIVATE cytnx)

if(USE_DEBUG)
  if(MSVC)
    target_compile_options(storage_init_link_test PRIVATE /fsanitize=address)
  else()
    target_compile_options(storage_init_link_test PRIVATE -fsanitize=address)
    target_link_options(storage_init_link_test PRIVATE -fsanitize=address)
  endif()
endif()

add_test(NAME storage_init_link_test COMMAND storage_init_link_test)
set_tests_properties(storage_init_link_test PROPERTIES LABELS cpu)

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

if(USE_HPTT)
  add_executable(tensor_transpose_thread_test Tensor_transpose_threads_test.cpp)
  target_link_libraries(tensor_transpose_thread_test PRIVATE cytnx)
  add_dependencies(test_main tensor_transpose_thread_test)
  if(USE_DEBUG AND NOT MSVC)
    target_compile_options(tensor_transpose_thread_test PRIVATE -fsanitize=address)
    target_link_options(tensor_transpose_thread_test PRIVATE -fsanitize=address)
  elseif(USE_DEBUG)
    target_compile_options(tensor_transpose_thread_test PRIVATE /fsanitize=address)
  endif()
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU"
     AND "gomp" IN_LIST OpenMP_CXX_LIB_NAMES)
    target_compile_definitions(tensor_transpose_thread_test PRIVATE CYTNX_TEST_GOMP_TEAMS)
    target_link_options(tensor_transpose_thread_test PRIVATE -Wl,--wrap=GOMP_parallel)
  endif()

  function(cytnx_transpose_thread_case name outer inner override)
    add_test(NAME TensorTransposeThreads.${name}
      COMMAND ${CMAKE_COMMAND} -E env --unset=HPTT_NUM_THREADS
        OMP_DYNAMIC=FALSE OMP_MAX_ACTIVE_LEVELS=2 OMP_THREAD_LIMIT=16
        OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ${ARGN}
        $<TARGET_FILE:tensor_transpose_thread_test> ${outer} ${inner} ${override})
    set_tests_properties(TensorTransposeThreads.${name} PROPERTIES LABELS cpu)
  endfunction()
  cytnx_transpose_thread_case(OpenmpSerial 1 1 0 OMP_NUM_THREADS=1)
  cytnx_transpose_thread_case(NestedSerial 4 1 0 OMP_NUM_THREADS=4,1)
  cytnx_transpose_thread_case(NestedParallel 4 2 0 OMP_NUM_THREADS=4,2)
  cytnx_transpose_thread_case(SerialOverride 1 1 1 OMP_NUM_THREADS=4,2 HPTT_NUM_THREADS=1)
  cytnx_transpose_thread_case(ParallelOverride 3 3 3 OMP_NUM_THREADS=1 HPTT_NUM_THREADS=3)
  cytnx_transpose_thread_case(ThreadLimit 4 1 0 OMP_NUM_THREADS=8,2 OMP_THREAD_LIMIT=4)
  cytnx_transpose_thread_case(SerializedNesting 4 1 0 OMP_NUM_THREADS=4,2 OMP_MAX_ACTIVE_LEVELS=1)
  foreach(value IN ITEMS 0 2,1 invalid)
    add_test(NAME TensorTransposeThreads.InvalidOverride_${value}
      COMMAND ${CMAKE_COMMAND} -E env HPTT_NUM_THREADS=${value} OMP_NUM_THREADS=1
        OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
        $<TARGET_FILE:tensor_transpose_thread_test> invalid)
    set_tests_properties(TensorTransposeThreads.InvalidOverride_${value} PROPERTIES LABELS cpu)
  endforeach()
endif()
