message(STATUS "")
message(STATUS "------------------------------------------------------------------------")
message(STATUS "  Project Cytnx, A Cross-section of Python & C++,Tensor network library ")
message(STATUS "------------------------------------------------------------------------")
message(STATUS "")

# #####################################################################
# ## CMAKE and CXX VERSION
# #####################################################################
cmake_minimum_required(VERSION 3.25) # 3.25 added CUDA device LTO via INTERPROCEDURAL_OPTIMIZATION

set(CMAKE_MODULE_PATH ${CMAKE_MODULE_PATH} "${CMAKE_CURRENT_SOURCE_DIR}/cmake/Modules")
# Inria's morse_cmake provides an up-to-date FindLAPACKE (and helpers) that
# correctly handles LAPACKE bundled inside LAPACK (e.g. OpenBLAS).
set(_morse_modules_dir "${CMAKE_CURRENT_SOURCE_DIR}/cmake_modules/morse_cmake/modules")
if(NOT EXISTS "${_morse_modules_dir}/MorseInit.cmake")
  message(FATAL_ERROR "morse_cmake submodule missing. Run: git submodule update --init --recursive")
endif()
list(APPEND CMAKE_MODULE_PATH "${_morse_modules_dir}")
include(MorseInit)
message(STATUS "CMAKE_MODULE_PATH: ${CMAKE_MODULE_PATH}")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT DEFINED CMAKE_CUDA_STANDARD)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
endif()

message(STATUS " Generator: ${CMAKE_GENERATOR}")
message(STATUS " Build Target: ${CMAKE_SYSTEM_NAME}-${CMAKE_SYSTEM_PROCESSOR}")
message(STATUS " Installation Prefix: ${CMAKE_INSTALL_PREFIX}")
message(STATUS " CMAKE_BINARY_DIR: ${CMAKE_BINARY_DIR}")
message(STATUS " PROJECT_BINARY_DIR: ${PROJECT_BINARY_DIR}")

# #####################################################################
# ## DISABLING IN-SOURCE BUILD
# ## (DO NOT MODIFY)
# #####################################################################
set(CMAKE_DISABLE_SOURCE_CHANGES ON)
set(CMAKE_DISABLE_IN_SOURCE_BUILD ON)

# Generate pif code
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(USE_DEBUG)
  set(CMAKE_BUILD_TYPE "DEBUG")
endif()

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE "RELEASE")
endif()

string(TOLOWER "${CMAKE_BUILD_TYPE}" cmake_build_type_tolower)

if(NOT cmake_build_type_tolower STREQUAL "debug"
  AND NOT cmake_build_type_tolower STREQUAL "release"
  AND NOT cmake_build_type_tolower STREQUAL "relwithdebinfo")
  message(FATAL_ERROR "Unknown build type \"${CMAKE_BUILD_TYPE}\". Allowed values are Debug, Release, RelWithDebInfo (case-insensitive).")
endif()

# #####################################################################
# Version information
# #####################################################################
include(version.cmake)
set(CYTNX_VERSION
  ${CYTNX_VERSION_MAJOR}.${CYTNX_VERSION_MINOR}.${CYTNX_VERSION_PATCH}
)
# `CYTNX_VERSION_FULL` carries an optional PEP 440-style suffix
# (e.g. `.dev202605311220`) supplied via the `CYTNX_VERSION_TAG`
# environment variable. The nightly release pipeline sets this from
# tools/prepare_nightly_release.py so that the wheel filename
# (cytnx_nightly-X.Y.Z.devN-*.whl) and the runtime `cytnx.__version__`
# agree. `CYTNX_VERSION` itself stays strictly numeric because
# `project(VERSION ...)` and `set_target_properties(VERSION ...)`
# require MAJOR.MINOR.PATCH.
set(CYTNX_VERSION_FULL "${CYTNX_VERSION}")
if(DEFINED ENV{CYTNX_VERSION_TAG} AND NOT "$ENV{CYTNX_VERSION_TAG}" STREQUAL "")
  string(APPEND CYTNX_VERSION_FULL "$ENV{CYTNX_VERSION_TAG}")
endif()
set(CYTNX_VARIANT_INFO "")

message(STATUS " Version: ${CYTNX_VERSION_FULL}")

# create a file that contain all the link flags:
FILE(WRITE "${CMAKE_BINARY_DIR}/linkflags.tmp" "" "")
FILE(WRITE "${CMAKE_BINARY_DIR}/cxxflags.tmp" "" "")

FILE(WRITE "${CMAKE_BINARY_DIR}/vinfo.tmp" "" "")
FILE(APPEND "${CMAKE_BINARY_DIR}/vinfo.tmp" "${CYTNX_VARIANT_INFO}" "")

# #####################################################################
# ## COMMAND LINE OPTIONS
# #####################################################################

# -----------------------------------------------------------------------------
# :Function: require_dependent_variable
#
# :Description:
#   Conditionally creates or validates a cache variable based on a set of
#   dependency conditions.
#
#   The dependency conditions are provided in the *depends* parameter as a
#   semicolon-separated list. The cache variable is required only when all
#   these conditions evaluate to true.
#
# :Parameters:
#   - **variable**: The name of the variable to set.
#   - **default**:  The default value for the variable.
#   - **type**:     The cache type (e.g., STRING, PATH) for the variable.
#   - **help**:     A descriptive help message for the variable.
#   - **depends**:  A semicolon-separated list of dependency conditions.
#                  The variable is required only if all conditions are met.
#
# :Behavior:
#   - Evaluates each dependency condition; if any condition evaluates to false,
#     will not update the variable.
#   - If all conditions are met and the variable is not already defined, the
#     variable is set to the provided default value in the cache using the
#     specified type and help message.
#   - If the variable's value is empty, a fatal error is raised.
#
# :Examples:
#
#   .. code-block:: cmake
#
#      require_dependent_variable(
#        PACKAGE_INCLUDE_DIRS
#        "$ENV{PACKAGE_INCLUDE_DIRS}"
#        PATH
#        "Path to the include directory of the package."
#        "USE_A AND (USE_B OR USE_C);USE_D"
#      )
#
#   In this example, if "USE_A AND (USE_B OR USE_C);USE_D" is true, then
#   PACKAGE_INCLUDE_DIRS must be defined and non-empty. Otherwise, a fatal error
#   is raised.
# -----------------------------------------------------------------------------
function(require_dependent_variable variable default type help depends)
  # Evaluate each dependency condition; if any condition is false, exit early.
  # This is copied from the source code of `cmake_dependent_option` function.
  set(IS_NOT_AVAILABLE 0)
  foreach(d ${depends})
    cmake_language(EVAL CODE "
      if (${d})
      else()
        set(IS_NOT_AVAILABLE 1)
      endif()"
    )
  endforeach()
  if(IS_NOT_AVAILABLE)
    return()
  endif()

  if(NOT DEFINED ${variable})
    set(${variable} "${default}" CACHE ${type} "${help}")
  endif()

  if("${${variable}}" STREQUAL "")
    message(FATAL_ERROR "\
Error: Cache variable '${variable}' is required under dependency conditions \
(${depends}) but its value is empty.
${help}
")
  endif()
endfunction()

include(CMakeDependentOption)

set(CMAKE_INSTALL_PREFIX "~/.local/cytnx" CACHE PATH "Destination path for installation")
option(BUILD_PYTHON "Build Python API. Requires Python and pybind11 installed." ON)
option(USE_MKL "Use MKL as a BLAS provider otherwise use OpenBLAS." OFF)
option(USE_HPTT "Use HPTT library to accelerate tensor transpose." OFF)
cmake_dependent_option(HPTT_ENABLE_FINE_TUNE "Tune HPTT for the CPU running the build (-march=native and friends). The objects then require whatever that CPU supports, so leave it OFF for any build that will be redistributed." OFF "USE_HPTT" OFF)
# TODO: use variable instead of option to handle HPTT variant.
# Each variant compiles HPTT's hand-vectorized micro-kernels for one
# architecture and assumes that architecture's ISA floor: ARM needs ARMv8-A
# arm64, AVX needs x86-64-v3 (AVX, AVX2, FMA), IBM needs POWER with AltiVec.
# HPTT raises a FATAL_ERROR when the one that is ON cannot be served by the
# build's target architecture, so a wrong choice fails during configure.
cmake_dependent_option(HPTT_ENABLE_ARM "Compile HPTT's Neon kernels; requires an ARMv8-A arm64 target." OFF "USE_HPTT;NOT HPTT_ENABLE_AVX; NOT HPTT_ENABLE_IBM" OFF)
cmake_dependent_option(HPTT_ENABLE_AVX "Compile HPTT's AVX kernels; requires an x86-64-v3 target." OFF "USE_HPTT;NOT HPTT_ENABLE_ARM; NOT HPTT_ENABLE_IBM" OFF)
cmake_dependent_option(HPTT_ENABLE_IBM "Compile HPTT's AltiVec kernels; requires a POWER target." OFF "USE_HPTT;NOT HPTT_ENABLE_ARM; NOT HPTT_ENABLE_AVX" OFF)
option(USE_CUDA "Enable CUDA support." OFF)
# cmake_dependent_option(USE_CUTT "Use CUTT library to accelrate tensor transpose." OFF "USE_CUDA" OFF)
# cmake_dependent_option(CUTT_ENABLE_FINE_TUNE "Enable CUTT fine tune for the native hardware." OFF "USE_CUTT" OFF)
cmake_dependent_option(USE_CUTENSOR "Enable cuTENSOR." OFF "USE_CUDA" OFF)
require_dependent_variable(CUTENSOR_ROOT "$ENV{CUTENSOR_ROOT}" PATH
"Please provide CUTENSOR_ROOT in the environment variables.
CUTENSOR_ROOT is the path to the folder of cuTENSOR." "USE_CUTENSOR")
cmake_dependent_option(USE_CUQUANTUM "Enable cuQuantum." OFF "USE_CUDA" OFF)
require_dependent_variable(CUQUANTUM_ROOT "$ENV{CUQUANTUM_ROOT}" PATH
"Please provide CUQUANTUM_ROOT in the environment variables.
CUQUANTUM_ROOT is the path to the folder of cuQuantum." "USE_CUQUANTUM")
option(RUN_TESTS "Run Cytnx tests." OFF)
option(RUN_BENCHMARKS "Run Cytnx benchmarks." OFF)
option(USE_DEBUG "Build in debug mode and enable address sanitizer." OFF)
option(BUILD_DOC "Build API documentation." OFF)

# #####################################################################
# ## PROJECT
# #####################################################################
project(CYTNX VERSION ${CYTNX_VERSION} LANGUAGES CXX C)

# #####################################################################
# ## HOST COMPILER REQUIREMENT: std::format availability
# #####################################################################
# Cytnx requires C++20 project-wide; for example, the core linalg code uses
# std::span in PairwiseSum/stride-view helpers. std::format (the C++20 <format>
# library, P0645) has a higher practical standard-library floor than many other
# C++20 features, so probe the actual feature during configure instead of using a
# compiler-version guard.
#
# std::format is absent from early C++20-era standard libraries, and its minimum
# differs per implementation -- and is NOT implied by the Clang front-end
# version, since Clang can use either libc++ or libstdc++:
#   * libstdc++ (GCC):              since GCC 13
#   * libc++    (Clang/AppleClang): since LLVM 17 (older needed
#                                   -fexperimental-library)
# See https://en.cppreference.com/cpp/compiler_support/20 for the C++20 library
# support matrix.
#
# check_cxx_source_compiles honors CMAKE_CXX_STANDARD here (cmake_minimum_required
# is >= 3.25, so policy CMP0067 is NEW), meaning the probe is compiled at C++20,
# not the compiler's default (typically C++17, where <format> is absent and the
# probe would false-negative).
include(CheckCXXSourceCompiles)
# Match the compile definition applied to the cytnx target below:
# target_compile_definitions(cytnx PUBLIC _LIBCPP_DISABLE_AVAILABILITY). On
# macOS/libc++ that define turns off std::format's deployment-target
# availability guards, so the probe predicts the actual project build instead of
# false-rejecting a low-deployment-target (e.g. cibuildwheel) macOS config
# that would in fact compile. It is a no-op on libstdc++/MSVC.
set(CMAKE_REQUIRED_DEFINITIONS -D_LIBCPP_DISABLE_AVAILABILITY)
check_cxx_source_compiles(
  "#include <format>
int main() { return std::format(\"{}\", 42).size() == 2 ? 0 : 1; }"
  CYTNX_HAS_STD_FORMAT)
unset(CMAKE_REQUIRED_DEFINITIONS)
if(NOT CYTNX_HAS_STD_FORMAT)
  message(FATAL_ERROR
    "Cytnx requires C++20 standard-library support for std::format (<format>), "
    "which this C++ toolchain does not provide. Compiler: "
    "${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION} "
    "(${CMAKE_CXX_COMPILER}).\n"
    "Minimum standard-library versions for std::format include GCC/libstdc++ >= "
    "13 and Clang/libc++ >= 17 (AppleClang: a recent Xcode with a matching "
    "macOS deployment target). See the C++20 library support table: "
    "https://en.cppreference.com/cpp/compiler_support/20.\n"
    "Select a compiler and standard library that provide std::format. If CMake "
    "picked the wrong system compiler, override it with CMAKE_CXX_COMPILER "
    "and CMAKE_C_COMPILER (or set the CXX/CC environment variables).")
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(USE_CUDA)
  # Record whether the caller already picked architectures via -D, the cache,
  # a preset's cacheVariables, or the CUDAARCHS environment variable, before
  # enable_language(CUDA) fills CMAKE_CUDA_ARCHITECTURES with its own default
  # and makes the "not specified" case impossible to detect.
  #
  # A *re*configure of an existing build dir needs more than that check: the
  # first configure leaves a CMAKE_CUDA_ARCHITECTURES cache entry behind, so
  # every later run sees a non-empty value and would mistake it for a caller's
  # choice, silently collapsing the portable fat binary below onto whatever
  # single architecture CMake defaulted to. CYTNX_CUDA_ARCHITECTURES_APPLIED
  # remembers the list this project installed, so a cache entry that still
  # matches it is recognized as ours and re-derived, while any other value --
  # including a -D given on a later configure -- is honored as the caller's.
  set(_cytnx_user_set_cuda_architectures FALSE)
  if(CMAKE_CUDA_ARCHITECTURES OR DEFINED ENV{CUDAARCHS})
    set(_cytnx_user_set_cuda_architectures TRUE)
    if(DEFINED CYTNX_CUDA_ARCHITECTURES_APPLIED
       AND CMAKE_CUDA_ARCHITECTURES STREQUAL CYTNX_CUDA_ARCHITECTURES_APPLIED)
      set(_cytnx_user_set_cuda_architectures FALSE)
    endif()
  endif()
  # enable_language(CUDA) runs its own internal compiler ABI-detection compile
  # using whatever CMAKE_CUDA_ARCHITECTURES is set to at this point, so our own
  # default below is applied only after this call returns (CMake's own default
  # is toolchain-aware and won't pick an architecture the detected nvcc
  # rejects; ours, chosen without knowing the CUDA version yet, might).
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  if(NOT _cytnx_user_set_cuda_architectures)
    # Default to a portable fat binary, embedding SASS for each supported real
    # architecture plus PTX of the newest (90-virtual) so the driver can JIT
    # for newer/unknown GPUs. CUDA 13.0 removed offline compilation support
    # for Maxwell/Pascal/Volta (sm_70 and below,
    # https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/),
    # so the floor is Turing (sm_75) on CUDA >=13 and Volta (sm_70) below that.
    if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL 13.0)
      set(_cytnx_cuda_architectures 75-real 80-real 86-real 89-real 90-real 90-virtual)
    else()
      set(_cytnx_cuda_architectures 70-real 75-real 80-real 86-real 89-real 90-real 90-virtual)
    endif()
    # Write the list to the cache rather than shadowing it with a normal
    # variable: the cache is what a reconfigure, an IDE, and anything else
    # reading CMakeCache.txt actually see, and leaving CMake's single-
    # architecture default sitting there is what made this collapse silent.
    set(CMAKE_CUDA_ARCHITECTURES "${_cytnx_cuda_architectures}" CACHE STRING
        "CUDA architectures to generate device code for" FORCE)
    set(CYTNX_CUDA_ARCHITECTURES_APPLIED "${_cytnx_cuda_architectures}" CACHE INTERNAL
        "Architecture list this project defaulted to; distinguishes it from a caller's choice")
    unset(_cytnx_cuda_architectures)
  else()
    unset(CYTNX_CUDA_ARCHITECTURES_APPLIED CACHE)
  endif()
  unset(_cytnx_user_set_cuda_architectures)
  # Disable generation of "--option-file" flag in compile_commands.json.
  # This workaround helps VSCode's cpptools extension correctly locate CUDA
  # include files.
  # Refer to: https://discourse.cmake.org/t/cmake-target-include-directories-doesnt-export-to-compile-commands-json-when-using-cuda/10072/10
  # Keep response files when CMake is hosted on Windows: the short Windows
  # command-line limit applies regardless of whether the compiler is MSVC,
  # clang-cl, or MinGW. Preserve the existing behavior on non-Windows hosts.
  if(NOT CMAKE_HOST_WIN32)
    set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_INCLUDES 0)
    set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_LIBRARIES 0)
    set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_OBJECTS 0)
  endif()
endif()


# C++ uses link-time optimization anyway; this enables additionally -flto=auto,
# for parallel compilation
# It cannot enable on MacOS since it causes building errors when linking the library libcytnx.a.
# Error message: Error running link command: no such file or directory make[2]: *** [CMakeFiles/cytnx.dir/build.make:3109: libcytnx.a]
#
# Only apply this default if the caller hasn't already set
# CMAKE_INTERPROCEDURAL_OPTIMIZATION via -D/cache/preset: a plain set() (no
# CACHE keyword) unconditionally shadows a cache value of the same name for
# the rest of this script, so skipping the set() when the variable is
# already DEFINED is what lets a caller's override actually take effect.
if(NOT DEFINED CMAKE_INTERPROCEDURAL_OPTIMIZATION)
  IF (APPLE)
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION FALSE)
  ELSE ()
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION TRUE)
  ENDIF ()
endif()

add_library(cytnx STATIC)
set_property(TARGET cytnx PROPERTY C_VISIBILITY_PRESET hidden)
set_property(TARGET cytnx PROPERTY VISIBILITY_INLINES_HIDDEN ON)

# The public headers require C++20 (std::format, std::source_location, and the
# CytnxType concept in Type.hpp). Export that requirement through the installed/
# exported target so find_package(cytnx) consumers compile the headers in C++20
# mode -- the build-level CMAKE_CXX_STANDARD does not propagate to consumers.
target_compile_features(cytnx PUBLIC cxx_std_20)

target_include_directories(cytnx
  PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  PUBLIC
  $<INSTALL_INTERFACE:include>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

target_compile_definitions(cytnx PRIVATE _LIBCPP_DISABLE_AVAILABILITY)
if(MSVC)
  target_compile_options(cytnx
    PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:/w>
      $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>
    # cytnx_error.hpp uses __VA_OPT__, so consumers compiling the installed
    # header with MSVC need the conforming preprocessor as a usage requirement.
    PUBLIC
      $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/Zc:preprocessor>
  )
  FILE(APPEND "${CMAKE_BINARY_DIR}/cxxflags.tmp" "/Zc:preprocessor\n" "")
else()
  target_compile_options(cytnx PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wformat=0>
    $<$<COMPILE_LANGUAGE:CXX>:-w>
    $<$<COMPILE_LANGUAGE:CXX>:-fsized-deallocation>
  )
endif()
add_subdirectory(src)

if(USE_DEBUG)
  target_compile_definitions(cytnx PUBLIC UNI_DEBUG)

  # Remember to add export ASAN_OPTIONS=protect_shadow_gap=0 in Install.sh
  if(MSVC)
    # CMake 3.x puts /RTC1 and /INCREMENTAL in its MSVC Debug defaults, but
    # both are incompatible with AddressSanitizer. Override only the local
    # project variables; do not rewrite the caller's cache entries.
    foreach(cytnx_compile_flags CMAKE_CXX_FLAGS_DEBUG CMAKE_CUDA_FLAGS_DEBUG)
      string(REGEX REPLACE "/RTC[1csu]*" "" ${cytnx_compile_flags}
        "${${cytnx_compile_flags}}")
    endforeach()
    foreach(cytnx_linker_flags
        CMAKE_EXE_LINKER_FLAGS_DEBUG
        CMAKE_SHARED_LINKER_FLAGS_DEBUG
        CMAKE_MODULE_LINKER_FLAGS_DEBUG)
      string(REGEX REPLACE "/INCREMENTAL([ ]|$)" "/INCREMENTAL:NO\\1"
        ${cytnx_linker_flags} "${${cytnx_linker_flags}}")
    endforeach()

    # MSVC embeds /DEFAULTLIB directives for the ASan runtime in instrumented
    # objects, so the static archive does not need an exported link option.
    set(cytnx_asan_compile_options
      $<$<COMPILE_LANGUAGE:CXX>:/fsanitize=address>
      $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/fsanitize=address>
    )
  else()
    set(cytnx_asan_compile_options
      $<$<COMPILE_LANGUAGE:CXX>:-fsanitize=address>
      $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fsanitize=address>
    )
    target_link_options(cytnx INTERFACE -fsanitize=address)
  endif()
  target_compile_options(cytnx PRIVATE ${cytnx_asan_compile_options})
endif()

include(GNUInstallDirs)

# #####################################################################

# ## Boost
if(WIN32)
  find_package(Boost CONFIG REQUIRED)
else()
  find_package(Boost REQUIRED)
endif()
# Boost::boost owns and propagates its own include directories, so cytnx does
# not add ${Boost_INCLUDE_DIRS} to its own interface as well. The BLAS/LAPACK
# link requirement belongs to CytnxBKNDCMakeLists.cmake, which resolves it and
# is included further below.
target_link_libraries(cytnx PUBLIC Boost::boost)
FILE(APPEND "${CMAKE_BINARY_DIR}/cxxflags.tmp" "-I${Boost_INCLUDE_DIRS}\n" "")

message(STATUS "backend = cytnx")
include(CytnxBKNDCMakeLists.cmake)


# #####################################################################
# ## Get Gtest & benchmark
# #####################################################################
if(RUN_TESTS)
  # Include CTest explicitly to suppress the error that DartConfiguration.tcl
  # is not found
  include(CTest)

  # Source-level coverage instrumentation for the library. The final consumer
  # link must also use the coverage runtime, including when cytnx is a static
  # archive, so keep the link option as an install-tree usage requirement.
  #
  #   - GCC / Clang / AppleClang: `--coverage` is a driver shorthand that
  #     expands to `-fprofile-arcs -ftest-coverage` at compile time and adds
  #     the gcov runtime (`-lgcov` on GCC, equivalent on Clang) at link time.
  #     Produces .gcno/.gcda files that gcovr and lcov can consume.
  #
  #   - MSVC: no native gcov-style instrumentation. On Windows, coverage is
  #     typically collected with OpenCppCoverage (post-build binary
  #     instrumentation), which needs no CMake flags. Skip silently except
  #     for a status message so configure still succeeds.
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR
     CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_compile_options(cytnx PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:--coverage>
      $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=--coverage>
    )
    target_link_options(cytnx INTERFACE --coverage)
  # TODO(coverage-msvc): wire up OpenCppCoverage in CI for Windows builds.
  # It instruments the test binary post-build and emits Cobertura XML that
  # Codecov ingests directly, so no compile flags are needed here -- only
  # a CI step that runs `OpenCppCoverage --sources <src> -- test_main.exe`
  # and uploads the result alongside the gcovr XML. Left as a follow-up
  # because Cytnx has no Windows CI today.
  elseif(MSVC)
    message(STATUS
      "Coverage: source-level instrumentation is not supported with MSVC; "
      "tests will run without it. Use OpenCppCoverage on the test binary "
      "if coverage data is needed on Windows.")
  else()
    message(WARNING
      "Coverage: unknown compiler '${CMAKE_CXX_COMPILER_ID}'; "
      "coverage flags were not applied.")
  endif()

  # "-fopenmp" flag is appended to CMAKE_CXX_FLAGS in CytnxBKNDCMakeLists.cmake.
  # To make the executalbe targets defined under tests/ link OpenMP correctly,
  # tests/ must be added after including CytnxBKNDCMakeLists.cmake.
  add_subdirectory(tests)
endif()

if(RUN_BENCHMARKS)
  # google benchmark
  find_package(benchmark REQUIRED)
  message(STATUS "benchmark found at: ${benchmark_DIR}")
  add_subdirectory(benchmarks)
endif()

# #######
# ## Python wrapper
# #######
IF(BUILD_PYTHON)
  find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
  # Require a compatible pybind11 to be installed. The committed
  # cytnx/cytnx/*.pyi stubs are regenerated only via the `pip` path, which
  # provisions the pybind11 pinned in [build-system].requires (==3.0.4).
  # TODO: bump this to `find_package(pybind11 3.0.4 REQUIRED)` to match the
  # pyproject.toml pin once pybind11 3.0.4 is available on conda-forge. It
  # currently ships 3.0.3, which a 3.0.4 requirement would reject and break the
  # conda build.
  # Pixi tasks and presets should expose package configs through
  # CMAKE_PREFIX_PATH or pybind11_ROOT.
  find_package(pybind11 3.0.0 REQUIRED CONFIG)

  pybind11_add_module(pycytnx MODULE pybind/cytnx.cpp
    pybind/generator_py.cpp
    pybind/storage_py.cpp
    pybind/tensor_py.cpp
    pybind/symmetry_py.cpp
    pybind/bond_py.cpp
    pybind/network_py.cpp
    pybind/linop_py.cpp
    pybind/unitensor_py.cpp
    pybind/linalg_py.cpp
    pybind/algo_py.cpp
    pybind/physics_related_py.cpp
    pybind/random_py.cpp
    pybind/ncon_py.cpp
  )
  target_link_libraries(pycytnx PUBLIC cytnx)
  target_compile_definitions(pycytnx PRIVATE
    CYTNX_VERSION="${CYTNX_VERSION_FULL}"
    _LIBCPP_DISABLE_AVAILABILITY
  )
  if(USE_HPTT)
    # UNI_HPTT is PRIVATE to the cytnx target. The bindings need it only to
    # record whether this build routes transposes through HPTT.
    target_compile_definitions(pycytnx PRIVATE UNI_HPTT)
  endif()
  if(USE_DEBUG)
    target_compile_options(pycytnx PRIVATE ${cytnx_asan_compile_options})
  endif()

  # On macOS, Python extensions should NOT link to libpython
  # Use -undefined dynamic_lookup to resolve symbols from the running interpreter
  if(APPLE)
    target_link_options(pycytnx PRIVATE "-undefined" "dynamic_lookup")
  endif()
  set_target_properties(pycytnx PROPERTIES OUTPUT_NAME cytnx)
  if(WIN32)
    # The static core already produces cytnx.lib. Keep the Python module named
    # cytnx.pyd while giving its otherwise-unused import library a distinct
    # name so link.exe does not treat its output as the static library input.
    set_target_properties(pycytnx PROPERTIES ARCHIVE_OUTPUT_NAME pycytnx)
  endif()
  message(STATUS "pybind11 include dir: ${CUTENSOR_LIBRARY_DIRS}")
  message(STATUS "pybind11 include dir: ${CUQUANTUM_LIBRARY_DIRS}")
  message(STATUS "pybind11 include dir: ${LAPACK_LIBRARY_DIRS}")
  message(STATUS "pybind11 include dir: ${LAPACKE_LIBRARY_DIRS}")
  # Configure RPATH for macOS to make the Python extension relocatable
  if(APPLE)
    set_target_properties(pycytnx
      PROPERTIES
      BUILD_WITH_INSTALL_RPATH TRUE
      INSTALL_RPATH_USE_LINK_PATH TRUE
      INSTALL_RPATH "@loader_path;@loader_path/../../../lib;${CMAKE_INSTALL_PREFIX}/lib"
    )
  else()
    set_target_properties(pycytnx
      PROPERTIES
      INSTALL_RPATH "${CMAKE_INSTALL_RPATH};${CMAKE_INSTALL_PREFIX}/lib"
    )
  endif()

  message(STATUS " Build Python Wrapper: YES")
  message(STATUS "  - Python Excutable  : ${Python_EXECUTABLE}")
  message(STATUS "  - Python Headers    : ${Python_INCLUDE_DIRS}")
  message(STATUS "  - Python Library    : ${Python_LIBRARIES}")

ELSE()
  message(STATUS " Build Python Wrapper: NO")
ENDIF()

# #####################################################################
# ## INSTALL
# #####################################################################
set(INSTALL_CONFIGDIR ${CMAKE_INSTALL_LIBDIR}/cmake/cytnx)
INSTALL(TARGETS cytnx EXPORT cytnx_targets
  LIBRARY
  DESTINATION ${CMAKE_INSTALL_LIBDIR}
  COMPONENT libraries
  ARCHIVE
  DESTINATION ${CMAKE_INSTALL_LIBDIR}
  COMPONENT Development
  PUBLIC_HEADER
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  COMPONENT Development
)

if(BUILD_PYTHON)
  # COMPONENT is scoped to each artifact group in install(TARGETS).
  INSTALL(TARGETS pycytnx EXPORT pycytnx_targets
    LIBRARY
    DESTINATION ${CMAKE_INSTALL_PREFIX}/cytnx
    COMPONENT libraries
    RUNTIME
    DESTINATION ${CMAKE_INSTALL_PREFIX}/cytnx
    COMPONENT libraries
  )
endif()

install(EXPORT cytnx_targets
  FILE CytnxTargets.cmake
  NAMESPACE Cytnx::
  DESTINATION ${INSTALL_CONFIGDIR}
  COMPONENT Development
)
install(DIRECTORY include/
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  COMPONENT headers
  FILES_MATCHING PATTERN "*.h*")

# Create a ConfigVersion.cmake file
include(CMakePackageConfigHelpers)
write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/CytnxConfigVersion.cmake
  VERSION ${CYTNX_VERSION}
  COMPATIBILITY AnyNewerVersion
)

# cytnx exports its LAPACKE / cuTENSOR / cuQuantum usage requirements by
# imported-target name, and an imported target only exists once the finder that
# creates it has run. CytnxConfig.cmake therefore re-runs those finders in the
# consumer's own environment, which means it has to be able to find the finder
# modules. Serializing the already-detected imported targets instead (Morse
# offers morse_export_imported_target() for that) would write this machine's
# absolute include and library paths into the package and reintroduce exactly
# the non-relocatability this arrangement avoids.
#
# cytnx ships two consumable packages -- the install tree, and the build tree via
# export(PACKAGE Cytnx) below -- and they locate those modules differently. One
# template is configured twice, differing only in the module search paths: the
# build-tree config reads the finders straight out of the source tree, so no
# copy of any Morse or Cytnx finder is staged into the build directory, while the
# installed config reads the copies placed inside the package. Everything else in
# CytnxConfig.cmake.in is shared between the two.
#
# CytnxConfig.cmake.in also references @USE_CUDA@ / @USE_HPTT@ / @USE_MKL@
# directly so the Config re-finds the imported-target deps that match the options
# of the cytnx build. See the template for the gating logic.

# Build-tree config: point straight at the source tree. FindMorseInit.cmake
# includes ParseArguments by bare name, and that one lives a directory above
# find/, so both directories are needed here; the installed bundle is flat.
set(CYTNX_MORSE_MODULE_DIRS "\"${_morse_modules_dir}/find\" \"${_morse_modules_dir}\"")
set(CYTNX_FIND_MODULE_DIRS "\"${CMAKE_CURRENT_LIST_DIR}/cmake/Modules\"")
configure_package_config_file(${CMAKE_CURRENT_LIST_DIR}/cmake/CytnxConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/CytnxConfig.cmake
  INSTALL_DESTINATION ${CMAKE_CURRENT_BINARY_DIR}
)

# Install-tree config: resolve the modules relative to the installed config
# itself. The backslashes keep ${CMAKE_CURRENT_LIST_DIR} literal in the
# generated file so it expands when the consumer loads it, not now.
set(CYTNX_MORSE_MODULE_DIRS "\"\${CMAKE_CURRENT_LIST_DIR}/morse\"")
set(CYTNX_FIND_MODULE_DIRS "\"\${CMAKE_CURRENT_LIST_DIR}/Modules\"")
configure_package_config_file(${CMAKE_CURRENT_LIST_DIR}/cmake/CytnxConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/install/CytnxConfig.cmake
  INSTALL_DESTINATION ${INSTALL_CONFIGDIR}
)

# The generated CytnxConfig.cmake also backs the build-tree export
# (export(PACKAGE Cytnx) below), where CMAKE_CURRENT_LIST_DIR is the binary dir.
# Copy the cccl-detection module next to it so both the build-tree and installed
# configs can include() it.
configure_file(${CMAKE_CURRENT_LIST_DIR}/cmake/CytnxDetectCCCL.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/CytnxDetectCCCL.cmake COPYONLY)

# #############################################
# # Finder modules the installed config re-runs
# #############################################
# Only the install tree needs its own copies; the build-tree config reads these
# finders from the source tree (see the two configure_package_config_file calls
# above).

# Morse's FindLAPACKE plus its finder dependency closure: morse_install_finds()
# adds the shared Morse helper modules and MORSE-Copyright.txt to whatever is
# named here, and FindLAPACKE needs FindLAPACKEXT (which only delegates to
# CMake's own FindLAPACK). Add TMG and its closure here as well if cytnx ever
# starts requesting `LAPACKE COMPONENTS TMG`.
set(CYTNX_MORSE_FINDS LAPACKE LAPACKEXT)
block(SCOPE_FOR VARIABLES)
  # morse_install_finds() emits install(FILES) without a COMPONENT; put its
  # files in the same component as the rest of the CMake package config. The
  # install rules it registers are directory-scoped and outlive this block; the
  # component override and Morse's own bookkeeping variables stay local.
  set(CMAKE_INSTALL_DEFAULT_COMPONENT_NAME Development)
  morse_install_finds(CYTNX_MORSE_FINDS "${INSTALL_CONFIGDIR}/morse")
endblock()

# cytnx's own finders, which create the CUTENSOR::CUTENSOR /
# CUQUANTUM::CUQUANTUM targets the exported cytnx target names.
install(FILES
  ${CMAKE_CURRENT_LIST_DIR}/cmake/Modules/FindCUTENSOR.cmake
  ${CMAKE_CURRENT_LIST_DIR}/cmake/Modules/FindCUQUANTUM.cmake
  DESTINATION ${INSTALL_CONFIGDIR}/Modules
  COMPONENT Development
)

install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/install/CytnxConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/CytnxConfigVersion.cmake
  # CytnxConfig.cmake includes this to re-detect the CUDA cccl include dir
  # against the consumer's toolkit, so it must ship next to the config.
  ${CMAKE_CURRENT_LIST_DIR}/cmake/CytnxDetectCCCL.cmake
  DESTINATION ${INSTALL_CONFIGDIR}
  COMPONENT Development
)

# #############################################
# # Exporting from the build tree
export(EXPORT cytnx_targets FILE ${CMAKE_CURRENT_BINARY_DIR}/CytnxTargets.cmake NAMESPACE Cytnx::)

export(PACKAGE Cytnx)

# build doc:
# #####################################################################
# ## Build & install Documents
# #####################################################################
IF(BUILD_DOC)
  FIND_PACKAGE(Doxygen REQUIRED)

  if(DOXYGEN_FOUND)
    configure_file(cytnx_Doxyfile.in cytnxDoxyfile)
    add_custom_target(doc ALL
      ${DOXYGEN_EXECUTABLE} ${CMAKE_CURRENT_BINARY_DIR}/cytnxDoxyfile
      WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
      COMMENT "Generating API documentation with Doxygen" VERBATIM
    )
  endif(DOXYGEN_FOUND)

  message(STATUS " Build Documentation: YES")
  message(STATUS "  - Doxygen: ${DOXYGEN_EXECUTABLE}")
else()
  message(STATUS " Build Documentation: NO")
endif()

if(DOXYGEN_FOUND)
  install(DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/docs/
    DESTINATION docs
    COMPONENT documentation
  )
endif()

# ====================================================================
set(libname "${CMAKE_SHARED_LIBRARY_PREFIX}cytnx.${CYTNX_VERSION}${CMAKE_SHARED_LIBRARY_SUFFIX}")

# #####################################################################
# Final Information Messages
# #####################################################################
message(STATUS "|= Final FLAGS information for install >>>>> ")
message(STATUS "    CXX Compiler: ${CMAKE_CXX_COMPILER}")
message(STATUS "    CXX Flags: ${CMAKE_CXX_FLAGS}")
message(STATUS "    BLAS and LAPACK Libraries: ${LAPACK_LIBRARIES}")
message(STATUS "    Link libraries: ${CYTNX_LINK_Libs}")

get_target_property(LINK_LIBS_PROP cytnx LINK_LIBRARIES)
message(STATUS "LINK_LIBRARIES for cytnx: ${LINK_LIBS_PROP}")

get_target_property(LINK_INTERFACE_LIBS_PROP cytnx INTERFACE_LINK_LIBRARIES)
message(STATUS "INTERFACE_LINK_LIBRARIES for cytnx: ${LINK_INTERFACE_LIBS_PROP}")

get_target_property(LINK_OPTIONS_PROP cytnx LINK_OPTIONS)
message(STATUS "LINK_OPTIONS for cytnx: ${LINK_OPTIONS_PROP}")

get_target_property(LINK_FLAGS_PROP cytnx LINK_FLAGS)
message(STATUS "LINK_FLAGS for cytnx: ${LINK_FLAGS_PROP}")

FILE(APPEND "${CMAKE_BINARY_DIR}/linkflags.tmp" "${LAPACK_LIBRARIES}\n" "")
FILE(APPEND "${CMAKE_BINARY_DIR}/cxxflags.tmp" "${CMAKE_CXX_FLAGS}\n" "")

message(STATUS "")
message(STATUS "")
message(STATUS "")

install(FILES ${CMAKE_BINARY_DIR}/linkflags.tmp DESTINATION ${CMAKE_INSTALL_PREFIX}/cytnx COMPONENT libraries)
install(FILES ${CMAKE_BINARY_DIR}/cxxflags.tmp DESTINATION ${CMAKE_INSTALL_PREFIX}/cytnx COMPONENT libraries)
install(FILES ${CMAKE_BINARY_DIR}/vinfo.tmp DESTINATION ${CMAKE_INSTALL_PREFIX}/cytnx COMPONENT libraries)

if(BUILD_PACKAGES)
  include("Package.cmake")
  include(CPack)
endif()
