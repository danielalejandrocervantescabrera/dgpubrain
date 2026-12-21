cmake_minimum_required(VERSION 3.22)

project(
    DGPUBrainXYFixed
    VERSION 1.0
    LANGUAGES CXX CUDA
)

# Root of the existing DGPUBrain repository.  When this directory is copied
# directly under the repository root, the default value is already correct.
get_filename_component(
    _DEFAULT_DGPU_ROOT
    "${CMAKE_CURRENT_LIST_DIR}/.."
    ABSOLUTE
)
set(
    DGPU_ROOT
    "${_DEFAULT_DGPU_ROOT}"
    CACHE PATH
    "Root directory of the existing DGPUBrain repository"
)

set(
    DGPU_CUDA_ARCHITECTURES
    "native"
    CACHE STRING
    "CUDA architectures passed to CMake, for example native, 86, or 61;86"
)

set(
    DGPU_OUTPUT_DIR
    "${DGPU_ROOT}/bin"
    CACHE PATH
    "Directory in which the corrected executable will be written"
)

set(
    XYFIX_SOURCE
    "${CMAKE_CURRENT_LIST_DIR}/q_kernels_pl_explicit8_unit_mass_xyfixed.cu"
)

foreach(_required_file
        "${XYFIX_SOURCE}"
        "${DGPU_ROOT}/include/num/Tensor.hpp"
        "${DGPU_ROOT}/include/num/Matrices2.hpp"
        "${DGPU_ROOT}/include/utils/GNUplot.hpp")
    if(NOT EXISTS "${_required_file}")
        message(FATAL_ERROR "Required file not found: ${_required_file}")
    endif()
endforeach()

find_package(CUDAToolkit REQUIRED)

add_executable(
    dgpubrain_anomdiff8_unit_mass_xyfixed
    "${XYFIX_SOURCE}"
)

target_include_directories(
    dgpubrain_anomdiff8_unit_mass_xyfixed
    PRIVATE
        "${DGPU_ROOT}/include"
)

target_link_libraries(
    dgpubrain_anomdiff8_unit_mass_xyfixed
    PRIVATE
        CUDA::cudart
)

target_compile_features(
    dgpubrain_anomdiff8_unit_mass_xyfixed
    PRIVATE
        cxx_std_14
        cuda_std_14
)

set_target_properties(
    dgpubrain_anomdiff8_unit_mass_xyfixed
    PROPERTIES
        CUDA_ARCHITECTURES "${DGPU_CUDA_ARCHITECTURES}"
        CUDA_SEPARABLE_COMPILATION OFF
        RUNTIME_OUTPUT_DIRECTORY "${DGPU_OUTPUT_DIR}"
        RUNTIME_OUTPUT_DIRECTORY_DEBUG "${DGPU_OUTPUT_DIR}"
        RUNTIME_OUTPUT_DIRECTORY_RELEASE "${DGPU_OUTPUT_DIR}"
        RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${DGPU_OUTPUT_DIR}"
        RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL "${DGPU_OUTPUT_DIR}"
        OUTPUT_NAME "dgpubrain_anomdiff8_unit_mass_xyfixed"
)

# Keep floating-point behavior conservative.  In particular, do not enable
# --use_fast_math, because the campaign compares moments and tensor entries.
target_compile_options(
    dgpubrain_anomdiff8_unit_mass_xyfixed
    PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra>
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)

message(STATUS "DGPU_ROOT                 = ${DGPU_ROOT}")
message(STATUS "DGPU_OUTPUT_DIR           = ${DGPU_OUTPUT_DIR}")
message(STATUS "DGPU_CUDA_ARCHITECTURES   = ${DGPU_CUDA_ARCHITECTURES}")
message(STATUS "XYFIX_SOURCE              = ${XYFIX_SOURCE}")
