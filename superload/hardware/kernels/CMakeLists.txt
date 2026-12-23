cmake_minimum_required(VERSION 3.18)
project(superload_scatter LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(RUN_MODE npu)
set(SOC_VERSION Ascend910B2 CACHE STRING "Ascend chip model")
set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}" CACHE PATH "CANN toolkit")
find_file(ASCENDC_CMAKE ascendc.cmake PATHS
    "${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/tikcpp/ascendc_kernel_cmake"
    "${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake"
    "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake"
    NO_DEFAULT_PATH REQUIRED)
include("${ASCENDC_CMAKE}")
ascendc_library(superload_scatter SHARED scatter.cpp scatter_pair.cpp)
