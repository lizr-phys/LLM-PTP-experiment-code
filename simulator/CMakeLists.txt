cmake_minimum_required(VERSION 3.16)
project(llm_ptp_native_bridge LANGUAGES CXX)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "Build the native PIM bridge on Linux.")
endif()

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(PIM_ROOT "" CACHE PATH "Path to the existing PIMSimulator source for this study")
set(LLMPTP_RUNTIME "factorial-hbm2-runtime" CACHE STRING "Runtime source directory")
set_property(CACHE LLMPTP_RUNTIME PROPERTY STRINGS factorial-hbm2-runtime pinned-hbm2 scheduling-runtime)

set(SUPPORTED_RUNTIMES factorial-hbm2-runtime pinned-hbm2 scheduling-runtime)
if(NOT LLMPTP_RUNTIME IN_LIST SUPPORTED_RUNTIMES)
    message(FATAL_ERROR "Select one of the archived runtime source directories.")
endif()

if(NOT EXISTS "${PIM_ROOT}/src/tests/PIMKernel.cpp")
    message(FATAL_ERROR "Set -DPIM_ROOT to the existing PIMSimulator source tree. See README.md.")
endif()

set(RUNTIME_SRC "${CMAKE_CURRENT_SOURCE_DIR}/${LLMPTP_RUNTIME}/src/pim")
file(GLOB PIM_CORE CONFIGURE_DEPENDS "${PIM_ROOT}/src/*.cpp")

add_library(pimsim STATIC
    ${PIM_CORE}
    "${PIM_ROOT}/src/tests/PIMKernel.cpp"
    "${PIM_ROOT}/src/tests/PIMCmdGen.cpp"
    "${PIM_ROOT}/src/tests/KernelAddrGen.cpp"
    "${RUNTIME_SRC}/tensor_backend.cpp"
)
target_include_directories(pimsim PUBLIC "${PIM_ROOT}/src" "${PIM_ROOT}/lib" "${RUNTIME_SRC}")
target_compile_options(pimsim PRIVATE -Wall -Wno-reorder -Wno-sign-compare)
target_link_libraries(pimsim PUBLIC pthread)

add_library(paise_study SHARED "${RUNTIME_SRC}/attention_session.cpp")
target_link_libraries(paise_study PRIVATE pimsim)
target_link_options(paise_study PRIVATE
    "-Wl,--wrap=_ZN7DRAMSim24MultiChannelMemorySystem10addBarrierEi"
)
