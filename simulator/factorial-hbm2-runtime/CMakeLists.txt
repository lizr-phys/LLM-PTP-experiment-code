cmake_minimum_required(VERSION 3.16)
project(paise_stage1_validation LANGUAGES C CXX)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "PAISE builds and tests must run on Ubuntu")
endif()
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(PIM_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/vendor/gem5-pim/ext/pimsim/PIMSimulator")
if(NOT EXISTS "${PIM_ROOT}/src/tests/PIMKernel.cpp")
    message(FATAL_ERROR "Missing pinned PIMSimulator checkout; see docs/03-build-and-run.md")
endif()
file(GLOB PIM_CORE CONFIGURE_DEPENDS "${PIM_ROOT}/src/*.cpp")
add_library(pimsim STATIC ${PIM_CORE}
    "${PIM_ROOT}/src/tests/PIMKernel.cpp"
    "${PIM_ROOT}/src/tests/PIMCmdGen.cpp"
    "${PIM_ROOT}/src/tests/KernelAddrGen.cpp"
    src/pim/tensor_backend.cpp)
target_include_directories(pimsim PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src/pim" "${PIM_ROOT}/src" "${PIM_ROOT}/lib")
target_compile_options(pimsim PRIVATE -Wall -Wno-reorder -Wno-sign-compare)
target_link_libraries(pimsim PUBLIC pthread)
set_target_properties(pimsim PROPERTIES ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")

option(BUILD_PAISE_STUDY_BACKEND "Build the standalone PIM attention study bridge" OFF)
if(BUILD_PAISE_STUDY_BACKEND)
    set_target_properties(pimsim PROPERTIES POSITION_INDEPENDENT_CODE ON)
    add_library(paise_study SHARED src/pim/attention_session.cpp)
    target_link_libraries(paise_study PRIVATE pimsim)
    target_link_options(paise_study PRIVATE
        "-Wl,--wrap=_ZN7DRAMSim24MultiChannelMemorySystem10addBarrierEi")
endif()

add_executable(backend_probe tests/backend_probe.cpp)
target_link_libraries(backend_probe PRIVATE pimsim)
enable_testing()
foreach(mode IN ITEMS mapping memory lifetime add mul relu gemv)
    add_test(NAME backend_${mode} COMMAND backend_probe "${PIM_ROOT}" ${mode} 64 256)
    set_tests_properties(backend_${mode} PROPERTIES WORKING_DIRECTORY "${CMAKE_BINARY_DIR}" TIMEOUT 60)
endforeach()
add_test(NAME backend_gemv_larger COMMAND backend_probe "${PIM_ROOT}" gemv 128 512)
set_tests_properties(backend_gemv_larger PROPERTIES WORKING_DIRECTORY "${CMAKE_BINARY_DIR}" TIMEOUT 60)

option(BUILD_UPSTREAM_KERNEL_TESTS "Build the five existing upstream kernel correctness tests" ON)
if(BUILD_UPSTREAM_KERNEL_TESTS)
    find_package(GTest REQUIRED)
    add_executable(upstream_kernel_tests
        "${PIM_ROOT}/src/tests/MainTest.cpp"
        "${PIM_ROOT}/src/tests/KernelTestCases.cpp")
    target_link_libraries(upstream_kernel_tests PRIVATE pimsim GTest::gtest)
endif()

# These binaries belong to the simulated guest. They are NEVER native CTest tests.
set(GUEST_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/vendor/gem5-pim/tests/test-progs/pim_runtime")
add_executable(mmio_negative_test tests/mmio_negative_test.c)
target_include_directories(mmio_negative_test PRIVATE "${GUEST_SOURCES}")
target_link_options(mmio_negative_test PRIVATE -static)
foreach(name IN ITEMS pim_eltwise_test pim_gemv_test pim_llm_decode_bench)
    add_executable(guest_${name} "${GUEST_SOURCES}/${name}.c")
    target_link_options(guest_${name} PRIVATE -static)
endforeach()

add_executable(guest_gemv tests/guest_gemv.c)
target_link_options(guest_gemv PRIVATE -static)

add_executable(ib_gemv_probe tests/ib_gemv_probe.cpp)
target_link_libraries(ib_gemv_probe PRIVATE pimsim)
foreach(layout IN ITEMS sequential interleaving)
    add_test(NAME ib_${layout} COMMAND ib_gemv_probe "${PIM_ROOT}" ${layout} 1024)
    set_tests_properties(ib_${layout} PROPERTIES WORKING_DIRECTORY "${CMAKE_BINARY_DIR}" TIMEOUT 120)
endforeach()

add_executable(tensor_backend_probe tests/tensor_backend_probe.cpp)
target_link_libraries(tensor_backend_probe PRIVATE pimsim)
add_test(NAME tensor_resident_rmw COMMAND tensor_backend_probe "${CMAKE_CURRENT_SOURCE_DIR}")
set_tests_properties(tensor_resident_rmw PROPERTIES WORKING_DIRECTORY "${CMAKE_BINARY_DIR}" TIMEOUT 60)

add_test(NAME tensor_resident_alignment COMMAND tensor_backend_probe "${CMAKE_CURRENT_SOURCE_DIR}" alignment)
set_tests_properties(tensor_resident_alignment PROPERTIES WORKING_DIRECTORY "${CMAKE_BINARY_DIR}" TIMEOUT 60)

add_executable(aquabolt_mapping_probe tests/aquabolt_mapping_probe.cpp)
target_link_libraries(aquabolt_mapping_probe PRIVATE pimsim)
add_test(NAME aquabolt_mapping_clock COMMAND aquabolt_mapping_probe "${CMAKE_CURRENT_SOURCE_DIR}")
set_tests_properties(aquabolt_mapping_clock PROPERTIES WORKING_DIRECTORY "${CMAKE_BINARY_DIR}" TIMEOUT 60)
