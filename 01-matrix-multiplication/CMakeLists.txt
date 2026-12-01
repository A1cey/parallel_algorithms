cmake_minimum_required(VERSION 3.25)

project(ParAlg-Exercise)

find_package(MPI REQUIRED)

include(FetchContent)

FetchContent_Declare(
  cli11
  GIT_REPOSITORY https://github.com/CLIUtils/CLI11.git
  GIT_TAG v2.6.1
  SYSTEM)

set(KAMPING_V2_ENABLE_REFLECTION OFF)
# dstl (not used here) would otherwise require OpenMP, which is missing e.g. with
# Apple clang.
set(KAMPING_V2_ENABLE_OPENMP OFF)
FetchContent_Declare(
  kamping-v2
  GIT_REPOSITORY https://github.com/kamping-site/kamping-v2
  GIT_TAG 0f906667db6d87bffd81f9e4d043c32ad05c395c # main, 2026-11-17
  SYSTEM)

FetchContent_Declare(
  kassert
  GIT_REPOSITORY https://github.com/kamping-site/kassert
  GIT_TAG v1.0.0)

FetchContent_Declare(
  fmt
  GIT_REPOSITORY https://github.com/fmtlib/fmt
  GIT_TAG 11.0.2
  SYSTEM)

FetchContent_Declare(
  range-v3
  GIT_REPOSITORY https://github.com/ericniebler/range-v3
  GIT_TAG 0.12.0
  SYSTEM)

FetchContent_Declare(
  KaTestrophe
  GIT_REPOSITORY https://github.com/kamping-site/KaTestrophe.cmake
  GIT_TAG v1.2.0)

FetchContent_MakeAvailable(cli11 kamping-v2 kassert fmt range-v3 KaTestrophe)

add_executable(MatMult runner.cpp)
target_include_directories(MatMult
                           PRIVATE $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}>)
target_link_libraries(
  MatMult PUBLIC MPI::MPI_CXX CLI11::CLI11 kassert::kassert kamping::v2
                 fmt::fmt range-v3::range-v3)
target_compile_features(MatMult PRIVATE cxx_std_20)
set_target_properties(MatMult PROPERTIES KASSERT_ASSERTION_LEVEL 30)

# Tests, run with `ctest --preset release`
enable_testing()
function(add_matmult_tests target source)
  add_executable(${target} ${source})
  target_include_directories(
    ${target} PRIVATE $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}>)
  target_link_libraries(
    ${target} PRIVATE KaTestrophe::main kassert::kassert kamping::v2
                      range-v3::range-v3 fmt::fmt)
  target_compile_features(${target} PRIVATE cxx_std_20)
  set_target_properties(${target} PROPERTIES KASSERT_ASSERTION_LEVEL 30)
  katestrophe_add_mpi_test(${target} CORES ${ARGN})
endfunction()

add_matmult_tests(MatMultTests tests.cpp 1 4 9)

# Additional tests for grading (only available to tutors, see grade.py).
if(EXISTS ${CMAKE_CURRENT_LIST_DIR}/grading_tests.cpp)
  add_matmult_tests(MatMultGradingTests grading_tests.cpp 1 4 9 16 25)
endif()

# Experiments and plots: use uv (recommended, installs the Python packages
# from pyproject.toml) if available, otherwise the system Python.
find_program(UV_EXECUTABLE uv)
if(UV_EXECUTABLE)
  set(eval_command ${UV_EXECUTABLE} run --project ${CMAKE_CURRENT_LIST_DIR}
                   ${CMAKE_CURRENT_LIST_DIR}/eval.py)
else()
  find_package(Python COMPONENTS Interpreter)
  if(Python_FOUND)
    set(eval_command ${Python_EXECUTABLE} ${CMAKE_CURRENT_LIST_DIR}/eval.py)
  else()
    message(WARNING "Neither uv nor Python found, the targets run and plot "
                    "will fail. Install uv (recommended) or Python.")
    set(eval_command ${CMAKE_COMMAND} -E false)
  endif()
endif()

set(result_file ${CMAKE_CURRENT_LIST_DIR}/result.txt)

add_custom_command(
  OUTPUT ${result_file}
  COMMAND ${eval_command} run
          --build-dir ${CMAKE_CURRENT_BINARY_DIR} ${result_file}
  COMMENT "Running experiment"
  WORKING_DIRECTORY ${CMAKE_CURRENT_LIST_DIR}
  DEPENDS MatMult ${CMAKE_CURRENT_SOURCE_DIR}/eval.py)

add_custom_target(run DEPENDS ${result_file})

set(plot_file ${CMAKE_CURRENT_LIST_DIR}/plot.pdf)

add_custom_command(
  OUTPUT ${plot_file}
  COMMAND ${eval_command} plot
          ${result_file}
  WORKING_DIRECTORY ${CMAKE_CURRENT_LIST_DIR}
  COMMENT "Plotting results"
  DEPENDS ${result_file} ${CMAKE_CURRENT_SOURCE_DIR}/eval.py)

add_custom_target(plot DEPENDS ${plot_file})

# The submission contains matmult.hpp and plot.pdf. It deliberately does not
# depend on building the code or running the experiments, so that a submission
# can be created even if the code does not compile.
set(submission_script ${CMAKE_CURRENT_BINARY_DIR}/make_submission.cmake)
file(
  WRITE ${submission_script}
  [=[
set(files matmult.hpp)
if(EXISTS "${SOURCE_DIR}/plot.pdf")
  list(APPEND files plot.pdf)
  if("${SOURCE_DIR}/matmult.hpp" IS_NEWER_THAN "${SOURCE_DIR}/plot.pdf")
    message(WARNING "plot.pdf is older than matmult.hpp. Consider recreating "
                    "it with `cmake --build --preset release --target plot`.")
  endif()
else()
  message(WARNING "plot.pdf not found, the submission only contains "
                  "matmult.hpp. Create the plot with "
                  "`cmake --build --preset release --target plot`.")
endif()
file(REMOVE "${SOURCE_DIR}/submission.zip")
execute_process(
  COMMAND ${CMAKE_COMMAND} -E tar cf submission.zip --format=zip ${files}
  WORKING_DIRECTORY "${SOURCE_DIR}"
  RESULT_VARIABLE result)
if(NOT result EQUAL 0)
  message(FATAL_ERROR "Creating submission.zip failed")
endif()
list(JOIN files ", " file_list)
message(STATUS "Created ${SOURCE_DIR}/submission.zip with: ${file_list}")
]=])

add_custom_target(
  submission
  COMMAND ${CMAKE_COMMAND} -DSOURCE_DIR=${CMAKE_CURRENT_LIST_DIR} -P
          ${submission_script}
  COMMENT "Creating submission"
  VERBATIM)

set(dist_file_list
    CMakeLists.txt
    CMakePresets.json
    eval.py
    runner.cpp
    tests.cpp
    matrix_utils.hpp
    Dockerfile
    pyproject.toml
    uv.lock
    README.md
    matmult.hpp
    matrix_concepts.hpp
    matrix_scatter_gather.hpp)

set(framework_dist_file ${CMAKE_CURRENT_LIST_DIR}/01-matrix-multiplication.zip)

add_custom_command(
  OUTPUT ${framework_dist_file}
  COMMAND ${CMAKE_COMMAND} -E tar cv ${framework_dist_file} --format=zip
          ${dist_file_list}
  DEPENDS ${dist_file_list}
  COMMENT "Creating framework dist archive"
  WORKING_DIRECTORY ${CMAKE_CURRENT_LIST_DIR})

add_custom_target(framework DEPENDS ${framework_dist_file})
