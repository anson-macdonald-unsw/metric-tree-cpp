cmake_minimum_required(VERSION 3.24)
project(metric_tree_cpp VERSION 0.1.0 LANGUAGES CXX)

if(POLICY CMP0148)
  cmake_policy(SET CMP0148 NEW)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(BUILD_TESTS "Build test targets" ON)
option(BUILD_BENCHMARKS "Build benchmark targets" ON)
option(BUILD_PYTHON_BINDINGS "Build pybind11 module" ON)

if(MSVC)
  add_compile_options(/W4 /permissive-)
else()
  add_compile_options(-Wall -Wextra -Wpedantic -Wconversion -Wshadow)
endif()

find_package(OpenMP)

add_library(mtree_core
  src/point_set.cpp
  src/tree.cpp
  src/interactions.cpp
  src/export.cpp
  src/targets.cpp
  src/metrics.cpp
  src/particle_system.cpp
  src/svgd.cpp
  src/kfr.cpp
  src/io_particle.cpp
)

target_include_directories(mtree_core PUBLIC include)

if(OpenMP_CXX_FOUND)
  target_link_libraries(mtree_core PUBLIC OpenMP::OpenMP_CXX)
  target_compile_definitions(mtree_core PUBLIC MTREE_HAS_OPENMP=1)
endif()

add_executable(mtree_cli apps/mtree_cli.cpp)
target_link_libraries(mtree_cli PRIVATE mtree_core)

add_executable(svgd_cli apps/svgd_cli.cpp)
target_link_libraries(svgd_cli PRIVATE mtree_core)

add_executable(kfr_cli apps/kfr_cli.cpp)
target_link_libraries(kfr_cli PRIVATE mtree_core)

if(BUILD_BENCHMARKS)
  add_executable(tree_bench benchmarks/tree_bench.cpp)
  target_link_libraries(tree_bench PRIVATE mtree_core)
endif()

if(BUILD_TESTS)
  enable_testing()

  add_executable(test_tree tests/test_tree.cpp)
  target_link_libraries(test_tree PRIVATE mtree_core)
  add_test(NAME test_tree COMMAND test_tree)

  add_executable(test_interactions tests/test_interactions.cpp)
  target_link_libraries(test_interactions PRIVATE mtree_core)
  add_test(NAME test_interactions COMMAND test_interactions)
endif()

if(BUILD_PYTHON_BINDINGS)
  add_subdirectory(bindings)
endif()
