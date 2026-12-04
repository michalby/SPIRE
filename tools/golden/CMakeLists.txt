# Golden-data harness for the Python port (test-only).
# Builds the ORIGINAL, unmodified C++ sources from ../../src without Qt and links them into
# `spire_golden`, which dumps internal arrays for parity tests. See README.md in this directory.
cmake_minimum_required(VERSION 3.16)
project(spire_golden CXX C)
set(CMAKE_CXX_STANDARD 11)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
# Bit-exactness: no FMA contraction, no -march=native (PORTING_PLAN.md §3.1.6).
set(CMAKE_C_FLAGS_RELEASE "-O3 -DNDEBUG -ffp-contract=off")
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG -ffp-contract=off")

option(GOLDEN_USE_CGAL "Build with CGAL surface areas (USE_CGAL)" OFF)

set(SPIRE_SRC ${CMAKE_CURRENT_SOURCE_DIR}/../../src)
set(IML_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../ext_libs/iml-1.0.5/src)
set(SRC_BASE ${SPIRE_SRC}/img_out.cpp ${SPIRE_SRC}/surface_projection.cpp ${SPIRE_SRC}/distance_transform.cpp
  ${SPIRE_SRC}/homotopic_thinning.cpp ${SPIRE_SRC}/iterable_voxel.cpp ${SPIRE_SRC}/percolation_analysis.cpp
  ${SPIRE_SRC}/batch_lib.cpp ${SPIRE_SRC}/level_sets.cpp ${SPIRE_SRC}/img_manip.cpp)
set(SRC_IML ${IML_DIR}/nullspace.c ${IML_DIR}/basisop.c ${IML_DIR}/certsolve.c ${IML_DIR}/error.c
  ${IML_DIR}/latreduce.c ${IML_DIR}/memalloc.c ${IML_DIR}/mtrans.c ${IML_DIR}/nonsysolve.c
  ${IML_DIR}/padiclift.c ${IML_DIR}/reconsolu.c ${IML_DIR}/RNSop.c)

add_executable(spire_golden dump.cpp ${SRC_BASE} ${SRC_IML})
target_include_directories(spire_golden PRIVATE ${SPIRE_SRC} ${IML_DIR})

find_library(GMP_LIB gmp REQUIRED)
set(BLA_VENDOR OpenBLAS)
find_package(BLAS REQUIRED)
find_package(PNG REQUIRED)
target_compile_definitions(spire_golden PRIVATE HAVE_PNG)
target_link_libraries(spire_golden PRIVATE BLAS::BLAS ${GMP_LIB} PNG::PNG)

if(GOLDEN_USE_CGAL)
  find_package(CGAL REQUIRED)
  target_compile_definitions(spire_golden PRIVATE USE_CGAL)
  target_link_libraries(spire_golden PRIVATE CGAL::CGAL)
endif()
