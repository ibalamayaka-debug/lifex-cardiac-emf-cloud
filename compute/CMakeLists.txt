cmake_minimum_required(VERSION 3.16)
project(lifex_cardiac_emf_3d LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(MPI REQUIRED)
set(CMAKE_CXX_COMPILER "${MPI_CXX_COMPILER}")

find_package(Boost 1.72.0 REQUIRED COMPONENTS filesystem iostreams serialization)
find_package(deal.II 9.5.1 REQUIRED HINTS ${DEAL_II_DIR} $ENV{DEAL_II_DIR} /usr/local /usr)
deal_ii_initialize_cached_variables()

set(HDF5_PREFER_PARALLEL ON)
set(HDF5_C_COMPILER_EXECUTABLE /usr/bin/h5pcc)
find_package(HDF5 REQUIRED)

add_compile_definitions(LIFEX_DIM=3 LIN_ALG_TRILINOS)

add_executable(cardiac_emf_3d cardiac_emf_3d.cpp)
deal_ii_setup_target(cardiac_emf_3d)

target_include_directories(cardiac_emf_3d PRIVATE
  /opt/lifex/include
  /opt/lifex/include/source/core
  ${Boost_INCLUDE_DIRS}
  ${HDF5_INCLUDE_DIRS}
)

find_library(LIFEX_CORE_LIB NAMES lifex_core HINTS /opt/lifex/lib REQUIRED)
target_link_libraries(cardiac_emf_3d
  ${LIFEX_CORE_LIB}
  ${Boost_LIBRARIES}
  ${HDF5_LIBRARIES}
)

set_target_properties(cardiac_emf_3d PROPERTIES
  INSTALL_RPATH "/opt/lifex/lib"
  BUILD_RPATH "/opt/lifex/lib"
)

install(TARGETS cardiac_emf_3d RUNTIME DESTINATION bin)
