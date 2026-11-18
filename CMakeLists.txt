cmake_minimum_required(VERSION 3.16)

project(ROM_library LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(HDF5_PREFER_PARALLEL TRUE)
set(HDF5_CXX_COMPILER_EXECUTABLE /usr/bin/h5c++.openmpi)

find_package(Eigen3 5.0 REQUIRED)
find_package(MPI REQUIRED)
find_package(HDF5 REQUIRED COMPONENTS CXX)
find_package(HIGHS REQUIRED)
find_package(Threads REQUIRED)
find_package(Boost 1.73 REQUIRED)

add_executable(main
    tests/main.cpp
    src/mesh/generators/HyperRectangleMeshGenerator.cpp
    src/FiniteElementSpace/FiniteElement.cpp
    src/FiniteElementSpace/FiniteElementSpace.cpp
    src/FiniteElementSpace/ElementGeometry.cpp
    src/FiniteElementSpace/ElementEvaluator.cpp
    src/BoundaryConditions/BoundaryConditions.cpp
    src/Problems/FOM.cpp
    src/Problems/ROM.cpp
    src/ROMutilities/ReducedBasis.cpp
    src/ROMutilities/Sinkhorn.cpp
    src/ROMutilities/ECSWInterpolator.cpp
    src/ROMutilities/ECSWWeightInterpolator.cpp
    src/ROMutilities/ECSWPruning.cpp
    src/IO/HDF5Writer.cpp
    src/IO/HDF5Reader.cpp
)

target_include_directories(main
    PRIVATE
        ${PROJECT_SOURCE_DIR}/include
        ${PROJECT_SOURCE_DIR}/tests/TestUtils
)

# Use mold as the linker
target_link_options(main PRIVATE -fuse-ld=mold)

target_link_libraries(main
    PRIVATE
        Eigen3::Eigen
        HDF5::HDF5
        MPI::MPI_CXX
        highs::highs
        Boost::boost
)

target_compile_definitions(main PRIVATE
    PROJECT_ROOT="${PROJECT_SOURCE_DIR}"
)

#target_compile_options(main PRIVATE
#    -Wall
#    -Wextra
#    -Wpedantic
#    -Wreorder
#)