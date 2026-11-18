#pragma once

#include <array>

#include <mesh/cells.hpp>
#include <mesh/mesh.hpp>

template <unsigned int numDim, CellType cellType>
class StructuredMeshGenerator
{
    private:
        std::array<unsigned int, numDim> nodesPerDim;
        std::array<double, numDim> lengths;
        std::array<double, numDim> bottomLeftCorner;

    public:
        StructuredMeshGenerator(
            std::array<unsigned int, numDim> nodesPerDim,
            std::array<double, numDim> lengths,
            std::array<double, numDim> bottomLeftCorner = std::array<double, numDim>{}
        );

        Mesh<numDim> generate();
};