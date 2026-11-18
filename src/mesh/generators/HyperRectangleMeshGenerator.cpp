#include <vector>
#include <array>
#include <utility>

#include <mesh/generators/HyperRectangleMeshGenerator.hpp>
#include <Common/CustomErrors.hpp>

template <unsigned int numDim, CellType cellType>
StructuredMeshGenerator<numDim, cellType>::StructuredMeshGenerator(
    std::array<unsigned int, numDim> nodesPerDim,
    std::array<double, numDim> lengths,
    std::array<double, numDim> bottomLeftCorner
):
nodesPerDim(std::move(nodesPerDim)),
lengths(std::move(lengths)),
bottomLeftCorner(std::move(bottomLeftCorner))
{
    static_assert(
        numDim <= 2,
        "Meshes of dimensionality higher than 2 not implemented yet."
    );

    if constexpr (numDim == 1)
    {
        static_assert(
            cellType == CellType::LINE,
            "1D structured meshes currently support only LINE cells."
        );
    }else if constexpr (numDim == 2)
    {
        static_assert(
            (cellType == CellType::TRIANGLE) || (cellType == CellType::QUADRILATERAL),
            "2D structured meshes currently support only TRIANGLE or QUADRILATERAL cells."
        );
    }

    for(unsigned int i(0); i < numDim; ++i)
    {
        if (this->nodesPerDim[i] < 2)
            throw VerboseError(
                "Each dimension must contain at least two nodes."
            , __FILE__, __LINE__);
    }
}

template <unsigned int numDim, CellType cellType>
Mesh<numDim> StructuredMeshGenerator<numDim, cellType>::generate()
{
    size_t numNodes = 1;
    for(unsigned int i(0); i < numDim; ++i)
    {
        numNodes*= nodesPerDim[i];
    }

    std::vector<Vector<numDim>> nodes(numNodes);
    std::vector<std::vector<size_t>> elems;

    if constexpr (numDim == 1)
    {
        elems.resize(numNodes - 1);
        for(size_t i(0); i < numNodes; ++i)
        {
            nodes[i][0]= bottomLeftCorner[0] + i * (lengths[0] / (numNodes-1));
            if (i < numNodes - 1)
            {
                elems[i]= std::vector<size_t>{i, i+1};
            }
        }
    }else if constexpr (numDim == 2)
    {
        if constexpr (cellType == CellType::TRIANGLE)
        {
            elems.resize((nodesPerDim[0] - 1) * (nodesPerDim[1] - 1) * 2);
        }
        else if constexpr (cellType == CellType::QUADRILATERAL)
        {
            elems.resize((nodesPerDim[0] - 1) * (nodesPerDim[1] - 1));
        }
        
        size_t k(0);

        for(size_t j(0); j < nodesPerDim[1]; ++j){

            double yPos(bottomLeftCorner[1] + j * (lengths[1] / (nodesPerDim[1] - 1)));

            for(size_t i(0); i < nodesPerDim[0]; ++i){
                size_t nodeID = (j * nodesPerDim[0] + i);

                nodes[nodeID][0]= bottomLeftCorner[0] + i * (lengths[0] / (nodesPerDim[0] - 1));
                nodes[nodeID][1]= yPos;

                if ((i < nodesPerDim[0] - 1) && (j < nodesPerDim[1] - 1))
                {
                    if constexpr (cellType == CellType::TRIANGLE)
                    {
                        elems[k] = std::vector<size_t>{nodeID, nodeID + 1, nodeID + 1 + nodesPerDim[0]};
                        ++k;
                        elems[k] = std::vector<size_t>{nodeID, nodeID + nodesPerDim[0], nodeID + 1 + nodesPerDim[0]};
                        ++k;
                    }
                    else if constexpr (cellType == CellType::QUADRILATERAL)
                    {
                        elems[k] = std::vector<size_t>{nodeID, nodeID + 1, nodeID + 1 + nodesPerDim[0], nodeID + nodesPerDim[0]};
                        ++k;
                    }
                }
            }
        }
    }

    return Mesh<numDim>(std::move(nodes), std::move(elems));
}

//Template instanciation
template class StructuredMeshGenerator<1, CellType::LINE>;
template class StructuredMeshGenerator<2, CellType::TRIANGLE>;
template class StructuredMeshGenerator<2, CellType::QUADRILATERAL>;