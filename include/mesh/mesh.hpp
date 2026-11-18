#pragma once

#include <vector>
#include <span>
#include <stdexcept>
#include <utility>

#include <Common/Types.hpp>
#include <Common/CustomErrors.hpp>

#include <Eigen/Dense>

template <unsigned int spatialDim>
class Mesh
{
    private:
        size_t numNodes_;
        std::vector<Vector<spatialDim>> nodes;
        std::vector<std::vector<size_t>> elements;

    public:
        Mesh(std::vector<Vector<spatialDim>> nodes, std::vector<std::vector<size_t>> elements)
        :
        numNodes_(nodes.size()), 
        nodes(std::move(nodes)),
        elements(std::move(elements))
        {
            if constexpr (spatialDim == 0)
                throw VerboseError("Spatial dimension must be positive", __FILE__, __LINE__);
        }

        std::size_t numNodes() const
        {
            return numNodes_;
        }

        std::size_t numElements() const
        {
            return elements.size();
        }

        const Vector<spatialDim>& getNode(std::size_t index) const
        {
            if (index >= numNodes_)
                throw VerboseError("Invalid node index.", __FILE__, __LINE__);

            return nodes[index];
        }
        
        const std::vector<size_t>& getElement(size_t index) const
        {
            if (index >= numElements()){
                throw VerboseError("Invalid index in getElement.", __FILE__, __LINE__);
            }
            return elements[index];
        }

        Eigen::MatrixXd getNodesMatrixForHDF5() const
        {
            Eigen::MatrixXd nodeMatrix(numNodes_, spatialDim);

            for (std::size_t i = 0; i < numNodes_; ++i)
                nodeMatrix.row(i) = nodes[i].transpose();

            return nodeMatrix;
        }

        Eigen::MatrixXd getElementsMatrixForHDF5() const
        {
            std::size_t connectivity = elements[0].size();
            Eigen::MatrixXd output(numElements(), connectivity);

            for (std::size_t i = 0; i < numElements(); ++i)
            {
                for (std::size_t j = 0; j < connectivity; ++j)
                    output(i, j) = static_cast<double>(elements[i][j]);
            }

            return output;
        }
};