#pragma once

#include <cstddef>
#include <vector>

#include <mesh/mesh.hpp>
#include <FiniteElementSpace/FiniteElement.hpp>
#include <mesh/cells.hpp>

#include <Eigen/Dense>

template <CellType cellType>
class FiniteElementSpace
{
    private:
        const std::size_t nFields;
        const std::size_t nScalarDOFs;
        const std::size_t nGlobalDOFs;
        const std::size_t nScalarLocalDOFs;
        const std::size_t nLocalDOFs;
        
        const Mesh<ReferenceCell<cellType>::spatialDim>& mesh;
        const FiniteElement<cellType>& finiteElement;

        std::vector<std::vector<std::size_t>> elementDOFs;

    public:
        FiniteElementSpace(const Mesh<ReferenceCell<cellType>::spatialDim>& mesh, const FiniteElement<cellType>& finiteElement, unsigned int numFields);

        const Mesh<ReferenceCell<cellType>::spatialDim>& getMesh() const
        {
            return mesh;
        }

        const FiniteElement<cellType>& getFE() const
        {
            return finiteElement;
        }

        std::size_t numGlobalDOFs() const
        {
            return nGlobalDOFs;
        }

        std::size_t numLocalDOFs() const
        {
            return nLocalDOFs;
        }

        std::size_t numScalarLocalDOFs() const
        {
            return nScalarLocalDOFs;
        }

        std::size_t numFields() const
        {
            return nFields;
        }

        std::size_t numElems() const
        {
            return elementDOFs.size();
        }

        const std::vector<std::size_t>&
        getElementDOFs(std::size_t element) const;

        Eigen::VectorXd getElementCoefficients(std::size_t element, const Eigen::VectorXd& globalCoefs) const;
};