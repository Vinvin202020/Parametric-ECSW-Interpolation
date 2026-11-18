#pragma once

#include <utility>
#include <vector>

#include <FiniteElementSpace/FiniteElement.hpp>
#include <mesh/cells.hpp>
#include <mesh/mesh.hpp>

#include <Common/Types.hpp>

template <CellType cellType>
class ElementGeometry
{
    private:
        ReferenceCell<cellType> refCell;
        const Mesh<ReferenceCell<cellType>::spatialDim>& mesh;

        using Matrix = DenseMatrix<
            ReferenceCell<cellType>::spatialDim,
            ReferenceCell<cellType>::spatialDim>;

        using Point = Vector<ReferenceCell<cellType>::spatialDim>;

    public:
        ElementGeometry(const Mesh<ReferenceCell<cellType>::spatialDim>& mesh)
        :
        mesh(mesh)
        {}

        Point map(const Point& refPos, std::size_t elem) const;

        Matrix jacobian(const Point& refPos, std::size_t elem) const;
        
        double jacobianDeterminant(const Point& refPos, std::size_t elem) const;

        Point barycenter(std::size_t elem) const;

        double squaredBarycentricDistance(std::size_t elem1, std::size_t elem2) const;

        std::vector<std::pair<double, std::size_t>> computeCutoffs(std::size_t refElem, std::size_t targetElem) const;
};