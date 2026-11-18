#pragma once

#include <vector>
#include <utility>
#include <cmath>

#include <mesh/cells.hpp>
#include <Common/Types.hpp>
#include <Common/CustomErrors.hpp>

template <CellType cellType>
class QuadratureRule
{
    private:
        std::vector<double> weights;
        std::vector<Vector<ReferenceCell<cellType>::spatialDim>> points;

        unsigned int polyExactness;

    public:
        QuadratureRule(std::vector<double> weights,
            std::vector<Vector<ReferenceCell<cellType>::spatialDim>> points,
            unsigned int polyExactness
        ):
        weights(std::move(weights)),
        points(std::move(points)),
        polyExactness(polyExactness)
        {
            if (weights.size() != points.size())
                throw VerboseError(
                    "Number of quadrature weights must match number of points", __FILE__, __LINE__
                );

            for (const auto& point : points)
            {
                if (point.size() != ReferenceCell<cellType>::spatialDim)
                    throw VerboseError(
                        "Quadrature point has incorrect spatial dimension.", __FILE__, __LINE__
                    );
            }
        }

        virtual ~QuadratureRule() = default;

        std::size_t numPoints() const
        {
            return weights.size();
        }

        std::size_t spatialDim() const
        {
            return ReferenceCell<cellType>::spatialDim;
        }

        const Vector<ReferenceCell<cellType>::spatialDim>& getPoint(std::size_t q) const
        {
            return points.at(q);
        }

        double getWeight(std::size_t q) const
        {
            return weights.at(q);
        }

        unsigned int exactnessDegree() const
        {
            return polyExactness;
        }

        std::size_t getPointIndex(const Vector<ReferenceCell<cellType>::spatialDim>& refPoint) const
        {
            for (std::size_t q = 0; q < this->numPoints(); ++q)
            {
                if ((points.at(q) - refPoint).squaredNorm() < 1e-14)
                    return q;
            }

            throw VerboseError(
                "Point is not part of the quadrature rule.", __FILE__, __LINE__);
        }
};

// Good quadrature for P1 LINE
class GaussLegendre2 : public QuadratureRule<CellType::LINE>
{
    public:
        GaussLegendre2()
        :QuadratureRule({0.5, 0.5}, {Vector<1>(0.5 - 0.5 / std::sqrt(3)), Vector<1>(0.5 + 0.5 / std::sqrt(3))}, 3)
        {}
};

// Good quadrature for P1 TRIANGLE (linear FEM)
class TriangleQuadrature1 : public QuadratureRule<CellType::TRIANGLE>
{
    public:
        TriangleQuadrature1()
        :QuadratureRule({0.5}, {Vector<2>(1.0/3.0, 1.0/3.0)}, 1)
        {}
};

// Good quadrature for P1 TRIANGLE (more precise)
class TriangleQuadrature3 : public QuadratureRule<CellType::TRIANGLE>
{
    public:
        TriangleQuadrature3()
        :QuadratureRule({1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0},
             {Vector<2>(1.0/6.0, 1.0/6.0), Vector<2>(2.0/3.0, 1.0/6.0), Vector<2>(1.0/6.0, 2.0/3.0)},
              2)
        {}
};

// Good quadrature for Q1 QUADRILATERAL
class GaussLegendre2x2 : public QuadratureRule<CellType::QUADRILATERAL>
{
    public:
        GaussLegendre2x2()
        :QuadratureRule({1.0, 1.0, 1.0, 1.0},
             {Vector<2>(- 1.0 / std::sqrt(3), - 1.0 / std::sqrt(3)),
              Vector<2>( 1.0 / std::sqrt(3), - 1.0 / std::sqrt(3)),
              Vector<2>( 1.0 / std::sqrt(3), 1.0 / std::sqrt(3)),
              Vector<2>(- 1.0 / std::sqrt(3), 1.0 / std::sqrt(3))},
              3)
        {}
};

template <CellType cellType>
const QuadratureRule<cellType>& getQuadrature()
{
    if constexpr (cellType == CellType::LINE)
    {
        static const GaussLegendre2 quadrature;
        return quadrature;
    }
    else if constexpr (cellType == CellType::TRIANGLE)
    {
        static const TriangleQuadrature3 quadrature;
        return quadrature;
    }
    else if constexpr (cellType == CellType::QUADRILATERAL)
    {
        static const GaussLegendre2x2 quadrature;
        return quadrature;
    }
}