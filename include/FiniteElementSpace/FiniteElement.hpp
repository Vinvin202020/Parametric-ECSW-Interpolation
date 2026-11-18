#pragma once

#include <vector>
#include <array>
#include <utility>

#include <mesh/cells.hpp>
#include <Common/Types.hpp>
#include <Common/CustomErrors.hpp>

template <CellType cellType>
class FiniteElement
{
    private:
        const unsigned int nLocalDOFs;
        const unsigned int polyOrder;

    protected:
        static constexpr unsigned int spatialDim = ReferenceCell<cellType>::spatialDim;

        FiniteElement(
            unsigned int nLocalDOFs,
            unsigned int polyOrder)
            :
            nLocalDOFs(nLocalDOFs),
            polyOrder(polyOrder)
        {}

    public:
        virtual ~FiniteElement() = default;
        
        virtual double basisFunction(std::size_t i, const Vector<spatialDim>& position) const = 0;

        virtual Vector<spatialDim> basisGradient(std::size_t i, const Vector<spatialDim>& position) const = 0;

        unsigned int getNumLocalDofs() const
        {
            return nLocalDOFs;
        }

        unsigned int getPolyOrder() const
        {
            return polyOrder;
        }
};

class P1_Line : public FiniteElement<CellType::LINE>
{
    public:
        P1_Line()
        :
        FiniteElement(2, 1)
        {}

        double basisFunction(std::size_t i, const Vector<spatialDim>& position) const override;

        Vector<spatialDim> basisGradient(std::size_t i, const Vector<spatialDim>& position) const override;
};

class P1_Triangle : public FiniteElement<CellType::TRIANGLE>
{
    public:
        P1_Triangle()
        :
        FiniteElement(3, 1)
        {}

        double basisFunction(std::size_t i, const Vector<spatialDim>& position) const override;

        Vector<spatialDim> basisGradient(std::size_t i, const Vector<spatialDim>& position) const override;
};

class Q1_Quadrilateral : public FiniteElement<CellType::QUADRILATERAL>
{
    public:
        Q1_Quadrilateral()
        :
        FiniteElement(4, 1)
        {}

        double basisFunction(std::size_t i, const Vector<spatialDim>& position) const override;

        Vector<spatialDim> basisGradient(std::size_t i, const Vector<spatialDim>& position) const override;
};

template <CellType cellType>
const FiniteElement<cellType>& getFiniteElement(unsigned int polyOrder = 1)
{
    if (polyOrder != 1)
    {
        throw VerboseError("FE of polynomial order different than 1 not implement yet.", __FILE__, __LINE__);
    }
    if constexpr (cellType == CellType::LINE)
    {
        static const P1_Line FE;
        return FE;
    }
    else if constexpr (cellType == CellType::TRIANGLE)
    {
        static const P1_Triangle FE;
        return FE;
    }
    else if constexpr (cellType == CellType::QUADRILATERAL)
    {
        static const Q1_Quadrilateral FE;
        return FE;
    }
    else
    {
        throw VerboseError("Unrecognized CellType", __FILE__, __LINE__);
    }
}