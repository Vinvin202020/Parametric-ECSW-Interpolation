#pragma once

#include <vector>
#include <cmath>

#include <mesh/cells.hpp>
#include <FiniteElementSpace/FiniteElementSpace.hpp>
#include <FiniteElementSpace/ElementGeometry.hpp>
#include <integrators/Quadratures.hpp>
#include <Common/Types.hpp>
#include <Common/CustomErrors.hpp>

template <unsigned int dim>
struct BasisEvaluation
{
    double value;
    Vector<dim> gradient;
};

template <unsigned int dim>
struct SolutionEvaluation
{
    std::vector<double> values;
    std::vector<Vector<dim>> gradients;

    SolutionEvaluation(std::size_t numFields)
    : values(numFields, 0.0),
    gradients(numFields, Vector<dim>::Zero())
    {}
};

template <CellType cellType>
struct QuadraturePointData
{
    static constexpr unsigned int dim =
        ReferenceCell<cellType>::spatialDim;

    Vector<dim> refPosition;
    Vector<dim> physPosition;

    double weight;

    double absDetJacobian;

    std::vector<BasisEvaluation<dim>> basis;
};

template <CellType cellType>
class ElementEvaluator
{
private:
    std::vector<std::vector<QuadraturePointData<cellType>>> data;
    const QuadratureRule<cellType>& quadrature;
    static constexpr unsigned int spatialDim = ReferenceCell<cellType>::spatialDim;

    const std::size_t nFields;
    const std::size_t nScalarLocalDOFs;

    SolutionEvaluation<spatialDim> getSolutionEvaluation(
        std::size_t element,
        std::size_t qIndex,
        const Eigen::VectorXd& localSolution) const
    {
        const auto& qData = data[element][qIndex];

        if (localSolution.size() != nFields * nScalarLocalDOFs)
            throw VerboseError(
                "Local solution size does not match number of local DOFs.",
                __FILE__, __LINE__);

        SolutionEvaluation<spatialDim> output(nFields);
    
        for (std::size_t i(0); i < nScalarLocalDOFs; ++i)
        {
            const auto& basis = qData.basis[i];

            for (std::size_t field(0); field < nFields; ++field)
            {
                output.values[field]+= localSolution(field * nScalarLocalDOFs + i) * basis.value;
                output.gradients[field]+= localSolution(field * nScalarLocalDOFs + i) * basis.gradient;
            }
        }
        return output;
    }

public:
    ElementEvaluator(
    const FiniteElementSpace<cellType>& FEspace,
    const ElementGeometry<cellType>& geometry,
    const QuadratureRule<cellType>& quadrature);

    const QuadraturePointData<cellType>&
    get(std::size_t element, std::size_t qPoint) const
    {
        return data[element][qPoint];
    }

    std::size_t getPointIndex(const Vector<spatialDim>& refPoint) const
    {
        return quadrature.getPointIndex(refPoint);
    }

    std::size_t quadratureNumPoints() const
    {
        return quadrature.numPoints();
    }

    std::size_t getNumLocalScalarDofs(std::size_t element) const
    {
        return data[element][0].basis.size();
    }

    std::size_t getNumFields() const
    {
        return nFields;
    }

    std::vector<SolutionEvaluation<spatialDim>> getSolutionEvaluations(
        std::size_t element,
        const Eigen::VectorXd& localSolution) const
    {
        const auto& elementData = data[element];

        std::vector<SolutionEvaluation<spatialDim>> output;
        output.reserve(elementData.size());

        for (std::size_t q = 0; q < elementData.size(); ++q)
        {
            output.push_back(getSolutionEvaluation(element, q, localSolution));
        }

        return output;
    }
};