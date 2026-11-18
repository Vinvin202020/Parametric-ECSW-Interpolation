#pragma once

#include <concepts>
#include <functional>

#include <FiniteElementSpace/ElementEvaluator.hpp>
#include <mesh/cells.hpp>
#include <Common/Types.hpp>

// Ensure that f is callable on Vector<spatialDim> and that the return type of f has the += operator
template <typename Integrand, typename Argument>
concept Integrable =
    requires(
        Integrand f,
        Argument x,
        std::invoke_result_t<Integrand, Argument> result,
        double scalar)
    {
        f(x);
        result += scalar * f(x);
    };

template <CellType cellType>
class ElementIntegrator
{
private:
    const ElementEvaluator<cellType>& elemEvaluator;

public:
    ElementIntegrator(
        const ElementEvaluator<cellType>& elemEvaluator)
        :elemEvaluator(elemEvaluator)
        {}

    template <typename Integrand>
    requires Integrable<Integrand,Vector<ReferenceCell<cellType>::spatialDim>>
    auto integrate(std::size_t element, Integrand&& f) const
    {
        const auto& qData = elemEvaluator.get(element, 0);

        auto output = qData.weight * f(qData.physPosition) * qData.absDetJacobian;

        for (size_t q(1); q < elemEvaluator.quadratureNumPoints(); ++q)
        {
            const auto& qData = elemEvaluator.get(element, q);

            output+= qData.weight * f(qData.physPosition) * qData.absDetJacobian;
        }
        return output;
    }

    template <typename Integrand>
    requires Integrable<Integrand,Vector<ReferenceCell<cellType>::spatialDim>>
    auto integrateReference(std::size_t element, Integrand&& f) const
    {
        const auto& qData = elemEvaluator.get(element, 0);

        auto output = qData.weight * f(qData.refPosition) * qData.absDetJacobian;

        for (size_t q(1); q < elemEvaluator.quadratureNumPoints(); ++q)
        {
            const auto& qData = elemEvaluator.get(element, q);

            output+= qData.weight * f(qData.refPosition) * qData.absDetJacobian;
        }
        return output;
    }
};