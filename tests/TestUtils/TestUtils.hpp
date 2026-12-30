#pragma once

#include <cstddef>
#include <iostream>
#include <vector>
#include <cmath>
#include <stdexcept>

#include <Eigen/Dense>

namespace TestUtils
{
    template <typename SolutionFunction, typename FEspace>
    Eigen::VectorXd evaluateNodalSolution(
        const FEspace& space,
        const SolutionFunction& sol,
        double t)
    {
        Eigen::VectorXd output(space.numGlobalDOFs());

        const auto& mesh = space.getMesh();
        const std::size_t numNodes = mesh.numNodes();

        for (std::size_t field = 0;
             field < space.numFields();
             ++field)
        {
            for (std::size_t node = 0;
                 node < numNodes;
                 ++node)
            {
                output(field * numNodes + node) =
                    sol(field, mesh.getNode(node), t);
            }
        }

        return output;
    }


    double relativeL2NodalError(
        const Eigen::VectorXd& u,
        const Eigen::VectorXd& uExact)
    {
        const Eigen::VectorXd error = u - uExact;

        const double exactNorm = uExact.norm();

        if (exactNorm == 0.0)
            return error.norm();

        return error.norm() / exactNorm;
    }


    template <
        typename SolutionFunction,
        typename FEspace,
        typename Integrator,
        typename Evaluator>
    std::vector<double> relativeL2Error(
        const SolutionFunction& sol,
        const FEspace& space,
        const Integrator& integrator,
        const Evaluator& evaluator,
        const Eigen::VectorXd& u,
        double time)
    {
        std::vector<double> errorSquared(space.numFields(), 0.0);
        std::vector<double> exactSquared(space.numFields(), 0.0);

        const auto& mesh = space.getMesh();

        for (std::size_t element = 0; element < mesh.numElements(); ++element)
        {
            const auto solutionEvaluations =
                evaluator.getSolutionEvaluations(element, space.getElementCoefficients(element, u));

            for (std::size_t field = 0; field < space.numFields(); ++field)
            {
                auto errorIntegrand = [&](const auto& xRef)
                {
                    std::size_t q = evaluator.getPointIndex(xRef);
                    const auto& qData = evaluator.get(element, q);

                    const double error =
                        sol(field, qData.physPosition, time)
                        - solutionEvaluations[q].values[field];

                    return error * error;
                };

                auto exactIntegrand = [&](const auto& x)
                {
                    const double exact =
                        sol(field, x, time);

                    return exact * exact;
                };

                errorSquared[field] +=
                    integrator.integrateReference(element, errorIntegrand);

                exactSquared[field] +=
                    integrator.integrate(element, exactIntegrand);
            }
        }

        std::vector<double> output(space.numFields());

        for (std::size_t field = 0;
            field < space.numFields();
            ++field)
        {
            output[field] =
                std::sqrt(errorSquared[field])
                / std::sqrt(exactSquared[field]);
        }

        return output;
    }

    template <
        typename FEspace,
        typename Integrator,
        typename Evaluator>
    std::vector<double> relativeL2Error(
        const FEspace& space,
        const Integrator& integrator,
        const Evaluator& evaluator,
        const Eigen::VectorXd& u,
        const Eigen::VectorXd& uRef)
    {
        std::vector<double> errorSquared(space.numFields(), 0.0);
        std::vector<double> exactSquared(space.numFields(), 0.0);

        const auto& mesh = space.getMesh();

        for (std::size_t element = 0; element < mesh.numElements(); ++element)
        {
            const auto solutionEvaluationsU =
                evaluator.getSolutionEvaluations(element, space.getElementCoefficients(element, u));

            const auto solutionEvaluationsURef =
                evaluator.getSolutionEvaluations(element, space.getElementCoefficients(element, uRef));

            for (std::size_t field = 0; field < space.numFields(); ++field)
            {
                auto errorIntegrand = [&](const auto& xRef)
                {
                    std::size_t q = evaluator.getPointIndex(xRef);

                    const double error =
                        solutionEvaluationsU[q].values[field]
                        - solutionEvaluationsURef[q].values[field];

                    return error * error;
                };

                auto refIntegrand = [&](const auto& xRef)
                {
                    std::size_t q = evaluator.getPointIndex(xRef);

                    const double refEval =
                        solutionEvaluationsURef[q].values[field];

                    return refEval * refEval;
                };

                errorSquared[field] +=
                    integrator.integrateReference(element, errorIntegrand);

                exactSquared[field] +=
                    integrator.integrateReference(element, refIntegrand);
            }
        }

        std::vector<double> output(space.numFields());

        for (std::size_t field = 0;
            field < space.numFields();
            ++field)
        {
            output[field] =
                std::sqrt(errorSquared[field])
                / std::sqrt(exactSquared[field]);
        }

        return output;
    }

    template <
        typename FEspace,
        typename Integrator,
        typename Evaluator>
    std::vector<double> relativeSpaceTimeL2Error(
        const FEspace& space,
        const Integrator& integrator,
        const Evaluator& evaluator,
        const Eigen::MatrixXd& u,
        const Eigen::MatrixXd& uRef)
    {
        if (u.rows() != uRef.rows() || u.cols() != uRef.cols())
            throw VerboseError(
                "Solution and reference solution dimensions do not match",
                __FILE__, __LINE__
            );

        if (u.cols() == 0)
            throw VerboseError(
                "Solution snapshots matrix is empty",
                __FILE__, __LINE__
            );

        if (u.rows() != static_cast<Eigen::Index>(space.numDOFs()))
            throw VerboseError(
                "Solution dimension does not match the finite element space",
                __FILE__, __LINE__
            );

        std::vector<double> errorSquared(space.numFields(), 0.0);
        std::vector<double> exactSquared(space.numFields(), 0.0);

        const auto& mesh = space.getMesh();

        for (Eigen::Index time = 0; time < u.cols(); ++time)
        {
            const auto uTime = u.col(time);
            const auto uRefTime = uRef.col(time);

            for (std::size_t element = 0; element < mesh.numElements(); ++element)
            {
                const auto solutionEvaluationsU =
                    evaluator.getSolutionEvaluations(
                        element,
                        space.getElementCoefficients(element, uTime)
                    );

                const auto solutionEvaluationsURef =
                    evaluator.getSolutionEvaluations(
                        element,
                        space.getElementCoefficients(element, uRefTime)
                    );

                for (std::size_t field = 0; field < space.numFields(); ++field)
                {
                    auto errorIntegrand = [&](const auto& xRef)
                    {
                        const std::size_t q = evaluator.getPointIndex(xRef);

                        const double error =
                            solutionEvaluationsU[q].values[field]
                            - solutionEvaluationsURef[q].values[field];

                        return error * error;
                    };

                    auto refIntegrand = [&](const auto& xRef)
                    {
                        const std::size_t q = evaluator.getPointIndex(xRef);

                        const double refEval =
                            solutionEvaluationsURef[q].values[field];

                        return refEval * refEval;
                    };

                    errorSquared[field] +=
                        integrator.integrateReference(element, errorIntegrand);

                    exactSquared[field] +=
                        integrator.integrateReference(element, refIntegrand);
                }
            }
        }

        std::vector<double> output(space.numFields());

        for (std::size_t field = 0; field < space.numFields(); ++field)
        {
            if (exactSquared[field] == 0.0)
                throw VerboseError(
                    "Reference solution has zero space-time L2 norm",
                    __FILE__, __LINE__
                );

            output[field] =
                std::sqrt(errorSquared[field] / exactSquared[field]);
        }

        return output;
    }
}