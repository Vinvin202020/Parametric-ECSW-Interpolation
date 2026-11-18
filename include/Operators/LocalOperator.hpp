#pragma once

#include <concepts>

#include <Common/Types.hpp>
#include <FiniteElementSpace/ElementIntegrator.hpp>
#include <FiniteElementSpace/ElementEvaluator.hpp>

#include <Eigen/Dense>

template <CellType cellType>
class LocalOperator
{
    protected:
        static constexpr unsigned int spatialDim = ReferenceCell<cellType>::spatialDim;
        const ElementEvaluator<cellType>& elemEvaluator;
        const ElementIntegrator<cellType>& integrator;

    public:
        LocalOperator(const ElementEvaluator<cellType>& elemEvaluator,
        const ElementIntegrator<cellType>& integrator)
        :elemEvaluator(elemEvaluator),
        integrator(integrator)
        {}

};

template <typename Form, unsigned int dim>
concept BilinearForm =
    requires(
        Form form,
        std::size_t testField,
        std::size_t trialField,
        const BasisEvaluation<dim>& phi_i,
        const BasisEvaluation<dim>& phi_j,
        const Vector<dim>& position)
    {
        { form(testField, trialField, phi_i, phi_j, position) } -> std::convertible_to<double>;
    };

template <CellType cellType>
class LocalBilinearOperator : public LocalOperator<cellType>
{
    private:
        using Base = LocalOperator<cellType>;
        static constexpr unsigned int spatialDim = Base::spatialDim;

    public:
        LocalBilinearOperator(const ElementEvaluator<cellType>& elemEvaluator,
            const ElementIntegrator<cellType>& integrator)
        :
        Base(elemEvaluator, integrator)
        {}

        template <typename Form>
        requires BilinearForm<Form, spatialDim>
        Eigen::MatrixXd getLocalContributions(std::size_t element, Form&& form) const
        {
            std::size_t numLocalDofs = this->elemEvaluator.getNumLocalScalarDofs(element);
            std::size_t numFields = this->elemEvaluator.getNumFields();
            Eigen::MatrixXd localMat(numLocalDofs * numFields, numLocalDofs * numFields);

            for (std::size_t testField(0); testField < numFields; ++testField)
            {
                for (std::size_t trialField(0); trialField < numFields; ++trialField)
                {
                    for (std::size_t i = 0; i < numLocalDofs; ++i)
                    {
                        for (std::size_t j = 0; j < numLocalDofs; ++j)
                        {
                            auto integrand = [&](const Vector<spatialDim>& refPoint)
                            {
                                const auto& qData = this->elemEvaluator.get(element, this->elemEvaluator.getPointIndex(refPoint));

                                return form(testField, trialField, qData.basis[i], qData.basis[j], qData.physPosition);
                            };

                            localMat(testField * numLocalDofs + i, trialField * numLocalDofs + j) = this->integrator.integrateReference(element, integrand);
                        }
                    }
                }
            }
            return localMat;
        }
};

template <typename Form, unsigned int dim>
concept LinearForm =
    requires(
        Form form,
        std::size_t testField,
        const BasisEvaluation<dim>& phi_i,
        const Vector<dim>& position)
    {
        { form(testField, phi_i, position) } -> std::convertible_to<double>;
    };

template <CellType cellType>
class LocalLinearOperator : public LocalOperator<cellType>
{
    private:
        using Base = LocalOperator<cellType>;
        static constexpr unsigned int spatialDim = Base::spatialDim;

    public:
        LocalLinearOperator(const ElementEvaluator<cellType>& elemEvaluator,
            const ElementIntegrator<cellType>& integrator)
        :
        Base(elemEvaluator, integrator)
        {}

        template <typename Form>
        requires LinearForm<Form, spatialDim>
        Eigen::VectorXd getLocalContributions(std::size_t element, Form&& form) const
        {
            std::size_t numLocalDofs = this->elemEvaluator.getNumLocalScalarDofs(element);
            std::size_t numFields = this->elemEvaluator.getNumFields();
            Eigen::VectorXd localVec(numLocalDofs * numFields);

            for (std::size_t testField(0); testField < numFields; ++testField)
            {
                for (std::size_t i = 0; i < numLocalDofs; ++i)
                {
                    auto integrand = [&](const Vector<spatialDim>& refPoint)
                    {
                        const auto& qData = this->elemEvaluator.get(element, this->elemEvaluator.getPointIndex(refPoint));

                        return form(testField, qData.basis[i], qData.physPosition);
                    };

                    localVec(testField * numLocalDofs + i) = this->integrator.integrateReference(element, integrand);
                }
            }
            return localVec;
        }
};

template <typename Form, unsigned int dim>
concept NonlinearForm =
    requires(
        Form form,
        std::size_t testField,
        const BasisEvaluation<dim>& phi_i,
        const SolutionEvaluation<dim>& u_elem,
        const Vector<dim>& position)
    {
        { form(testField, phi_i, u_elem, position) } -> std::convertible_to<double>;
    };

template <typename Form, unsigned int dim>
concept NonlinearJacobianForm =
    requires(
        Form form,
        std::size_t testField,
        std::size_t trialField,
        const BasisEvaluation<dim>& phi_i,
        const BasisEvaluation<dim>& phi_j,
        const SolutionEvaluation<dim>& u_elem,
        const Vector<dim>& position)
    {
        { form(testField, trialField, phi_i, phi_j, u_elem, position)} -> std::convertible_to<double>;
    };

template <CellType cellType>
class LocalNonlinearOperator : public LocalOperator<cellType>
{
    private:
        using Base = LocalOperator<cellType>;
        static constexpr unsigned int spatialDim = Base::spatialDim;

    public:
        LocalNonlinearOperator(const ElementEvaluator<cellType>& elemEvaluator,
            const ElementIntegrator<cellType>& integrator)
        :
        Base(elemEvaluator, integrator)
        {}

        template <typename Form>
        requires NonlinearForm<Form, spatialDim>
        Eigen::VectorXd getLocalContributions(
            std::size_t element,
            const Eigen::VectorXd& localSolution,
            Form&& form) const
        {
            const std::size_t numLocalDofs = this->elemEvaluator.getNumLocalScalarDofs(element);
            const std::size_t numFields = this->elemEvaluator.getNumFields();
            Eigen::VectorXd localVec(numLocalDofs * numFields);

            const std::vector<SolutionEvaluation<spatialDim>> solutionEvaluations = 
                this->elemEvaluator.getSolutionEvaluations(element, localSolution);

            for (std::size_t testField(0); testField < numFields; ++testField)
            {
                for (std::size_t i = 0; i < numLocalDofs; ++i)
                {
                    auto integrand = [&](const Vector<spatialDim>& refPoint)
                    {
                        const std::size_t q = this->elemEvaluator.getPointIndex(refPoint);
                        const auto& qData = this->elemEvaluator.get(element, q);

                        return form(testField, qData.basis[i], solutionEvaluations[q], qData.physPosition);
                    };

                    localVec(testField * numLocalDofs + i) = this->integrator.integrateReference(element, integrand);
                }
            }
            return localVec;
        }

        template <typename Form>
        requires NonlinearJacobianForm<Form, spatialDim>
        Eigen::MatrixXd getLocalJacobian(
            std::size_t element, 
            const Eigen::VectorXd& localSolution, 
            Form&& form) const
        {
            const std::size_t numLocalDofs = this->elemEvaluator.getNumLocalScalarDofs(element);
            const std::size_t numFields = this->elemEvaluator.getNumFields();
            Eigen::MatrixXd localJac(numLocalDofs * numFields, numLocalDofs * numFields);

            const std::vector<SolutionEvaluation<spatialDim>> solutionEvaluations = 
                this->elemEvaluator.getSolutionEvaluations(element, localSolution);

            for (std::size_t testField(0); testField < numFields; ++testField)
            {
                for (std::size_t trialField(0); trialField < numFields; ++trialField)
                {
                    for (std::size_t i = 0; i < numLocalDofs; ++i)
                    {
                        for (std::size_t j = 0; j < numLocalDofs; ++j)
                        {
                            auto integrand = [&](const Vector<spatialDim>& refPoint)
                            {
                                const std::size_t q = this->elemEvaluator.getPointIndex(refPoint);
                                const auto& qData = this->elemEvaluator.get(element, q);

                                return form(
                                    testField,
                                    trialField,
                                    qData.basis[i],
                                    qData.basis[j],
                                    solutionEvaluations[q],
                                    qData.physPosition);
                            };

                            localJac(testField * numLocalDofs + i, trialField * numLocalDofs + j) =
                                this->integrator.integrateReference(element, integrand);
                        }
                    }
                }
            }
            return localJac;
        }
};