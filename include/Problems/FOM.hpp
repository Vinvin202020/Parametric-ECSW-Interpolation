#pragma once

#include <utility>
#include <functional>
#include <concepts>

#include <Problems/TimeDependentSystem.hpp>
#include <mesh/cells.hpp>
#include <Common/Types.hpp>
#include <FiniteElementSpace/FiniteElementSpace.hpp>
#include <FiniteElementSpace/ElementEvaluator.hpp>
#include <FiniteElementSpace/ElementIntegrator.hpp>
#include <Operators/LocalOperator.hpp>
#include <Assembly/GlobalAssembler.hpp>
#include <BoundaryConditions/BoundaryConditions.hpp>
#include <integrators/Quadratures.hpp>

#include <Eigen/Sparse>
#include <Eigen/Dense>

template <typename Term, unsigned int dim>
concept SourceTerm =
    requires(
        Term source,
        std::size_t field,
        const Vector<dim>& x,
        double t)
    {
        { source(field, x, t) } -> std::convertible_to<double>;
    };

template <CellType cellType>
class HeatEquationFOM : public LinearTimeDependentSystem<Eigen::SparseMatrix<double>>
{
    // dt[u] - Delta[u] = source(x,y,t)
    private:
        Eigen::SparseMatrix<double> M;
        Eigen::SparseMatrix<double> A;

        const QuadratureRule<cellType>& quadrature = getQuadrature<cellType>();

        ElementEvaluator<cellType> elemEvaluator;

        ElementIntegrator<cellType> integrator;

        LocalLinearOperator<cellType> linearOperator;
        
        GlobalAssembler<cellType> assembler;

        const ConstraintHandler& BC;
        
        std::function<double(std::size_t field, const Vector<ReferenceCell<cellType>::spatialDim>&, double)> source;

        Eigen::VectorXd rhs(double t) const;

    public:
        template <typename Source>
        requires SourceTerm<Source, ReferenceCell<cellType>::spatialDim>
        HeatEquationFOM(
            const FiniteElementSpace<cellType>& FEspace,
            const ConstraintHandler& BC,
            const Source& source)
        :BC(BC),
        elemEvaluator(FEspace, ElementGeometry<cellType>(FEspace.getMesh()), quadrature),
        integrator(elemEvaluator),
        linearOperator(elemEvaluator, integrator),
        assembler(FEspace),
        source(source)
        {
            LocalBilinearOperator<cellType> bilinearOperator(
                this->elemEvaluator,
                this->integrator
            );

            // Laplacian bilinear form:
            // a(phi_i, phi_j) = grad(phi_i) * grad(phi_j)
            auto laplacianForm = [](std::size_t testField, std::size_t trialField,
                 const auto& phi_i, const auto& phi_j, const Vector<ReferenceCell<cellType>::spatialDim>& x)
            {
                return phi_i.gradient.dot(phi_j.gradient);
            };

            auto localContribA = [&](std::size_t elem)
            {
                return bilinearOperator.getLocalContributions(elem, laplacianForm);
            };

            this->A = this->BC.reduceMatrix(this->assembler.assemble(localContribA));

            // Mass bilinear form:
            // a(phi_i, phi_j) = phi_i.value * phi_j.value
            auto massForm = [](std::size_t testField, std::size_t trialField,
                const auto& phi_i, const auto& phi_j, const Vector<ReferenceCell<cellType>::spatialDim>& x)
            {
                return phi_i.value * phi_j.value;
            };

            auto localContribM = [&](std::size_t elem)
            {
                return bilinearOperator.getLocalContributions(elem, massForm);
            };

            this->M = this->BC.reduceMatrix(this->assembler.assemble(localContribM));
        }

        const Eigen::SparseMatrix<double>& massMatrix() const override
        {
            return M;
        }

        Eigen::VectorXd spatialResidual(const Eigen::VectorXd& u, double t) const override
        {
            return A * u - this->rhs(t);
        }

        const Eigen::SparseMatrix<double>& spatialJacobian(const Eigen::VectorXd& u, double t) const override
        {
            return A;
        }

        const Eigen::SparseMatrix<double>& spatialMatrix() const override
        {
            return A;
        }

        Eigen::VectorXd forcing(double t) const override
        {
            return this->rhs(t);
        }

        const auto& getIntegrator() const
        {
            return this->integrator;
        }

        const auto& getEvaluator() const
        {
            return this->elemEvaluator;
        }

        Eigen::VectorXd fullSolution(const Eigen::VectorXd& uConstrained, double t) const
        {
            return this->BC.reconstruct(uConstrained, t);
        }
};

template <CellType cellType>
class NonlinearDiffusionFOM : public TimeDependentSystem<Eigen::SparseMatrix<double>>
{
    // dt[u] - nabla \cdot ((1+u^2)nabla[u]) = source(x,y,t)
    private:
        Eigen::SparseMatrix<double> M;
        mutable Eigen::SparseMatrix<double> J_res;

        const QuadratureRule<cellType>& quadrature = getQuadrature<cellType>();

        ElementEvaluator<cellType> elemEvaluator;

        ElementIntegrator<cellType> integrator;

        LocalLinearOperator<cellType> linearOperator; //Source

        LocalNonlinearOperator<cellType> nonlinearOperator; //Non linear divergence
        
        GlobalAssembler<cellType> assembler;

        const FiniteElementSpace<cellType>& FEspace;
        const ConstraintHandler& BC;
        
        std::function<double(std::size_t field, const Vector<ReferenceCell<cellType>::spatialDim>&, double)> source;
            
    public:
        template <typename Source>
        requires SourceTerm<Source, ReferenceCell<cellType>::spatialDim>
        NonlinearDiffusionFOM(
            const FiniteElementSpace<cellType>& FEspace,
            const ConstraintHandler& BC,
            const Source& source)
        :BC(BC),
        elemEvaluator(FEspace, ElementGeometry<cellType>(FEspace.getMesh()), quadrature),
        integrator(elemEvaluator),
        linearOperator(elemEvaluator, integrator),
        nonlinearOperator(elemEvaluator, integrator),
        assembler(FEspace),
        FEspace(FEspace),
        source(source)
        {
            LocalBilinearOperator<cellType> bilinearOperator(
                this->elemEvaluator,
                this->integrator
            );

            // Mass bilinear form:
            // a(phi_i, phi_j) = phi_i.value * phi_j.value
            auto massForm = [](std::size_t testField, std::size_t trialField,
                 const auto& phi_i, const auto& phi_j, const Vector<ReferenceCell<cellType>::spatialDim>& x)
            {
                return phi_i.value * phi_j.value;
            };

            auto localContribM = [&](std::size_t elem)
            {
                return bilinearOperator.getLocalContributions(elem, massForm);
            };

            this->M = this->BC.reduceMatrix(this->assembler.assemble(localContribM));
        }

        const Eigen::SparseMatrix<double>& massMatrix() const override
        {
            return M;
        }

        Eigen::VectorXd spatialResidual(const Eigen::VectorXd& u, double t) const override;

        const Eigen::SparseMatrix<double>& spatialJacobian(const Eigen::VectorXd& u, double t) const override;

        Eigen::VectorXd fullSolution(const Eigen::VectorXd& uConstrained, double t) const
        {
            return this->BC.reconstruct(uConstrained, t);
        }
};

template <CellType cellType>
class ReactionDiffusionFOM : public TimeDependentSystem<Eigen::SparseMatrix<double>>
{
    // dt[u] - d \Delta[u] - (1- (u*u + v*v)) * u - mu * (u*u + v*v) * v = f_u (source for u)
    // dt[v] - d \Delta[v] + mu * (u*u + v*v) * u - (1 - (u*u + v*v)) * v = f_v (source for v)
    private:
        double d;
        double mu;

        Eigen::SparseMatrix<double> M;
        Eigen::SparseMatrix<double> A;
        mutable Eigen::SparseMatrix<double> J_res;

        const QuadratureRule<cellType>& quadrature = getQuadrature<cellType>();

        ElementEvaluator<cellType> elemEvaluator;

        ElementIntegrator<cellType> integrator;

        LocalNonlinearOperator<cellType> nonlinearOperator; //Non linear reaction term

        LocalLinearOperator<cellType> linearOperator; //Linear source term
        
        GlobalAssembler<cellType> assembler;

        const FiniteElementSpace<cellType>& FEspace;
        const ConstraintHandler& BC;

        std::function<double(std::size_t field, const Vector<ReferenceCell<cellType>::spatialDim>&, double)> source;
        
    public:
        template <typename Source>
        requires SourceTerm<Source, ReferenceCell<cellType>::spatialDim>
        ReactionDiffusionFOM(
            const FiniteElementSpace<cellType>& FEspace,
            const ConstraintHandler& BC,
            const Source& source,
            double d,
            double mu)
        :BC(BC),
        elemEvaluator(FEspace, ElementGeometry<cellType>(FEspace.getMesh()), quadrature),
        integrator(elemEvaluator),
        nonlinearOperator(elemEvaluator, integrator),
        linearOperator(elemEvaluator, integrator),
        assembler(FEspace),
        FEspace(FEspace),
        d(d),
        mu(mu),
        source(source)
        {
            LocalBilinearOperator<cellType> bilinearOperator(
                this->elemEvaluator,
                this->integrator
            );

            // Mass bilinear form:
            // a(phi_i, phi_j) = phi_i.value * phi_j.value
            auto massForm = [](std::size_t testField, std::size_t trialField,
                 const auto& phi_i, const auto& phi_j, const Vector<ReferenceCell<cellType>::spatialDim>& x)
            {
                if ((testField == 0 && trialField == 0) || (testField == 1 && trialField == 1))
                {
                    return phi_i.value * phi_j.value;
                }else
                {
                    return 0.0;
                }
                
            };

            auto localContribM = [&](std::size_t elem)
            {
                return bilinearOperator.getLocalContributions(elem, massForm);
            };

            this->M = this->BC.reduceMatrix(this->assembler.assemble(localContribM));

            // Diffusion bilinear form:
            // a(phi_i, phi_j) = d * grad(phi_i) . grad(phi_j)
            auto LaplForm = [this](std::size_t testField, std::size_t trialField,
                 const auto& phi_i, const auto& phi_j, const Vector<ReferenceCell<cellType>::spatialDim>& x)
            {
                if ((testField == 0 && trialField == 0) || (testField == 1 && trialField == 1))
                {
                    return this->d * phi_i.gradient.dot(phi_j.gradient);
                }else
                {
                    return 0.0;
                }
                
            };

            auto localContribA = [&](std::size_t elem)
            {
                return bilinearOperator.getLocalContributions(elem, LaplForm);
            };

            this->A = this->BC.reduceMatrix(this->assembler.assemble(localContribA));
        }

        const Eigen::SparseMatrix<double>& massMatrix() const override
        {
            return M;
        }

        Eigen::VectorXd spatialResidual(const Eigen::VectorXd& u, double t) const override;

        const Eigen::SparseMatrix<double>& spatialJacobian(const Eigen::VectorXd& u, double t) const override;

        Eigen::VectorXd fullSolution(const Eigen::VectorXd& uConstrained, double t) const
        {
            return this->BC.reconstruct(uConstrained, t);
        }
};