#pragma once

#include <utility>

#include <Problems/TimeDependentSystem.hpp>
#include <ROMutilities/ReducedBasis.hpp>
#include <BoundaryConditions/BoundaryConditions.hpp>
#include <ECSW/ECSW.hpp>
#include <Common/Types.hpp>

#include <Eigen/Dense>

template <typename FOM>
class ProblemROM : public TimeDependentSystem<Eigen::MatrixXd>
{
    private:
        const FOM& fom;
        const ReducedBasis& reducedBasis;

        Eigen::MatrixXd Mr;
        mutable Eigen::MatrixXd Jacr;

    public:
        ProblemROM(const FOM& fom, const ReducedBasis& reducedBasis)
        :fom(fom),
        reducedBasis(reducedBasis),
        Mr(this->reducedBasis.matrix().transpose()
            * this->fom.massMatrix()
            * this->reducedBasis.matrix())
        {}

        const Eigen::MatrixXd& massMatrix() const override
        {
            return Mr;
        }

        Eigen::VectorXd spatialResidual(const Eigen::VectorXd& q, double t) const override
        {
            const Eigen::MatrixXd V = this->reducedBasis.matrix();
            return V.transpose() * fom.spatialResidual(V * q, t);
        }

        const Eigen::MatrixXd& spatialJacobian(const Eigen::VectorXd& q, double t) const override
        {
            const Eigen::MatrixXd V = this->reducedBasis.matrix();
            Jacr = V.transpose() * this->fom.spatialJacobian(V * q, t) * V;
            return Jacr;
        }

        Eigen::VectorXd fullSolution(const Eigen::VectorXd& q, double t) const
        {
            return fom.fullSolution(reducedBasis.reconstruct(q),t);
        }
};

/*
template <typename FOM>
class linearProblemROM : public LinearTimeDependentSystem<Eigen::MatrixXd>
{

};
*/

template <CellType cellType>
class ReactionDiffusionROM : public TimeDependentSystem<Eigen::MatrixXd>
{
    // dt[u] - d \Delta[u] - (1- (u*u + v*v)) * u - mu * (u*u + v*v) * v = 0
    // dt[v] - d \Delta[v] + mu * (u*u + v*v) * u - (1 - (u*u + v*v)) * v = 0
    private:
        double d;
        double mu;

        Eigen::MatrixXd Mr;
        Eigen::MatrixXd Ar;
        mutable Eigen::MatrixXd J_resr;

        const QuadratureRule<cellType>& quadrature = getQuadrature<cellType>();

        ElementEvaluator<cellType> elemEvaluator;

        ElementIntegrator<cellType> integrator;

        LocalNonlinearOperator<cellType> nonlinearOperator; //Non linear reaction term
        
        GlobalAssembler<cellType> globAssembler;
        ReducedAssembler<cellType> redAssembler;

        const FiniteElementSpace<cellType>& FEspace;
        const ConstraintHandler& BC;

        const ReducedBasis& reducedBasis;
        ECSW<cellType> ecsw;
        bool hyperReduced = false;
        
    public:
        ReactionDiffusionROM(
            const FiniteElementSpace<cellType>& FEspace,
            const ConstraintHandler& BC,
            double d,
            double mu,
            const ReducedBasis& redBasis, bool verboseECSW = true)
        :BC(BC),
        elemEvaluator(FEspace, ElementGeometry<cellType>(FEspace.getMesh()), quadrature),
        integrator(elemEvaluator),
        nonlinearOperator(elemEvaluator, integrator),
        globAssembler(FEspace),
        redAssembler(FEspace, BC, redBasis),
        FEspace(FEspace),
        d(d),
        mu(mu),
        reducedBasis(redBasis),
        ecsw(verboseECSW)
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

            this->Mr = this->redAssembler.assemble(localContribM);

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

            this->Ar = this->redAssembler.assemble(localContribA);
        }

        const Eigen::MatrixXd& massMatrix() const override
        {
            return Mr;
        }

        Eigen::VectorXd spatialResidual(const Eigen::VectorXd& q, double t) const override;

        const Eigen::MatrixXd& spatialJacobian(const Eigen::VectorXd& q, double t) const override;

        Eigen::VectorXd fullSolution(const Eigen::VectorXd& q, double t) const
        {
            return this->BC.reconstruct(reducedBasis.reconstruct(q), t);
        }

        void hyperReduceNonlinearOperator(const SimulationResult& results, double tolerance = 5e-4);

        void hyperReduceNonlinearOperator(double tolerance = 5e-4);

        std::pair<Eigen::VectorXd, Eigen::VectorXd> getElementWeightsForHDF5() const // For saving with HDF5Writer
        {
            return ecsw.getElementWeightsForHDF5();
        }

        void loadECSWInstance(const std::pair<Eigen::VectorXd, Eigen::VectorXd>& ecswPair)
        {
            ecsw.loadECSWInstance(ecswPair);
            hyperReduced = true;
        }

        double computeRelativeResidualError(const SimulationResult& results)
        {
            auto nonlinearReactionForm = [&](
                std::size_t testField,
                const auto& phi_i,
                const auto& u_elem,
                const Vector<ReferenceCell<cellType>::spatialDim>& x)
            {
                const double u = u_elem.values[0];
                const double v = u_elem.values[1];
                const double norm_ = u * u + v * v;
                if (testField == 0)
                {    
                    return ((1 - norm_) * u + this->mu * norm_ * v) * phi_i.value;
                }else
                {
                    return (-this->mu * norm_ * u + (1 - norm_) * v) * phi_i.value;
                }
            };

            ecsw.constructTrainingData(reducedBasis, FEspace, BC, redAssembler, results, nonlinearOperator, nonlinearReactionForm);

            return ecsw.computeRelativeResidualError();
        }

        double computeRelativeResidualError() const
        {
            return ecsw.computeRelativeResidualError();
        }

        /*
        void updateEcswWeights()
        {
            ecsw.updateElementWeights();
        }
        */
};