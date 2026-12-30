#include <Problems/ROM.hpp>

template <CellType cellType>
Eigen::VectorXd ReactionDiffusionROM<cellType>::spatialResidual(const Eigen::VectorXd& q, double t) const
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

    if (!hyperReduced)
    {
        const Eigen::VectorXd u_full = this->BC.reconstruct(this->reducedBasis.reconstruct(q), t);

        auto localContribReaction = [&](std::size_t elem)
        {
            return this->nonlinearOperator.getLocalContributions(
                        elem,
                        this->FEspace.getElementCoefficients(elem, u_full),
                        nonlinearReactionForm
                    );
        };

        return Ar * q - this->redAssembler.assemble(localContribReaction);
    }
    else
    {
        auto localContribReaction = [&](std::size_t elem)
        {
            return this->nonlinearOperator.getLocalContributions(
                        elem,
                        this->redAssembler.reconstructElementVector(elem, q, t),
                        nonlinearReactionForm
                    );
        };
  
        return Ar * q - this->redAssembler.assemble(localContribReaction, this->ecsw.getElementWeights());
    }
}

template <CellType cellType>
const Eigen::MatrixXd& ReactionDiffusionROM<cellType>::spatialJacobian(const Eigen::VectorXd& q, double t) const
{
    auto nonlinearJacobianForm = [&](
        std::size_t testField,
        std::size_t trialField,
        const auto& phi_i,
        const auto& phi_j,
        const auto& u_elem,
        const Vector<ReferenceCell<cellType>::spatialDim>& x)
    {
        const double u = u_elem.values[0];
        const double v = u_elem.values[1];
        const double norm_ = u * u + v * v;

        double derivative;

        if (testField == 0 && trialField == 0)
        {
            derivative = (1 - norm_) - 2 * u * u + 2 * this->mu * u * v;
        }
        else if (testField == 0 && trialField == 1)
        {
            derivative =  - 2 * u * v + this->mu * (2 * v * v + norm_);
        }
        else if (testField == 1 && trialField == 0)
        {
            derivative = -this->mu * (norm_ + 2 * u * u) - 2 * u * v;
        }
        else
        {
            derivative = -2 * this->mu * u * v + (1 - norm_) - 2 * v * v;
        }

        return derivative * phi_i.value * phi_j.value;
    };

    if (!hyperReduced)
    {
        const Eigen::VectorXd u_full = this->BC.reconstruct(this->reducedBasis.reconstruct(q), t);

        auto localContribJacobian = [&](std::size_t elem)
        {
            return this->nonlinearOperator.getLocalJacobian(
                        elem,
                        this->FEspace.getElementCoefficients(elem, u_full),
                        nonlinearJacobianForm
                    );
        };

        J_resr = Ar - this->redAssembler.assemble(localContribJacobian);
    }
    else
    {
        auto localContribJacobian = [&](std::size_t elem)
        {
            return this->nonlinearOperator.getLocalJacobian(
                        elem,
                        this->redAssembler.reconstructElementVector(elem, q, t),
                        nonlinearJacobianForm
                    );
        };

        J_resr = Ar - this->redAssembler.assemble(localContribJacobian, this->ecsw.getElementWeights());
    }
    return J_resr;
}

template <CellType cellType>
void ReactionDiffusionROM<cellType>::hyperReduceNonlinearOperator(const SimulationResult& snapshots, double tolerance)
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

    ecsw.constructTrainingData(reducedBasis, FEspace, BC, redAssembler, snapshots, nonlinearOperator, nonlinearReactionForm);

    ecsw.computeElementWeights(FEspace.numElems(), tolerance);

    hyperReduced = true;
}

template <CellType cellType>
void ReactionDiffusionROM<cellType>::hyperReduceNonlinearOperator(double tolerance)
{
    ecsw.computeElementWeights(FEspace.numElems(), tolerance);

    hyperReduced = true;
}


template class ReactionDiffusionROM<CellType::LINE>;
template class ReactionDiffusionROM<CellType::TRIANGLE>;
template class ReactionDiffusionROM<CellType::QUADRILATERAL>;