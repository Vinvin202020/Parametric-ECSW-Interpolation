#include <Problems/FOM.hpp>
#include <FiniteElementSpace/ElementGeometry.hpp>
#include <FiniteElementSpace/ElementEvaluator.hpp>
#include <FiniteElementSpace/ElementIntegrator.hpp>
#include <Operators/LocalOperator.hpp>
#include <integrators/Quadratures.hpp>
#include <Common/Types.hpp>

template <CellType cellType>
Eigen::VectorXd HeatEquationFOM<cellType>::rhs(double t) const
{
    // Source linear form
    // f(phi_i, x) = source(x) * phi_i.value
    auto sourceForm = [&](std::size_t testField, const auto& phi_i, const Vector<ReferenceCell<cellType>::spatialDim>& x)
    {
        return source(testField, x, t) * phi_i.value;
    };

    auto localContribRHS = [&](std::size_t elem)
    {
        return this->linearOperator.getLocalContributions(elem, sourceForm);
    };

    return this->BC.reduceResidual(this->assembler.assemble(localContribRHS));
}

template <CellType cellType>
Eigen::VectorXd NonlinearDiffusionFOM<cellType>::spatialResidual(const Eigen::VectorXd& u, double t) const
{
    // Source linear form
    // f(field, phi_i, x) = source(field, x, t) * phi_i.value
    auto sourceForm = [&](std::size_t testField, const auto& phi_i, const Vector<ReferenceCell<cellType>::spatialDim>& x)
    {
        return source(testField, x, t) * phi_i.value;
    };

    auto nonlinearDiffusionForm = [&](
        std::size_t testField,
        const auto& phi_i,
        const auto& u_elem,
        const Vector<ReferenceCell<cellType>::spatialDim>& x)
    {
        return (1 + u_elem.values[0] * u_elem.values[0]) * (u_elem.gradients[0].dot(phi_i.gradient));
    };
    
    const Eigen::VectorXd u_full = this->BC.reconstruct(u, t);

    auto localContribResidual = [&](std::size_t elem)
    {
        const auto localCoefs = this->FEspace.getElementCoefficients(elem, u_full);
        return Eigen::VectorXd(this->nonlinearOperator.getLocalContributions(elem, localCoefs, nonlinearDiffusionForm)
            - this->linearOperator.getLocalContributions(elem, sourceForm));
    };

    return this->BC.reduceResidual(this->assembler.assemble(localContribResidual));
}

template <CellType cellType>
const Eigen::SparseMatrix<double>& NonlinearDiffusionFOM<cellType>::spatialJacobian(const Eigen::VectorXd& u, double t) const
{
    auto nonlinearJacobianForm = [&](
        std::size_t testField,
        std::size_t trialField,
        const auto& phi_i,
        const auto& phi_j,
        const auto& u_elem,
        const Vector<ReferenceCell<cellType>::spatialDim>& x)
    {
        const double uv = u_elem.values[0];

        const auto derivative =
            2.0 * uv * phi_j.value * u_elem.gradients[0]
            + (1.0 + uv * uv) * phi_j.gradient;

        return derivative.dot(phi_i.gradient);;
    };

    const Eigen::VectorXd u_full = this->BC.reconstruct(u, t);

    auto localContribJacobian = [&](std::size_t elem)
    {
        const auto localCoefs = this->FEspace.getElementCoefficients(elem, u_full);
        return this->nonlinearOperator.getLocalJacobian(elem, localCoefs, nonlinearJacobianForm);
    };

    J_res = this->BC.reduceMatrix(this->assembler.assemble(localContribJacobian));

    return J_res;
}

template <CellType cellType>
Eigen::VectorXd ReactionDiffusionFOM<cellType>::spatialResidual(const Eigen::VectorXd& u, double t) const
{
    // Source linear form
    // f(field, phi_i, x, t) = source_field(x, t) * phi_i.value
    auto sourceForm = [&](std::size_t testField, const auto& phi_i, const Vector<ReferenceCell<cellType>::spatialDim>& x)
    {
        return source(testField, x, t) * phi_i.value;
    };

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
    
    const Eigen::VectorXd u_full = this->BC.reconstruct(u, t);

    auto localContribReaction = [&](std::size_t elem)
    {
        const auto localCoefs = this->FEspace.getElementCoefficients(elem, u_full);
        return Eigen::VectorXd(this->nonlinearOperator.getLocalContributions(elem, localCoefs, nonlinearReactionForm)
        + this->linearOperator.getLocalContributions(elem, sourceForm));
    };

    return A * u - this->BC.reduceResidual(this->assembler.assemble(localContribReaction));
}

template <CellType cellType>
const Eigen::SparseMatrix<double>& ReactionDiffusionFOM<cellType>::spatialJacobian(const Eigen::VectorXd& u, double t) const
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

    const Eigen::VectorXd u_full = this->BC.reconstruct(u, t);

    auto localContribJacobian = [&](std::size_t elem)
    {
        const auto localCoefs = this->FEspace.getElementCoefficients(elem, u_full);
        return this->nonlinearOperator.getLocalJacobian(elem, localCoefs, nonlinearJacobianForm);
    };

    J_res = A - this->BC.reduceMatrix(this->assembler.assemble(localContribJacobian));

    return J_res;
}

template class HeatEquationFOM<CellType::LINE>;
template class HeatEquationFOM<CellType::TRIANGLE>;
template class HeatEquationFOM<CellType::QUADRILATERAL>;

template class NonlinearDiffusionFOM<CellType::LINE>;
template class NonlinearDiffusionFOM<CellType::TRIANGLE>;
template class NonlinearDiffusionFOM<CellType::QUADRILATERAL>;

template class ReactionDiffusionFOM<CellType::LINE>;
template class ReactionDiffusionFOM<CellType::TRIANGLE>;
template class ReactionDiffusionFOM<CellType::QUADRILATERAL>;
