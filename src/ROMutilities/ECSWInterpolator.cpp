#include <unordered_map>
#include <utility>
#include <vector>
#include <cmath>

#include <ROMutilities/ECSWInterpolator.hpp>
#include <Common/CustomErrors.hpp>
#include <Common/Types.hpp>

#include <Eigen/Dense>

template <CellType cellType>
void ECSWInterpolator<cellType>::setup(
    OTSolver& OT_Solver,
    const ElementGeometry<cellType>& geom,
    const ECSW<cellType>& ref,
    const ECSW<cellType>& target
)
{
    const std::vector<AssemblyElement>& ecswRef = ref.getElementWeights();
    const std::vector<AssemblyElement>& ecswTarget = target.getElementWeights();

    Eigen::VectorXd a(ecswRef.size());

    for (std::size_t i = 0; i < ecswRef.size(); ++i)
    {
        a[static_cast<Eigen::Index>(i)] = ecswRef[i].weight;
    }

    massRef = a.sum();
    a = a / massRef;

    Eigen::VectorXd b(ecswTarget.size());

    for (std::size_t i = 0; i < ecswTarget.size(); ++i)
    {
        b[static_cast<Eigen::Index>(i)] = ecswTarget[i].weight;
    }

    massTarget = b.sum();
    b = b / massTarget;

    Eigen::MatrixXd costMat(a.size(), b.size());

    for (Eigen::Index j(0); j < costMat.cols(); ++j)
    {
        for (Eigen::Index i(0); i < costMat.rows(); ++i)
        {
            costMat(i,j) = geom.squaredBarycentricDistance(ecswRef[i].element, ecswTarget[j].element);
        }
    }

    OT_Solver.setup(costMat, a, b);

    coupling = OT_Solver.solve();

    // Sparsify the coupling such that the discarded mass does not exceed the smallest weight.
    // WARNING: only exists for Sinkhorn solver.
    // TODO: this should be done directly within the sinkhornSolver.solve() method
    // OT_Solver.sparsifyCoupling(coupling, std::min(a.minCoeff(), b.minCoeff()));

    trajectories.resize(static_cast<std::size_t>(a.size()));
    
    for (Eigen::Index i(0); i < a.size(); ++i)
    {
        auto& elemTrajs = trajectories[static_cast<std::size_t>(i)];
        std::size_t refElem = ecswRef[static_cast<std::size_t>(i)].element;

        for (Eigen::Index j(0); j < b.size(); ++j)
        {
            if (coupling(i, j) > 0.0)
            {
                auto cutoffs = geom.computeCutoffs(refElem, ecswTarget[static_cast<std::size_t>(j)].element);
                elemTrajs.emplace_back(static_cast<std::size_t>(j), std::move(cutoffs));
            }
        }
    }

    computed = true;
}

template <CellType cellType>
ECSW<cellType> ECSWInterpolator<cellType>::computeInterpolant(double interpolantParameter) const
{
    if (!computed)
        throw VerboseError("Can not compute ECSW interpolant without a subsequent call to ECSWInterpolator::setup()", __FILE__, __LINE__);

    if (interpolantParameter < 0.0 || interpolantParameter > 1.0)
        throw VerboseError("Invalid interpolant parameter provided to ECSWInterpolator::computeInterpolant", __FILE__, __LINE__);

    double massInterp = massRef + interpolantParameter * (massTarget - massRef);

    std::unordered_map<std::size_t, std::size_t> elementToIndex;

    std::vector<AssemblyElement> ecswInter;

    for (std::size_t i(0); i < trajectories.size(); ++i)
    {
        const auto& elemTrajectories = trajectories[i];

        for (std::size_t j(0); j < elemTrajectories.size(); ++j)
        {
            const std::size_t uncompressedIndex_j = elemTrajectories[j].first;
            const auto& cutoffs = elemTrajectories[j].second;

            if (cutoffs.empty())
                throw VerboseError(
                    "Empty cutoff sequence in ECSWInterpolator::computeInterpolant",
                    __FILE__, __LINE__);

            std::size_t interElem; // Do not mistake with Inter Milan. They may look similar, but this has nothing to do with football

            for (std::size_t k(0); k < cutoffs.size(); ++k)
            {
                const auto& cutoff = cutoffs[k];
            
                if (interpolantParameter <= cutoff.first)
                {
                    interElem = cutoff.second;
                    break;
                }
                if (k == cutoffs.size() - 1)
                    throw VerboseError("Cutoff value never found in ECSWInterpolator::computeInterpolant", __FILE__, __LINE__);
            }
            
            double weightAlong_ij = coupling(i, uncompressedIndex_j) * massInterp;

            const auto [it, inserted] = elementToIndex.try_emplace(interElem, ecswInter.size());

            if (inserted)
            {
                ecswInter.push_back({interElem, weightAlong_ij});
            }
            else
            {
                ecswInter[it->second].weight += weightAlong_ij;
            }
        }
    }

    return ECSW<cellType>(std::move(ecswInter));
}

template class ECSWInterpolator<CellType::LINE>;
template class ECSWInterpolator<CellType::TRIANGLE>;
template class ECSWInterpolator<CellType::QUADRILATERAL>;
