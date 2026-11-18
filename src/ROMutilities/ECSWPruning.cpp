#include <algorithm>
#include <utility>
#include <iostream>

#include "ROMutilities/ECSWPruning.hpp"

template <CellType cellType>
ECSWPruner<cellType>::ECSWPruner(const ECSW<cellType>& globalECSW, bool verbose)
:nSubspace(globalECSW.getNumSubspace()),
verbose(verbose)
{
    restrictedTrainingMatrices = globalECSW.getRestrictedTrainingMatrices();

    const auto& ecsw_elems = globalECSW.getElementWeights();

    m0 = static_cast<Eigen::Index>(ecsw_elems.size());

    Eigen::VectorXd w_0(m0);

    for (Eigen::Index k(0); k < m0; ++k)
    {
        activeSet.insert(k);
        activeSetToElem.emplace(k, ecsw_elems[static_cast<std::size_t>(k)].element);
        w_0(k) = ecsw_elems[static_cast<std::size_t>(k)].weight;
    }

    restrictedTargetVectors.resize(nSubspace);
    restrictedTargetVectorNorms.resize(nSubspace);
    adaptiveWeights.resize(m0, nSubspace);

    for (std::size_t k(0); k < nSubspace; ++k)
    {
        std::cout << "Train mats size : " << restrictedTrainingMatrices[k].rows() << " X " << restrictedTrainingMatrices[k].cols() << std::endl;
        restrictedTargetVectors[k] = restrictedTrainingMatrices[k] * w_0;
        restrictedTargetVectorNorms[k] = restrictedTargetVectors[k].norm();
        adaptiveWeights.col(static_cast<Eigen::Index>(k)) = w_0;
    }
}

template <CellType cellType>
std::pair<std::vector<std::size_t>, Eigen::MatrixXd> ECSWPruner<cellType>::constructOutput() const
{
    std::vector<std::size_t> elems(activeSet.size());

    std::size_t k(0);
    for (const auto& activeID : activeSet)
    {
        elems[k] = activeSetToElem.at(activeID);
        ++k;
    }

    std::vector<Eigen::Index> rowIndices(activeSet.begin(), activeSet.end());

    return {elems, adaptiveWeights(rowIndices, Eigen::placeholders::all)};
}

template <CellType cellType>
std::optional<std::pair<std::vector<Eigen::VectorXd>, double>> ECSWPruner<cellType>::pruneStep(Eigen::Index candidateElem)
{
    bool enforce = false;

    std::vector<std::vector<Eigen::Index>> freeSets(nSubspace);
    std::vector<Eigen::VectorXd> updatedWeights(nSubspace);
    std::vector<Eigen::MatrixXd> nullSpaces(nSubspace);
 
    for (std::size_t j(0); j < nSubspace; ++j)
    {
        auto& free = freeSets[j];

        free.assign(activeSet.begin(), activeSet.end());
        updatedWeights[j] = adaptiveWeights.col(static_cast<Eigen::Index>(j));

        auto it = std::find(free.begin(), free.end(), candidateElem);

        if (it != free.end())
            free.erase(it);

        updatedWeights[j](candidateElem) = 0.0;
    }

    std::vector<bool> wasClamped(nSubspace, true);

    while (true)
    {
        for (std::size_t j(0); j < nSubspace; ++j)
        {
            if (wasClamped[j])
            {
                const auto restrictedG = restrictedTrainingMatrices[j](Eigen::placeholders::all, freeSets[j]);

                Eigen::JacobiSVD<Eigen::MatrixXd> svd(restrictedG, Eigen::ComputeThinU | Eigen::ComputeFullV);

                Eigen::Index r_j = svd.rank();

                auto restrictedWeights = updatedWeights[j](freeSets[j]);

                restrictedWeights +=
                    svd.matrixV().leftCols(r_j) * (svd.singularValues().head(r_j).cwiseInverse().asDiagonal()
                    * (svd.matrixU().leftCols(r_j).transpose()
                    * (restrictedTargetVectors[j] - restrictedG
                    * restrictedWeights)));
                
                double relativeResidual = (restrictedG * restrictedWeights - restrictedTargetVectors[j]).norm() / restrictedTargetVectorNorms[j];

                std::cout << "Rel Residual : " << relativeResidual << std::endl;

                if (relativeResidual > 5e-4)
                {
                    return std::nullopt;
                }

                Eigen::Index nullSpaceSize = freeSets[j].size() - r_j;

                if (nullSpaceSize > 0)
                {
                    nullSpaces[j] = svd.matrixV().rightCols(nullSpaceSize);
                }
                else
                {
                    nullSpaces[j].resize(freeSets[j].size(), 0);
                }

                if (updatedWeights[j].minCoeff() < -1e-14)
                    enforce = true;
            }
        }

        if (!enforce)
        {
            double energy = 0.0;

            for (std::size_t j = 0; j < nSubspace; ++j)
            {
                const auto oldWeights = adaptiveWeights.col(static_cast<Eigen::Index>(j));

                energy +=
                    (updatedWeights[j] - oldWeights).squaredNorm()
                    / oldWeights.squaredNorm();
            }

            return std::make_pair(updatedWeights, energy);
        }

        enforce = false;

        for (std::size_t j(0); j < nSubspace; ++j)
        {
            if (wasClamped[j])
            {
                auto restrictedWeights = updatedWeights[j](freeSets[j]);

                const auto referenceWeights = adaptiveWeights.col(static_cast<Eigen::Index>(j))(freeSets[j]);

                restrictedWeights +=
                    nullSpaces[j] *
                    (nullSpaces[j].transpose() *
                    (referenceWeights - restrictedWeights));

                if (updatedWeights[j].minCoeff() < -1e-14)
                    enforce = true;
            }
        }

        if (!enforce)
        {
            double energy = 0.0;

            for (std::size_t j = 0; j < nSubspace; ++j)
            {
                const auto oldWeights = adaptiveWeights.col(static_cast<Eigen::Index>(j));

                energy +=
                    (updatedWeights[j] - oldWeights).squaredNorm()
                    / oldWeights.squaredNorm();
            }

            return std::make_pair(updatedWeights, energy);
        }
        else
        {
            for (std::size_t j(0); j < nSubspace; ++j)
            {
                wasClamped[j] = false;

                auto& free = freeSets[j];

                for (auto it = free.begin(); it != free.end(); )
                {
                    const Eigen::Index id = *it;

                    if (updatedWeights[j](id) < 0.0)
                    {
                        updatedWeights[j](id) = 0.0;
                        it = free.erase(it);
                        wasClamped[j] = true;
                    }
                    else
                    {
                        ++it;
                    }
                }
            }
        }
    }
}

template <CellType cellType>
bool ECSWPruner<cellType>::pruneSweep(std::size_t nTryPerRemoval)
{
    std::vector<Eigen::Index> sortedIds(activeSet.begin(), activeSet.end());

    std::sort(sortedIds.begin(), sortedIds.end(),
        [&](Eigen::Index a, Eigen::Index b)
        {
            return adaptiveWeights.row(a).mean() < adaptiveWeights.row(b).mean();
        });

    std::vector<Eigen::Index> candidates;
    std::vector<std::vector<Eigen::VectorXd>> candidatesWeights;
    std::vector<double> candidatesEnergy;
    
    std::size_t stepCounter = 0;

    while (stepCounter < 3 * nTryPerRemoval && candidates.size() < nTryPerRemoval)
    {
        Eigen::Index p = sortedIds[stepCounter];

        if (auto result = pruneStep(p))
        {
            auto& [stepWeights, stepEnergy] = *result;

            candidates.push_back(p);
            candidatesWeights.push_back(std::move(stepWeights));
            candidatesEnergy.push_back(stepEnergy);
            if (verbose)
            {
                std::cout << "Succesfull remove attempt of candidate " << p << ". Resulting energy : " << stepEnergy << std::endl;
            }
        }
        else if (verbose)
        {
            std::cout << "Unsuccesfull remove attempt of candidate " << p << std::endl;
        }

        ++stepCounter;
    }

    if (candidates.size() == 0)
    {
        return false;
    }
    else
    {
        double minEnergy = candidatesEnergy[0];
        std::size_t argMin = 0;

        for (std::size_t k(1); k < candidates.size(); ++k)
        {
            if (candidatesEnergy[k] < minEnergy)
            {
                argMin = k;
                minEnergy = candidatesEnergy[k];
            }
        }

        activeSet.erase(candidates[argMin]);

        std::vector<Eigen::Index> remainingIds(activeSet.begin(), activeSet.end());

        for (std::size_t k(0); k < nSubspace; ++k)
        {
            adaptiveWeights(remainingIds, static_cast<Eigen::Index>(k)) = candidatesWeights[argMin][k](remainingIds);
        }

        return true;
    }
}


template <CellType cellType>
std::pair<std::vector<std::size_t>, Eigen::MatrixXd> ECSWPruner<cellType>::pruneECSW(std::size_t nTryPerRemoval)
{
    bool feasable = true;

    while (feasable)
    {
        feasable = pruneSweep(nTryPerRemoval);

        if (verbose && feasable)
        {
            std::cout << "Succesfully removed an element. Current ECSW size : " << activeSet.size() << std::endl;
        }
    }

    return constructOutput();
}



template class ECSWPruner<CellType::LINE>;
template class ECSWPruner<CellType::TRIANGLE>;
template class ECSWPruner<CellType::QUADRILATERAL>;