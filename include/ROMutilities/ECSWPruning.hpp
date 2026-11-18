#pragma once

#include <set>
#include <map>
#include <utility>
#include <optional>

#include <mesh/cells.hpp>
#include "ECSW/ECSW.hpp"

#include <Eigen/Dense>

template <CellType cellType>
class ECSWPruner
{
    private:
        bool verbose;
        std::size_t nSubspace; //Number of blocks in the global ECSW training
        Eigen::Index m0; //Store ecsw.size()
        std::set<Eigen::Index> activeSet; // Local indices between 0 and ecsw.size() - 1
        std::map<Eigen::Index, std::size_t> activeSetToElem; // Maps local indices to elements

        Eigen::MatrixXd adaptiveWeights;

        std::vector<Eigen::MatrixXd> restrictedTrainingMatrices;
        std::vector<Eigen::VectorXd> restrictedTargetVectors;
        std::vector<double> restrictedTargetVectorNorms;

        std::optional<std::pair<std::vector<Eigen::VectorXd>, double>> pruneStep(Eigen::Index candidateElem);

        bool pruneSweep(std::size_t nTryPerRemoval);

        std::pair<std::vector<std::size_t>, Eigen::MatrixXd> constructOutput() const;

    public:
        ECSWPruner(const ECSW<cellType>& globalECSW, bool verbose = false);

        std::pair<std::vector<std::size_t>, Eigen::MatrixXd> pruneECSW(std::size_t nTryPerRemoval = 3);
};