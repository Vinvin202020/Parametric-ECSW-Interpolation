#pragma once

#include <vector>
#include <utility>

#include <mesh/cells.hpp>
#include <ECSW/ECSW.hpp>
#include <ROMutilities/Sinkhorn.hpp>
#include <FiniteElementSpace/ElementGeometry.hpp>

#include <Eigen/Dense>

template <CellType cellType>
class ECSWInterpolator
{
    private:
        Eigen::MatrixXd coupling;
        
        std::vector<std::vector<std::pair<std::size_t, std::vector<std::pair<double, std::size_t>>>>> trajectories;

        double massRef;
        double massTarget;

        bool computed = false;

    public:
        void setup(
            OTSolver& OT_Solver,
            const ElementGeometry<cellType>& geom,
            const ECSW<cellType>& ref,
            const ECSW<cellType>& target
        );

        ECSW<cellType> computeInterpolant(double interpolantParameter) const;
};