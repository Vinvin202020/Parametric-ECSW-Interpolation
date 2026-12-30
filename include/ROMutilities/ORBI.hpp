#pragma once

#include <vector>
#include <array>
#include <limits>

#include "ROMutilities/Interpolator.hpp"
#include "ROMutilities/ReducedBasis.hpp"

#include <Eigen/Dense>

template <std::size_t paramDim>
class ORBI
{
    private:
        bool verbose_;

        double svdTolerance_;
        double logMTolerance_;

        std::size_t refID_;

        const TensorProductInterpolator<paramDim>& interpolator_;

        Eigen::MatrixXd W_; //Common space basis

        Eigen::MatrixXd Y_ref_; //Reference POD-basis expressed in the common space basis

        std::vector<Eigen::MatrixXd> A_; //List of the points in the tangent spaces

        Eigen::Index computeFullSpaceBasis(const std::vector<ReducedBasis>& basisToInterpolate);

        Eigen::MatrixXd computeNullSpaceBasis(const Eigen::MatrixXd& Y) const;

        Eigen::VectorXd computeFlippingVector(
            const Eigen::MatrixXd& Y_0,
            const Eigen::MatrixXd& Y_1,
            const Eigen::MatrixXd& Y_0_h,
            const Eigen::MatrixXd& Y_1_perp_Q
        ) const;


        Eigen::MatrixXd computeSkewSymmetricLog(const Eigen::MatrixXd& Q) const;

        std::size_t computeMedoidReferenceID(
            const std::vector<ReducedBasis>& basisToInterpolate,
            const Eigen::Index r
        );

    public:
        ORBI(
            const std::vector<ReducedBasis>& basisToInterpolate,
            const TensorProductInterpolator<paramDim>& interpolator,
            std::size_t refID = std::numeric_limits<std::size_t>::max(),
            double svdTolerance = 1e-12,
            double logMTolerance = 1e-8,
            bool verbose_ = true
        );

        ReducedBasis getInterpolatedBasis(const std::array<double, paramDim>& evalParameter) const;

        ReducedBasis getInterpolatedBasis(
            double evalParameter
        ) const requires (paramDim == 1)
        {
            return getInterpolatedBasis(std::array<double, 1>{evalParameter});
        }
};