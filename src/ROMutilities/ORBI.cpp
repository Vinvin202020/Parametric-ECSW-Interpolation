#include "ROMutilities/ORBI.hpp"
#include "Common/CustomErrors.hpp"

#include <vector>
#include <array>
#include <iostream>
#include <algorithm>
#include <cmath>
#include <limits>

#include <unsupported/Eigen/MatrixFunctions> // Matrix logarithm and exponential
#include <Eigen/SVD>
#include <Eigen/LU>
#include <Eigen/QR>

template <std::size_t paramDim>
Eigen::MatrixXd ORBI<paramDim>::computeNullSpaceBasis(const Eigen::MatrixXd& Y) const
{
    Eigen::HouseholderQR<Eigen::MatrixXd> qr(Y);

    Eigen::MatrixXd Q =
        qr.householderQ() *
        Eigen::MatrixXd::Identity(W_.cols(), W_.cols());

    return Q.rightCols(W_.cols() - Y.cols());
}

template <std::size_t paramDim>
Eigen::VectorXd ORBI<paramDim>::computeFlippingVector(
    const Eigen::MatrixXd& Y_0,
    const Eigen::MatrixXd& Y_1,
    const Eigen::MatrixXd& Y_0_h,
    const Eigen::MatrixXd& Y_1_perp_Q
) const
{
    Eigen::VectorXd flippingVector = Eigen::VectorXd::Ones(Y_1.cols());

    Eigen::VectorXd cosAngles(Y_1.cols());

    for (Eigen::Index i(0); i < Y_1.cols(); ++i)
    {
        cosAngles(i) = Y_0.col(i).dot(Y_1.col(i));
        if (cosAngles(i) < 0.0)
        {
            flippingVector(i) = -1.0;
            cosAngles(i) *= -1.0;
        }
    }

    Eigen::MatrixXd Y_1_h(Y_1.rows(), Y_1.cols() + Y_1_perp_Q.cols());
    Y_1_h << Y_1.array().rowwise() * flippingVector.transpose().array(), Y_1_perp_Q;

    if ((Y_1_h * Y_0_h.transpose()).determinant() < 0.0)
    {
        Eigen::Index argminCosAngle = -1;
        cosAngles.minCoeff(&argminCosAngle);
        flippingVector(argminCosAngle) *= -1.0;
    }

    return flippingVector;
}

template <std::size_t paramDim>
Eigen::MatrixXd ORBI<paramDim>::computeSkewSymmetricLog(const Eigen::MatrixXd& Q) const
{
    Eigen::MatrixXd A = Q.log();
    A = 0.5 * (A - A.transpose());

    const double reconstructionError =
        (A.exp() - Q).norm() / std::max(1.0, Q.norm());

    if (verbose_)
    {
        const Eigen::MatrixXd I =
            Eigen::MatrixXd::Identity(Q.rows(), Q.cols());

        const double skewError =
            (A + A.transpose()).norm() / std::max(1.0, A.norm());

        const double orthogonalityError =
            (Q.transpose() * Q - I).norm();

        std::cout << "Matrix logarithm errors: skew-error = " << skewError
                  << "; reconstruction-error = " << reconstructionError
                  << "; orthogonality-error = " << orthogonalityError << std::endl;
    }

    if (reconstructionError > logMTolerance_)
    {
        std::cout << "[WARNING] matrix logarithm with high reconstruction error detected during ORBI initialization."  << std::endl
                  << "Probable cause: angle near 180 degrees in the rotation matrix." << std::endl;
    }

    return A;
}

template <std::size_t paramDim>
ReducedBasis ORBI<paramDim>::getInterpolatedBasis(const std::array<double, paramDim>& evalParameter) const
{
    Eigen::MatrixXd A = interpolator_.interpolate(A_, evalParameter);
    A = 0.5 * (A - A.transpose());

    return ReducedBasis(W_ * A.exp() * Y_ref_);
}

template <std::size_t paramDim>
Eigen::Index ORBI<paramDim>::computeFullSpaceBasis(const std::vector<ReducedBasis>& basisToInterpolate)
{
    if (basisToInterpolate.size() < 2)
        throw VerboseError("At least two reduced basis are required for ORBI to interpolate", __FILE__, __LINE__);

    const Eigen::Index n =
        basisToInterpolate[0].matrix().rows();

    Eigen::Index r =
        basisToInterpolate[0].matrix().cols();

    for (const auto& basis : basisToInterpolate)
    {
        if (basis.matrix().rows() != n)
            throw VerboseError("Incompatible basis dimensions", __FILE__, __LINE__);

        if (r > basis.matrix().cols())
            r = basis.matrix().cols();
    }

    Eigen::MatrixXd X_stack_(n, r * basisToInterpolate.size());

    Eigen::Index offset(0);

    Eigen::Index i(0);
    for (const auto& basis : basisToInterpolate)
    {
        if (verbose_ && basis.matrix().cols() > r)
        {
            std::cout << "Truncation of basis " << i << " columns from " << basis.matrix().cols() << " to " << r << "." << std::endl;
        }

        X_stack_.middleCols(offset, r) = basis.matrix().leftCols(r);
        
        offset+= r;
        ++i;
    }

    Eigen::JacobiSVD<Eigen::MatrixXd> svd(X_stack_, Eigen::ComputeThinU);

    svd.setThreshold(svdTolerance_);

    const Eigen::Index rank = svd.rank();

    if (rank < r)
        throw VerboseError("Numerical rank of the common space is smaller than the truncated basis rank", __FILE__, __LINE__);

    W_ = svd.matrixU().leftCols(rank);

    return r;
}

template <std::size_t paramDim>
std::size_t ORBI<paramDim>::computeMedoidReferenceID(
    const std::vector<ReducedBasis>& basisToInterpolate,
    const Eigen::Index r
)
{
    std::vector<double> distanceSums(basisToInterpolate.size(), 0.0);

    for (std::size_t i = 0; i < basisToInterpolate.size(); ++i)
    {
        const Eigen::MatrixXd Xi =
            basisToInterpolate[i].matrix().leftCols(r);

        for (std::size_t j = i + 1; j < basisToInterpolate.size(); ++j)
        {
            const Eigen::MatrixXd Xj =
                basisToInterpolate[j].matrix().leftCols(r);

            const Eigen::MatrixXd overlap = Xi.transpose() * Xj;

            const double squaredDistance =
                2.0 * r - 2.0 * overlap.squaredNorm();

            const double distance =
                std::sqrt(std::max(0.0, squaredDistance));

            distanceSums[i] += distance;
            distanceSums[j] += distance;
        }
    }

    return static_cast<std::size_t>(
        std::distance(
            distanceSums.begin(),
            std::min_element(distanceSums.begin(), distanceSums.end())
        )
    );
}

template <std::size_t paramDim>
ORBI<paramDim>::ORBI(
    const std::vector<ReducedBasis>& basisToInterpolate,
    const TensorProductInterpolator<paramDim>& interpolator,
    std::size_t refID,
    double svdTolerance,
    double logMTolerance,
    bool verbose
):
verbose_(verbose),
svdTolerance_(svdTolerance),
logMTolerance_(logMTolerance),
refID_(refID),
interpolator_(interpolator)
{
    if (basisToInterpolate.size() != interpolator_.getNumParams())
        throw VerboseError("Number of reduced bases does not match the parameter grid", __FILE__, __LINE__);

    const Eigen::Index r = computeFullSpaceBasis(basisToInterpolate);

    if (refID_ == std::numeric_limits<std::size_t>::max())
    {
        refID_ = computeMedoidReferenceID(basisToInterpolate, r);

        if (verbose_)
        {
            std::cout << "Selected reference ID based on medoid: " << refID_ << std::endl;
        }
    }

    if (refID_ >= basisToInterpolate.size())
        throw VerboseError("Invalid reference basis index", __FILE__, __LINE__);

    Y_ref_ = W_.transpose() * basisToInterpolate[refID_].matrix().leftCols(r);
    Eigen::MatrixXd Y_ref_perp = computeNullSpaceBasis(Y_ref_);

    A_.resize(basisToInterpolate.size());

    for (std::size_t i(0); i < basisToInterpolate.size(); ++i)
    {
        if (i == refID_)
        {
            A_[i] = Eigen::MatrixXd::Zero(Y_ref_.rows(), Y_ref_.rows());
        }
        else
        {
            Eigen::MatrixXd Y_i = W_.transpose() * basisToInterpolate[i].matrix().leftCols(r);
            Eigen::MatrixXd Y_i_perp = computeNullSpaceBasis(Y_i);

            Eigen::JacobiSVD<Eigen::MatrixXd> svd2(Y_ref_perp.transpose() * Y_i_perp, Eigen::ComputeThinU|Eigen::ComputeThinV);

            Eigen::MatrixXd Y_ref_P = Y_ref_perp * svd2.matrixU();

            Eigen::MatrixXd Y_i_Q = Y_i_perp * svd2.matrixV();

            Eigen::MatrixXd Y_ref_h(Y_ref_.rows(), Y_ref_.cols() + Y_ref_P.cols());
            Y_ref_h << Y_ref_, Y_ref_P;

            Eigen::VectorXd flippingVector = computeFlippingVector(Y_ref_, Y_i, Y_ref_h, Y_i_Q);

            Eigen::MatrixXd Y_i_h(Y_i.rows(), Y_i.cols() + Y_i_Q.cols());
            Y_i_h << Y_i.array().rowwise() * flippingVector.transpose().array(), Y_i_Q;

            Eigen::MatrixXd rotationMat = Y_i_h * Y_ref_h.transpose();

            A_[i] = computeSkewSymmetricLog(rotationMat);           
        }
    }
}

template class ORBI<1>;
template class ORBI<2>;
template class ORBI<3>;
template class ORBI<4>;
template class ORBI<5>;
template class ORBI<6>;
template class ORBI<7>;
template class ORBI<8>;
template class ORBI<9>;
template class ORBI<10>;
template class ORBI<11>;
template class ORBI<12>;
template class ORBI<13>;
template class ORBI<14>;
template class ORBI<15>;
template class ORBI<16>;
template class ORBI<17>;
template class ORBI<18>;
template class ORBI<19>;
template class ORBI<20>;
template class ORBI<21>;
template class ORBI<22>;
template class ORBI<23>;
template class ORBI<24>;
template class ORBI<25>;
template class ORBI<26>;
template class ORBI<27>;
template class ORBI<28>;
template class ORBI<29>;
template class ORBI<30>;
template class ORBI<31>;
template class ORBI<32>;
