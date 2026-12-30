
#include "ROMutilities/Interpolator.hpp"
#include "Common/CustomErrors.hpp"

#include <cmath>
#include <algorithm>
#include <numeric>
#include <utility>
#include <vector>
#include <limits>

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

template <std::size_t paramDim>
TensorProductInterpolator<paramDim>::TensorProductInterpolator(const std::array<std::vector<double>, paramDim>& parameters)
:totNumParams_(1),
parameters_(parameters)
{
    std::size_t l(0);
    for (const auto& dimVector : parameters_)
    { 
        if (dimVector.size() < 2)
            throw VerboseError("At least two parameters per dimension are required for interpolation", __FILE__, __LINE__);

        for (std::size_t i(1); i < dimVector.size(); ++i)
        {
            if (dimVector[i-1] >= dimVector[i])
                throw VerboseError("Interpolation parameters of each dimension must be all distinct and sorted in ascending order", __FILE__, __LINE__);
        }

        if (totNumParams_ > std::numeric_limits<std::size_t>::max() / dimVector.size())
        {
            throw VerboseError("Too many interpolation parameters", __FILE__, __LINE__);
        }

        numParams_[l++] = dimVector.size();
        totNumParams_ *= dimVector.size();
    }
}

template <std::size_t paramDim>
std::array<std::size_t, paramDim> TensorProductInterpolator<paramDim>::getParamCoordinates(std::size_t j) const
{
    std::array<std::size_t, paramDim> output;
    for (std::size_t i(0); i < paramDim; ++i)
    {
        output[i] = j % numParams_[i];
        j /= numParams_[i];
    }

    return output;
}

template <std::size_t paramDim>
std::size_t TensorProductInterpolator<paramDim>::getCoordinatesParam(const std::array<std::size_t, paramDim>& k) const
{
    std::size_t flattenedID = 0;
    std::size_t stride = 1;

    for (std::size_t i = 0; i < paramDim; ++i)
    {
        flattenedID += k[i] * stride;
        stride *= numParams_[i];
    }

    return flattenedID;
}

template <std::size_t paramDim>
Eigen::VectorXd TensorProductInterpolator<paramDim>::interpolate(const std::vector<Eigen::VectorXd>& weights, const std::array<double, paramDim>& parameter) const
{
    for (std::size_t i(0); i < paramDim; ++i)
    {
        if (parameter[i] < parameters_[i].front() || parameter[i] > parameters_[i].back())
            throw VerboseError("Extrapolation is not permitted", __FILE__, __LINE__);
    }

    if (totNumParams_ != weights.size())
        throw VerboseError("The number of weights' vectors must match the number of parameters provided during initialization", __FILE__, __LINE__);

    Eigen::VectorXd output = weights[0] * basisFunction(getParamCoordinates(0), parameter);

    for (std::size_t i(1); i < totNumParams_; ++i)
    {
        if (output.size() != weights[i].size())
            throw VerboseError("Weights provided for interpolation have incompatible dimensions", __FILE__, __LINE__);

        output += weights[i] * basisFunction(getParamCoordinates(i), parameter);
    }

    return output;
}

template <std::size_t paramDim>
Eigen::MatrixXd TensorProductInterpolator<paramDim>::interpolate(const std::vector<Eigen::MatrixXd>& mats, const std::array<double, paramDim>& parameter) const
{
    for (std::size_t i(0); i < paramDim; ++i)
    {
        if (parameter[i] < parameters_[i].front() || parameter[i] > parameters_[i].back())
            throw VerboseError("Extrapolation is not permitted", __FILE__, __LINE__);
    }

    if (totNumParams_ != mats.size())
        throw VerboseError("The number of matrices must match the number of parameters provided during initialization", __FILE__, __LINE__);

    Eigen::MatrixXd output = mats[0] * basisFunction(getParamCoordinates(0), parameter);

    for (std::size_t i(1); i < mats.size(); ++i)
    {
        if (output.rows() != mats[i].rows() || output.cols() != mats[i].cols())
            throw VerboseError("Matrices provided for interpolation have incompatible dimensions", __FILE__, __LINE__);

        output += mats[i] * basisFunction(getParamCoordinates(i), parameter);
    }

    return output;
}

PiecewiseLinearInterpolator::PiecewiseLinearInterpolator(const std::array<std::vector<double>, 1>& parameters)
:TensorProductInterpolator<1>(parameters)
{}

PiecewiseLinearInterpolator::PiecewiseLinearInterpolator(const std::vector<double>& parameters)
:PiecewiseLinearInterpolator(std::array<std::vector<double>, 1>{parameters})
{}

double PiecewiseLinearInterpolator::basisFunction(const std::array<std::size_t, 1>& j, const std::array<double, 1>& evaluationParam) const
{
    const std::size_t i(j[0]);
    const double evalParam(evaluationParam[0]);

    if (i == parameters_[0].size() - 1 && evalParam == parameters_[0][i])
        return 1.0;

    std::size_t iMinus = i > 0 ? i-1 : i;
    std::size_t iPlus = i < parameters_[0].size() - 1 ? i + 1 : i;

    if (evalParam < parameters_[0][iMinus] || evalParam > parameters_[0][iPlus])
    {
        return 0.0;
    }
    else if (evalParam < parameters_[0][i])
    {
        return (evalParam - parameters_[0][i-1]) / (parameters_[0][i] - parameters_[0][i-1]);
    }
    else
    {
        return 1.0 - (evalParam - parameters_[0][i]) / (parameters_[0][i+1] - parameters_[0][i]);
    }
}

double PiecewiseLinearInterpolator::basisFunctionDerivative(
    const std::array<std::size_t, 1>& j,
    const std::array<double, 1>& evaluationParam,
    std::size_t var
) const
{
    const std::size_t i(j[0]);
    const double evalParam(evaluationParam[0]);

    if (i == parameters_[0].size() - 1 && evalParam == parameters_[0][i])
        return 1.0 / (parameters_[0][i] - parameters_[0][i-1]);
    
    std::size_t iMinus = i > 0 ? i-1 : i;
    std::size_t iPlus = i < parameters_[0].size() - 1 ? i + 1 : i;

    if (evalParam < parameters_[0][iMinus] || evalParam > parameters_[0][iPlus])
    {
        return 0.0;
    }
    else if (evalParam < parameters_[0][i])
    {
        return 1.0 / (parameters_[0][i] - parameters_[0][i-1]);
    }
    else
    {
        return - 1.0 / (parameters_[0][i+1] - parameters_[0][i]);
    }
}

Eigen::MatrixXd PiecewiseLinearInterpolator::penalizationMatrix() const
{
    Eigen::MatrixXd output = Eigen::MatrixXd::Zero(parameters_[0].size() - 2, parameters_[0].size());

    for (Eigen::Index i(0); i < parameters_[0].size() - 2; ++i)
    { 
        const double h_i = parameters_[0][i+1] - parameters_[0][i];
        const double h_iPlus1 = parameters_[0][i+2] - parameters_[0][i+1];
        const double scale = std::sqrt(2.0 / (h_i + h_iPlus1));

        output(i, i)     = scale / h_i;
        output(i, i + 1) = - scale * (1.0 / h_i + 1.0 / h_iPlus1);
        output(i, i + 2) = scale / h_iPlus1;
    }

    return output;
}

void computeGaussLegendreQuadrature(
    std::size_t nQuadraturePoints,
    double parameterCenter,
    double parameterScale,
    std::vector<double>& points,
    std::vector<double>& weights)
{
    if (nQuadraturePoints == 0)
        throw VerboseError("Quadrature order must be positive.", __FILE__, __LINE__);

    const Eigen::Index n = static_cast<Eigen::Index>(nQuadraturePoints);

    // Construct the symmetric Jacobi matrix.
    Eigen::MatrixXd J = Eigen::MatrixXd::Zero(n, n);

    for (Eigen::Index k = 1; k < n; ++k)
    {
        const double kd = static_cast<double>(k);
        const double beta = kd / std::sqrt(4.0 * kd * kd - 1.0);

        J(k - 1, k) = beta;
        J(k, k - 1) = beta;
    }

    // Compute eigenvalues and eigenvectors.
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(J);

    if (solver.info() != Eigen::Success)
        throw VerboseError("Gauss-Legendre eigendecomposition failed.", __FILE__, __LINE__);

    // Eigenvalues are the quadrature points.
    // Squared first-row eigenvector components give the weights.
    points.resize(nQuadraturePoints);
    weights.resize(nQuadraturePoints);

    const auto& eigenvalues = solver.eigenvalues();
    const auto& eigenvectors = solver.eigenvectors();

    for (Eigen::Index q = 0; q < n; ++q)
    {
        points[q] = parameterCenter + eigenvalues[q] / parameterScale;
        weights[q] = 2.0 * eigenvectors(0, q) * eigenvectors(0, q)
                     / parameterScale;
    }
}

template <std::size_t paramDim>
TensorLagrangeInterpolator<paramDim>::TensorLagrangeInterpolator(const std::array<std::vector<double>, paramDim>& parameters, bool clampToZero)
:TensorProductInterpolator<paramDim>(parameters),
clampToZero_(clampToZero),
totNumPoints_(1)
{
    for (std::size_t l(0); l < paramDim; ++l)
    {
        const auto& params = this->parameters_[l];

        parameterCenter_[l] = 0.5 * (params.front() + params.back());
        parameterScale_[l] = 2.0 / (params.back() - params.front());

        normalizedParameters_[l].resize(params.size());
        barycentricWeights_[l].resize(params.size());
        derivativeMatrix_[l].resize(params.size(), params.size());
        secondDerivativeMatrix_[l].resize(params.size(), params.size());

        std::vector<double> logBarycentricWeights(params.size(), 0.0);
        std::vector<int> signBarycentricWeights(params.size(), 1);

        for (std::size_t j(0); j < params.size(); ++j)
        {
            double x_j = (params[j] - parameterCenter_[l]) * parameterScale_[l];
            normalizedParameters_[l][j] = x_j;
            
            for (std::size_t m(0); m < params.size(); ++m)
            {
                if (m != j)
                {
                    double x_m = (params[m] - parameterCenter_[l]) * parameterScale_[l];
                    logBarycentricWeights[j] -= std::log(std::abs(x_j - x_m));
                    signBarycentricWeights[j] *= x_j > x_m ? 1 : -1;
                }
            }
        }

        double maxLogWeight = *std::max_element(logBarycentricWeights.begin(), logBarycentricWeights.end());
        
        for (std::size_t j(0); j < params.size(); ++j)
            barycentricWeights_[l][j] = signBarycentricWeights[j] * std::exp(logBarycentricWeights[j] - maxLogWeight);

        for (std::size_t k(0); k < params.size(); ++k)
        {
            for (std::size_t i(0); i < params.size(); ++i)
            {
                if (k == i)
                {
                    derivativeMatrix_[l](k, k) = 0.0;
                }
                else
                {
                    derivativeMatrix_[l](k, i) = barycentricWeights_[l][i] / (barycentricWeights_[l][k] * (normalizedParameters_[l][k] - normalizedParameters_[l][i]));
                }
            }
            derivativeMatrix_[l](k, k) = -derivativeMatrix_[l].row(k).sum();
        }

        secondDerivativeMatrix_[l] = derivativeMatrix_[l] * derivativeMatrix_[l];

        computeGaussLegendreQuadrature(params.size(), parameterCenter_[l], parameterScale_[l], GLpoints_[l], GLweights_[l]);

        numPoints_[l] = GLpoints_[l].size();
        totNumPoints_ *= numPoints_[l];
    }
}

template <std::size_t paramDim>
TensorLagrangeInterpolator<paramDim>::TensorLagrangeInterpolator(
    const std::vector<double>& parameters,
    bool clampToZero
) requires (paramDim == 1)
: TensorLagrangeInterpolator(
    std::array<std::vector<double>, 1>{parameters},
    clampToZero)
{}

template <std::size_t paramDim>
std::pair<double, std::array<double, paramDim>> TensorLagrangeInterpolator<paramDim>::getCubaturePoint(std::size_t q) const
{
    double weight = 1.0;
    std::array<double, paramDim> output;
    for (std::size_t i(0); i < paramDim; ++i)
    {
        const std::size_t qi = q % numPoints_[i];
        q /= numPoints_[i];

        weight *= GLweights_[i][qi];
        output[i] = GLpoints_[i][qi];
    }

    return {weight, output};
}


template <std::size_t paramDim>
double TensorLagrangeInterpolator<paramDim>::oneDimensionalBasisFunction(
    std::size_t l,
    std::size_t i,
    double evalParam
) const
{
    double normalizedEvalParam = (evalParam - parameterCenter_[l]) * parameterScale_[l];

    std::size_t closestNodeId = 0;
    double minDistance = std::abs(normalizedEvalParam - normalizedParameters_[l][0]);

    for (std::size_t j(1); j < this->parameters_[l].size(); ++j)
    {
        double delta = std::abs(normalizedEvalParam - normalizedParameters_[l][j]);
        if (delta < minDistance)
        {
            minDistance = delta;
            closestNodeId = j;
        }
    }

    if (normalizedEvalParam == normalizedParameters_[l][closestNodeId])
        return i == closestNodeId ? 1.0 : 0.0;

    double rFactorSum = 0.0;
    std::vector<double> rFactors(this->parameters_[l].size());
    for (std::size_t j(0); j < this->parameters_[l].size(); ++j)
    {
        if (j != closestNodeId)
        {
            rFactors[j] = barycentricWeights_[l][j] * (normalizedEvalParam - normalizedParameters_[l][closestNodeId])
                / (barycentricWeights_[l][closestNodeId] * (normalizedEvalParam - normalizedParameters_[l][j]));

            rFactorSum += rFactors[j];
        }
        else
        {
            rFactors[j] = 1.0;
        }
    }

    return rFactors[i] / (1 + rFactorSum);
}

template <std::size_t paramDim>
double TensorLagrangeInterpolator<paramDim>::basisFunction(const std::array<std::size_t, paramDim>& k, const std::array<double, paramDim>& evalParameter) const
{
    double output = 1.0;

    for (std::size_t l(0); l < paramDim; ++l)
    {
        const std::size_t i = k[l];
        const double evalParam = evalParameter[l];

        output *= oneDimensionalBasisFunction(l, i, evalParam);
    }

    return output;
}

template <std::size_t paramDim>
double TensorLagrangeInterpolator<paramDim>::basisFunctionDerivative(
    const std::array<std::size_t, paramDim>& j,
    const std::array<double, paramDim>& evalParameter,
    std::size_t variable
) const
{
    double output = 1.0;

    for (std::size_t l(0); l < paramDim; ++l)
    {
        const std::size_t i = j[l];
        const double evalParam = evalParameter[l];

        double factor;

        if (l == variable)
        {
            double sum = 0.0;

            for (std::size_t k(0); k < this->parameters_[l].size(); ++k)
            {
                sum += derivativeMatrix_[l](k, i) * oneDimensionalBasisFunction(l, k, evalParam);
            }

            factor = parameterScale_[l] * sum;
        }
        else
        {
            factor = oneDimensionalBasisFunction(l, i, evalParam);
        }

        output *= factor;
    }

    return output;
}

template <std::size_t paramDim>
double TensorLagrangeInterpolator<paramDim>::basisFunctionSecondDerivative(
    const std::array<std::size_t, paramDim>& j,
    const std::array<double, paramDim>& evalParameter,
    std::size_t var1,
    std::size_t var2
) const
{
    double output = 1.0;

    for (std::size_t l(0); l < paramDim; ++l)
    {
        const std::size_t i = j[l];
        const double evalParam = evalParameter[l];

        double factor;

        if ((l == var1 || l == var2) && var1 != var2)
        {
            double sum = 0.0;

            for (std::size_t k(0); k < this->parameters_[l].size(); ++k)
            {
                sum += derivativeMatrix_[l](k, i) * oneDimensionalBasisFunction(l, k, evalParam);
            }

            factor = parameterScale_[l] * sum;
        }
        else if ((l == var1 || l == var2) && var1 == var2)
        {
            double sum = 0.0;

            for (std::size_t k(0); k < this->parameters_[l].size(); ++k)
            {
                sum += secondDerivativeMatrix_[l](k, i) * oneDimensionalBasisFunction(l, k, evalParam);
            }

            factor = parameterScale_[l] * parameterScale_[l] * sum;
        }
        else
        {
            factor = oneDimensionalBasisFunction(l, i, evalParam);
        }

        output *= factor;
    }

    return output;
}

template <std::size_t paramDim>
Eigen::VectorXd TensorLagrangeInterpolator<paramDim>::interpolate(
    const std::vector<Eigen::VectorXd>& correctedWeights,
    const std::array<double, paramDim>& parameter
) const
{
    Eigen::VectorXd output = TensorProductInterpolator<paramDim>::interpolate(correctedWeights, parameter);

    if (clampToZero_)
    {
        // Finding left and right nodes corresponding to this parameter in each dimension
        std::array<std::size_t, paramDim> leftIndices;
        std::array<std::size_t, paramDim> rightIndices;
        for (std::size_t l(0); l < paramDim; ++l)
        {
            std::size_t left;
            std::size_t right;

            if (parameter[l] <= this->parameters_[l].front())
            {
                left = 0;
                right = left + 1;
            }
            else if (parameter[l] >= this->parameters_[l].back())
            {
                left = this->parameters_[l].size() - 2;
                right = left + 1;
            }
            else
            {
                auto it = std::upper_bound(this->parameters_[l].begin(), this->parameters_[l].end(), parameter[l]);

                right = std::distance(this->parameters_[l].begin(), it);
                left = right - 1;
            }

            leftIndices[l] = left;
            rightIndices[l] = right;
        }

        // Constructing the neighbors list for this parameter
        constexpr std::size_t numNeighbors = std::size_t(1) << paramDim; // numNeighbors = 2^paramDim;
        std::array<std::array<std::size_t, paramDim>, numNeighbors> neighbors;

        for (std::size_t neighbor = 0; neighbor < numNeighbors; ++neighbor)
        {
            std::size_t combinations = neighbor;

            for (std::size_t k = 0; k < paramDim; ++k)
            {
                if (combinations % 2 == 0)
                    neighbors[neighbor][k] = leftIndices[k];
                else
                    neighbors[neighbor][k] = rightIndices[k];

                combinations /= 2;
            }
        }


        for (Eigen::Index i(0); i < output.size(); ++i)
        {
            bool zeroAtAllNeighbors = true;

            for (const auto& coord : neighbors)
            {
                std::size_t flattenedID = this->getCoordinatesParam(coord);
                if (correctedWeights[flattenedID](i) != 0.0)
                {
                    zeroAtAllNeighbors = false;
                    break;
                }
            }

            if (output(i) < 0.0 || zeroAtAllNeighbors)
                output(i) = 0.0;
        }
    }

    return output;
}

template <std::size_t paramDim>
Eigen::MatrixXd TensorLagrangeInterpolator<paramDim>::penalizationMatrix() const
{
    std::size_t numSecondDerivatives = (paramDim * (paramDim + 1)) / 2;

    Eigen::MatrixXd outputMatrix(totNumPoints_ * numSecondDerivatives, this->totNumParams_);

    const double sqrt2 = std::sqrt(2.0);

    for (std::size_t j(0); j < this->totNumParams_; ++j)
    {
        const std::array<std::size_t, paramDim> i = this->getParamCoordinates(j);
    
        for (std::size_t q(0); q < totNumPoints_; ++q)
        {
            const auto cubatureData = getCubaturePoint(q);
            const double weight_q = std::sqrt(cubatureData.first);
            const std::array<double, paramDim> x_q = cubatureData.second;

            std::size_t k(0);
            for (std::size_t var1(0); var1 < paramDim; ++var1)
            {
                for (std::size_t var2(0); var2 <= var1; ++var2)
                {
                    if (var1 == var2)
                    {
                        outputMatrix(q * numSecondDerivatives + k, j) = weight_q * basisFunctionSecondDerivative(i, x_q, var1, var2);
                    }
                    else
                    {
                        outputMatrix(q * numSecondDerivatives  + k, j) = sqrt2 * weight_q * basisFunctionSecondDerivative(i, x_q, var1, var2);
                    }
                    ++k;
                }
            }
        }
    }

    return outputMatrix;
}

template class TensorProductInterpolator<1>;
template class TensorProductInterpolator<2>;
template class TensorProductInterpolator<3>;
template class TensorProductInterpolator<4>;
template class TensorProductInterpolator<5>;
template class TensorProductInterpolator<6>;
template class TensorProductInterpolator<7>;
template class TensorProductInterpolator<8>;
template class TensorProductInterpolator<9>;
template class TensorProductInterpolator<10>;
template class TensorProductInterpolator<11>;
template class TensorProductInterpolator<12>;
template class TensorProductInterpolator<13>;
template class TensorProductInterpolator<14>;
template class TensorProductInterpolator<15>;
template class TensorProductInterpolator<16>;
template class TensorProductInterpolator<17>;
template class TensorProductInterpolator<18>;
template class TensorProductInterpolator<19>;
template class TensorProductInterpolator<20>;
template class TensorProductInterpolator<21>;
template class TensorProductInterpolator<22>;
template class TensorProductInterpolator<23>;
template class TensorProductInterpolator<24>;
template class TensorProductInterpolator<25>;
template class TensorProductInterpolator<26>;
template class TensorProductInterpolator<27>;
template class TensorProductInterpolator<28>;
template class TensorProductInterpolator<29>;
template class TensorProductInterpolator<30>;
template class TensorProductInterpolator<31>;
template class TensorProductInterpolator<32>;

template class TensorLagrangeInterpolator<1>;
template class TensorLagrangeInterpolator<2>;
template class TensorLagrangeInterpolator<3>;
template class TensorLagrangeInterpolator<4>;
template class TensorLagrangeInterpolator<5>;
template class TensorLagrangeInterpolator<6>;
template class TensorLagrangeInterpolator<7>;
template class TensorLagrangeInterpolator<8>;
template class TensorLagrangeInterpolator<9>;
template class TensorLagrangeInterpolator<10>;
template class TensorLagrangeInterpolator<11>;
template class TensorLagrangeInterpolator<12>;
template class TensorLagrangeInterpolator<13>;
template class TensorLagrangeInterpolator<14>;
template class TensorLagrangeInterpolator<15>;
template class TensorLagrangeInterpolator<16>;
template class TensorLagrangeInterpolator<17>;
template class TensorLagrangeInterpolator<18>;
template class TensorLagrangeInterpolator<19>;
template class TensorLagrangeInterpolator<20>;
template class TensorLagrangeInterpolator<21>;
template class TensorLagrangeInterpolator<22>;
template class TensorLagrangeInterpolator<23>;
template class TensorLagrangeInterpolator<24>;
template class TensorLagrangeInterpolator<25>;
template class TensorLagrangeInterpolator<26>;
template class TensorLagrangeInterpolator<27>;
template class TensorLagrangeInterpolator<28>;
template class TensorLagrangeInterpolator<29>;
template class TensorLagrangeInterpolator<30>;
template class TensorLagrangeInterpolator<31>;
template class TensorLagrangeInterpolator<32>;