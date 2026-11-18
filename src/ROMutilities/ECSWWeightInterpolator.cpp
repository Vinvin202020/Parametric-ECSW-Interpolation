
#include "ROMutilities/ECSWWeightInterpolator.hpp"
#include "Common/CustomErrors.hpp"

#include <cmath>
#include <algorithm>
#include <numeric>
#include <utility>
#include <optional>

// Workaround for Boost's unqualified isnan calls.
// This does not propagate to other translation units.
using std::isnan;

#include <boost/math/interpolators/pchip.hpp>

std::vector<std::size_t> ECSWWeightInterpolator::sortParameters(const std::vector<double>& parameters)
{
    if (parameters.size() < 2)
        throw VerboseError(
            "WeightInterpolator: At least two parameter points are required", __FILE__, __LINE__
        );

    sortedParameters.resize(parameters.size());

    // Sort indices according to parameter values.
    std::vector<std::size_t> indices(parameters.size());
    std::iota(indices.begin(), indices.end(), 0);

    std::sort(indices.begin(), indices.end(),
        [&](std::size_t i, std::size_t j)
        {
            return parameters[i] < parameters[j];
        });

    for (std::size_t i = 0; i < indices.size(); ++i)
    {
        const std::size_t idx = indices[i];

        if (!std::isfinite(parameters[idx]))
            throw VerboseError(
                "WeightInterpolator: parameters must be finite", __FILE__, __LINE__);

        if (i > 0 && parameters[idx] == sortedParameters[i - 1])
            throw VerboseError(
                "WeightInterpolator: duplicate parameter values", __FILE__, __LINE__);

        sortedParameters[i] = parameters[idx];
    }

    return indices;
};

void PiecewiseLinearInterp::fit(
    const std::vector<double>& parameters,
    const std::vector<Eigen::VectorXd>& weights)
{
    if (parameters.size() != weights.size())
        throw VerboseError(
            "PiecewiseLinearInterp: Number of parameter points and weight vectors differ",
            __FILE__, __LINE__);

    const auto indices = ECSWWeightInterpolator::sortParameters(parameters);

    const Eigen::Index weightSize = weights[indices[0]].size();

    std::vector<Eigen::VectorXd> newWeights;
    newWeights.reserve(indices.size());

    for (const std::size_t idx : indices)
    {
        if (weights[idx].size() != weightSize)
            throw VerboseError(
                "PiecewiseLinearInterp: All weight vectors must have the same size",
                __FILE__, __LINE__);

        newWeights.push_back(weights[idx]);
    }

    weights_.swap(newWeights);
}

void PiecewiseLinearInterp::fit(
    const std::vector<double>& parameters,
    std::vector<Eigen::VectorXd>&& weights)
{
    if (parameters.size() != weights.size())
        throw VerboseError(
            "PiecewiseLinearInterp: Number of parameter points and weight vectors differ",
            __FILE__, __LINE__);

    const auto indices = ECSWWeightInterpolator::sortParameters(parameters);

    const Eigen::Index weightSize = weights[indices[0]].size();

    std::vector<Eigen::VectorXd> newWeights;
    newWeights.reserve(indices.size());

    for (const std::size_t idx : indices)
    {
        if (weights[idx].size() != weightSize)
            throw VerboseError(
                "PiecewiseLinearInterp: All weight vectors must have the same size",
                __FILE__, __LINE__);

        newWeights.push_back(std::move(weights[idx]));
    }

    weights_.swap(newWeights);
}

Eigen::VectorXd PiecewiseLinearInterp::evaluate(double parameter) const
{
    if (sortedParameters.empty())
        throw VerboseError(
            "PiecewiseLinearInterp: interpolator has not been fitted", __FILE__, __LINE__);

    if (!std::isfinite(parameter))
        throw VerboseError(
            "PiecewiseLinearInterp: evaluation parameter must be finite", __FILE__, __LINE__);

    // Constant extrapolation outside the interpolation interval.
    if (parameter <= sortedParameters.front())
        return weights_.front();

    if (parameter >= sortedParameters.back())
        return weights_.back();

    // Find the first interpolation point strictly greater than parameter.
    const auto upper = std::upper_bound(
        sortedParameters.begin(), sortedParameters.end(), parameter);

    const std::size_t i =
        static_cast<std::size_t>(std::distance(sortedParameters.begin(), upper) - 1);

    const double alpha =
        (parameter - sortedParameters[i]) /
        (sortedParameters[i + 1] - sortedParameters[i]);

    return (1.0 - alpha) * weights_[i] + alpha * weights_[i + 1];
}

class PCHIP::Impl
{
public:
    using PCHIPInstance =
        boost::math::interpolators::pchip<std::vector<double>>;

    std::vector<PCHIPInstance> interpolators;

    std::optional<PCHIPInstance> totalMassInterpolator;
};

// Constructors and destructor must be defined where Impl is complete.
PCHIP::PCHIP()
    : impl(std::make_unique<Impl>())
{}

PCHIP::~PCHIP() = default;

PCHIP::PCHIP(PCHIP&&) noexcept = default;

PCHIP& PCHIP::operator=(PCHIP&&) noexcept = default;


void PCHIP::fit(
    const std::vector<double>& parameters,
    const std::vector<Eigen::VectorXd>& weights)
{
    if (parameters.size() != weights.size())
        throw VerboseError(
            "PCHIP: Number of parameter points and weight vectors differ",
            __FILE__, __LINE__);

    const auto indices = ECSWWeightInterpolator::sortParameters(parameters);

    const Eigen::Index numElements = weights[indices[0]].size();

    std::vector<double> sortedMasses(indices.size());

    for (std::size_t i = 0; i < indices.size(); ++i)
    {
        const auto& w = weights[indices[i]];

        if (w.size() != numElements)
            throw VerboseError(
                "PCHIP: Weight vectors have inconsistent dimensions",
                __FILE__, __LINE__);

        if (!w.allFinite())
            throw VerboseError(
                "PCHIP: Weight vectors must contain finite values",
                __FILE__, __LINE__);

        sortedMasses[i] = w.sum();

        if (!(sortedMasses[i] > 0.0))
            throw VerboseError(
                "PCHIP: Total weight must be strictly positive",
                __FILE__, __LINE__);
    }

    std::vector<Impl::PCHIPInstance> newInterpolators;
    newInterpolators.reserve(numElements);

    for (Eigen::Index e = 0; e < numElements; ++e)
    {
        std::vector<double> y(indices.size());

        for (std::size_t i = 0; i < indices.size(); ++i)
            y[i] = weights[indices[i]][e] / sortedMasses[i];

        newInterpolators.emplace_back(
            std::vector<double>(sortedParameters),
            std::move(y));
    }

    std::optional<Impl::PCHIPInstance> newTotalMassInterpolator;
    newTotalMassInterpolator.emplace(
        std::vector<double>(sortedParameters),
        std::move(sortedMasses));

    // Commit only after successful construction.
    impl->interpolators.swap(newInterpolators);
    impl->totalMassInterpolator.swap(newTotalMassInterpolator);
}

Eigen::VectorXd PCHIP::evaluate(double parameter) const
{
    if (!impl || impl->interpolators.empty())
        throw VerboseError(
            "PCHIP: Interpolator has not been fitted", __FILE__, __LINE__
        );

    Eigen::VectorXd result(impl->interpolators.size());

    for (std::size_t e = 0; e < impl->interpolators.size(); ++e)
        result[e] = impl->interpolators[e](parameter);

    result*= ((*impl->totalMassInterpolator)(parameter) / result.sum());

    return result;
}
