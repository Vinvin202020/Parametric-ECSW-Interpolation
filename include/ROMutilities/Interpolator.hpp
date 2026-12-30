#pragma once

#include <memory>
#include <vector>
#include <array>
#include <utility>

#include <Eigen/Dense>

template <std::size_t paramDim>
class TensorProductInterpolator
{
    static_assert(
        paramDim > 0,
        "paramDim == 0 is nonsensical here."
    );

    protected:
        std::size_t totNumParams_;
        std::array<std::size_t, paramDim> numParams_;
        std::array<std::vector<double>, paramDim> parameters_;

        virtual double basisFunction(
            const std::array<std::size_t, paramDim>& i,
            const std::array<double, paramDim>& evalParameter
        ) const = 0;

        virtual double basisFunctionDerivative(
            const std::array<std::size_t, paramDim>& i,
            const std::array<double, paramDim>& evalParameter,
            std::size_t variable
        ) const = 0;

    public:
        virtual ~TensorProductInterpolator() = default;

        TensorProductInterpolator(const std::array<std::vector<double>, paramDim>& parameters);

        std::array<std::size_t, paramDim> getParamCoordinates(std::size_t i) const;

        std::size_t getCoordinatesParam(const std::array<std::size_t, paramDim>& k) const;

        virtual Eigen::VectorXd interpolate(
            const std::vector<Eigen::VectorXd>& vecs,
            const std::array<double, paramDim>& parameter) const;

        virtual Eigen::MatrixXd interpolate(
            const std::vector<Eigen::MatrixXd>& mats,
            const std::array<double, paramDim>& parameter) const;

        virtual Eigen::MatrixXd penalizationMatrix() const = 0;

        std::size_t getNumParams() const
        {
            return totNumParams_;
        }

        const std::array<std::vector<double>, paramDim>& getParams() const
        {
            return parameters_;
        }
};

class PiecewiseLinearInterpolator : public TensorProductInterpolator<1>
{
    private:
        double basisFunction(
            const std::array<std::size_t, 1>& i,
            const std::array<double, 1>& evalParameter
        ) const override;

        double basisFunction(std::size_t i, double evalParameter) const
        {
            return basisFunction(
                std::array<std::size_t, 1>{i},
                std::array<double, 1>{evalParameter}
            );
        }

        double basisFunctionDerivative(
            const std::array<std::size_t, 1>& i,
            const std::array<double, 1>& evalParameter,
            std::size_t var = 0
        ) const override;

        double basisFunctionDerivative(std::size_t i, double evalParameter) const
        {
            return basisFunctionDerivative(
                std::array<std::size_t, 1>{i},
                std::array<double, 1>{evalParameter}
            );
        }

    public:
        using TensorProductInterpolator<1>::interpolate;

        PiecewiseLinearInterpolator(const std::array<std::vector<double>, 1>& parameters);

        PiecewiseLinearInterpolator(const std::vector<double>& parameters);

        Eigen::VectorXd interpolate(
            const std::vector<Eigen::VectorXd>& vecs,
            double parameter) const
        {
            return TensorProductInterpolator<1>::interpolate(vecs, std::array<double, 1>{parameter});
        }

        Eigen::MatrixXd interpolate(
            const std::vector<Eigen::MatrixXd>& mats,
            double parameter) const
        {
            return TensorProductInterpolator<1>::interpolate(mats, std::array<double, 1>{parameter});
        }

        Eigen::MatrixXd penalizationMatrix() const override;
};

template <std::size_t paramDim>
class TensorLagrangeInterpolator : public TensorProductInterpolator<paramDim>
{
    static_assert(
        paramDim < std::numeric_limits<std::size_t>::digits,
        "paramDim is too large for the neighbour bit mask in interpolate override."
    );

    private:
        bool clampToZero_;

        std::array<double, paramDim> parameterCenter_;
        std::array<double, paramDim> parameterScale_;
        std::array<std::vector<double>, paramDim> normalizedParameters_;
        
        std::array<std::vector<double>, paramDim> barycentricWeights_;

        std::array<Eigen::MatrixXd, paramDim> derivativeMatrix_;
        std::array<Eigen::MatrixXd, paramDim> secondDerivativeMatrix_;

        std::size_t totNumPoints_;
        std::array<std::size_t, paramDim> numPoints_;
        std::array<std::vector<double>, paramDim> GLpoints_;
        std::array<std::vector<double>, paramDim> GLweights_;

        std::pair<double, std::array<double, paramDim>> getCubaturePoint(std::size_t q) const;

        double oneDimensionalBasisFunction(
            std::size_t l,
            std::size_t i,
            double evalParam
        ) const;

        double basisFunction(
            const std::array<std::size_t, paramDim>& i,
            const std::array<double, paramDim>& evalParameter
        ) const override;

        double basisFunctionDerivative(
            const std::array<std::size_t, paramDim>& i,
            const std::array<double, paramDim>& evalParameter,
            std::size_t variable
        ) const override;

        double basisFunctionSecondDerivative(
            const std::array<std::size_t, paramDim>& i,
            const std::array<double, paramDim>& evalParameter,
            std::size_t var1,
            std::size_t var2
        ) const;

    public:
        using TensorProductInterpolator<paramDim>::interpolate;

        TensorLagrangeInterpolator(
            const std::array<std::vector<double>, paramDim>& parameters,
            bool clampToZero = false
        );

        TensorLagrangeInterpolator(
            const std::vector<double>& parameters,
            bool clampToZero = false
        ) requires (paramDim == 1);

        Eigen::VectorXd interpolate(
            const std::vector<Eigen::VectorXd>& weights,
            const std::array<double, paramDim>& parameter) const override;

        Eigen::VectorXd interpolate(
            const std::vector<Eigen::VectorXd>& weights,
            double parameter) const requires (paramDim == 1)
        {
            return interpolate(weights, std::array<double, 1>{parameter});
        }

        Eigen::MatrixXd penalizationMatrix() const override;
};