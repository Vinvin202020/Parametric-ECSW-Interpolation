
#pragma once

#include <memory>
#include <vector>

#include <Eigen/Dense>

class ECSWWeightInterpolator
{
    protected:
        std::vector<double> sortedParameters;
        virtual std::vector<std::size_t> sortParameters(const std::vector<double>& parameters);

    public:
        virtual ~ECSWWeightInterpolator() = default;

        virtual void fit(
            const std::vector<double>& parameters,
            const std::vector<Eigen::VectorXd>& weights
        ) = 0;

        virtual Eigen::VectorXd evaluate(double parameter) const = 0;
};

class PiecewiseLinearInterp : public ECSWWeightInterpolator
{
    private:
        std::vector<Eigen::VectorXd> weights_;    

    public:
        void fit(
            const std::vector<double>& parameters,
            const std::vector<Eigen::VectorXd>& weights
        ) override;

        void fit(
            const std::vector<double>& parameters,
            std::vector<Eigen::VectorXd>&& weights
        );

        Eigen::VectorXd evaluate(double parameter) const override;
};

class PCHIP : public ECSWWeightInterpolator
{
    private:
        class Impl;
        std::unique_ptr<Impl> impl;

    public:
        PCHIP();
        ~PCHIP() override;

        // PImpl classes should explicitly define move operations
        // if moving instances is needed.
        PCHIP(PCHIP&&) noexcept;
        PCHIP& operator=(PCHIP&&) noexcept;

        PCHIP(const PCHIP&) = delete;
        PCHIP& operator=(const PCHIP&) = delete;

        void fit(
            const std::vector<double>& parameters,
            const std::vector<Eigen::VectorXd>& weights
        ) override;

        Eigen::VectorXd evaluate(double parameter) const override;
};