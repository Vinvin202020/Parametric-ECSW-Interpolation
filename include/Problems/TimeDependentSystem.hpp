#pragma once

#include <utility>
#include <concepts>

#include <Eigen/Sparse>
#include <Eigen/Dense>

template <typename T>
concept ValidMatrixType =
    requires(const T& A, const Eigen::VectorXd& x)
{
    typename T::Scalar;

    { A.rows() } -> std::convertible_to<Eigen::Index>;
    { A.cols() } -> std::convertible_to<Eigen::Index>;

    requires std::convertible_to<
        decltype(A * x),
        Eigen::VectorXd>;
};

template <typename MatType>
requires ValidMatrixType<MatType>
class TimeDependentSystem
{
    public:
        using MatrixType = MatType;

        virtual ~TimeDependentSystem() = default;

        virtual const MatrixType& massMatrix() const = 0;

        virtual Eigen::VectorXd spatialResidual(const Eigen::VectorXd& u, double t) const = 0;

        virtual const MatrixType& spatialJacobian(const Eigen::VectorXd& u, double t) const = 0;
};

template <typename MatType>
class LinearTimeDependentSystem : public TimeDependentSystem<MatType>
{
public:
    virtual const MatType& spatialMatrix() const = 0;

    virtual Eigen::VectorXd forcing(double t) const = 0;
};