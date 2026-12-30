#pragma once

#include <algorithm>
#include <cstddef>
#include <iostream>
#include <concepts>
#include <type_traits>

#include <Eigen/Core>

template <class MatrixType_>
class PGDNNLS
{
    public:
        typedef MatrixType_ MatrixType;

        enum {
            RowsAtCompileTime = MatrixType::RowsAtCompileTime,
            ColsAtCompileTime = MatrixType::ColsAtCompileTime,
            Options = MatrixType::Options,
            MaxRowsAtCompileTime = MatrixType::MaxRowsAtCompileTime,
            MaxColsAtCompileTime = MatrixType::MaxColsAtCompileTime
        };

        typedef typename MatrixType::Scalar Scalar;
        typedef typename MatrixType::Index Index;

        typedef Eigen::Matrix<Scalar, ColsAtCompileTime, 1> SolutionVectorType;
        typedef Eigen::Matrix<Scalar, RowsAtCompileTime, 1> RhsVectorType;

        PGDNNLS(Index maxIter = Index(1e6), Scalar tolerance = Scalar(1e-8), bool verbose = false)
        :maxIter_(maxIter),
        residualTolerance_(tolerance),
        verbose_(verbose)
        {}

        template <typename MatrixDerived>
        PGDNNLS<MatrixType>& compute(const Eigen::EigenBase<MatrixDerived>& A);

        const SolutionVectorType& solve(const RhsVectorType& b)
        {
            SolutionVectorType initialGuess = SolutionVectorType::Ones(A_.cols());
            return solve(b, initialGuess);
        }

        const SolutionVectorType& solve(
            const RhsVectorType& b,
            const SolutionVectorType& initialGuess
        );

        Index iterations() const { return iterations_; }

        Eigen::ComputationInfo info() const { return info_; }

        Scalar tolerance() const { return residualTolerance_; }

        PGDNNLS<MatrixType>& setTolerance(const Scalar &tolerance) {
            residualTolerance_ = tolerance > 0 ? tolerance : Scalar(1e-8);
            return *this;
        }

        PGDNNLS<MatrixType>& setMaxIterations(Index maxIters) {
            maxIter_ = maxIters > 0 ? maxIters : Index(1e6);
            return *this;
        }

        PGDNNLS<MatrixType>& setVerbosity(bool verbose) {
            verbose_ = verbose;
            return *this;
        }

    private:
        typedef Eigen::Matrix<Scalar, ColsAtCompileTime, ColsAtCompileTime> MatrixAtAType;

        // Hyper parameters
        Index maxIter_;
        Scalar stepSize_;
        Scalar oneOverStepSize_;
        Scalar convStepSize_;
        Scalar oneOverConvStepSize_;
        Scalar residualTolerance_;

        // Storing problem's data
        MatrixType A_;
        MatrixAtAType AtA_;
        SolutionVectorType Atb_;
        SolutionVectorType preconditionerScaling_;
        
        // Internal variables
        Eigen::ComputationInfo info_;
        
        Index iterations_;

        bool verbose_;

        SolutionVectorType gradient_;
        SolutionVectorType x_;
        SolutionVectorType projectedX_;
        SolutionVectorType kktResidualVector_;

        Scalar x0Norm_;

        Scalar estimateHessianLargestEigenvalue(Index maxIterations = 10000, Scalar tolerance = Scalar(1e-10));
};

template <typename MatrixType>
typename PGDNNLS<MatrixType>::Scalar PGDNNLS<MatrixType>::estimateHessianLargestEigenvalue(
    Index maxIterations,
    Scalar tolerance)
{
    x_.setOnes();
    x_.normalize();

    projectedX_.noalias() = AtA_ * x_;

    Scalar lambda = 0.0;

    for (std::size_t k = 0; k < maxIterations; ++k)
    {
        const Scalar norm = projectedX_.norm();

        if (norm == 0.0)
            return 0.0;

        projectedX_ /= norm;

        x_.noalias() = AtA_ * projectedX_;

        const Scalar newLambda = projectedX_.dot(x_);

        const Scalar residual = (x_ - newLambda * projectedX_).norm();

        if (residual < tolerance * std::max(newLambda, Scalar(1e-14)))
        {
            return newLambda;
        }

        lambda = newLambda;

        projectedX_.swap(x_);
    }

    if (verbose_)
    {
        std::cout << "[WARNING PGD]: Hessian's largest eigenvalue estimation using power method did not converge." << std::endl;
    }

    return lambda;
}

template <typename MatrixType>
template <typename MatrixDerived>
PGDNNLS<MatrixType>& PGDNNLS<MatrixType>::compute(const Eigen::EigenBase<MatrixDerived>& A)
{
    // max_iter_: unchanged
    // verbose_: unchanged
    iterations_ = 0;
    info_ = Eigen::ComputationInfo::Success;
    // tolerance: unchanged
    A_ = A.derived();
    x_.resize(A_.cols());
    gradient_.resize(A_.cols());
    projectedX_.resize(A_.cols());
    Atb_.resize(A_.cols());
    AtA_.noalias() = A_.transpose() * A_;
    
    preconditionerScaling_ = AtA_.diagonal().array().sqrt().inverse().matrix();

    //Applying preconditionerScaling_ to the Hessian
    AtA_.array().colwise() *= preconditionerScaling_.array();
    AtA_.array().rowwise() *= preconditionerScaling_.transpose().array();

    Scalar lambdaMax = estimateHessianLargestEigenvalue();

    Scalar conservativeEstimate = 1.05 * lambdaMax;

    oneOverStepSize_ = conservativeEstimate / 1.0;
    stepSize_ = 1.0 / conservativeEstimate;

    return *this;
}

template <typename MatrixType>
const typename PGDNNLS<MatrixType>::SolutionVectorType& PGDNNLS<MatrixType>::solve(const RhsVectorType& b, const SolutionVectorType& initialGuess)
{
    // Initialize solver
    iterations_ = 0;
    info_ = Eigen::ComputationInfo::NumericalIssue;
    x_.noalias() = initialGuess.cwiseQuotient(preconditionerScaling_);

    Atb_.noalias() = A_.transpose() * b;

    Scalar qNorm = Atb_.norm();

    Atb_ = Atb_.cwiseProduct(preconditionerScaling_);

    Scalar tOld = 1.0;
    Scalar tNew;

    SolutionVectorType y = x_;

    while (iterations_ < maxIter_)
    {
        // Computing gradient step and projection on the constrained space
        projectedX_.noalias() = (y - stepSize_ * (AtA_ * y - Atb_)).cwiseMax(0.0);

        tNew = (1.0 + std::sqrt(1 + 4.0 * tOld * tOld)) / 2.0;
        y.noalias() = projectedX_ + ((tOld - 1.0) / tNew) * (projectedX_ - x_);

        tOld = tNew;

        x_.swap(projectedX_);
        ++iterations_;

        if (iterations_ % 1000 == 0 || iterations_ == maxIter_)
        {
            kktResidualVector_.noalias() = x_.cwiseProduct(preconditionerScaling_);

            Scalar target = residualTolerance_ * std::max<Scalar>(Scalar(1.0), qNorm);

            // Gradient in original (unpreconditioned) coordinates
            projectedX_.noalias() = (AtA_ * x_ - Atb_).cwiseQuotient(preconditionerScaling_);

            Scalar activeSetThreshold = Scalar(1e-10) * std::max<Scalar>(Scalar(1.0), kktResidualVector_.template lpNorm<Eigen::Infinity>());

            for (Eigen::Index i(0); i < A_.cols(); ++i)
                kktResidualVector_(i) = kktResidualVector_(i) > activeSetThreshold ? projectedX_(i) : std::min<Scalar>(projectedX_(i), Scalar(0.0));

            Scalar residualKKT = kktResidualVector_.norm();

            if (verbose_)
            {
                std::cout << "\rPGD NNLS KKT residual norm at iteration " << iterations_ 
                        << " : " << residualKKT << ". Target based on tolerance : " << target
                        << ".                      " << std::flush;
            }

            if (residualKKT < target)
            {
                info_ = Eigen::ComputationInfo::Success;
                break;
            } 
        }
    }

    x_.array() *= preconditionerScaling_.array();

    if (iterations_ == maxIter_ && info_ != Eigen::ComputationInfo::Success)
        info_ = Eigen::ComputationInfo::NoConvergence;

    return x_;
}
