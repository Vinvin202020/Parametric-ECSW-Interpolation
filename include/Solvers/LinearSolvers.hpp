#pragma once

#include <iostream>
#include <concepts>

#include <Common/CustomErrors.hpp>

#include <Eigen/Sparse>
#include <Eigen/Dense>
#include <Eigen/IterativeLinearSolvers>

template <typename T>
concept MatrixType =
    requires(const T& A, const Eigen::VectorXd& x)
{
    typename T::Scalar;

    { A.rows() } -> std::convertible_to<Eigen::Index>;
    { A.cols() } -> std::convertible_to<Eigen::Index>;

    requires std::convertible_to<
        decltype(A * x),
        Eigen::VectorXd>;
};

template <typename matType>
requires MatrixType<matType>
class LinearSolver
{
    public:
        virtual ~LinearSolver() = default;

        virtual void setup(const matType& mat) = 0;

        virtual Eigen::VectorXd solve(const matType& mat, const Eigen::VectorXd& vec) = 0;

        virtual Eigen::VectorXd solve(const Eigen::VectorXd& vec) const = 0;
};

class CGSolver : public LinearSolver<Eigen::SparseMatrix<double>>
{
    private:
        Eigen::ConjugateGradient<Eigen::SparseMatrix<double>> solver;
        bool verbose;
        bool computed = false;

    public:
        CGSolver(int maxIter, double tol, bool verbose = true)
        :verbose(verbose)
        {
            solver.setMaxIterations(maxIter);
            solver.setTolerance(tol);
        }

        void setVerbose(bool blabla)
        {
            verbose = blabla;
        }

        void setup(const Eigen::SparseMatrix<double>& mat) override
        {
            if (mat.rows() != mat.cols())
            {
                throw VerboseError(
                    "CG_Solver requires a square matrix",
                    __FILE__, __LINE__);
            }

            solver.compute(mat);

            if (solver.info() != Eigen::Success)
            {
                throw VerboseError("Factorization setup failed", __FILE__, __LINE__);
            }
            computed = true;
        }

        Eigen::VectorXd solve(const Eigen::SparseMatrix<double>& mat, const Eigen::VectorXd& vec) override
        {
            this->setup(mat);

            if (mat.rows() != vec.size())
            {
                throw VerboseError(
                    "Matrix and vector dimensions do not match",
                    __FILE__, __LINE__);
            }

            Eigen::VectorXd sol = solver.solve(vec);

            if (solver.info() != Eigen::Success)
            {
                throw VerboseError("CG_Solver.solve did not converge.", __FILE__, __LINE__);
            }

            if (verbose)
            {
                std::cout << "iterations = " << solver.iterations() << '\n';

                std::cout << "error = " << solver.error() << '\n';
            }

            return sol;
        }

        Eigen::VectorXd solve(const Eigen::VectorXd& vec) const override
        {
            if (!computed)
            {
                throw VerboseError("Cannot solve without matrix if solver is not setted up", __FILE__, __LINE__);
            }

            Eigen::VectorXd sol = solver.solve(vec);

            if (solver.info() != Eigen::Success)
            {
                throw VerboseError("CG_Solver.solve did not converge.", __FILE__, __LINE__);
            }

            if (verbose)
            {
                std::cout << "iterations = " << solver.iterations() << '\n';

                std::cout << "error = " << solver.error() << '\n';
            }

            return sol;
        }
};

class SparseLLTSolver : public LinearSolver<Eigen::SparseMatrix<double>>
{
    private:
        Eigen::SimplicialLLT<Eigen::SparseMatrix<double>> solver;
        bool verbose;
        bool factorized = false;
        bool analyzed = false;

    public:
        SparseLLTSolver(bool verbose = true)
        :verbose(verbose)
        {}

        void setVerbose(bool blabla)
        {
            verbose = blabla;
        }

        void setup(const Eigen::SparseMatrix<double>& mat) override
        {
            if (mat.rows() != mat.cols())
            {
                throw VerboseError(
                    "SparseLLTSolver requires a square matrix",
                    __FILE__, __LINE__);
            }

            if (!analyzed)
            {
                solver.analyzePattern(mat);
                analyzed = true;
            }

            solver.factorize(mat);

            if (solver.info() != Eigen::Success)
            {
                throw VerboseError(
                    "LLT factorization setup failed",
                    __FILE__, __LINE__);
            }

            factorized = true;
        }

        Eigen::VectorXd solve(
            const Eigen::SparseMatrix<double>& mat,
            const Eigen::VectorXd& vec) override
        {
            analyzed = false;
            this->setup(mat);

            if (mat.rows() != vec.size())
            {
                throw VerboseError(
                    "Matrix and vector dimensions do not match",
                    __FILE__, __LINE__);
            }

            Eigen::VectorXd sol = solver.solve(vec);

            if (solver.info() != Eigen::Success)
            {
                throw VerboseError(
                    "SparseLLTSolver.solve failed",
                    __FILE__, __LINE__);
            }

            if (verbose)
            {
                std::cout << "LLT solve successful\n";
            }

            return sol;
        }

        Eigen::VectorXd solve(const Eigen::VectorXd& vec) const override
        {
            if (!factorized)
            {
                throw VerboseError("Cannot solve without matrix if solver is not setted up", __FILE__, __LINE__);
            }

            Eigen::VectorXd sol = solver.solve(vec);

            if (solver.info() != Eigen::Success)
            {
                throw VerboseError(
                    "SparseLLTSolver.solve failed",
                    __FILE__, __LINE__);
            }

            if (verbose)
            {
                std::cout << "LLT solve successful\n";
            }

            return sol;
        }
};

class SparseLUSolver : public LinearSolver<Eigen::SparseMatrix<double>>
{
private:
    Eigen::SparseLU<Eigen::SparseMatrix<double>> solver;
    bool verbose;
    bool factorized = false;
    bool analyzed = false;

public:
    SparseLUSolver(bool verbose = true)
        : verbose(verbose)
    {}

    void setVerbose(bool blabla)
    {
        verbose = blabla;
    }

    void setup(const Eigen::SparseMatrix<double>& mat) override
    {
        if (mat.rows() != mat.cols())
        {
            throw VerboseError(
                "SparseLUSolver requires a square matrix",
                __FILE__, __LINE__);
        }

        if (!analyzed)
        {
            solver.analyzePattern(mat);
            analyzed = true;
        }

        solver.factorize(mat);

        if (solver.info() != Eigen::Success)
        {
            throw VerboseError(
                "LU factorization setup failed",
                __FILE__, __LINE__);
        }

        factorized = true;
    }

    Eigen::VectorXd solve(
        const Eigen::SparseMatrix<double>& mat,
        const Eigen::VectorXd& vec) override
    {
        analyzed = false;
        this->setup(mat);

        if (mat.rows() != vec.size())
        {
            throw VerboseError(
                "Matrix and vector dimensions do not match",
                __FILE__, __LINE__);
        }

        Eigen::VectorXd sol = solver.solve(vec);

        if (solver.info() != Eigen::Success)
        {
            throw VerboseError(
                "SparseLUSolver.solve failed",
                __FILE__, __LINE__);
        }

        if (verbose)
        {
            std::cout << "LU solve successful\n";
        }

        return sol;
    }

    Eigen::VectorXd solve(const Eigen::VectorXd& vec) const override
    {
        if (!factorized)
        {
            throw VerboseError(
                "Cannot solve without matrix if solver is not set up",
                __FILE__, __LINE__);
        }

        Eigen::VectorXd sol = solver.solve(vec);

        if (solver.info() != Eigen::Success)
        {
            throw VerboseError(
                "SparseLUSolver.solve failed",
                __FILE__, __LINE__);
        }

        if (verbose)
        {
            std::cout << "LU solve successful\n";
        }

        return sol;
    }
};

class DenseLUSolver : public LinearSolver<Eigen::MatrixXd>
{
private:
    Eigen::PartialPivLU<Eigen::MatrixXd> solver;

    bool verbose;
    bool factorized = false;

public:
    DenseLUSolver(bool verbose = true)
        : verbose(verbose)
    {}

    void setVerbose(bool value)
    {
        verbose = value;
    }

    void setup(const Eigen::MatrixXd& mat) override
    {
        if (mat.rows() != mat.cols())
        {
            throw VerboseError(
                "DenseLUSolver requires a square matrix",
                __FILE__, __LINE__);
        }

        solver.compute(mat);

        factorized = true;
    }

    Eigen::VectorXd solve(
        const Eigen::MatrixXd& mat,
        const Eigen::VectorXd& vec) override
    {
        if (mat.rows() != vec.size())
        {
            throw VerboseError(
                "Matrix and vector dimensions do not match",
                __FILE__, __LINE__);
        }

        this->setup(mat);

        Eigen::VectorXd sol = solver.solve(vec);

        if (verbose)
        {
            std::cout << "Dense LU solve successful\n";
        }

        return sol;
    }

    Eigen::VectorXd solve(
        const Eigen::VectorXd& vec) const override
    {
        if (!factorized)
        {
            throw VerboseError(
                "Cannot solve without matrix: "
                "solver has not been set up",
                __FILE__, __LINE__);
        }

        if (solver.rows() != vec.size())
        {
            throw VerboseError(
                "Matrix and vector dimensions do not match",
                __FILE__, __LINE__);
        }

        Eigen::VectorXd sol = solver.solve(vec);

        if (verbose)
        {
            std::cout << "Dense LU solve successful\n";
        }

        return sol;
    }
};
