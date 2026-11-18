#pragma once

#include <Eigen/Dense>
#include "Highs.h"

class OTSolver
{
    public:
        virtual ~OTSolver() = default;

        virtual void setup(const Eigen::MatrixXd& costMat, const Eigen::VectorXd& distrib_a, const Eigen::VectorXd& distrib_b) = 0;

        virtual Eigen::MatrixXd solve() const = 0;
};

class LinearProgramSolver : public OTSolver
{
    private:
        bool verbose;
        std::size_t n;
        std::size_t m;

        mutable Highs highs;
        HighsModel model;

    public:
        LinearProgramSolver(bool verbose = false);

        void setup(const Eigen::MatrixXd& costMat, const Eigen::VectorXd& distrib_a, const Eigen::VectorXd& distrib_b) override;

        Eigen::MatrixXd solve() const override;
};

class SinkhornSolver : public OTSolver
{
    private:
        bool isSetup = false;
        double epsilon;
        double oneOverEpsilon;
    
        double userTol;
        double tolerance;
        double effectiveTolerance;
    
        unsigned int maxIter;
        unsigned int convCheckInterval;
        bool verbose;

        Eigen::VectorXd a;
        Eigen::VectorXd b;
        double sum_a;
        double sum_b;

        Eigen::VectorXd espiLog_a;
        Eigen::VectorXd espiLog_b;

        Eigen::MatrixXd costMatrix;

        // Internal variables
        mutable Eigen::VectorXd f; // Dual potential associated to u
        mutable Eigen::VectorXd g; // Dual potential associated to v
        mutable Eigen::MatrixXd S; // Resudual cost matrix

        // Enforce validity of the coupling using Altschuler's rounding scheme
        Eigen::MatrixXd applyAltschulerRoundingScheme(
            Eigen::MatrixXd& S,
            Eigen::VectorXd& f,
            Eigen::VectorXd& g) const;

    public:
        SinkhornSolver(unsigned int maxIter, double tol, bool verbose = false);

        void setTolerance(double tol);

        void setup(const Eigen::MatrixXd& costMat, const Eigen::VectorXd& distrib_a, const Eigen::VectorXd& distrib_b) override;

        Eigen::MatrixXd solve(const Eigen::VectorXd& initialGuess_u, const Eigen::VectorXd& initialGuess_v) const;

        Eigen::MatrixXd solve() const override; // Sinkhorn solve with default initialization

        void sparsifyCoupling(Eigen::MatrixXd& coupling, double massConservationTolerance) const;

        void sparsifyCoupling(Eigen::MatrixXd& coupling, unsigned int numElem) const;
};