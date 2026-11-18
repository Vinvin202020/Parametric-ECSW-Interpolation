#pragma once

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include <vector>

class ReducedBasis
{
    private:
        Eigen::MatrixXd V;

    public:
        ReducedBasis(Eigen::MatrixXd basis);

        std::size_t fullDimension() const
        {
            return V.rows();
        }

        std::size_t reducedDimension() const
        {
            return V.cols();
        }

        const Eigen::MatrixXd& matrix() const
        {
            return V;
        }

        Eigen::VectorXd project(const Eigen::VectorXd& u) const;

        Eigen::MatrixXd project(const Eigen::SparseMatrix<double>& u) const;

        Eigen::MatrixXd::ConstRowXpr getBasisRow(std::size_t freeDOF_ID) const;

        Eigen::VectorXd orthogonalProjection(const Eigen::VectorXd& u) const;

        //Eigen::MatrixXd orthogonalProjection(const Eigen::MatrixXd& u_snapshots) const;

        Eigen::VectorXd reconstruct(const Eigen::VectorXd& q) const;

        Eigen::MatrixXd reconstruct(const Eigen::MatrixXd& q_snapshots) const;
};

class POD
{
    public:
        static ReducedBasis compute(const Eigen::MatrixXd& snapshots, std::size_t reducedDimension, bool verbose = false);

        static ReducedBasis compute(const Eigen::MatrixXd& snapshots, double tolerance = 1e-4, bool verbose = false);
};
