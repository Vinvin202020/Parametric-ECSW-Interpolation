#pragma once

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include <vector>

#include <Common/CustomErrors.hpp>

class ReducedBasis
{
    private:
        Eigen::MatrixXd fullV;
        Eigen::MatrixXd V;

    public:
        ReducedBasis(Eigen::MatrixXd basis, std::size_t reducedDimension = 0);

        std::size_t fullDimension() const
        {
            return V.rows();
        }

        std::size_t reducedDimension() const
        {
            return V.cols();
        }

        void setReducedDimension(std::size_t reducedDimension)
        {
            if (reducedDimension > static_cast<std::size_t>(fullV.cols()))
                throw VerboseError(
                    "Reduced dimension exceeds the number of available basis vectors",
                    __FILE__, __LINE__
                );
            
            V = fullV.leftCols(reducedDimension > 0 ? reducedDimension : static_cast<std::size_t>(fullV.cols()));
        }

        const Eigen::MatrixXd& matrix() const
        {
            return V;
        }

        const Eigen::MatrixXd& fullMatrix() const
        {
            return fullV;
        }

        Eigen::VectorXd project(const Eigen::VectorXd& u) const;

        Eigen::MatrixXd project(const Eigen::SparseMatrix<double>& u) const;

        Eigen::MatrixXd::ConstRowXpr getBasisRow(std::size_t freeDOF_ID) const;

        Eigen::VectorXd orthogonalProjection(const Eigen::VectorXd& u) const;

        Eigen::VectorXd reconstruct(const Eigen::VectorXd& q) const;

        Eigen::MatrixXd reconstruct(const Eigen::MatrixXd& q_snapshots) const;
};

class POD
{
    public:
        static ReducedBasis compute(const Eigen::MatrixXd& snapshots, std::size_t reducedDimension, bool verbose = false);

        static ReducedBasis compute(const Eigen::MatrixXd& snapshots, double tolerance = 1e-4, bool verbose = false);
};
