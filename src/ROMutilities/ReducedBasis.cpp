#include <iostream>

#include <ROMutilities/ReducedBasis.hpp>
#include <Common/CustomErrors.hpp>

ReducedBasis::ReducedBasis(Eigen::MatrixXd basis, std::size_t reducedDimension)
:fullV(std::move(basis))
{
    if (reducedDimension > static_cast<std::size_t>(fullV.cols()))
        throw VerboseError(
            "Reduced dimension exceeds the number of available basis vectors",
            __FILE__, __LINE__
        );

    V = fullV.leftCols(reducedDimension > 0 ? reducedDimension : static_cast<std::size_t>(fullV.cols()));
}

Eigen::VectorXd ReducedBasis::project(const Eigen::VectorXd& u) const
{
    return V.transpose() * u;
}

Eigen::MatrixXd ReducedBasis::project(const Eigen::SparseMatrix<double>& mat) const
{
    return V.transpose() * mat;
}

Eigen::MatrixXd::ConstRowXpr ReducedBasis::getBasisRow(std::size_t freeDOF_ID) const
{
    return V.row(freeDOF_ID);
}

Eigen::VectorXd ReducedBasis::orthogonalProjection(const Eigen::VectorXd& u) const
{
    return V * (V.transpose() * u);
}

Eigen::VectorXd ReducedBasis::reconstruct(const Eigen::VectorXd& q) const
{
    return V * q;
}

Eigen::MatrixXd ReducedBasis::reconstruct(const Eigen::MatrixXd& q_snapshots) const
{
    return V * q_snapshots;
}


ReducedBasis POD::compute(const Eigen::MatrixXd& snapshots, std::size_t reducedDimension, bool verbose)
{
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(snapshots, Eigen::ComputeThinU);

    if (svd.info() != Eigen::Success)
        throw VerboseError(
            "SVD computation failed",
            __FILE__, __LINE__
        );

    const auto& sigma = svd.singularValues();
    const double totalEnergy = sigma.squaredNorm();

    if (reducedDimension == 0)
        throw VerboseError("Reduced dimension must be positive", __FILE__, __LINE__);

    if (reducedDimension > static_cast<std::size_t>(sigma.size()))
        throw VerboseError("Reduced dimension exceeds the number of available singular values",
                           __FILE__, __LINE__);

    if (totalEnergy == 0.0)
    {
        throw VerboseError("Provided snapshots matrix is the null-matrix", __FILE__, __LINE__);
    }

    if (verbose)
    {
        double retainedEnergy = 0.0;

        for (std::size_t r(0); r < reducedDimension; ++r)
        {
            retainedEnergy += sigma(r) * sigma(r);
        }

        std::cout << "Amount of energy lost based on given dimension: " 
                  << (totalEnergy - retainedEnergy)*100.0/totalEnergy 
                  << " %" << std::endl;
    }

    return ReducedBasis(svd.matrixU(), reducedDimension);
}

ReducedBasis POD::compute(const Eigen::MatrixXd& snapshots, double tolerance, bool verbose)
{
    if (tolerance < 0.0 || tolerance >= 1.0)
        throw VerboseError(
            "Tolerance must belong to [0, 1)",
            __FILE__, __LINE__
        );

    Eigen::JacobiSVD<Eigen::MatrixXd> svd(
        snapshots,
        Eigen::ComputeThinU
    );

    if (svd.info() != Eigen::Success)
        throw VerboseError(
            "SVD computation failed",
            __FILE__, __LINE__
        );

    const auto& sigma = svd.singularValues();

    const double totalEnergy = sigma.squaredNorm();

    if (totalEnergy == 0.0)
    {
        throw VerboseError("Provided snapshots matrix is the null-matrix", __FILE__, __LINE__);
    }

    double retainedEnergy = 0.0;
    const double targetEnergy = (1.0 - tolerance * tolerance) * totalEnergy;

    std::size_t r = 0;
    while (r < sigma.size() && retainedEnergy < targetEnergy)
    {
        retainedEnergy += sigma(r) * sigma(r);
        ++r;
    }

    if (verbose)
    {
        const double energyLost = totalEnergy > 0.0? (totalEnergy - retainedEnergy) / totalEnergy : 0.0;

        std::cout << "Basis dimension obtained based on the tolerance: "
                << r << '\n'
                << "Relative energy lost: "
                << 100.0 * energyLost << " %\n"
                << "Relative Frobenius reconstruction error: "
                << std::sqrt(energyLost) << '\n';
    }

    return ReducedBasis(svd.matrixU(), r);
}