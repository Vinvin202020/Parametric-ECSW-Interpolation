#pragma once

#include <vector>
#include <set>
#include <unordered_map>
#include <functional>
#include <optional>
#include <limits>

#include <Common/CustomErrors.hpp>

#include <Eigen/Dense>
#include <Eigen/Sparse>

struct DirichletCondition
{
    std::size_t dofID;
    std::function<double(double)> value;
    std::function<double(double)> derivative;
};

struct PeriodicCondition
{
    std::size_t slave_DOF;
    std::size_t master_DOF;
};

class ConstraintHandler
{
private:
    static constexpr std::size_t prescribedDOF =
        std::numeric_limits<std::size_t>::max();

    const std::size_t numDOFs;
    std::size_t numIndepDOFs;
    bool setupCalled = false;
    bool isTimeDependent_ = false;

    std::vector<std::size_t> fullToReduced;
    std::vector<std::size_t> reducedToFull;

    std::vector<PeriodicCondition> periodicConditions;
    std::vector<std::size_t> prescribedDOFs;
    std::unordered_map<std::size_t, std::function<double(double)>> prescribedValuesFunctions;
    std::unordered_map<std::size_t, std::function<double(double)>> prescribedDerivativesFunctions;

    void setup();

    void ensureSetup() const;

public:
    ConstraintHandler(std::size_t numDOFs);

    void addDirichletCondition(const DirichletCondition& condition);
    void addDirichletCondition(std::size_t dofID, double value = 0.0);

    void addPeriodicCondition(const PeriodicCondition& condition);

    std::optional<std::size_t> getFreeDOF(std::size_t fullDOF) const;

    double prescibedValue(std::size_t DOF, double t) const
    {
        return prescribedValuesFunctions.at(DOF)(t);
    }

    Eigen::VectorXd reconstruct(const Eigen::VectorXd& independentDOFs, double time) const;

    Eigen::MatrixXd reconstruct(const Eigen::MatrixXd& snapshots, const Eigen::VectorXd& times) const;

    Eigen::VectorXd extractIndependent(const Eigen::VectorXd& fullVector) const;

    Eigen::MatrixXd extractIndependent(const Eigen::MatrixXd& fullVectors) const;

    Eigen::VectorXd reduceResidual(const Eigen::VectorXd& fullResidual) const;

    Eigen::SparseMatrix<double> reduceMatrix(const Eigen::SparseMatrix<double> & fullMatrix) const;

    Eigen::VectorXd reducePrescribedContribution(const Eigen::SparseMatrix<double> & fullMatrix, double time, int order) const;

    Eigen::MatrixXd getDirichletConditionsForHDF5() const;
    Eigen::MatrixXd getPeriodicConditionsForHDF5() const;

    std::size_t getNumDOFs() const
    {
        return numDOFs;
    }
};