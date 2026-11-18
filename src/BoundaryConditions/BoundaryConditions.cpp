#include <BoundaryConditions/BoundaryConditions.hpp>

ConstraintHandler::ConstraintHandler(std::size_t numDOFs)
:numDOFs(numDOFs),
numIndepDOFs(numDOFs),
fullToReduced(numDOFs)
{
    for (std::size_t i(0); i < numDOFs; ++i)
    {
        fullToReduced[i]= i;
    }
}

void ConstraintHandler::addDirichletCondition(const DirichletCondition& condition)
{
    if (setupCalled)
    {      
        throw VerboseError("Adding a condition to the constraint handler after setup is not allowed."
            , __FILE__, __LINE__);
    }
    std::size_t dofID = condition.dofID;

    if (dofID >= numDOFs)
        throw VerboseError("Condition provided to the ConstraintHandler has an out of bound DOF ID"
            , __FILE__, __LINE__);

    if (fullToReduced[dofID] != dofID)
        throw VerboseError("Several BCs applied to same DOF", __FILE__, __LINE__);

    if (!condition.value)
    {
        throw VerboseError(
            "Dirichlet condition has an empty value function",
            __FILE__, __LINE__);
    }

    if (!condition.derivative)
    {
        throw VerboseError(
            "Dirichlet condition has an empty derivative function",
            __FILE__, __LINE__);
    }

    prescribedDOFs.push_back(dofID);
    fullToReduced[dofID] = prescribedDOF;
    prescribedValuesFunctions[dofID] = condition.value;
    prescribedDerivativesFunctions[dofID] = condition.derivative;

    --numIndepDOFs;

    isTimeDependent_ = true;
}

void ConstraintHandler::addDirichletCondition(std::size_t dofID, double value)
{
    if(!isTimeDependent_)
    {
        this->addDirichletCondition({dofID, [value](double) { return value; }, [](double) { return 0.0; }});
        isTimeDependent_ = false;
    }
    else
    {  
        this->addDirichletCondition({dofID, [value](double) { return value; }, [](double) { return 0.0; }});
    }
}


void ConstraintHandler::addPeriodicCondition(const PeriodicCondition& condition)
{
    if (setupCalled)
    {      
        throw VerboseError("Adding a condition to the constraint handler after setup is not allowed."
            , __FILE__, __LINE__);
    }
    std::size_t slaveID = condition.slave_DOF;
    std::size_t masterID = condition.master_DOF;

    if (slaveID >= numDOFs || masterID >= numDOFs)
        throw VerboseError("Condition provided to the ConstraintHandler has an out of bound DOF ID"
            , __FILE__, __LINE__);

    if (slaveID == masterID)
        throw VerboseError("DOF cannot be periodic on itself"
            , __FILE__, __LINE__);

    if (fullToReduced[slaveID] != slaveID || fullToReduced[masterID] != masterID)
        throw VerboseError("Several BCs applied to same DOF", __FILE__, __LINE__);

    periodicConditions.push_back(condition);
    fullToReduced[slaveID] = masterID;
    --numIndepDOFs;
}

void ConstraintHandler::setup()
{
    if (setupCalled)
    {
        throw VerboseError(
            "Constraint handler setup has already been called.",
            __FILE__, __LINE__);
    }

    reducedToFull.resize(numIndepDOFs);

    const auto originalMapping = fullToReduced;

    std::vector<std::size_t> fullToCompact(numDOFs, prescribedDOF);

    std::size_t k(0);
    for (std::size_t i(0); i < numDOFs; ++i)
    {
        if (originalMapping[i] == i)
        {
            fullToCompact[i] = k;
            reducedToFull[k++] = i;
        }
    }

     for (std::size_t i = 0; i < numDOFs; ++i)
    {
        if (originalMapping[i] != prescribedDOF)
            fullToReduced[i] = fullToCompact[originalMapping[i]];
    }

    setupCalled = true;
}

void ConstraintHandler::ensureSetup() const
{
    if (!setupCalled)
        const_cast<ConstraintHandler*>(this)->setup();
}

std::optional<std::size_t> ConstraintHandler::getFreeDOF(std::size_t fullDOF) const
{
    ensureSetup();

    if (fullDOF >= numDOFs)
        throw VerboseError(
            "Requested DOF is out of bounds",
            __FILE__, __LINE__);

    const std::size_t reducedDOF = fullToReduced[fullDOF];

    if (reducedDOF == prescribedDOF)
        return std::nullopt;

    return reducedDOF;
}

Eigen::VectorXd ConstraintHandler::reconstruct(const Eigen::VectorXd& independentDOFs, double time) const
{
    ensureSetup();

    if (independentDOFs.size() != numIndepDOFs)
    {      
        throw VerboseError("Dimension of the vector to reconstruct does not match the constraint handler number of free DOFs"
            , __FILE__, __LINE__);
    }
    Eigen::VectorXd output(numDOFs);

    for (std::size_t i(0); i < numDOFs; ++i)
    {
        std::size_t rID = fullToReduced[i];

        if (rID != prescribedDOF)
        {
            output(i) = independentDOFs(rID);
        }
        else
        {
            output(i) = prescibedValue(i, time);
        }
    }
    return output;
}

Eigen::MatrixXd ConstraintHandler::reconstruct(const Eigen::MatrixXd& snapshots, const Eigen::VectorXd& times) const
{
    if (snapshots.rows() != numIndepDOFs)
        throw VerboseError("Number of DOFs in the snapshots matrix does not match number of independent DOFs registered in the constraint handler",
            __FILE__, __LINE__);

    const Eigen::Index numSnapshots = snapshots.cols();

    if (times.size() != numSnapshots)
        throw VerboseError(
            "Number of time values does not match the number of snapshots",
            __FILE__, __LINE__);

    Eigen::MatrixXd fullSnapshots(numDOFs, numSnapshots);

    for (std::size_t k = 0; k < numSnapshots; ++k)
    {
        fullSnapshots.col(k) = this->reconstruct(snapshots.col(k), times(k));
    }
    return fullSnapshots;
}


Eigen::VectorXd ConstraintHandler::extractIndependent(const Eigen::VectorXd& fullVector) const
{
    ensureSetup();

    if (fullVector.size() != numDOFs)
    {      
        throw VerboseError("Dimension of the vector to reduce does not match the constraint handler number of DOFs",
                           __FILE__, __LINE__);
    }
    Eigen::VectorXd output(numIndepDOFs);

    for (std::size_t r(0); r < numIndepDOFs; ++r)
    {
        output(r) = fullVector(reducedToFull[r]);
    }
    return output;
}

Eigen::MatrixXd ConstraintHandler::extractIndependent(const Eigen::MatrixXd& fullVectors) const
{
    ensureSetup();

    if (fullVectors.rows() != numDOFs)
    {      
        throw VerboseError("Dimension of the vectors to reduce does not match the constraint handler number of DOFs",
                           __FILE__, __LINE__);
    }

    Eigen::MatrixXd output(numIndepDOFs, fullVectors.cols());

    for (std::size_t r(0); r < numIndepDOFs; ++r)
    {
        output.row(r) = fullVectors.row(reducedToFull[r]);
    }

    return output;
}

Eigen::VectorXd ConstraintHandler::reduceResidual(const Eigen::VectorXd& fullResidual) const
{
    ensureSetup();

    if (fullResidual.size() != numDOFs)
    {      
        throw VerboseError("Dimension of the residual to reduce does not match the constraint handler number of DOFs"
            , __FILE__, __LINE__);
    }
    Eigen::VectorXd output = Eigen::VectorXd::Zero(numIndepDOFs);

    for (std::size_t f(0); f < numDOFs; ++f)
    {
        std::size_t r = fullToReduced[f];

        if (r != prescribedDOF)
        {
            output(r)+= fullResidual[f];
        }
    }
    return output;
}

Eigen::SparseMatrix<double> ConstraintHandler::reduceMatrix(const Eigen::SparseMatrix<double> & fullMatrix) const
{
    ensureSetup();

    if (fullMatrix.rows() != numDOFs || fullMatrix.cols() != numDOFs)
    {      
        throw VerboseError("Dimensions of the matrix to reduce does not match the constraint handler number of DOFs"
            , __FILE__, __LINE__);
    }
     Eigen::SparseMatrix<double> output(numIndepDOFs, numIndepDOFs);

    std::vector<Eigen::Triplet<double>> triplets;

    triplets.reserve(fullMatrix.nonZeros());

    for (int outer = 0; outer < fullMatrix.outerSize(); ++outer)
    {
        for (Eigen::SparseMatrix<double>::InnerIterator it(fullMatrix, outer);
             it;
             ++it)
        {
            const auto row = static_cast<std::size_t>(it.row());
            const auto col = static_cast<std::size_t>(it.col());

            if (fullToReduced[row] != std::numeric_limits<std::size_t>::max() &&
                fullToReduced[col] != std::numeric_limits<std::size_t>::max())
            {
                triplets.emplace_back(
                    fullToReduced[row],
                    fullToReduced[col],
                    it.value());
            }
        }
    }

    output.setFromTriplets(
        triplets.begin(),
        triplets.end());

    return output;
}

Eigen::VectorXd ConstraintHandler::reducePrescribedContribution(const Eigen::SparseMatrix<double> & fullMatrix, double time, int order = 1) const
{
    ensureSetup();

    if (order != 1 && order != 0)
        throw VerboseError("Invalid order provided to ConstraintHandler::prescribedContribution",
            __FILE__, __LINE__);

    if (fullMatrix.rows() != numDOFs || fullMatrix.cols() != numDOFs)
    {      
        throw VerboseError("Dimensions of the matrix to reduce does not match the constraint handler number of DOFs"
            , __FILE__, __LINE__);
    }

    const auto& prescribedFunctions = (order == 1) ?
        prescribedDerivativesFunctions : prescribedValuesFunctions;

    Eigen::VectorXd output = Eigen::VectorXd::Zero(numIndepDOFs);

    for (const std::size_t col : prescribedDOFs)
    {
        const double value = prescribedFunctions.at(col)(time);

        for (Eigen::SparseMatrix<double>::InnerIterator it(fullMatrix, col);
             it;
             ++it)
        {
            const std::size_t row = it.row();
            const std::size_t reducedRow = fullToReduced[row];

            // P^T eliminates prescribed rows.
            if (reducedRow != prescribedDOF)
            {
                output(reducedRow) += it.value() * value;
            }
        }
    }

    return output;
}

Eigen::MatrixXd ConstraintHandler::getDirichletConditionsForHDF5() const
{
    if (isTimeDependent_)
        throw VerboseError("Saving time-dependent dirichlet BCs is unsupported", __FILE__, __LINE__);

    Eigen::MatrixXd output;
    output.resize(prescribedValuesFunctions.size(), 2);

    std::size_t k(0);
    for (const auto& [dofID, valueFunction] : prescribedValuesFunctions)
    {
        output(k, 0) = static_cast<double>(dofID);
        output(k, 1) = valueFunction(0.0);
        ++k;
    }

    return output;
}

Eigen::MatrixXd ConstraintHandler::getPeriodicConditionsForHDF5() const
{
    Eigen::MatrixXd output;

    output.resize(periodicConditions.size(), 2);

    std::size_t k(0);
    for (const auto& condition : periodicConditions)
    {
        output(k, 0) = static_cast<double>(condition.slave_DOF);
        output(k, 1) = static_cast<double>(condition.master_DOF);
        ++k;
    }

    return output;
}