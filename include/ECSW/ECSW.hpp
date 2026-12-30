#pragma once

#include <vector>
#include <array>
#include <iostream>
#include <cmath>
#include <utility>
#include <limits>

#include <Operators/LocalOperator.hpp>
#include <ROMutilities/ReducedBasis.hpp>
#include <ROMutilities/Interpolator.hpp>
#include <BoundaryConditions/BoundaryConditions.hpp>
#include <Assembly/GlobalAssembler.hpp>
#include <Common/Types.hpp>
#include <Common/CustomErrors.hpp>

#include <ThirdParty/CustomEigenNNLS.hpp>
#include <Solvers/PGDNNLS.hpp>

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include "Highs.h"

template <CellType cellType>
class ECSW
{
    private:
        std::size_t nSubspace = 0;
        std::vector<Eigen::Index> subspaceStart;

        Eigen::MatrixXd G;
        Eigen::VectorXd b;
        
        Eigen::NNLS<Eigen::MatrixXd> NNLS_solver;

        std::vector<AssemblyElement> ECSW_elems;
        bool computed = false;
        bool verbose;

    public:
        ECSW(bool verbose = false)
        :verbose(verbose)
        {}

        ECSW(std::vector<AssemblyElement> ECSW_elems)
        :ECSW_elems(std::move(ECSW_elems)),
        verbose(false)
        {
            computed = true;
        }

        void loadECSWInstance(const std::pair<Eigen::VectorXd, Eigen::VectorXd>& ecswPair)
        {
            const Eigen::VectorXd& elems = ecswPair.first;
            const Eigen::VectorXd& weights = ecswPair.second;
            
            ECSW_elems.resize(static_cast<std::size_t>(elems.size()));

            for(Eigen::Index e(0); e < elems.size(); ++e)
            {
                ECSW_elems[static_cast<std::size_t>(e)] = {static_cast<std::size_t>(elems(e)), weights(e)};
            }

            computed = true;
        }


        void loadECSWInstance(const std::vector<AssemblyElement>& ecsw_elems)
        {
            ECSW_elems = ecsw_elems;

            computed = true;
        }

        template <typename Form>
        requires NonlinearForm<Form, ReferenceCell<cellType>::spatialDim>
        void constructTrainingData(
            const ReducedBasis& redBasis,
            const FiniteElementSpace<cellType>& FESpace,
            const ConstraintHandler& constraints,
            const ReducedAssembler<cellType>& redAssembler,
            const SimulationResult& results,
            const LocalNonlinearOperator<cellType>& localOp,
            Form&& form
        )
        {
            const Eigen::MatrixXd& snapshots = results.snapshots;
            const Eigen::VectorXd& times = results.times;

            const std::size_t numSnapshots = snapshots.cols();
            const std::size_t numElems = FESpace.numElems();
            const std::size_t nr = redBasis.reducedDimension();

            if (times.size() != numSnapshots)
                throw VerboseError("Number of snapshots and time values do not match ...", __FILE__, __LINE__);

            G.resize(nr * numSnapshots, numElems);

            b = Eigen::VectorXd::Zero(nr * numSnapshots);

            Eigen::VectorXd beta(FESpace.numGlobalDOFs());

            for (std::size_t t(0); t < numSnapshots; ++t)
            {
                const std::size_t rowID = t * nr;

                beta.noalias() = constraints.reconstruct(redBasis.orthogonalProjection(snapshots.col(t)), times(t));

                auto b_segment = b.segment(rowID, nr);

                for (std::size_t elem(0); elem < numElems; ++elem)
                {
                    const Eigen::VectorXd contrib = redAssembler.projectElementVector(elem,
                        localOp.getLocalContributions(elem, FESpace.getElementCoefficients(elem, beta), form)
                    );

                    G.block(rowID, elem, nr, 1) = contrib;
                    b_segment+= contrib;
                }
            }

            nSubspace = 1;
            subspaceStart.clear();
            subspaceStart.push_back(0);
            subspaceStart.push_back(G.rows());
        }

        template <typename Form>
        requires NonlinearForm<Form, ReferenceCell<cellType>::spatialDim>
        void enrichTrainingData(
            const ReducedBasis& redBasis,
            const FiniteElementSpace<cellType>& FESpace,
            const ConstraintHandler& constraints,
            const ReducedAssembler<cellType>& redAssembler,
            const SimulationResult& results,
            const LocalNonlinearOperator<cellType>& localOp,
            Form&& form
        )
        {
            if (nSubspace == 0)
                throw VerboseError("Cannot enrich training data without a subsequent call to ECSW::constructTrainingData",
                                    __FILE__, __LINE__);

            computed = false;

            const Eigen::MatrixXd& snapshots = results.snapshots;
            const Eigen::VectorXd& times = results.times;

            const std::size_t numSnapshots = snapshots.cols();
            const std::size_t numElems = FESpace.numElems();
            const std::size_t nr = redBasis.reducedDimension();

            if (G.cols() != numElems)
                throw VerboseError("Incompatible number of elements during enrichment", __FILE__, __LINE__);

            if (times.size() != numSnapshots)
                throw VerboseError("Number of snapshots and time values do not match ...", __FILE__, __LINE__);

            const std::size_t firstNewRow = G.rows();
            const std::size_t numNewRow = nr * numSnapshots;

            G.conservativeResize(firstNewRow + numNewRow, Eigen::NoChange);

            b.conservativeResize(firstNewRow + numNewRow);

            b.segment(firstNewRow, numNewRow).setZero();

            Eigen::VectorXd beta(FESpace.numGlobalDOFs());

            for (std::size_t t(0); t < numSnapshots; ++t)
            {
                const std::size_t rowID = firstNewRow + t * nr;

                beta.noalias() = constraints.reconstruct(redBasis.orthogonalProjection(snapshots.col(t)), times(t));

                auto b_segment = b.segment(rowID, nr);

                for (std::size_t elem(0); elem < numElems; ++elem)
                {
                    const Eigen::VectorXd contrib = redAssembler.projectElementVector(elem,
                        localOp.getLocalContributions(elem, FESpace.getElementCoefficients(elem, beta), form)
                    );

                    G.block(rowID, elem, nr, 1) = contrib;
                    b_segment += contrib;
                }
            }

            ++nSubspace;
            subspaceStart.push_back(G.rows());
        }

        void computeElementWeights(std::size_t maxNumElem, double tolerance)
        {
            if (nSubspace == 0)
                throw VerboseError("Cannot run ECSW without a subsequent call to ECSW::constructTrainingData",
                                    __FILE__, __LINE__);

            NNLS_solver.compute(G);
            
            NNLS_solver.setMaxNumberOfSelected(maxNumElem);
            NNLS_solver.setTolerance(tolerance);
            NNLS_solver.setVerbosity(verbose);

            Eigen::VectorXd sol = NNLS_solver.solve(b);
            
            std::cout << "\n";

            if (NNLS_solver.info() != Eigen::Success)
                throw VerboseError("Sparse NNLS solve did not converge.", __FILE__, __LINE__);


            ECSW_elems.clear();
            ECSW_elems.reserve(maxNumElem > 0 ? maxNumElem : std::sqrt(sol.size()));

            for (std::size_t e(0); e < sol.size(); ++e)
            {
                if (sol[e] > 0.0)
                    ECSW_elems.emplace_back(e, sol[e]);
            }

            ECSW_elems.shrink_to_fit();

            if (verbose)
            {
                std::cout << "Number of elements selected by ECSW : " << ECSW_elems.size() << std::endl
                          << "Tolerance on the projected residual error : " << tolerance << std::endl;
            }

            computed = true;
        }

        void computeElementWeightsOnSupport(const std::vector<Eigen::Index>& support)
        {
            if (nSubspace == 0)
                throw VerboseError("Cannot run ECSW without a subsequent call to ECSW::constructTrainingData",
                                    __FILE__, __LINE__);

            NNLS_solver.compute(G(Eigen::placeholders::all, support));

            NNLS_solver.setMaxIterations(100 * support.size());
            NNLS_solver.setVerbosity(verbose);

            Eigen::VectorXd sol = NNLS_solver.solve(b);
            
            std::cout << "\n";

            if (NNLS_solver.info() != Eigen::Success)
                throw VerboseError("Restricted-support NNLS solve did not converge.", __FILE__, __LINE__);


            ECSW_elems.clear();
            ECSW_elems.reserve(support.size());
            
            std::size_t k(0);
            for (Eigen::Index i : support)
            {
                if (sol[k] > 0.0)
                    ECSW_elems.emplace_back(i, sol[k]);
                ++k;
            }

            ECSW_elems.shrink_to_fit();

            if (verbose)
            {
                std::cout << "Number of elements selected by ECSW : " << ECSW_elems.size() << std::endl;
            }

            computed = true;
        }

        /*
        void updateElementWeights()
        {
            if (!computed)
                throw VerboseError("Cannot update weights without an existing ECSW instance",
                    __FILE__, __LINE__);

            if (nSubspace == 0)
                throw VerboseError("Cannot update weights without a subsequent call to ECSW::constructTrainingData",
                                    __FILE__, __LINE__);

            const std::size_t initialSize = ECSW_elems.size();

            std::vector<std::size_t> inactiveSet(initialSize);

            for (std::size_t k(0); k < initialSize; ++k)
                inactiveSet[k] = ECSW_elems[k].element;

            Eigen::VectorXd sol = NNLS_solver.solve(b, inactiveSet);
            
            if (NNLS_solver.info() != Eigen::Success)
                throw VerboseError("Restricted-support NNLS solve did not converge.", __FILE__, __LINE__);


            ECSW_elems.clear();
            ECSW_elems.reserve(initialSize);

            for (std::size_t e : inactiveSet)
            {
                if (sol[e] > 0.0)
                    ECSW_elems.emplace_back(e, sol[e]);

            }

            if (verbose)
            {
                std::cout << "Number of elements before restricted solve : " << initialSize << std::endl
                          << "Number of elements after restricted solve : " << ECSW_elems.size() << std::endl;
            }
        }
        */

        double computeRelativeResidualError() const
        {
            if (!computed)
                throw VerboseError("Cannot compute relative residual error without an existing ECSW instance",
                    __FILE__, __LINE__);

            if (nSubspace == 0)
                throw VerboseError("Cannot compute relative residual error without a subsequent call to ECSW::constructTrainingData",
                                    __FILE__, __LINE__);

            Eigen::VectorXd ecswVector = Eigen::VectorXd::Zero(G.cols());

            for (std::size_t i(0); i < ECSW_elems.size(); ++i)
            {
                ecswVector(static_cast<Eigen::Index>(ECSW_elems[i].element)) = ECSW_elems[i].weight;
            }

            return (G * ecswVector - b).norm() / b.norm();
        }

        std::size_t getNumElem() const
        {
            return ECSW_elems.size();
        }

        std::size_t getNumSubspace() const
        {
            return nSubspace;
        }

        std::size_t getNumRows() const
        {
            return G.rows();
        }

        const Eigen::VectorXd& getTargetVector() const
        {
            return b;
        }

        std::vector<Eigen::MatrixXd> getRestrictedTrainingMatrices() const
        {
            if (nSubspace == 0)
                throw VerboseError("Cannot access restricted training matrices without a subsequent call to ECSW::constructTrainingData",
                        __FILE__, __LINE__);

            if (!computed)
                throw VerboseError("Cannot access ECSW assembly element without a subsequent call to ECSW::computeElementWeights",
                                    __FILE__, __LINE__);

            std::vector<Eigen::Index> selectedCols(ECSW_elems.size());

            for (std::size_t k(0); k < ECSW_elems.size(); ++k)
            {
                selectedCols[k] = static_cast<Eigen::Index>(ECSW_elems[k].element);
            }

            Eigen::MatrixXd restrictedMat = G(Eigen::placeholders::all, selectedCols);

            std::vector<Eigen::MatrixXd> restrictedMats(nSubspace);

            for (std::size_t k(0); k < nSubspace; ++k)
            {
                restrictedMats[k] = restrictedMat.middleRows(subspaceStart[k], subspaceStart[k+1] - subspaceStart[k]);
            }

            return restrictedMats;
        }

        const std::vector<AssemblyElement>& getElementWeights() const
        {
            if (!computed)
                throw VerboseError("Cannot access ECSW assembly element without a subsequent call to ECSW::computeElementWeights",
                                    __FILE__, __LINE__);
            return ECSW_elems;
        }

        std::pair<Eigen::VectorXd, Eigen::VectorXd> getElementWeightsForHDF5() const // For saving with HDF5Writer
        {
            if (!computed)
                throw VerboseError("Cannot access ECSW assembly element without a subsequent call to ECSW::computeElementWeights",
                                    __FILE__, __LINE__);

            Eigen::VectorXd elementIDs(ECSW_elems.size());
            Eigen::VectorXd weights(ECSW_elems.size());

            for (std::size_t i = 0; i < ECSW_elems.size(); ++i)
            {
                elementIDs(i) = static_cast<double>(ECSW_elems[i].element);
                weights(i) = ECSW_elems[i].weight;
            }

            return {elementIDs, weights};
        }
};

template <CellType cellType, std::size_t paramDim>
class SAW_ECSW
{
    private:
        const TensorProductInterpolator<paramDim>& interpolator;

        std::size_t numTrainingRows;

        double smoothnessParameter;

        Eigen::MatrixXd penalyzed_A;
        Eigen::VectorXd penalyzed_b;
        Eigen::VectorXd initialGuess;

        double trainingDataFrobeniusNorm;

        PGDNNLS<Eigen::MatrixXd> NNLS_solver;

        mutable Highs highs;
        HighsModel QP_solver;

        Eigen::SparseMatrix<double> nullSpaceBasis;

        std::size_t nSubspace;
        std::vector<std::size_t> elements;
        std::vector<Eigen::VectorXd> SAW_weights;

        bool computed = false;
        bool verbose;

        void constructPenalyzedNNLSDATA(const ECSW<cellType>& globalECSW)
        {
            std::size_t numElements = globalECSW.getNumElem();

            elements.resize(numElements);

            const auto& ecswElems = globalECSW.getElementWeights();

            Eigen::VectorXd globalECSW_weights(numElements);

            for (std::size_t i(0); i < numElements; ++i)
            {
                elements[i] = ecswElems[i].element;
                globalECSW_weights(i) = ecswElems[i].weight;
            }

            numTrainingRows = globalECSW.getNumRows();

            penalyzed_A = Eigen::MatrixXd::Zero(numTrainingRows, numElements * nSubspace);
            initialGuess.resize(numElements * nSubspace);

            std::vector<Eigen::MatrixXd> subspaceMats = globalECSW.getRestrictedTrainingMatrices();

            Eigen::Index startRow = 0;
            for (Eigen::Index i(0); i < nSubspace; ++i)
            {
                penalyzed_A.block(startRow, i * numElements, subspaceMats[i].rows(), numElements) = subspaceMats[i];
                initialGuess.segment(i * numElements, numElements) = globalECSW_weights;
                startRow += subspaceMats[i].rows();
            }

            penalyzed_b = globalECSW.getTargetVector();

            trainingDataFrobeniusNorm = penalyzed_A.squaredNorm();
        }

    public:
        SAW_ECSW(const ECSW<cellType>& globalECSW, const TensorProductInterpolator<paramDim>& interpolator, double smoothness, bool verbose = false)
        :interpolator(interpolator),
        smoothnessParameter(smoothness),
        nSubspace(globalECSW.getNumSubspace()),
        SAW_weights(globalECSW.getNumSubspace()),
        verbose(verbose)
        {
            if (nSubspace != interpolator.getNumParams())
            {
                throw VerboseError("Number of interpolation parameters do not match number of training subspaces",
                                   __FILE__, __LINE__);
            }

            constructPenalyzedNNLSDATA(globalECSW);
            updateSmoothnessRegularization(smoothness);
        }

        void updateSmoothnessRegularization(double smoothness)
        {
            if (std::isnan(smoothness) || smoothness < 0.0)
            {
                throw VerboseError("Smoothness parameter must be non negative", __FILE__, __LINE__);
            }

            smoothnessParameter = smoothness;

            computed = false;

            Eigen::MatrixXd penalizationMatrix = interpolator.penalizationMatrix();

            if (penalizationMatrix.cols() != nSubspace)
                throw VerboseError("Incompatible penalization matrix dimensions", __FILE__, __LINE__);

            if (std::isinf(smoothness) && penalizationMatrix.rows() != 0)
            {
                // Construct a basis of the null-space of the penalization matrix
                const std::array<std::vector<double>, paramDim>& parameters = interpolator.getParams();

                const std::size_t numElements = elements.size();

                nullSpaceBasis.resize(interpolator.getNumParams() * numElements, (paramDim + 1) * numElements);

                std::vector<Eigen::Triplet<double>> triplets;
                triplets.reserve((paramDim + 1) * interpolator.getNumParams() * numElements);

                // True constraints are those that constrain the vertices of the cartesian product of the parameter space
                const Eigen::Index numConstraints = std::pow<std::size_t>(2, paramDim) * numElements;

                std::vector<Eigen::Index> idConstraints(numConstraints);

                std::size_t constraintCount(0);
                for (Eigen::Index i = 0; i < interpolator.getNumParams() * numElements; ++i)
                {
                    const Eigen::Index paramIndex = i / numElements;
                    const Eigen::Index elementIndex = i % numElements;

                    const Eigen::Index col = (paramDim + 1) * elementIndex;

                    const auto paramCoordinates = interpolator.getParamCoordinates(paramIndex);

                    bool isVertex = true;
                    for (std::size_t l(0); l < paramDim; ++l)
                    {
                        const bool isEndpoint = paramCoordinates[l] == 0 || paramCoordinates[l] == parameters[l].size() - 1;

                        isVertex = isVertex && isEndpoint;

                        triplets.emplace_back(i, col + l, parameters[l][paramCoordinates[l]]);
                    }
                    triplets.emplace_back(i, col + paramDim, 1.0);

                    if (isVertex)
                        idConstraints[constraintCount++] = i;
                }

                nullSpaceBasis.setFromTriplets(triplets.begin(), triplets.end());

                // Construct the QP objective: (1/2) * x^T Hessian x + c^T * x
                Eigen::MatrixXd G_hat = penalyzed_A.topRows(numTrainingRows) * nullSpaceBasis;

                Eigen::MatrixXd Hessian = G_hat.transpose() * G_hat;
                Eigen::VectorXd c = -G_hat.transpose() * penalyzed_b.segment(0, numTrainingRows);

                // Populate the HIGHS model (i.e. QP_solver)
                const Eigen::Index numVar = G_hat.cols();

                QP_solver.lp_.num_col_ = numVar;
                QP_solver.lp_.num_row_ = numConstraints;
                QP_solver.lp_.sense_ = ObjSense::kMinimize;

                QP_solver.lp_.col_cost_.resize(numVar);

                for (Eigen::Index i(0); i < numVar; ++i)
                    QP_solver.lp_.col_cost_[i] = c(i);

                // Variable bounds: free variables
                QP_solver.lp_.col_lower_.assign(numVar, -kHighsInf);
                QP_solver.lp_.col_upper_.assign(numVar,  kHighsInf);

                // Constraint bounds: +inf => M*x >= 0
                QP_solver.lp_.row_lower_.assign(numConstraints, 0.0);
                QP_solver.lp_.row_upper_.assign(numConstraints, kHighsInf);

                // Populate the constraint matrix
                QP_solver.lp_.a_matrix_.format_ = MatrixFormat::kColwise;

                std::vector<Eigen::Index> rowMap(nullSpaceBasis.rows(), -1);
                for (Eigen::Index i = 0; i < numConstraints; ++i)
                    rowMap[idConstraints[i]] = i;

                Eigen::SparseMatrix<double> M(numConstraints, nullSpaceBasis.cols());

                triplets.clear();
                triplets.reserve((paramDim + 1) * numConstraints);
                for (Eigen::Index j = 0; j < nullSpaceBasis.outerSize(); ++j)
                {
                    for (Eigen::SparseMatrix<double>::InnerIterator it(nullSpaceBasis, j); it; ++it)
                    {
                        const Eigen::Index newRow = rowMap[it.row()];
                        if (newRow >= 0)
                            triplets.emplace_back(newRow, j, it.value());
                    }
                }

                M.setFromTriplets(triplets.begin(), triplets.end());

                Eigen::SparseMatrix<double, Eigen::ColMajor> M_col = M;
                M_col.makeCompressed();

                QP_solver.lp_.a_matrix_.start_.resize(numVar + 1);
                QP_solver.lp_.a_matrix_.index_.resize(M_col.nonZeros());
                QP_solver.lp_.a_matrix_.value_.resize(M_col.nonZeros());

                for (Eigen::Index j = 0; j <= numVar; ++j)
                    QP_solver.lp_.a_matrix_.start_[j] = M_col.outerIndexPtr()[j];

                for (Eigen::Index k = 0; k < M_col.nonZeros(); ++k)
                {
                    QP_solver.lp_.a_matrix_.index_[k] = M_col.innerIndexPtr()[k];
                    QP_solver.lp_.a_matrix_.value_[k] = M_col.valuePtr()[k];
                }

                // Populate the Hessian matrix
                Eigen::SparseMatrix<double, Eigen::ColMajor> Hessian_sparse = Hessian.sparseView();

                QP_solver.hessian_.dim_ = numVar;
                QP_solver.hessian_.format_ = HessianFormat::kTriangular;

                QP_solver.hessian_.start_.resize(numVar + 1);

                QP_solver.hessian_.index_.clear();
                QP_solver.hessian_.value_.clear();
                for (Eigen::Index j = 0; j < numVar; ++j)
                {
                    QP_solver.hessian_.start_[j] = QP_solver.hessian_.index_.size();

                    for (Eigen::SparseMatrix<double>::InnerIterator it(Hessian_sparse, j); it; ++it)
                    {
                        if (it.row() >= j)
                        {
                            QP_solver.hessian_.index_.push_back(it.row());
                            QP_solver.hessian_.value_.push_back(it.value());
                        }
                    }
                }

                QP_solver.hessian_.start_[numVar] = QP_solver.hessian_.index_.size();

                HighsStatus return_status = highs.passModel(QP_solver);

                if (return_status != HighsStatus::kOk)
                    throw VerboseError("HiGHS failed to load the model during setup", __FILE__, __LINE__);
            }
            else if (smoothness == 0.0 || penalizationMatrix.rows() == 0)
            {
                penalyzed_A.conservativeResize(numTrainingRows, Eigen::NoChange);
                penalyzed_b.conservativeResize(numTrainingRows);
            }
            else
            {
                std::size_t numElements = elements.size();

                double penalizationDataFrobeniusNorm = numElements * penalizationMatrix.squaredNorm();
            
                std::size_t numPenalizationRows = numElements * penalizationMatrix.rows();

                if (verbose)
                {
                    std::cout << "SAW-ECSW: Penalization Data  numRows : " << numPenalizationRows 
                              << "; Training Data numRows : " << numTrainingRows << std::endl;
                }

                double sqrtlambda = std::sqrt(smoothness * numPenalizationRows * trainingDataFrobeniusNorm / (numTrainingRows * penalizationDataFrobeniusNorm));

                penalyzed_A.conservativeResize(numTrainingRows + numElements * penalizationMatrix.rows(), Eigen::NoChange);
                penalyzed_A.bottomRows(numElements * penalizationMatrix.rows()).setZero();

                penalyzed_b.conservativeResize(numTrainingRows + numElements * penalizationMatrix.rows());

                for (Eigen::Index k(0); k < penalizationMatrix.rows(); ++k)
                {
                    for (std::size_t e(0); e < numElements; ++e)
                    {
                        Eigen::Index row = numTrainingRows + k * numElements + e;

                        for (std::size_t l(0); l < nSubspace; ++l)
                        {
                            penalyzed_A(row, l * numElements + e) = sqrtlambda * penalizationMatrix(k, l);
                        }
                        penalyzed_b(row) = 0.0;
                    }
                }
            }
        }

        void computeSubspaceAdaptiveWeights()
        {
            Eigen::VectorXd solution;

            const Eigen::MatrixXd penalizationMatrix = interpolator.penalizationMatrix();

            if (!std::isinf(smoothnessParameter) || penalizationMatrix.rows() == 0)
            {
                NNLS_solver.compute(penalyzed_A);
            
                NNLS_solver.setVerbosity(verbose);

                solution = NNLS_solver.solve(penalyzed_b, initialGuess);
            
                std::cout << "\n";

                if (NNLS_solver.info() == Eigen::NoConvergence)
                {
                    std::cout << "[WARNING SAW]: SAW-NNLS did not converge to the prescribed tolerance." << std::endl;
                }
                else if (NNLS_solver.info() != Eigen::Success)
                {
                    throw VerboseError("SAW-NNLS solve failed.", __FILE__, __LINE__);
                }
            }
            else
            {
                HighsStatus status = highs.run();

                if (status != HighsStatus::kOk)
                    throw VerboseError("HiGHS failed to solve the QP.", __FILE__, __LINE__);

                if (highs.getModelStatus() != HighsModelStatus::kOptimal)
                    throw VerboseError("QP solution is not optimal.", __FILE__, __LINE__);

                const HighsSolution& highs_solution = highs.getSolution();

                Eigen::VectorXd x(highs_solution.col_value.size());

                for (Eigen::Index i = 0; i < highs_solution.col_value.size(); ++i)
                    x[i] = highs_solution.col_value[i];

                solution = nullSpaceBasis * x;
            }

            for (std::size_t i(0); i < nSubspace; ++i)
            {
                SAW_weights[i] = solution.segment(i * elements.size(), elements.size());
            }

            if (verbose)
            {
                const auto nonPenalyzed_b = penalyzed_b.segment(0, numTrainingRows);
                const auto nonPenalyzed_A = penalyzed_A.topRows(numTrainingRows);

                double relativeResidualError = 
                    (nonPenalyzed_A * solution - nonPenalyzed_b).norm() / nonPenalyzed_b.norm();

                std::cout << "SAW-NNLS total relative residual error on the non penalyzed problem : " << relativeResidualError << std::endl;
            }

            computed = true;
        }

        std::vector<AssemblyElement> getElementWeights(
            const std::array<double, paramDim>& evalParameter
        ) const
        {
            if (!computed)
                throw VerboseError("Cannot interpolate weights without a subsequent call to SAWECSW::computeSubspaceAdaptiveWeights",
                                    __FILE__, __LINE__);

            Eigen::VectorXd weights = interpolator.interpolate(SAW_weights, evalParameter);

            std::vector<AssemblyElement> output;

            output.reserve(weights.size());

            for (Eigen::Index i(0); i < weights.size(); ++i)
            {
                if (weights(i) > 0.0)
                    output.emplace_back(elements[i], weights(i));
            }

            output.shrink_to_fit();

            return output;
        }

        std::vector<AssemblyElement> getElementWeights(
            double evalParameter
        ) const requires (paramDim == 1)
        {
            return getElementWeights(std::array<double, 1>{evalParameter});
        }

        std::pair<Eigen::VectorXd, Eigen::VectorXd> getElementWeightsForHDF5(
            const std::array<double, paramDim>& evalParameter
        ) const // For saving with HDF5Writer
        {
            std::vector<AssemblyElement> ECSW_elems = getElementWeights(evalParameter);

            Eigen::VectorXd elementIDs(ECSW_elems.size());
            Eigen::VectorXd weights(ECSW_elems.size());

            for (std::size_t i = 0; i < ECSW_elems.size(); ++i)
            {
                elementIDs(i) = static_cast<double>(ECSW_elems[i].element);
                weights(i) = ECSW_elems[i].weight;
            }

            return {elementIDs, weights};
        }

        std::pair<Eigen::VectorXd, Eigen::VectorXd> getElementWeightsForHDF5(
            double evalParameter
        ) const requires(paramDim == 1)
        {
            return getElementWeightsForHDF5(std::array<double, 1>{evalParameter});
        }

        const std::array<std::vector<double>, paramDim>& getParameters() const
        {
            return interpolator.getParams();
        }

        const std::vector<std::size_t>& getElements() const
        {
            return elements;
        }

        double getSmoothness() const
        {
            return smoothnessParameter;
        }

        const std::vector<Eigen::VectorXd>& getTrainingWeights() const
        {
            return SAW_weights;
        }
};