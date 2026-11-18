#pragma once

#include <vector>
#include <iostream>
#include <cmath>
#include <utility>

#include <Operators/LocalOperator.hpp>
#include <ROMutilities/ReducedBasis.hpp>
#include <BoundaryConditions/BoundaryConditions.hpp>
#include <Assembly/GlobalAssembler.hpp>
#include <Common/Types.hpp>
#include <Common/CustomErrors.hpp>

#include <ThirdParty/CustomEigenNNLS.hpp>
#include <Eigen/Dense>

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

            if (verbose)
            {
                std::cout << "Number of elements selected by ECSW : " << ECSW_elems.size() << std::endl
                          << "Tolerance on the projected residual error : " << tolerance << std::endl;
            }

            computed = true;
        }

        std::pair<std::vector<std::size_t>, std::vector<Eigen::VectorXd>> computeSubspaceAdaptiveWeights(
            std::size_t maxNumElem,
            double tolerance,
            const std::vector<Eigen::Index>& initialSupport = {}
        )
        {
            if (nSubspace < 2)
                throw VerboseError("SAW-ECSW requires at least two subspaces. Call ECSW::enrichTrainingData to add additional subspaces.",
                                    __FILE__, __LINE__);

            NNLS_solver.compute(G);
            
            NNLS_solver.setMaxNumberOfSelected(maxNumElem);
            NNLS_solver.setTolerance(tolerance);
            NNLS_solver.setVerbosity(verbose);

            std::vector<Eigen::VectorXd> adaptiveWeights = NNLS_solver.solve(b, subspaceStart, initialSupport);
            
            std::cout << "\n";

            if (NNLS_solver.info() != Eigen::Success)
                throw VerboseError("Sparse SAW-NNLS solve did not converge.", __FILE__, __LINE__);


            std::vector<std::size_t> selectedElems;
            selectedElems.reserve(maxNumElem > 0 ? maxNumElem : std::sqrt(G.cols()));

            for (Eigen::Index e(0); e < G.cols(); ++e)
            {
                bool selected = false;

                for (std::size_t k(0); k < nSubspace; ++k)
                {
                    if (adaptiveWeights[k](e) > 0.0)
                    {
                        selected = true;
                        break;
                    }
                }

                if (selected)
                    selectedElems.push_back(e);
            }

            std::vector<Eigen::VectorXd> denseAdaptiveWeights(nSubspace);

            for (std::size_t k(0); k < nSubspace; ++k)
            {
                denseAdaptiveWeights[k].resize(selectedElems.size());

                for (std::size_t i = 0; i < selectedElems.size(); ++i)
                {
                    denseAdaptiveWeights[k](i) = adaptiveWeights[k](selectedElems[i]);
                }
            }

            if (verbose)
            {
                std::cout << "Number of elements selected by SAW-ECSW : " << selectedElems.size() << std::endl
                          << "Tolerance on the projected residual error : " << tolerance << std::endl;
            }

            return {selectedElems, denseAdaptiveWeights};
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