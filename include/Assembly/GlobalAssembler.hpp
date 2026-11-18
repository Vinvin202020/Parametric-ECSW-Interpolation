#pragma once

#include <concepts>
#include <vector>
#include <utility>

#include <FiniteElementSpace/FiniteElementSpace.hpp>
#include <ROMutilities/ReducedBasis.hpp>
#include <BoundaryConditions/BoundaryConditions.hpp>
#include <Common/Types.hpp>

#include <Eigen/Sparse>
#include <Eigen/Dense>

template <typename LocalContribution>
concept LocalMatrixProvider =
    requires(
        const LocalContribution& contribution,
        std::size_t elem)
    {
        { contribution(elem) } -> std::same_as<Eigen::MatrixXd>;
    };

template <typename LocalContribution>
concept LocalVectorProvider =
    requires(
        const LocalContribution& contribution,
        std::size_t elem)
    {
        { contribution(elem) } -> std::same_as<Eigen::VectorXd>;
    };

template <CellType cellType>
class GlobalAssembler
{
    private:
        const FiniteElementSpace<cellType>& FEspace;

    public:
        GlobalAssembler(const FiniteElementSpace<cellType>& FEspace)
        :FEspace(FEspace)
        {}
        
        template <typename LocalContribution>
        requires LocalMatrixProvider<LocalContribution>
        Eigen::SparseMatrix<double> assemble(const LocalContribution& localContrib) const
        {
            const std::size_t nGlobalDOFs = FEspace.numGlobalDOFs();
            const std::size_t nLocalDOFs = FEspace.numLocalDOFs();
            const std::size_t numElems = FEspace.numElems();

            Eigen::SparseMatrix<double> globalMat(nGlobalDOFs, nGlobalDOFs);

            std::vector<Eigen::Triplet<double>> triplets;

            triplets.reserve(numElems * nLocalDOFs * nLocalDOFs);

            for (std::size_t i(0); i < numElems; ++i)
            {
                const Eigen::MatrixXd localMat = localContrib(i);

                const auto& elemDOFs = FEspace.getElementDOFs(i);
                
                for (std::size_t k(0); k < localMat.rows(); ++k)
                {
                    for (std::size_t j(0); j < localMat.cols(); ++j)
                    {
                        triplets.emplace_back(elemDOFs[k], elemDOFs[j], localMat(k, j));
                    }
                }
            }

            // Duplicate (i,j) indexes are accumulated by setFromTriplets
            globalMat.setFromTriplets(triplets.begin(), triplets.end());

            return globalMat;
        }

        template <typename LocalContribution>
        requires LocalVectorProvider<LocalContribution>
        Eigen::VectorXd assemble(const LocalContribution& localContrib) const
        {
            const std::size_t nGlobalDOFs = FEspace.numGlobalDOFs();
            const std::size_t numElems = FEspace.numElems();

            Eigen::VectorXd globalVec = Eigen::VectorXd::Zero(nGlobalDOFs);

            for (std::size_t i(0); i < numElems; ++i)
            {
                const Eigen::VectorXd localVec = localContrib(i);

                const auto& elemDOFs = FEspace.getElementDOFs(i);
                
                for (std::size_t k(0); k < localVec.size(); ++k)
                {
                    globalVec(elemDOFs[k]) += localVec[k];
                }
            }
            return globalVec;
        }

        // TODO: implement a more efficient one later (to remove dependency on nGlobalDOFs completely)
        template <typename LocalContribution>
        requires LocalMatrixProvider<LocalContribution>
        Eigen::SparseMatrix<double> assemble(const LocalContribution& localContrib, const std::vector<AssemblyElement>& elements) const
        {
            const std::size_t nGlobalDOFs = FEspace.numGlobalDOFs();
            const std::size_t nLocalDOFs = FEspace.numLocalDOFs();
            const std::size_t numElems = elements.size();

            Eigen::SparseMatrix<double> globalMat(nGlobalDOFs, nGlobalDOFs);

            std::vector<Eigen::Triplet<double>> triplets;

            triplets.reserve(numElems * nLocalDOFs * nLocalDOFs);

            for (std::size_t i(0); i < numElems; ++i)
            {
                const std::size_t elem = elements[i].element;
                const double weight = elements[i].weight;

                const Eigen::MatrixXd localMat = localContrib(elem);

                const auto& elemDOFs = FEspace.getElementDOFs(elem);
                
                for (std::size_t k(0); k < localMat.rows(); ++k)
                {
                    for (std::size_t j(0); j < localMat.cols(); ++j)
                    {
                        triplets.emplace_back(elemDOFs[k], elemDOFs[j], weight * localMat(k, j));
                    }
                }
            }

            // Duplicate (i,j) indexes are accumulated by setFromTriplets
            globalMat.setFromTriplets(triplets.begin(), triplets.end());

            return globalMat;
        }

        template <typename LocalContribution>
        requires LocalVectorProvider<LocalContribution>
        Eigen::VectorXd assemble(const LocalContribution& localContrib, const std::vector<AssemblyElement>& elements) const
        {
            const std::size_t nGlobalDOFs = FEspace.numGlobalDOFs();
            const std::size_t numElems = elements.size();

            Eigen::VectorXd globalVec = Eigen::VectorXd::Zero(nGlobalDOFs);

            for (std::size_t i(0); i < numElems; ++i)
            {
                const std::size_t elem = elements[i].element;
                const double weight = elements[i].weight;

                const Eigen::VectorXd localVec = localContrib(elem);

                const auto& elemDOFs = FEspace.getElementDOFs(elem);
                
                for (std::size_t k(0); k < localVec.size(); ++k)
                {
                    globalVec(elemDOFs[k]) += weight * localVec[k];
                }
            }
            return globalVec;
        }
};

template <CellType cellType>
class ReducedAssembler
{
    private:
        const FiniteElementSpace<cellType>& FEspace;
        const ConstraintHandler& constraints;
        const ReducedBasis& redBasis;

        std::vector<Eigen::MatrixXd> localReducedBases;
        std::vector<std::vector<std::pair<std::size_t, std::size_t>>> prescribedDOFs;

        void precomputeLocalInfo()
        {
            const std::size_t redDim = redBasis.reducedDimension();
            const std::size_t numElems = FEspace.numElems();

            localReducedBases.resize(numElems);
            prescribedDOFs.resize(numElems);

            for (std::size_t e = 0; e < numElems; ++e)
            {
                const auto& elemDOFs = FEspace.getElementDOFs(e);

                Eigen::MatrixXd Ve =
                    Eigen::MatrixXd::Zero(elemDOFs.size(), redDim);

                for (std::size_t i = 0; i < elemDOFs.size(); ++i)
                {
                    const auto freeDOF =
                        constraints.getFreeDOF(elemDOFs[i]);

                    if (freeDOF)
                    {
                        Ve.row(i) = redBasis.getBasisRow(*freeDOF);
                    }
                    else
                    {
                        prescribedDOFs[e].emplace_back(i, elemDOFs[i]);
                    }
                }

                localReducedBases[e] = std::move(Ve);
            }
        }

    public:
        ReducedAssembler(const FiniteElementSpace<cellType>& FEspace, const ConstraintHandler& constraints, const ReducedBasis& redBasis)
        :FEspace(FEspace),
        constraints(constraints),
        redBasis(redBasis)
        {
            precomputeLocalInfo();
        }

        Eigen::VectorXd projectElementVector(std::size_t elem, const Eigen::VectorXd& localVector) const
        {
            return localReducedBases[elem].transpose() * localVector;
        }

        Eigen::VectorXd reconstructElementVector(std::size_t elem, const Eigen::VectorXd& reducedVector, double t) const
        {
            Eigen::VectorXd u_e = localReducedBases[elem] * reducedVector;

            for (const auto& [localDOF, fullDOF] : prescribedDOFs[elem])
                u_e(localDOF) = constraints.prescibedValue(fullDOF, t);

            return u_e;
        }
        
        template <typename LocalContribution>
        requires LocalMatrixProvider<LocalContribution>
        Eigen::MatrixXd assemble(const LocalContribution& localContrib) const
        {
            const std::size_t redDim = redBasis.reducedDimension();

            Eigen::MatrixXd reducedMat = Eigen::MatrixXd::Zero(redDim, redDim);

            for (std::size_t e(0); e < FEspace.numElems(); ++e)
            {
                const Eigen::MatrixXd localMat = localContrib(e);

                const Eigen::MatrixXd& Ve = localReducedBases[e];

                reducedMat += Ve.transpose() * localMat * Ve;
            }

            return reducedMat;
        }

        template <typename LocalContribution>
        requires LocalVectorProvider<LocalContribution>
        Eigen::VectorXd assemble(const LocalContribution& localContrib) const
        {
            Eigen::VectorXd reducedVec = Eigen::VectorXd::Zero(redBasis.reducedDimension());

            for (std::size_t e(0); e < FEspace.numElems(); ++e)
            {
                const Eigen::VectorXd localVec = localContrib(e);

                const Eigen::MatrixXd& Ve = localReducedBases[e];

                reducedVec += Ve.transpose() * localVec;
            }

            return reducedVec;
        }

        template <typename LocalContribution>
        requires LocalMatrixProvider<LocalContribution>
        Eigen::MatrixXd assemble(const LocalContribution& localContrib, const std::vector<AssemblyElement>& elements) const
        {
            const std::size_t redDim = redBasis.reducedDimension();

            Eigen::MatrixXd reducedMat = Eigen::MatrixXd::Zero(redDim, redDim);

            for (std::size_t i(0); i < elements.size(); ++i)
            {
                const std::size_t e = elements[i].element;
                const double w_e = elements[i].weight;

                const Eigen::MatrixXd localMat = localContrib(e);

                const Eigen::MatrixXd& Ve = localReducedBases[e];

                reducedMat += w_e * Ve.transpose() * localMat * Ve;
            }

            return reducedMat;
        }

        template <typename LocalContribution>
        requires LocalVectorProvider<LocalContribution>
        Eigen::VectorXd assemble(const LocalContribution& localContrib, const std::vector<AssemblyElement>& elements) const
        {
            const std::size_t redDim = redBasis.reducedDimension();

            Eigen::VectorXd reducedVec = Eigen::VectorXd::Zero(redDim);

            for (std::size_t i(0); i < elements.size(); ++i)
            {
                const std::size_t e = elements[i].element;
                const double w_e = elements[i].weight;

                const Eigen::VectorXd localVec = localContrib(e);

                const Eigen::MatrixXd& Ve = localReducedBases[e];

                reducedVec += w_e * Ve.transpose() * localVec;
            }

            return reducedVec;
        }
};