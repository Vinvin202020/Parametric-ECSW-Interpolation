#pragma once

#include <cmath>
#include <cstddef>
#include <vector>
#include <utility>

#include <IO/HDF5Reader.hpp>
#include <mesh/mesh.hpp>
#include <ROMutilities/ReducedBasis.hpp>
#include <BoundaryConditions/BoundaryConditions.hpp>
#include <ECSW/ECSW.hpp>
#include <Common/Types.hpp>
#include <Common/CustomErrors.hpp>

template <unsigned int spatialDim>
Mesh<spatialDim> readMesh(const HDF5Reader& reader)
{
    Eigen::MatrixXd nodes = reader.readDataset("mesh/nodes");
    Eigen::MatrixXd elements = reader.readDataset("mesh/elements");

    if (nodes.cols() != spatialDim)
        throw VerboseError("Dimension of the nodes in the file does not match spatial dimension", __FILE__, __LINE__);

    if (!nodes.allFinite())
        throw VerboseError( "Node coordinates contain non-finite values", __FILE__, __LINE__);
    
    std::vector<Vector<spatialDim>> nodesArray;
    nodesArray.reserve(static_cast<std::size_t>(nodes.rows()));
    
    for (Eigen::Index i(0); i < nodes.rows(); ++i)
    {
        nodesArray.emplace_back(nodes.row(i).transpose());
    }

    std::vector<std::vector<std::size_t>> elementsArray;
    elementsArray.reserve(static_cast<std::size_t>(elements.rows()));
    
    for (Eigen::Index e = 0; e < elements.rows(); ++e)
    { 
        std::vector<std::size_t> connectivity; 
        connectivity.reserve(static_cast<std::size_t>(elements.cols()));

        for (Eigen::Index j = 0; j < elements.cols(); ++j)
        {
            const double value = elements(e, j);
            
            if (!std::isfinite(value) ||
                value < 0.0 ||
                std::floor(value) != value ||
                value >= static_cast<double>(nodes.rows()))
            {
                throw VerboseError( "Invalid node index in mesh connectivity", __FILE__, __LINE__);
            } 
            
            connectivity.push_back(static_cast<std::size_t>(value));
        }

        elementsArray.emplace_back(std::move(connectivity));
    }

    return Mesh<spatialDim>(std::move(nodesArray), std::move(elementsArray));
}

inline ReducedBasis readBasis(const HDF5Reader& reader, const std::string& model = "rom")
{
    return ReducedBasis(reader.readDataset(model + "/basis"), reader.readSizeTAttribute(model, "basisDim"));
}

inline ConstraintHandler readConstraints(const HDF5Reader& reader)
{
    ConstraintHandler output(reader.readSizeTAttribute("/bcs", "numDOFs"));

    Eigen::MatrixXd dirichletBCs;
    if (reader.exists("/bcs/dirichlet_conditions"))
        dirichletBCs = reader.readDataset("/bcs/dirichlet_conditions");
    
    for (Eigen::Index i(0); i < dirichletBCs.rows(); ++i)
    {
        output.addDirichletCondition(static_cast<std::size_t>(dirichletBCs(i,0)), dirichletBCs(i,1));
    }

    Eigen::MatrixXd periodicBCs;
    if (reader.exists("/bcs/periodic_conditions"))
        periodicBCs = reader.readDataset("/bcs/periodic_conditions");

    for (Eigen::Index i(0); i < periodicBCs.rows(); ++i)
    {
        output.addPeriodicCondition({static_cast<std::size_t>(periodicBCs(i,0)), static_cast<std::size_t>(periodicBCs(i,1))});
    }

    return output;
}

inline std::pair<Eigen::VectorXd, Eigen::VectorXd> readECSW(const HDF5Reader& reader, const std::string& model = "hyper_rom")
{
    return {reader.readVector(model + "/ecsw_elements"),
            reader.readVector(model + "/ecsw_weights")};
}

inline SimulationResult readSolutionEvolution(const HDF5Reader& reader, const std::string& model)
{
    return {reader.readDataset(model + "/snapshots"), reader.readVector(model + "/times")};
}