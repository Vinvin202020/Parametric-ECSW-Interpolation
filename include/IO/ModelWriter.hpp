#pragma once

#include <cstddef>
#include <string>
#include <utility>

#include <IO/HDF5Writer.hpp>
#include <mesh/mesh.hpp>
#include <mesh/cells.hpp>
#include <FiniteElementSpace/FiniteElementSpace.hpp>
#include <Common/CustomErrors.hpp>
#include <BoundaryConditions/BoundaryConditions.hpp>

#include <Eigen/Dense>

inline std::string cellTypeToString(CellType cellType)
{
    switch (cellType)
    {
        case CellType::LINE:
            return "LINE";

        case CellType::TRIANGLE:
            return "TRIANGLE";

        case CellType::QUADRILATERAL:
            return "QUADRILATERAL";
    }

    return "UNKNOWN";
}

template <unsigned int spatialDim>
void writeMesh(HDF5Writer& writer, const Mesh<spatialDim>& mesh)
{
    writer.writeDataset("/mesh/nodes", mesh.getNodesMatrixForHDF5());
    writer.writeDataset("/mesh/elements", mesh.getElementsMatrixForHDF5());
    writer.writeAttribute("/mesh", "numElems", static_cast<std::size_t>(mesh.numElements()));
}

template <CellType cellType>
void writeFESpace(HDF5Writer& writer, const FiniteElementSpace<cellType>& FESpace)
{
    writer.writeAttribute("/FESpace", "cellType", cellTypeToString(cellType));
    writer.writeAttribute("/FESpace", "numFields", static_cast<std::size_t>(FESpace.numFields()));
}

inline void writeSolutionEvolution(
    HDF5Writer& writer, 
    const Eigen::MatrixXd& snapshots,
    const Eigen::VectorXd& times,
    const std::string& group = "fom")
{
    if (snapshots.cols() != times.size())
        throw VerboseError(
            "Number of snapshots must match number of time points",
            __FILE__, __LINE__);
    
    writer.writeDataset("/" + group + "/snapshots", snapshots);
    writer.writeDataset("/" + group + "/times", times);
}

inline void writeReducedBasis(
        HDF5Writer& writer, 
    const Eigen::MatrixXd& redBasis,
    const std::string& model = "rom")
{
    if (model != "rom" && model != "hyper_rom")
        throw VerboseError("Provided model is invalid, accepted values are: \"rom\" and \"hyper_rom\"",
            __FILE__,
            __LINE__);

    writer.writeDataset("/" + model + "/basis", redBasis);
}

inline void writeECSW(HDF5Writer& writer, const std::pair<Eigen::VectorXd, Eigen::VectorXd>& ecswData, const std::string& group = "hyper_rom")
{
    writer.writeDataset("/" + group + "/ecsw_elements", ecswData.first);
    writer.writeDataset("/" + group + "/ecsw_weights", ecswData.second);
}

inline void writeBorderConditions(HDF5Writer& writer, const ConstraintHandler& BCs)
{
    Eigen::MatrixXd dirichlet = BCs.getDirichletConditionsForHDF5();
    if (dirichlet.rows() > 0)
        writer.writeDataset("/bcs/dirichlet_conditions", dirichlet);

    Eigen::MatrixXd periodic = BCs.getPeriodicConditionsForHDF5();
    if (periodic.rows() > 0)
        writer.writeDataset("/bcs/periodic_conditions", periodic);

    writer.writeAttribute("/bcs", "numDOFs", BCs.getNumDOFs());
}