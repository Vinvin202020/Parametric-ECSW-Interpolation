#include <FiniteElementSpace/FiniteElementSpace.hpp>

// For now, we have elementsDOFs[e] = mesh.getElement(e); 
// but this is not valid for FE of order higher than 1 !
template <CellType cellType>
FiniteElementSpace<cellType>::FiniteElementSpace(const Mesh<ReferenceCell<cellType>::spatialDim>& mesh, const FiniteElement<cellType>& finiteElement, unsigned int numFields)
:mesh(mesh),
finiteElement(finiteElement),
nFields(numFields),
nScalarDOFs(mesh.numNodes()),
nGlobalDOFs(nScalarDOFs * nFields),
nScalarLocalDOFs(finiteElement.getNumLocalDofs()),
nLocalDOFs(nScalarLocalDOFs * nFields)
{
    elementDOFs.resize(mesh.numElements());
    for (std::size_t e(0); e < mesh.numElements(); ++e)
    {
        const auto& nodes = mesh.getElement(e);
        const std::size_t numNodes = nodes.size();

        auto& dofs = elementDOFs[e];
        dofs.resize(numNodes * nFields);

        for (std::size_t i(0); i < numNodes; ++i)
        {
            const auto nodeID = nodes[i];
            for (unsigned int j(0); j < nFields; ++j)
            {
                dofs[j * numNodes + i] = nodeID + j * nScalarDOFs;
            }
        }
    }
}

template <CellType cellType>
const std::vector<std::size_t>& FiniteElementSpace<cellType>::getElementDOFs(std::size_t element) const
{
    return elementDOFs.at(element);
}

template <CellType cellType>
Eigen::VectorXd FiniteElementSpace<cellType>::getElementCoefficients(std::size_t element, const Eigen::VectorXd& globalCoefs) const
{
    const auto& dofs = elementDOFs[element];

    Eigen::VectorXd local(dofs.size());

    for (std::size_t i = 0; i < dofs.size(); ++i)
        local(i) = globalCoefs(dofs[i]);

    return local;
}


template class FiniteElementSpace<CellType::LINE>;
template class FiniteElementSpace<CellType::TRIANGLE>;
template class FiniteElementSpace<CellType::QUADRILATERAL>;