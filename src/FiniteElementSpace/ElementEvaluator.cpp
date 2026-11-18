#include <FiniteElementSpace/ElementEvaluator.hpp>
#include <mesh/cells.hpp>

template <CellType cellType>
ElementEvaluator<cellType>::ElementEvaluator(
const FiniteElementSpace<cellType>& FEspace,
const ElementGeometry<cellType>& geometry,
const QuadratureRule<cellType>& quadrature)
:quadrature(quadrature),
nFields(FEspace.numFields()),
nScalarLocalDOFs(FEspace.numScalarLocalDOFs())
{
    const auto& mesh = FEspace.getMesh();
    const auto& finiteElem = FEspace.getFE();

    data.resize(mesh.numElements());

    for (size_t e(0); e < mesh.numElements(); ++e)
    {
        data[e].resize(quadrature.numPoints());

        for (size_t q(0); q < quadrature.numPoints(); ++q)
        {
            auto& qData = data[e][q];

            qData.refPosition = quadrature.getPoint(q);

            qData.physPosition = geometry.map(qData.refPosition, e);

            qData.weight = quadrature.getWeight(q);
            
            const auto jacobian = geometry.jacobian(qData.refPosition, e);

            qData.absDetJacobian = std::abs(jacobian.determinant());

            const auto jacobianInvT = jacobian.inverse().transpose();

            qData.basis.resize(finiteElem.getNumLocalDofs());

            for (size_t localDOF_ID(0); localDOF_ID < finiteElem.getNumLocalDofs(); ++localDOF_ID)
            {
                const double value = finiteElem.basisFunction(localDOF_ID, qData.refPosition);

                const auto refGradient = finiteElem.basisGradient(localDOF_ID, qData.refPosition);

                const auto physicalGradient =
                    jacobianInvT * refGradient;
                
                qData.basis[localDOF_ID] = {value, physicalGradient};
            }
        }
    }
}

template class ElementEvaluator<CellType::LINE>;
template class ElementEvaluator<CellType::TRIANGLE>;
template class ElementEvaluator<CellType::QUADRILATERAL>;