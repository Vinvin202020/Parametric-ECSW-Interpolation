#include <iostream>
#include <fstream>
#include <stdexcept>
#include <string>
#include <memory>
#include <cmath>
#include <complex>
#include <chrono>
#include <filesystem>
#include <sstream>
#include <iomanip>
#include <algorithm>
#include <numeric>
#include <vector>

#include <mesh/mesh.hpp>
#include <mesh/generators/HyperRectangleMeshGenerator.hpp>

#include <FiniteElementSpace/FiniteElement.hpp>
#include <FiniteElementSpace/ElementGeometry.hpp>
#include <FiniteElementSpace/ElementIntegrator.hpp>
#include <FiniteElementSpace/ElementEvaluator.hpp>

#include <integrators/Quadratures.hpp>
#include <integrators/TimeIntegrators.hpp>

#include <Operators/LocalOperator.hpp>

#include <Assembly/GlobalAssembler.hpp>

#include <BoundaryConditions/BoundaryConditions.hpp>

#include <Solvers/LinearSolvers.hpp>

#include <ROMutilities/Sinkhorn.hpp>
#include <ROMutilities/ECSWInterpolator.hpp>
#include <ROMutilities/ECSWWeightInterpolator.hpp>
#include <ROMutilities/ECSWPruning.hpp>

#include <Problems/FOM.hpp>
#include <Problems/ROM.hpp>

#include <TestUtils.hpp>

#include <IO/HDF5Writer.hpp>
#include <IO/ModelWriter.hpp>

#include <IO/HDF5Reader.hpp>
#include <IO/ModelReader.hpp>

#include <Common/Types.hpp>

#include <Eigen/Dense>

using namespace std;

template <CellType cellType>
void testMeshGenerator()
{
    cout << "Mesh tests---------------------------------------------------------------------------" << endl;

    static constexpr unsigned int spatialDim = ReferenceCell<cellType>::spatialDim;
    array<unsigned int, spatialDim> ns;
    array<double, spatialDim> Ls;

    if constexpr (cellType == CellType::LINE)
    {
        Ls = {1};
        ns = {3};
    }else{
        Ls = {1,1};
        ns = {3,3};
    }

    StructuredMeshGenerator<spatialDim, cellType> generator(ns, Ls);

    auto mesh = generator.generate();

    for (int i(0); i < mesh.numNodes(); ++i)
    {
        const auto& node = mesh.getNode(i);
        for (const auto& x : node)
        {
            std::cout << x << " ";
        }
        std::cout << "\n";
    }
    for (int i(0); i < mesh.numElements(); ++i)
    {
        const auto& elem = mesh.getElement(i);
        for (const auto& x : elem)
        {
            std::cout << x << " ";
        }
        std::cout << "\n";
    }
    cout << "END Mesh tests-----------------------------------------------------------------------" << endl;
}

void testFE()
{
    cout << "FE tests-----------------------------------------------------------------------------" << endl;

    P1_Line FE_line;

    cout << FE_line.basisFunction(0, Vector<1>(0))<< endl;
    cout << FE_line.basisFunction(0, Vector<1>(0.25))<< endl;
    cout << FE_line.basisFunction(0, Vector<1>(1.0)) << endl;
    cout << FE_line.basisFunction(1, Vector<1>(0.0))<< endl;
    cout << FE_line.basisFunction(1, Vector<1>(0.25))<< endl;
    cout << FE_line.basisFunction(1, Vector<1>(1.0)) << endl;

    cout << "END FE tests-------------------------------------------------------------------------" << endl;
}

void testElemGeom()
{
    cout << "Elem Geom tests----------------------------------------------------------------------" << endl;

    cout << "Line : " << endl;

    StructuredMeshGenerator<1, CellType::LINE> generator0({6}, {1});

    auto mesh0 = generator0.generate();

    ElementGeometry<CellType::LINE> elemGeom0(mesh0);

    Vector<1> test1 = elemGeom0.map(Vector<1>(0.25), 0);

    std::cout << test1.transpose() << "\n";

    Vector<1> test2 = elemGeom0.map(Vector<1>(0.25), 1);

    std::cout << test2.transpose() << "\n";

    cout << "Triangle : " << endl;

    StructuredMeshGenerator<2, CellType::TRIANGLE> generator({3,3}, {1,1});

    auto mesh = generator.generate();

    ElementGeometry<CellType::TRIANGLE> elemGeom(mesh);

    Vector<2> test3 = elemGeom.map(Vector<2>(0, 0), 0);

    std::cout << test3.transpose() << "\n";

    Vector<2> test4 = elemGeom.map(Vector<2>(1, 0), 1);

    std::cout << test4.transpose() << "\n";

    cout << "Rectangle : " << endl;

    StructuredMeshGenerator<2, CellType::QUADRILATERAL> generator2({3,3}, {1,1});

    auto mesh2 = generator2.generate();

    ElementGeometry<CellType::QUADRILATERAL> elemGeom2(mesh2);

    Vector<2> test5 = elemGeom2.map(Vector<2>(1, 0), 0);

    std::cout << test5.transpose() << "\n";

    Vector<2> test6 = elemGeom2.map(Vector<2>(1, 0), 1);

    std::cout << test6.transpose() << "\n";

    cout << "END Elem Geom tests------------------------------------------------------------------" << endl;
}

template <CellType cellType>
void testElemIntegrator(std::array<unsigned int, ReferenceCell<cellType>::spatialDim> ns, std::array<double, ReferenceCell<cellType>::spatialDim> Ls)
{
    StructuredMeshGenerator<ReferenceCell<cellType>::spatialDim, cellType> meshGen(ns, Ls);

    auto mesh = meshGen.generate();

    ElementGeometry<cellType> geometry(mesh);

    const auto& quadrature = getQuadrature<cellType>();

    std::unique_ptr<FiniteElement<cellType>> finiteElem;

    if constexpr (cellType == CellType::TRIANGLE)
    {
        finiteElem = std::make_unique<P1_Triangle>();
    }
    if constexpr (cellType == CellType::QUADRILATERAL)
    {
        finiteElem = std::make_unique<Q1_Quadrilateral>();
    }
    if constexpr (cellType == CellType::LINE)
    {
        finiteElem = std::make_unique<P1_Line>();
    }

    FiniteElementSpace<cellType> FESpace(mesh, *finiteElem, 1);

    ElementEvaluator<cellType> elemEvaluator(FESpace, geometry, quadrature);

    ElementIntegrator<cellType> integrator(
        elemEvaluator
    );

    double result = 0.0;

    auto f = [](const Vector<ReferenceCell<cellType>::spatialDim>&)
            {
                return 1.0;
            };

    for (int i(0); i < mesh.numElements(); ++i)
    {
        result+= integrator.integrate(i,f);
    }

    cout << "For "<< cellTypeToString(cellType) << ": Integral = " << result << '\n';
}

void testElemIntegrators()
{
    cout << "Elem Integrators tests---------------------------------------------------------------" << endl;

    cout << "Target: 500\n";

    testElemIntegrator<CellType::LINE>({10000}, {500});

    testElemIntegrator<CellType::QUADRILATERAL>({100, 100}, {20, 25});

    testElemIntegrator<CellType::TRIANGLE>({100, 100}, {20, 25});

    cout << "END Elem Integrators tests-----------------------------------------------------------" << endl;
}

void testLocalOperators()
{
    cout << "Local operator tests ----------------------------------------------------------------\n";

    constexpr CellType triangle = CellType::TRIANGLE;

    StructuredMeshGenerator<2, triangle> meshGen(
        {2, 2},
        {1.0, 1.0}
    );

    auto mesh = meshGen.generate();

    P1_Triangle finiteElem;

    ElementGeometry<triangle> geometry(mesh);

    const auto& quadrature = getQuadrature<triangle>();
    
    FiniteElementSpace<triangle> FEspace(mesh, finiteElem, 1);

    ElementEvaluator<triangle> elemEvaluator(FEspace, geometry, quadrature);

    ElementIntegrator<triangle> integrator(
        elemEvaluator
    );

    LocalBilinearOperator<triangle> stiffnessOperator(
        elemEvaluator,
        integrator
    );

    LocalLinearOperator<triangle> rhsOperator(
        elemEvaluator,
        integrator
    );

    // Poisson bilinear form:
    // a(phi_i, phi_j) = grad(phi_i) . grad(phi_j)
    auto poissonForm = [](size_t testField, size_t trialField, auto& phi_i, const auto& phi_j, const Vector<2>& x)
    {
        return phi_i.gradient.dot(phi_j.gradient);
    };

    // Constant source f = 1:
    // l(phi_i) = phi_i
    auto rhsForm = [](size_t testField, const auto& phi_i, const Vector<2>& x)
    {
        return phi_i.value;
    };

    cout << "TRIANGLE\n";

    for (std::size_t e = 0; e < mesh.numElements(); ++e)
    {
        const auto Ke =
            stiffnessOperator.getLocalContributions(
                e, poissonForm);

        const auto fe =
            rhsOperator.getLocalContributions(
                e, rhsForm);

        std::cout << "\nElement " << e << '\n';

        std::cout << "K_e =\n"
                  << Ke << '\n';

        std::cout << "f_e =\n"
                  << fe << '\n';
    }

    constexpr CellType square = CellType::QUADRILATERAL;

    StructuredMeshGenerator<2, square> meshGen2(
        {2, 2},
        {1.0, 1.0}
    );

    auto mesh2 = meshGen2.generate();

    Q1_Quadrilateral finiteElem2;

    ElementGeometry<square> geometry2(mesh2);

    const auto& quadrature2 = getQuadrature<square>();

    FiniteElementSpace<square> FEspace2(mesh2, finiteElem2, 1);

    ElementEvaluator<square> elemEvaluator2(FEspace2, geometry2, quadrature2);

    ElementIntegrator<square> integrator2(
        elemEvaluator2
    );

    LocalBilinearOperator<square> stiffnessOperator2(
        elemEvaluator2,
        integrator2
    );

    LocalLinearOperator<square> rhsOperator2(
        elemEvaluator2,
        integrator2
    );

    cout << "SQUARE\n";

    for (std::size_t e = 0; e < mesh2.numElements(); ++e)
    {
        const auto Ke =
            stiffnessOperator2.getLocalContributions(
                e, poissonForm);

        const auto fe =
            rhsOperator2.getLocalContributions(
                e, rhsForm);

        std::cout << "\nElement " << e << '\n';

        std::cout << "K_e =\n"
                  << Ke << '\n';

        std::cout << "f_e =\n"
                  << fe << '\n';
    }

    cout << "END Local operator tests ------------------------------------------------------------\n";
}

template <CellType cellType>
void testPoissonProblem(unsigned int numNodesX, unsigned int numNodesY)
{
    static_assert(cellType != CellType::LINE);

    StructuredMeshGenerator<2, cellType> meshGen({numNodesX, numNodesY}, {1.0,1.0});

    auto mesh = meshGen.generate();

    std::unique_ptr<FiniteElement<cellType>> finiteElem;

    if constexpr (cellType == CellType::TRIANGLE)
    {
        finiteElem = std::make_unique<P1_Triangle>();
    }
    else
    {
        finiteElem = std::make_unique<Q1_Quadrilateral>();
    }

    FiniteElementSpace<cellType> FEspace(mesh, *finiteElem, 1);

    ElementGeometry<cellType> geometry(mesh);

    const auto& quadrature = getQuadrature<cellType>();

    ElementEvaluator<cellType> elemEvaluator(FEspace, geometry, quadrature);

    ElementIntegrator<cellType> integrator(
        elemEvaluator
    );

    // Poisson bilinear form:
    // a(phi_i, phi_j) = grad(phi_i) . grad(phi_j)
    auto poissonForm = [](size_t testField, size_t trialField, const auto& phi_i, const auto& phi_j, const Vector<2>& x)
    {
        return phi_i.gradient.dot(phi_j.gradient);
    };

    // Source f = 2y(1-y) + 2x(1-x):
    auto rhsForm = [](size_t testField, const auto& phi_i, const Vector<2>& x)
    {
        const double f =
            2.0 * x[1] * (1.0 - x[1])
          + 2.0 * x[0] * (1.0 - x[0]);
        return f * phi_i.value;
    };

    LocalBilinearOperator<cellType> stiffnessOperator(
        elemEvaluator,
        integrator
    );

    LocalLinearOperator<cellType> rhsOperator(
        elemEvaluator,
        integrator
    );

    GlobalAssembler<cellType> assembler(FEspace);

    auto localContribRHS = [&](std::size_t elem)
    {
        return rhsOperator.getLocalContributions(elem, rhsForm);
    };

    Eigen::VectorXd rhsFullVec = assembler.assemble(localContribRHS);

    auto localContribLHS = [&](std::size_t elem)
    {
        return stiffnessOperator.getLocalContributions(elem, poissonForm);
    };

    Eigen::SparseMatrix<double> lhsFullMat = assembler.assemble(localContribLHS);

    ConstraintHandler bcs(rhsFullVec.size());

    for (unsigned int i(0); i < numNodesX; ++i)
    {
        bcs.addDirichletCondition(i);
        bcs.addDirichletCondition(numNodesX * (numNodesY - 1) + i);
    }
    for (unsigned int i(1); i < numNodesY-1; ++i)
    {
        bcs.addDirichletCondition(numNodesX * i);
        bcs.addDirichletCondition(numNodesX * i + numNodesX - 1);
    }

    Eigen::SparseMatrix<double> lhsFreeFree = bcs.reduceMatrix(lhsFullMat);
    Eigen::VectorXd rhsFree = bcs.reduceResidual(rhsFullVec);

    CGSolver solver(1000, 1e-8, true);

    Eigen::VectorXd solutionFree = solver.solve(lhsFreeFree, rhsFree);

    Eigen::VectorXd solutionFull = bcs.reconstruct(solutionFree, 0.0);

    auto trueSol = [](const Vector<2>& x)
    {
        return x[0] * (1.0 - x[0]) * x[1] * (1.0 - x[1]);
    };

    double errorSquared = 0.0;
    double exactSquared = 0.0;

    for (std::size_t i = 0; i < mesh.numNodes(); ++i)
    {
        const auto& node = mesh.getNode(i);

        const double error = solutionFull(i) - trueSol(node);

        errorSquared += error * error;
        exactSquared += trueSol(node) * trueSol(node);
    }

    const double relativeError =
        std::sqrt(errorSquared / exactSquared);

    cout << "Nodal relative L2 error: " << relativeError << endl;
}

void testPoissonProblem1D(unsigned int numNodes)
{
    static constexpr CellType cellType = CellType::LINE;

    StructuredMeshGenerator<1, cellType> meshGen({numNodes}, {1.0});

    auto mesh = meshGen.generate();

    P1_Line finiteElem;

    FiniteElementSpace<cellType> FEspace(mesh, finiteElem, 1);

    ElementGeometry<cellType> geometry(mesh);

    const auto& quadrature = getQuadrature<cellType>();

    ElementEvaluator<cellType> elemEvaluator(FEspace, geometry, quadrature);

    ElementIntegrator<cellType> integrator(
        elemEvaluator
    );

    // Poisson bilinear form:
    // a(phi_i, phi_j) = grad(phi_i) . grad(phi_j)
    auto poissonForm = [](size_t testField, size_t trialField, const auto& phi_i, const auto& phi_j, const Vector<1>& x)
    {
        return phi_i.gradient.dot(phi_j.gradient);
    };

    // Source f = pi² * sin(pi*x)
    auto rhsForm = [](size_t testField, const auto& phi_i, const Vector<1>& x)
    {
        const double f = M_PI * M_PI * std::sin(M_PI * x[0]);
        return f * phi_i.value;
    };

    LocalBilinearOperator<cellType> stiffnessOperator(
        elemEvaluator,
        integrator
    );

    LocalLinearOperator<cellType> rhsOperator(
        elemEvaluator,
        integrator
    );

    GlobalAssembler<cellType> assembler(FEspace);

    auto localContribRHS = [&](std::size_t elem)
    {
        return rhsOperator.getLocalContributions(elem, rhsForm);
    };

    Eigen::VectorXd rhsFullVec = assembler.assemble(localContribRHS);

    auto localContribLHS = [&](std::size_t elem)
    {
        return stiffnessOperator.getLocalContributions(elem, poissonForm);
    };

    Eigen::SparseMatrix<double> lhsFullMat = assembler.assemble(localContribLHS);

    ConstraintHandler bcs(rhsFullVec.size());

    bcs.addDirichletCondition(0);
    bcs.addDirichletCondition(numNodes - 1);

    Eigen::SparseMatrix<double> lhsFreeFree = bcs.reduceMatrix(lhsFullMat);
    Eigen::VectorXd rhsFree = bcs.reduceResidual(rhsFullVec);

    CGSolver solver(1000, 1e-8, true);

    Eigen::VectorXd solutionFree = solver.solve(lhsFreeFree, rhsFree);
    Eigen::VectorXd solutionFull = bcs.reconstruct(solutionFree, 0.0);

    auto trueSol = [](const Vector<1>& x)
    {
        return std::sin(M_PI * x[0]);
    };

    double errorSquared = 0.0;
    double exactSquared = 0.0;

    for (std::size_t i = 0; i < mesh.numNodes(); ++i)
    {
        const auto& node = mesh.getNode(i);

        const double error = solutionFull(i) - trueSol(node);

        errorSquared += error * error;
        exactSquared += trueSol(node) * trueSol(node);
    }

    const double relativeError =
        std::sqrt(errorSquared / exactSquared);

    cout << "Nodal relative L2 error: " << relativeError << endl;
}

template <CellType cellType>
void testNonLinearDiffusionProblem2D(unsigned int nx, unsigned int ny)
{
    static constexpr int spatialDim = ReferenceCell<cellType>::spatialDim;

    StructuredMeshGenerator<spatialDim, cellType> meshGen({nx, ny}, {1,1});

    auto mesh = meshGen.generate();

    const auto& FE = getFiniteElement<cellType>();

    FiniteElementSpace<cellType> FESpace(mesh, FE, 1);

    auto trueSolution = [](const Vector<spatialDim>& x, double t)
    {
        return std::exp(-t) * std::sin(M_PI * x[0]) * std::sin(M_PI * x[1]);
    };

    auto source = [&](std::size_t testField, const Vector<spatialDim>& x, double t)
    {
        const auto u = trueSolution(x, t);

        double cosx = std::cos(M_PI * x[0]);
        double sinx = std::sin(M_PI * x[0]);
        double cosy = std::cos(M_PI * x[1]);
        double siny = std::sin(M_PI * x[1]);

        return -u + 2 * M_PI * M_PI * u * (1 + u * u) 
            - 2 * u * M_PI * M_PI * std::exp(-2 * t) *
            (cosx * cosx * siny * siny + cosy * cosy * sinx * sinx);
    };

    ConstraintHandler bcs(nx * ny);

    for (unsigned int i(0); i < nx; ++i)
    {
        bcs.addDirichletCondition(i);
        bcs.addDirichletCondition(nx * (ny - 1) + i);
    }
    for (unsigned int i(1); i < ny-1; ++i)
    {
        bcs.addDirichletCondition(nx * i);
        bcs.addDirichletCondition(nx * i + nx - 1);
    }

    NonlinearDiffusionFOM<cellType> NonlineFOM(FESpace, bcs, source);

    //CGSolver linSolver(100, 1e-8, false); //Positive-semidefinite matrices
    //SparseLLTSolver linSolver(false); // Symmetric positive-definite matrices
    SparseLUSolver linSolver(false); //General non-symmetric matrices

    BackwardEuler<NonlinearDiffusionFOM<cellType>, SparseLUSolver> timeIntegrator(linSolver);

    double dt = 1e-3;

    timeIntegrator.setup(NonlineFOM, dt);

    Eigen::VectorXd u_full(nx * ny);

    for (std::size_t i = 0; i < mesh.numNodes(); ++i)
    {
        u_full(i) = trueSolution(mesh.getNode(i), 0.0);
    }

    Eigen::VectorXd u_prev = bcs.extractIndependent(u_full);

    double Tmax = 501 * dt;

    unsigned int numIter = 0;

    auto start = std::chrono::steady_clock::now();

    while (timeIntegrator.getTime() < Tmax)
    {
        if (numIter % 1000 == 0)
        {
            double currentTime = timeIntegrator.getTime();

            cout << "Nodal relative L2 error at time " << currentTime << ": ";

            u_full = bcs.reconstruct(u_prev, currentTime);

            double errorSquared = 0.0;
            double exactSquared = 0.0;

            for (std::size_t i = 0; i < mesh.numNodes(); ++i)
            {
                const auto& node = mesh.getNode(i);

                const double error = u_full(i) - trueSolution(node, currentTime);

                errorSquared += error * error;
                exactSquared += trueSolution(node, currentTime) * trueSolution(node, currentTime);
            }
            const double relativeError =
                    std::sqrt(errorSquared / exactSquared);

            cout << relativeError << endl;
        }

        u_prev = timeIntegrator.step(NonlineFOM, u_prev, dt);
        ++numIter;
    }
    auto end = std::chrono::steady_clock::now();

    double totalTime =
        std::chrono::duration<double>(end - start).count();

    cout << "Total solve time : " << totalTime << endl;
}

template <CellType cellType>
void testReactionDiffusionSystem2D(unsigned int nx, unsigned int ny, double d, double mu)
{
    static constexpr int spatialDim = ReferenceCell<cellType>::spatialDim;

    StructuredMeshGenerator<spatialDim, cellType> meshGen({nx, ny}, {1,1});

    auto mesh = meshGen.generate();

    const auto& FE = getFiniteElement<cellType>();

    FiniteElementSpace<cellType> FESpace(mesh, FE, 2);

    auto trueSolution = [](std::size_t field, const Vector<spatialDim>& x, double t)
    {
        if (field == 0)
        {
            return std::exp(-t) * std::sin(M_PI * x[0]) * std::sin(M_PI * x[1]);
        }
        else
        {
            return std::exp(-t) * std::sin(2 * M_PI * x[0]) * std::sin(M_PI * x[1]);
        }
    };

    auto source = [&](std::size_t testField, const Vector<spatialDim>& x, double t)
    {
        const auto u = trueSolution(0, x, t);
        const auto v = trueSolution(1, x, t);

        double rho = u * u + v * v;

        if (testField == 0)
        {
            return (2 * M_PI * M_PI * d - 2 + rho) * u - mu * rho * v;
        }
        else
        {
            return (5 * M_PI * M_PI * d - 2 + rho) * v + mu * rho * u;
        }
    };

    ConstraintHandler bcs(2 * nx * ny);

    for (unsigned int i(0); i < nx; ++i)
    {
        bcs.addDirichletCondition(i);
        bcs.addDirichletCondition(nx * ny + i);
        bcs.addDirichletCondition(nx * (ny - 1) + i);
        bcs.addDirichletCondition(nx * ny + nx * (ny - 1) + i);
    }
    for (unsigned int i(1); i < ny - 1; ++i)
    {
        bcs.addDirichletCondition(nx * i);
        bcs.addDirichletCondition(nx * ny + nx * i);
        bcs.addDirichletCondition(nx * i + nx - 1);
        bcs.addDirichletCondition(nx * ny + nx * i + nx - 1);
    }

    ReactionDiffusionFOM<cellType> reactionDiffusionFOM(FESpace, bcs, source, d, mu);

    //CGSolver linSolver(100, 1e-8, false); //Positive-semidefinite matrices
    //SparseLLTSolver linSolver(false); // Symmetric positive-definite matrices
    SparseLUSolver linSolver(false); //General non-symmetric matrices

    BackwardEuler<ReactionDiffusionFOM<cellType>, SparseLUSolver> timeIntegrator(linSolver);

    double dt = 1e-3;

    timeIntegrator.setup(reactionDiffusionFOM, dt);

    Eigen::VectorXd u_full(2 * nx * ny);

    for (std::size_t i = 0; i < mesh.numNodes(); ++i)
    {
        u_full(i) = trueSolution(0, mesh.getNode(i), 0.0);
        u_full(mesh.numNodes() + i) = trueSolution(1, mesh.getNode(i), 0.0);
    }

    Eigen::VectorXd u_prev = bcs.extractIndependent(u_full);

    double Tmax = 100 * dt;

    unsigned int numIter = 0;

    auto start = std::chrono::steady_clock::now();

    while (timeIntegrator.getTime() < Tmax)
    {
        if (numIter % 1 == 0)
        {
            double currentTime = timeIntegrator.getTime();

            u_full = bcs.reconstruct(u_prev, currentTime);

            cout << "Nodal relative L2 error at time " << currentTime << ": for u => ";

            double errorSquared = 0.0;
            double exactSquared = 0.0;

            for (std::size_t i = 0; i < mesh.numNodes(); ++i)
            {
                const auto& node = mesh.getNode(i);

                const double error = u_full(i) - trueSolution(0, node, currentTime);

                errorSquared += error * error;
                exactSquared += trueSolution(0, node, currentTime) * trueSolution(0, node, currentTime);
            }
            double relativeError =
                    std::sqrt(errorSquared / exactSquared);

            cout << relativeError << " | for v => ";

            errorSquared = 0.0;
            exactSquared = 0.0;

            for (std::size_t i = 0; i < mesh.numNodes(); ++i)
            {
                const auto& node = mesh.getNode(i);

                const double error = u_full(i + mesh.numNodes()) - trueSolution(1, node, currentTime);

                errorSquared += error * error;
                exactSquared += trueSolution(1, node, currentTime) * trueSolution(1, node, currentTime);
            }
            relativeError = std::sqrt(errorSquared / exactSquared);

            cout << relativeError << endl;
        }

        u_prev = timeIntegrator.step(reactionDiffusionFOM, u_prev, dt);
        ++numIter;
    }
    auto end = std::chrono::steady_clock::now();

    double totalTime =
        std::chrono::duration<double>(end - start).count();

    cout << "Total solve time : " << totalTime << endl;
}

template <CellType cellType>
void testHeatEquationROM(unsigned int nx, unsigned int ny)
{
    static constexpr int spatialDim = ReferenceCell<cellType>::spatialDim;

    StructuredMeshGenerator<spatialDim, cellType> meshGen({nx, ny}, {1,1});

    auto mesh = meshGen.generate();

    const auto& FE = getFiniteElement<cellType>();

    FiniteElementSpace<cellType> FESpace(mesh, FE, 1);

    auto trueSolution = [](std::size_t field, const Vector<spatialDim>& x, double t)
    {
        
        const double X = x(0);
        const double Y = x(1);

        return std::exp(-t) * std::sin(M_PI * X) * std::sin(M_PI * Y)
            + 0.5 * std::exp(-4.0 * t) * std::sin(2.0 * M_PI * X) * std::sin(2.0 * M_PI * Y)
            + (1.0 / 3.0) * std::exp(-9.0 * t) * std::sin(3.0 * M_PI * X) * std::sin(3.0 * M_PI * Y);
    };

    auto source = [&](std::size_t testField, const Vector<spatialDim>& x, double t)
    {
        const double X = x(0);
        const double Y = x(1);

        return (2.0 * M_PI * M_PI - 1.0)
                * std::exp(-t)
                * std::sin(M_PI * X) * std::sin(M_PI * Y)

            + (4.0 * M_PI * M_PI - 2.0)
                * std::exp(-4.0 * t)
                * std::sin(2.0 * M_PI * X) * std::sin(2.0 * M_PI * Y)

            + (6.0 * M_PI * M_PI - 3.0)
                * std::exp(-9.0 * t)
                * std::sin(3.0 * M_PI * X) * std::sin(3.0 * M_PI * Y);
    };

    ConstraintHandler bcs(nx * ny);

    for (unsigned int i(0); i < nx; ++i)
    {
        bcs.addDirichletCondition(i);
        bcs.addDirichletCondition(nx * (ny - 1) + i);
    }
    for (unsigned int i(1); i < ny - 1; ++i)
    {
        bcs.addDirichletCondition(nx * i);
        bcs.addDirichletCondition(nx * i + nx - 1);
    }

    HeatEquationFOM<cellType> heatEquationFOM(FESpace, bcs, source);

    //CGSolver linSolver(100, 1e-8, false); //Positive-semidefinite matrices
    //SparseLLTSolver linSolver(false); // Symmetric positive-definite matrices
    SparseLUSolver linSolver(false); //General non-symmetric matrices

    BackwardEuler<HeatEquationFOM<cellType>, SparseLUSolver> timeIntegrator(linSolver);

    Eigen::VectorXd u_full = TestUtils::evaluateNodalSolution(FESpace, trueSolution, 0.0);

    Eigen::VectorXd u_prev = bcs.extractIndependent(u_full);

    double dt = 1e-3;
    double numSteps = 1000;

    auto start = std::chrono::steady_clock::now();

    auto result = timeIntegrator.solve(heatEquationFOM, u_prev, dt, numSteps, 10);

    auto end = std::chrono::steady_clock::now();

    double totalTime =
        std::chrono::duration<double>(end - start).count();

    const auto& snapshots = result.snapshots;

    cout << "|FOM|---------------------------------------------------------------" << endl;
    cout << "Total solve time : " << totalTime << endl;

    cout << "Initial relative L2 error: " << TestUtils::relativeL2Error(
        trueSolution, FESpace, heatEquationFOM.getIntegrator(),
        heatEquationFOM.getEvaluator(), heatEquationFOM.fullSolution(snapshots.col(0), result.times(0)), 0.0)[0]
        << endl << "Initial relative nodal error: "
        << TestUtils::relativeL2NodalError(heatEquationFOM.fullSolution(snapshots.col(0), result.times(0)), TestUtils::evaluateNodalSolution(FESpace, trueSolution, 0.0))
        << endl;

    cout << "Final relative L2 error: " << TestUtils::relativeL2Error(
        trueSolution, FESpace, heatEquationFOM.getIntegrator(),
        heatEquationFOM.getEvaluator(), heatEquationFOM.fullSolution(snapshots.col(snapshots.cols() - 1), result.times(snapshots.cols() - 1)), numSteps*dt)[0]
        << endl << "Final relative nodal error: "
        << TestUtils::relativeL2NodalError(heatEquationFOM.fullSolution(snapshots.col(snapshots.cols() - 1), result.times(snapshots.cols() - 1)), TestUtils::evaluateNodalSolution(FESpace, trueSolution, dt * numSteps))
        << endl;

    ReducedBasis redBasis(POD::compute(snapshots, 1e-4, true));

    ProblemROM<HeatEquationFOM<cellType>> ROM(heatEquationFOM, redBasis);

    DenseLUSolver denseLinSolver(false);

    BackwardEuler<ProblemROM<HeatEquationFOM<cellType>>, DenseLUSolver> timeIntegratorROM(denseLinSolver);

    Eigen::VectorXd q_prev = redBasis.project(bcs.extractIndependent(u_full));

    start = std::chrono::steady_clock::now();

    result = timeIntegratorROM.solve(ROM, q_prev, dt, numSteps, 10);

    end = std::chrono::steady_clock::now();

    const auto& redSnaps = result.snapshots;

    totalTime =
        std::chrono::duration<double>(end - start).count();

    cout << "|ROM|---------------------------------------------------------------" << endl;
    cout << "Total solve time : " << totalTime << endl;

    cout << "Initial relative L2 error: " << TestUtils::relativeL2Error(
        trueSolution, FESpace, heatEquationFOM.getIntegrator(), 
        heatEquationFOM.getEvaluator(), ROM.fullSolution(redSnaps.col(0), 0.0), 0.0)[0]
        << endl << "Initial relative nodal error: "
        << TestUtils::relativeL2NodalError(ROM.fullSolution(redSnaps.col(0), 0.0), TestUtils::evaluateNodalSolution(FESpace, trueSolution, 0.0))
        << endl;

    cout << "Final relative L2 error: " << TestUtils::relativeL2Error(
        trueSolution, FESpace, heatEquationFOM.getIntegrator(),
        heatEquationFOM.getEvaluator(), ROM.fullSolution(redSnaps.col(redSnaps.cols() - 1), timeIntegratorROM.getTime()), numSteps*dt)[0]
        << endl << "Final relative nodal error: "
        << TestUtils::relativeL2NodalError(ROM.fullSolution(redSnaps.col(redSnaps.cols() - 1), timeIntegratorROM.getTime()), TestUtils::evaluateNodalSolution(FESpace, trueSolution, dt * numSteps))
        << endl;
}

template <CellType cellType>
void simulateReactionDiffusionSystem2D(
    unsigned int nx, unsigned int ny, double d, double mu,
    double lx = 1.0, double ly = 1.0, double xl = 0.0, double yd = 0.0)
{
    static constexpr int spatialDim = ReferenceCell<cellType>::spatialDim;

    StructuredMeshGenerator<spatialDim, cellType> meshGen({nx, ny}, {lx,ly}, {xl, yd});

    auto mesh = meshGen.generate();

    const auto& FE = getFiniteElement<cellType>();

    FiniteElementSpace<cellType> FESpace(mesh, FE, 2);

    
    auto initialCondition = [](size_t field, const Vector<spatialDim>& X, double t)
    {
        double x = X[0];
        double y = X[1];

        double r = sqrt(x * x + y * y);
        
        if (field == 0)
            return tanh(r * cos(atan2(y,x) - r));
        if (field == 1)
            return tanh(r * sin(atan2(y,x) - r));
        throw VerboseError("field superior to 1 is nonsensical here", __FILE__, __LINE__);
    };
    

    auto source = [](size_t field, const Vector<spatialDim>& X, double t)
    {
        return 0.0;
    };

    ConstraintHandler bcs(2 * mesh.numNodes());

    unsigned int stride = mesh.numNodes();

    for (unsigned int i(0); i < nx; ++i)
    {
        bcs.addPeriodicCondition({i, (ny - 1) * nx + i});
        bcs.addPeriodicCondition({stride + i, stride + (ny - 1) * nx + i});
    }
    for (unsigned int j(1); j < ny - 1; ++j)
    {
        bcs.addPeriodicCondition({j * nx, j * nx + (nx - 1)});
        bcs.addPeriodicCondition({stride + j * nx, stride + j * nx + (nx - 1)});
    }

    ReactionDiffusionFOM<cellType> reactionDiffusionFOM(FESpace, bcs, source, d, mu);

    //CGSolver linSolver(100, 1e-8, false); //Positive-semidefinite matrices
    //SparseLLTSolver linSolver(false); // Symmetric positive-definite matrices
    SparseLUSolver linSolver(false); //General non-symmetric matrices

    BackwardEuler<ReactionDiffusionFOM<cellType>, SparseLUSolver> timeIntegrator(linSolver);

    const double dt = 5e-2;
    const unsigned int numIter = 800;
    const unsigned int snapshotFrequency = 4;

    timeIntegrator.setup(reactionDiffusionFOM, dt);

    const Eigen::VectorXd u0 = 
        TestUtils::evaluateNodalSolution(FESpace, initialCondition, 0.0);

    Eigen::VectorXd u_prev = bcs.extractIndependent(u0);

    auto start = std::chrono::steady_clock::now();

    const SimulationResult FOM_results = 
        timeIntegrator.solve(reactionDiffusionFOM, u_prev, dt, numIter, snapshotFrequency);

    auto end = std::chrono::steady_clock::now();

    double totalTime =
        std::chrono::duration<double>(end - start).count();

    cout << "FOM Total solve time : " << totalTime << endl;

    auto snapshots = FOM_results.snapshots;

    ReducedBasis redBasis(POD::compute(snapshots, 1e-4, true));

    snapshots = bcs.reconstruct(snapshots, FOM_results.times);

    ProblemROM<ReactionDiffusionFOM<cellType>> ROM(reactionDiffusionFOM, redBasis);

    DenseLUSolver denseLinSolver(false);

    BackwardEuler<ProblemROM<ReactionDiffusionFOM<cellType>>, DenseLUSolver> timeIntegratorROM(denseLinSolver);

    timeIntegratorROM.setup(ROM, dt);

    Eigen::VectorXd q_prev = redBasis.project(bcs.extractIndependent(u0));

    start = std::chrono::steady_clock::now();

    const SimulationResult ROM_results = 
        timeIntegratorROM.solve(ROM, q_prev, dt, numIter, snapshotFrequency);

    end = std::chrono::steady_clock::now();

    totalTime =
        std::chrono::duration<double>(end - start).count();

    cout << "ROM Total solve time : " << totalTime << endl;

    Eigen::MatrixXd ROM_snapshots = 
        bcs.reconstruct(redBasis.matrix() * ROM_results.snapshots, ROM_results.times);

    const std::filesystem::path outputDir =
        std::filesystem::path(PROJECT_ROOT) / "data" / "SimulationData" / "ReactionDiffusion";

    //std::filesystem::create_directories(outputDir);

    std::ostringstream filename;
    filename << "results_mu_" << std::fixed << std::setprecision(3) << mu
             << "_d_" << d << ".h5";

    HDF5Writer writer(outputDir / filename.str());

    // Mesh
    writer.writeDataset("/mesh/nodes", mesh.getNodesMatrixForHDF5());
    writer.writeAttribute("/mesh", "nx", static_cast<std::size_t>(nx));
    writer.writeAttribute("/mesh", "ny", static_cast<std::size_t>(ny));

    // Simulation data
    writer.writeDataset("/time/values", FOM_results.times);
    writer.writeDataset("/fom/snapshots", snapshots);
    writer.writeDataset("/rom/snapshots", ROM_snapshots);
    writer.writeDataset("/rom/basis", redBasis.matrix());

    // PDE parameters
    writer.writeAttribute("/metadata", "diffusion", d);
    writer.writeAttribute("/metadata", "reaction_parameter", mu);
}

template <CellType cellType>
void simulateReactionDiffusionSystem2DHyperReduced(
    unsigned int nx, unsigned int ny, double d, double mu,
    double lx = 1.0, double ly = 1.0, double xl = 0.0, double yd = 0.0)
{
    static constexpr int spatialDim = ReferenceCell<cellType>::spatialDim;

    StructuredMeshGenerator<spatialDim, cellType> meshGen({nx, ny}, {lx,ly}, {xl, yd});

    auto mesh = meshGen.generate();

    const auto& FE = getFiniteElement<cellType>();

    FiniteElementSpace<cellType> FESpace(mesh, FE, 2);

    
    auto initialCondition = [](size_t field, const Vector<spatialDim>& X, double t)
    {
        double x = X[0];
        double y = X[1];

        double r = sqrt(x * x + y * y);
        
        if (field == 0)
            return tanh(r * cos(atan2(y,x) - r));
        if (field == 1)
            return tanh(r * sin(atan2(y,x) - r));
        throw VerboseError("field superior to 1 is nonsensical here", __FILE__, __LINE__);
    };
    

    auto source = [](size_t field, const Vector<spatialDim>& X, double t)
    {
        return 0.0;
    };

    ConstraintHandler bcs(2 * mesh.numNodes());

    unsigned int stride = mesh.numNodes();

    for (unsigned int i(0); i < nx; ++i)
    {
        bcs.addPeriodicCondition({i, (ny - 1) * nx + i});
        bcs.addPeriodicCondition({stride + i, stride + (ny - 1) * nx + i});
    }
    for (unsigned int j(1); j < ny - 1; ++j)
    {
        bcs.addPeriodicCondition({j * nx, j * nx + (nx - 1)});
        bcs.addPeriodicCondition({stride + j * nx, stride + j * nx + (nx - 1)});
    }

    /*
    ReactionDiffusionFOM<cellType> reactionDiffusionFOM(FESpace, bcs, source, d, mu);

    //CGSolver linSolver(100, 1e-8, false); //Positive-semidefinite matrices
    //SparseLLTSolver linSolver(false); // Symmetric positive-definite matrices
    SparseLUSolver linSolver(false); //General non-symmetric matrices

    BackwardEuler<ReactionDiffusionFOM<cellType>, SparseLUSolver> timeIntegrator(linSolver);
    */

    const double dt = 5e-2;
    const unsigned int numIter = 800;
    const unsigned int snapshotFrequency = 4;

    //timeIntegrator.setup(reactionDiffusionFOM, dt);

    const Eigen::VectorXd u0 = 
        TestUtils::evaluateNodalSolution(FESpace, initialCondition, 0.0);

    /*
    Eigen::VectorXd u_prev = bcs.extractIndependent(u0);

    auto start = std::chrono::steady_clock::now();

    const SimulationResult FOM_results = 
        timeIntegrator.solve(reactionDiffusionFOM, u_prev, dt, numIter, snapshotFrequency);

    auto end = std::chrono::steady_clock::now();

    double totalTime =
        std::chrono::duration<double>(end - start).count();

    cout << "FOM Total solve time : " << totalTime << endl;
    */

    const std::filesystem::path inputDir =
        std::filesystem::path(PROJECT_ROOT) / "data" / "SimulationData" / "ReactionDiffusion" / "LocalPOD";

    std::ostringstream filename1;
    filename1 << "results_hyperRed_mu_" << std::fixed << std::setprecision(3) << 1.0
             << "_d_" << d << ".h5";

    std::ostringstream filename2;
    filename2 << "results_hyperRed_mu_" << std::fixed << std::setprecision(3) << 1.5
             << "_d_" << d << ".h5";

    HDF5Reader reader1(inputDir / filename1.str());
    HDF5Reader reader2(inputDir / filename2.str());

    auto snapshots1 = readSolutionEvolution(reader1, "fom").snapshots;
    auto snapshots2 = readSolutionEvolution(reader2, "fom").snapshots;

    Eigen::MatrixXd snapshotsForPOD(snapshots1.rows(), snapshots1.cols() + snapshots2.cols());

    snapshotsForPOD << snapshots1, snapshots2;

    const ReducedBasis redBasis(POD::compute(bcs.extractIndependent(snapshotsForPOD), 0.5e-4, true));

    ReactionDiffusionROM<cellType> ROM(FESpace, bcs, d, mu, redBasis);

    DenseLUSolver denseLinSolver(false);

    BackwardEuler<ReactionDiffusionROM<cellType>, DenseLUSolver> timeIntegratorROM(denseLinSolver);

    timeIntegratorROM.setup(ROM, dt);

    const Eigen::VectorXd q_prev = redBasis.project(bcs.extractIndependent(u0));

    auto start2 = std::chrono::steady_clock::now();

    const SimulationResult ROM_results = 
        timeIntegratorROM.solve(ROM, q_prev, dt, numIter, snapshotFrequency);

    auto end2 = std::chrono::steady_clock::now();

    double totalTime2 =
        std::chrono::duration<double>(end2 - start2).count();

    cout << "ROM Total solve time : " << totalTime2 << endl;

    Eigen::MatrixXd ROM_snapshots = 
        bcs.reconstruct(redBasis.reconstruct(ROM_results.snapshots), ROM_results.times);

    std::ostringstream filenameFOM;
    filenameFOM << "results_hyperRed_mu_" << std::fixed << std::setprecision(3) << mu
             << "_d_" << d << ".h5";

    HDF5Reader readerFOM(inputDir / filenameFOM.str());

    auto fomResults = readSolutionEvolution(readerFOM, "fom");
    fomResults.snapshots = bcs.extractIndependent(fomResults.snapshots);

    ROM.hyperReduceNonlinearOperator(fomResults);

    start2 = std::chrono::steady_clock::now();

    const SimulationResult hyperROM_results = 
        timeIntegratorROM.solve(ROM, q_prev, dt, numIter, snapshotFrequency);

    end2 = std::chrono::steady_clock::now();

    totalTime2 =
        std::chrono::duration<double>(end2 - start2).count();

    cout << "hyper-ROM Total solve time : " << totalTime2 << endl;

    Eigen::MatrixXd hyperROM_snapshots = 
        bcs.reconstruct(redBasis.reconstruct(hyperROM_results.snapshots), hyperROM_results.times);

    const std::filesystem::path outputDir =
        std::filesystem::path(PROJECT_ROOT) / "data" / "SimulationData" / "ReactionDiffusion" / "GlobalPOD";

    //std::filesystem::create_directories(outputDir);

    std::ostringstream filename;
    filename << "results_hyperRed_mu_" << std::fixed << std::setprecision(3) << mu
             << "_d_" << d << ".h5";

    HDF5Writer writer(outputDir / filename.str());

    // Domain data
    writeMesh(writer, mesh);
    writeFESpace(writer, FESpace);
    writeBorderConditions(writer, bcs);

    // Simulation data
    writeSolutionEvolution(writer, ROM_snapshots, ROM_results.times, "rom");
    writeSolutionEvolution(writer, hyperROM_snapshots, hyperROM_results.times, "hyper_rom");

    writeReducedBasis(writer, redBasis.matrix());
    
    auto ecswData = ROM.getElementWeightsForHDF5();
    writeECSW(writer, ecswData);

    // PDE parameters
    writer.writeAttribute("/metadata", "diffusion", d);
    writer.writeAttribute("/metadata", "reaction_parameter", mu);
}

template <CellType cellType>
void simulateReactionDiffusionSystem2DHyperReducedWithFOM(
    unsigned int nx, unsigned int ny, double d, double mu,
    double lx = 1.0, double ly = 1.0, double xl = 0.0, double yd = 0.0)
{
    static constexpr int spatialDim = ReferenceCell<cellType>::spatialDim;

    StructuredMeshGenerator<spatialDim, cellType> meshGen({nx, ny}, {lx,ly}, {xl, yd});

    auto mesh = meshGen.generate();

    const auto& FE = getFiniteElement<cellType>();

    FiniteElementSpace<cellType> FESpace(mesh, FE, 2);

    
    auto initialCondition = [](size_t field, const Vector<spatialDim>& X, double t)
    {
        double x = X[0];
        double y = X[1];

        double r = sqrt(x * x + y * y);
        
        if (field == 0)
            return tanh(r * cos(atan2(y,x) - r));
        if (field == 1)
            return tanh(r * sin(atan2(y,x) - r));
        throw VerboseError("field superior to 1 is nonsensical here", __FILE__, __LINE__);
    };
    

    auto source = [](size_t field, const Vector<spatialDim>& X, double t)
    {
        return 0.0;
    };

    ConstraintHandler bcs(2 * mesh.numNodes());

    unsigned int stride = mesh.numNodes();

    for (unsigned int i(0); i < nx; ++i)
    {
        bcs.addPeriodicCondition({i, (ny - 1) * nx + i});
        bcs.addPeriodicCondition({stride + i, stride + (ny - 1) * nx + i});
    }
    for (unsigned int j(1); j < ny - 1; ++j)
    {
        bcs.addPeriodicCondition({j * nx, j * nx + (nx - 1)});
        bcs.addPeriodicCondition({stride + j * nx, stride + j * nx + (nx - 1)});
    }

    
    ReactionDiffusionFOM<cellType> reactionDiffusionFOM(FESpace, bcs, source, d, mu);

    //CGSolver linSolver(100, 1e-8, false); //Positive-semidefinite matrices
    //SparseLLTSolver linSolver(false); // Symmetric positive-definite matrices
    SparseLUSolver linSolver(false); //General non-symmetric matrices

    BackwardEuler<ReactionDiffusionFOM<cellType>, SparseLUSolver> timeIntegrator(linSolver);

    const double dt = 5e-2;
    const unsigned int numIter = 800;
    const unsigned int snapshotFrequency = 4;

    timeIntegrator.setup(reactionDiffusionFOM, dt);

    const Eigen::VectorXd u0 = 
        TestUtils::evaluateNodalSolution(FESpace, initialCondition, 0.0);

    Eigen::VectorXd u_prev = bcs.extractIndependent(u0);

    auto start = std::chrono::steady_clock::now();

    const SimulationResult FOM_results = 
        timeIntegrator.solve(reactionDiffusionFOM, u_prev, dt, numIter, snapshotFrequency);

    auto end = std::chrono::steady_clock::now();

    double totalTime =
        std::chrono::duration<double>(end - start).count();

    cout << "FOM Total solve time : " << totalTime << endl;

    const ReducedBasis redBasis(POD::compute(FOM_results.snapshots, 0.5e-4, true));

    ReactionDiffusionROM<cellType> ROM(FESpace, bcs, d, mu, redBasis);

    DenseLUSolver denseLinSolver(false);

    BackwardEuler<ReactionDiffusionROM<cellType>, DenseLUSolver> timeIntegratorROM(denseLinSolver);

    timeIntegratorROM.setup(ROM, dt);

    const Eigen::VectorXd q_prev = redBasis.project(bcs.extractIndependent(u0));

    auto start2 = std::chrono::steady_clock::now();

    const SimulationResult ROM_results = 
        timeIntegratorROM.solve(ROM, q_prev, dt, numIter, snapshotFrequency);

    auto end2 = std::chrono::steady_clock::now();

    double totalTime2 =
        std::chrono::duration<double>(end2 - start2).count();

    cout << "ROM Total solve time : " << totalTime2 << endl;

    Eigen::MatrixXd ROM_snapshots = 
        bcs.reconstruct(redBasis.reconstruct(ROM_results.snapshots), ROM_results.times);

    ROM.hyperReduceNonlinearOperator(FOM_results);

    Eigen::MatrixXd FOM_snapshots = bcs.reconstruct(FOM_results.snapshots, FOM_results.times);

    start2 = std::chrono::steady_clock::now();

    const SimulationResult hyperROM_results = 
        timeIntegratorROM.solve(ROM, q_prev, dt, numIter, snapshotFrequency);

    end2 = std::chrono::steady_clock::now();

    totalTime2 =
        std::chrono::duration<double>(end2 - start2).count();

    cout << "hyper-ROM Total solve time : " << totalTime2 << endl;

    Eigen::MatrixXd hyperROM_snapshots = 
        bcs.reconstruct(redBasis.reconstruct(hyperROM_results.snapshots), hyperROM_results.times);

    const std::filesystem::path outputDir =
        std::filesystem::path(PROJECT_ROOT) / "data" / "SimulationData" / "ReactionDiffusion" / "LocalPOD";

    //std::filesystem::create_directories(outputDir);

    std::ostringstream filename;
    filename << "results_hyperRed_mu_" << std::fixed << std::setprecision(3) << mu
             << "_d_" << d << ".h5";

    HDF5Writer writer(outputDir / filename.str());

    // Domain data
    writeMesh(writer, mesh);
    writeFESpace(writer, FESpace);
    writeBorderConditions(writer, bcs);

    // Simulation data
    writeSolutionEvolution(writer, FOM_snapshots, FOM_results.times, "fom");
    writeSolutionEvolution(writer, ROM_snapshots, ROM_results.times, "rom");
    writeSolutionEvolution(writer, hyperROM_snapshots, hyperROM_results.times, "hyper_rom");

    writeReducedBasis(writer, redBasis.matrix());
    
    auto ecswData = ROM.getElementWeightsForHDF5();
    writeECSW(writer, ecswData);

    // PDE parameters
    writer.writeAttribute("/metadata", "diffusion", d);
    writer.writeAttribute("/metadata", "reaction_parameter", mu);
}

void testECSWInterpolator(double mu_1, double mu_2, const std::string& localOrGlobal = "LocalPOD")
{
    static constexpr unsigned int spatialDim = 2U;
    static constexpr CellType cellType = CellType::QUADRILATERAL;

    // Reading ECSW information for interpolation
    const std::filesystem::path outputDir =
        std::filesystem::path(PROJECT_ROOT) / "data" / "SimulationData" / "ReactionDiffusion" / localOrGlobal;

    std::ostringstream filename1;
    filename1 << "results_hyperRed_mu_" << std::fixed << std::setprecision(3) << mu_1
              << "_d_" << 0.05 << ".h5";

    const std::string fileName1 = outputDir / filename1.str();

    HDF5Reader reader1(fileName1);

    std::ostringstream filename2;
    filename2 << "results_hyperRed_mu_" << std::fixed << std::setprecision(3) << mu_2
              << "_d_" << 0.05 << ".h5";

    const std::string fileName2 = outputDir / filename2.str();

    HDF5Reader reader2(fileName2);

    auto ecsw1 = readECSW(reader1);
    auto ecsw2 = readECSW(reader2);

    ECSW<cellType> refECSW(false);
    refECSW.loadECSWInstance(ecsw1);
    
    ECSW<cellType> targetECSW(false);
    targetECSW.loadECSWInstance(ecsw2);

    Mesh<spatialDim> mesh = readMesh<spatialDim>(reader1);

    ElementGeometry<cellType> geom(mesh);

    ECSWInterpolator<cellType> interpol;

    LinearProgramSolver OTSolver(true);

    interpol.setup(OTSolver, geom, refECSW, targetECSW);

    std::ostringstream filename;
    filename << "results_sameECSW_mu_" << std::fixed << std::setprecision(3) << mu_1 << "_mu_" << mu_2 << ".h5";

    HDF5Writer writer(outputDir / filename.str());

    writeECSW(writer, refECSW.getElementWeightsForHDF5(), "ref");
    writeECSW(writer, targetECSW.getElementWeightsForHDF5(), "target");

    // Reading information to setup reaction diffusion ROM problem
    const auto& FE = getFiniteElement<cellType>();

    FiniteElementSpace<cellType> FESpace(mesh, FE, reader1.readSizeTAttribute("/FESpace", "numFields"));

    auto initialCondition = [](size_t field, const Vector<spatialDim>& X, double t)
    {
        double x = X[0];
        double y = X[1];

        double r = sqrt(x * x + y * y);
        
        if (field == 0)
            return tanh(r * cos(atan2(y,x) - r));
        if (field == 1)
            return tanh(r * sin(atan2(y,x) - r));
        throw VerboseError("field superior to 1 is nonsensical here", __FILE__, __LINE__);
    };

    ConstraintHandler bcs = readConstraints(reader1);

    DenseLUSolver denseLinSolver(false);

    BackwardEuler<ReactionDiffusionROM<cellType>, DenseLUSolver> timeIntegratorROM(denseLinSolver);

    const double dt = 5e-2;
    const unsigned int numIter = 800;
    const unsigned int snapshotFrequency = 4;

    const double d = 0.05;

    for (double t(0.0); t <= 1.0; t += 0.2)
    {
        // ECSW interpolation
        ECSW<cellType> interpECSW = interpol.computeInterpolant(t);

        std::ostringstream oss;
        oss << std::fixed << std::setprecision(3) << t;

        std::string s = oss.str();

        const double mu = mu_1 + t * (mu_2 - mu_1);

        std::ostringstream filename;
        filename << "results_hyperRed_mu_" << std::fixed << std::setprecision(3) << mu
                << "_d_" << d << ".h5";

        // hyper ROM simulation
        HDF5Reader reader(outputDir / filename.str());

        const ReducedBasis redBasis = readBasis(reader);

        ReactionDiffusionROM<cellType> ROM(FESpace, bcs, d, mu, redBasis);

        std::ostringstream filenameECSW;
        filenameECSW << "results_hyperRed_mu_" << std::fixed << std::setprecision(3) << 1.0
                << "_d_" << d << ".h5";

        // hyper ROM simulation
        HDF5Reader readerECSW(outputDir / filenameECSW.str());

        /*
        std::ostringstream oss2;
        oss2 << std::fixed << std::setprecision(3) << 0.2;

        std::string s2 = oss2.str();

        std::pair<Eigen::VectorXd, Eigen::VectorXd> temp = {readerECSW.readVector("interp_t_" + s2 + "/ecsw_elements"),
            readerECSW.readVector("interp_t_" + s2 + "/ecsw_weights")};
        */
        ROM.loadECSWInstance(readECSW(readerECSW));
        //ROM.loadECSWInstance(interpECSW.getElementWeightsForHDF5());

        timeIntegratorROM.setup(ROM, dt);

        const Eigen::VectorXd q_prev = 
            redBasis.project(
                bcs.extractIndependent(
                    TestUtils::evaluateNodalSolution(FESpace, initialCondition, 0.0)
                )
            );

        auto start = std::chrono::steady_clock::now();

        const SimulationResult hyperROM_results = 
            timeIntegratorROM.solve(ROM, q_prev, dt, numIter, snapshotFrequency);

        auto end = std::chrono::steady_clock::now();

        double totalTime =
            std::chrono::duration<double>(end - start).count();

        cout << "Total solve time for mu = " << mu << " : " << totalTime << endl;
        cout << "Reduced basis dimension : " << redBasis.reducedDimension() 
             << "; number of ECSW elements : " << ROM.getElementWeightsForHDF5().first.size() << endl;

        Eigen::MatrixXd hyperROM_snapshots = 
            bcs.reconstruct(redBasis.reconstruct(hyperROM_results.snapshots), hyperROM_results.times);

        writeSolutionEvolution(writer, hyperROM_snapshots, hyperROM_results.times, "interp_t_" + s);

        // Checking if the interpolated ECSW still approximate well the non linear form
        const std::filesystem::path inputDir =
            std::filesystem::path(PROJECT_ROOT) / "data" / "SimulationData" / "ReactionDiffusion" / "LocalPOD";
        
        std::ostringstream filenameFOM;
        filenameFOM << "results_hyperRed_mu_" << std::fixed << std::setprecision(3) << mu
                << "_d_" << d << ".h5";

        HDF5Reader readerFOM(inputDir / filenameFOM.str());

        SimulationResult FOM_Results = readSolutionEvolution(readerFOM, "fom");
        FOM_Results.snapshots = bcs.extractIndependent(FOM_Results.snapshots);

        double ecswResidual = ROM.computeRelativeResidualError(FOM_Results);

        writeECSW(writer, ROM.getElementWeightsForHDF5(), "interp_t_" + s);

        writer.writeAttribute("/interp_t_" + s, "ecsw_residual", ecswResidual);
    }
}

void testECSWRobustnessToPerturbations()
{
    static constexpr unsigned int spatialDim = 2U;
    static constexpr CellType cellType = CellType::QUADRILATERAL;

    double d = 0.05;
    double mu = 1.0;

    // Reading ECSW information for interpolation
    const std::filesystem::path outputDir =
        std::filesystem::path(PROJECT_ROOT) / "data" / "SimulationData" / "ReactionDiffusion" / "LocalPOD";

    std::ostringstream filename1;
    filename1 << "results_hyperRed_mu_" << std::fixed << std::setprecision(3) << mu
              << "_d_" << 0.05 << ".h5";

    const std::string fileName1 = outputDir / filename1.str();

    HDF5Reader reader1(fileName1);

    ECSW<cellType> ecsw;
    ecsw.loadECSWInstance(readECSW(reader1));

    Mesh<spatialDim> mesh = readMesh<spatialDim>(reader1);

    ElementGeometry<cellType> geom(mesh);

    const auto& FE = getFiniteElement<cellType>();

    FiniteElementSpace<cellType> FESpace(mesh, FE, reader1.readSizeTAttribute("/FESpace", "numFields"));

    ConstraintHandler bcs = readConstraints(reader1);

    const ReducedBasis redBasis = readBasis(reader1);

    ReactionDiffusionROM<cellType> ROM(FESpace, bcs, d, mu, redBasis, false);

    ROM.loadECSWInstance(ecsw.getElementWeightsForHDF5());

    auto FOM_Results = readSolutionEvolution(reader1, "fom");

    FOM_Results.snapshots = bcs.extractIndependent(FOM_Results.snapshots);

    cout << "Error with the exact ECSW : " << ROM.computeRelativeResidualError(FOM_Results) << endl;

    auto perturbedECSW = ecsw.getElementWeightsForHDF5();

    auto& ids = perturbedECSW.first;
    const auto& weights = perturbedECSW.second;

    const std::size_t n = weights.size();

    if (ids.size() != weights.size() || n > weights.size())
        throw std::invalid_argument("Invalid ECSW vector sizes or n");

    std::vector<std::size_t> indices(weights.size());
    std::iota(indices.begin(), indices.end(), 0);

    /*
    std::partial_sort(
        indices.begin(), indices.begin() + n, indices.end(),
        [&weights](std::size_t i, std::size_t j) {
            return weights(i) > weights(j);
        }
    );
    */

    std::sort(
        indices.begin(), indices.end(),
        [&weights](std::size_t i, std::size_t j) {
            return weights(i) > weights(j);
        }
    );

    std::size_t perturbedID = indices[0];

    const std::size_t perturbedElement = static_cast<std::size_t>(ids(perturbedID));

    cout << perturbedElement << endl;

    std::pair<Eigen::VectorXd, Eigen::VectorXd> residualHeatMap;
    residualHeatMap.first.resize(FESpace.numElems());
    residualHeatMap.second.resize(FESpace.numElems());

    std::vector<bool> isInECSW(FESpace.numElems(), false);

    for (auto id : ids)
        isInECSW[static_cast<std::size_t>(id)] = true;

    for (std::size_t k(0); k < FESpace.numElems(); ++k)
    {
        bool validTestID = !isInECSW[k];

        if (k == perturbedElement)
            validTestID = true;
        
        double relError = -0.01;

        if (validTestID)
        {
            ids(perturbedID) = k;
            ROM.loadECSWInstance(perturbedECSW);
            //ROM.updateEcswWeights();
            relError = ROM.computeRelativeResidualError();
        }

        residualHeatMap.first(k) = static_cast<double>(k);
        residualHeatMap.second(k) = relError;

        if (k % 10 == 0)
        {
            cout << "Residual at elem " << k << " : " << relError << endl;
        }
    }

    std::ostringstream filename;
    filename << "testPerturbedECSW.h5";

    HDF5Writer writer(outputDir / filename.str());

    writeECSW(writer, residualHeatMap, "perturbed");
    writeECSW(writer, ecsw.getElementWeightsForHDF5(), "true");
    writeMesh(writer, mesh);
}

void testProjectionElementSensitivityOfNonLinearForm()
{
    static constexpr unsigned int spatialDim = 2U;
    static constexpr CellType cellType = CellType::QUADRILATERAL;

    double d = 0.05;
    double mu = 1.0;

    // Reading ECSW information for interpolation
    const std::filesystem::path outputDir =
        std::filesystem::path(PROJECT_ROOT) / "data" / "SimulationData" / "ReactionDiffusion" / "LocalPOD";

    std::ostringstream filename1;
    filename1 << "results_hyperRed_mu_" << std::fixed << std::setprecision(3) << mu
              << "_d_" << 0.05 << ".h5";

    const std::string fileName1 = outputDir / filename1.str();

    HDF5Reader reader1(fileName1);

    Mesh<spatialDim> mesh = readMesh<spatialDim>(reader1);

    ElementGeometry<cellType> geom(mesh);

    const auto& FE = getFiniteElement<cellType>();

    FiniteElementSpace<cellType> FESpace(mesh, FE, reader1.readSizeTAttribute("/FESpace", "numFields"));

    ConstraintHandler bcs = readConstraints(reader1);

    const ReducedBasis redBasis = readBasis(reader1);

    ReducedAssembler<cellType> redAssembler(FESpace, bcs, redBasis);

    GlobalAssembler<cellType> globAssembler(FESpace);

    const QuadratureRule<cellType>& quadrature = getQuadrature<cellType>();

    ElementEvaluator<cellType> elemEvaluator(FESpace, ElementGeometry<cellType>(FESpace.getMesh()), quadrature);

    ElementIntegrator<cellType> integrator(elemEvaluator);

    LocalNonlinearOperator<cellType> nonlinearOperator(elemEvaluator, integrator);

    auto nonlinearReactionForm = [&](
        std::size_t testField,
        const auto& phi_i,
        const auto& u_elem,
        const Vector<ReferenceCell<cellType>::spatialDim>& x)
    {
        const double u = u_elem.values[0];
        const double v = u_elem.values[1];
        const double norm_ = u * u + v * v;
        if (testField == 0)
        {    
            return ((1 - norm_) * u + mu * norm_ * v) * phi_i.value;
            //return 1.0 * phi_i.value;
        }else
        {
            return (-mu * norm_ * u + (1 - norm_) * v) * phi_i.value;
            //return 1.0 * phi_i.value;
        }
    };

    //Eigen::VectorXd qPrev = Eigen::VectorXd::Ones(redBasis.reducedDimension());

    auto FOM_Results = readSolutionEvolution(reader1, "fom");

    FOM_Results.snapshots = bcs.extractIndependent(FOM_Results.snapshots);

    Eigen::VectorXd qPrev = redBasis.orthogonalProjection(Eigen::VectorXd(FOM_Results.snapshots.col(FOM_Results.snapshots.cols() - 1)));

    auto localContribReaction = [&](std::size_t elem)
    {
        return nonlinearOperator.getLocalContributions(
                    elem,
                    redAssembler.reconstructElementVector(elem, qPrev, 0.0),
                    nonlinearReactionForm
                );
       /*
        return nonlinearOperator.getLocalContributions(
                    elem,
                    Eigen::VectorXd::Ones(FESpace.numLocalDOFs()),
                    nonlinearReactionForm
                );
        */
    };

    std::pair<Eigen::VectorXd, Eigen::VectorXd> contribNormHeatMap;
    contribNormHeatMap.first.resize(FESpace.numElems());
    contribNormHeatMap.second.resize(FESpace.numElems());

    std::vector<AssemblyElement> testElem(1);

    for (std::size_t k(0); k < FESpace.numElems(); ++k)

    {
        testElem[0] = {k, 1.0};

        Eigen::VectorXd q1 = redAssembler.assemble(localContribReaction, testElem);

        contribNormHeatMap.first(k) = k;
        contribNormHeatMap.second(k) = q1.norm();

        if (k % 1000 == 0)
            cout << "Norm at elem " << k << " : " << q1.norm() << endl;
    }

    std::ostringstream filename;
    filename << "testNormHeatMap.h5";

    HDF5Writer writer(outputDir / filename.str());

    writeECSW(writer, contribNormHeatMap, "perturbed");
    writeECSW(writer, readECSW(reader1), "true");
    writeMesh(writer, mesh);
}

void testPerturbedNNLS_for_ECSW()
{
    static constexpr unsigned int spatialDim = 2U;
    static constexpr CellType cellType = CellType::QUADRILATERAL;

    double d = 0.05;
    double mu = 1.0;

    // Reading ECSW information for interpolation
    const std::filesystem::path outputDir =
        std::filesystem::path(PROJECT_ROOT) / "data" / "SimulationData" / "ReactionDiffusion" / "LocalPOD";

    std::ostringstream filename1;
    filename1 << "results_hyperRed_mu_" << std::fixed << std::setprecision(3) << mu
              << "_d_" << d << ".h5";

    const std::string fileName1 = outputDir / filename1.str();

    HDF5Reader reader1(fileName1);

    Mesh<spatialDim> mesh = readMesh<spatialDim>(reader1);

    const auto& FE = getFiniteElement<cellType>();

    FiniteElementSpace<cellType> FESpace(mesh, FE, reader1.readSizeTAttribute("/FESpace", "numFields"));

    ConstraintHandler bcs = readConstraints(reader1);

    const ReducedBasis redBasis = readBasis(reader1);

    ReactionDiffusionROM<cellType> ROM(FESpace, bcs, d, mu, redBasis, true);

    auto FOM_snapshots = readSolutionEvolution(reader1, "fom");

    FOM_snapshots.snapshots = bcs.extractIndependent(FOM_snapshots.snapshots);

    ROM.hyperReduceNonlinearOperator(FOM_snapshots);

    std::ostringstream filename;
    filename << "testPerturbedNNLS.h5";

    HDF5Writer writer(outputDir / filename.str());

    writeECSW(writer, readECSW(reader1), "true");
    writeECSW(writer, ROM.getElementWeightsForHDF5(), "perturb1");

    ROM.hyperReduceNonlinearOperator();

    writeECSW(writer, ROM.getElementWeightsForHDF5(), "perturb2");

    ROM.hyperReduceNonlinearOperator();

    writeECSW(writer, ROM.getElementWeightsForHDF5(), "perturb3");

    writeMesh(writer, mesh);
}

void testSAWECSW()
{
    static constexpr unsigned int spatialDim = 2U;
    static constexpr CellType cellType = CellType::QUADRILATERAL;

    double d = 0.05;
    double muCommon = 1.0;

    // Reading ECSW information for interpolation
    const std::filesystem::path outputDir =
        std::filesystem::path(PROJECT_ROOT) / "data" / "SimulationData" / "ReactionDiffusion" / "LocalPOD";

    std::ostringstream filename1;
    filename1 << "results_hyperRed_mu_" << std::fixed << std::setprecision(3) << muCommon
              << "_d_" << d << ".h5";

    const std::string fileName1 = outputDir / filename1.str();

    HDF5Reader reader1(fileName1);

    Mesh<spatialDim> mesh = readMesh<spatialDim>(reader1);

    ElementGeometry<cellType> geom(mesh);

    const auto& FE = getFiniteElement<cellType>();

    FiniteElementSpace<cellType> FESpace(mesh, FE, reader1.readSizeTAttribute("/FESpace", "numFields"));

    ConstraintHandler bcs = readConstraints(reader1);

    const QuadratureRule<cellType>& quadrature = getQuadrature<cellType>();

    ElementEvaluator<cellType> elemEvaluator(FESpace, ElementGeometry<cellType>(FESpace.getMesh()), quadrature);

    ElementIntegrator<cellType> integrator(elemEvaluator);

    LocalNonlinearOperator<cellType> nonlinearOperator(elemEvaluator, integrator);

    ECSW<cellType> globalECSW(true);

    std::vector<double> muTrain = {1.0, 1.1, 1.2, 1.3, 1.4, 1.5};
    //double muTrain[6] = {1.0, 1.02, 1.04, 1.06, 1.08, 1.1};

    int k = 0;
    for (double mu : muTrain)
    {
        std::ostringstream filename;
        filename << "results_hyperRed_mu_" << std::fixed << std::setprecision(3) << mu
                << "_d_" << d << ".h5";

        const std::string fileName = outputDir / filename.str();

        HDF5Reader reader(fileName);

        const ReducedBasis redBasis = readBasis(reader);

        ReducedAssembler<cellType> redAssembler(FESpace, bcs, redBasis);

        auto FOM_snapshots = readSolutionEvolution(reader, "fom");

        FOM_snapshots.snapshots = bcs.extractIndependent(FOM_snapshots.snapshots);

        auto nonlinearReactionForm = [&](
            std::size_t testField,
            const auto& phi_i,
            const auto& u_elem,
            const Vector<ReferenceCell<cellType>::spatialDim>& x)
        {
            const double u = u_elem.values[0];
            const double v = u_elem.values[1];
            const double norm_ = u * u + v * v;
            if (testField == 0)
            {    
                return ((1 - norm_) * u + mu * norm_ * v) * phi_i.value;
            }else
            {
                return (-mu * norm_ * u + (1 - norm_) * v) * phi_i.value;
            }
        };

        if (k == 0)
        {
            globalECSW.constructTrainingData(redBasis, FESpace, bcs, redAssembler, FOM_snapshots, nonlinearOperator, nonlinearReactionForm);
        }   
        else
        {
            globalECSW.enrichTrainingData(redBasis, FESpace, bcs, redAssembler, FOM_snapshots, nonlinearOperator, nonlinearReactionForm);
        }
        ++k;
    }

    auto start = std::chrono::steady_clock::now();

    globalECSW.computeElementWeights(3000, 5e-4);

    auto end = std::chrono::steady_clock::now();

    double totalTime = std::chrono::duration<double>(end - start).count();

    cout << "Solve time of GLOBAL-ECSW : " << totalTime << endl;

    auto globalECSWSolution = globalECSW.getElementWeights();

    std::vector<Eigen::Index> initialSupport(globalECSWSolution.size());

    for (std::size_t i(0); i < initialSupport.size(); ++i)
    {
        initialSupport[i] = static_cast<Eigen::Index>(globalECSWSolution[i].element);
    }
    
    auto start2 = std::chrono::steady_clock::now();

    auto elementsAndAdaptiveWeights = globalECSW.computeSubspaceAdaptiveWeights(3000, 5e-4, initialSupport);

    auto end2 = std::chrono::steady_clock::now();

    double totalTime2 = std::chrono::duration<double>(end2 - start2).count();

    cout << "Solve time of SAW-ECSW : " << totalTime2 << endl;

    Eigen::VectorXd idsEigen(elementsAndAdaptiveWeights.first.size());

    for (std::size_t i = 0; i < idsEigen.size(); ++i)
        idsEigen(static_cast<Eigen::Index>(i)) = static_cast<double>(elementsAndAdaptiveWeights.first[i]);

    std::ostringstream filename;
    filename << "testSAWECSWInterp.h5";

    HDF5Writer writer(outputDir / filename.str());

    writeMesh(writer, mesh);

    ECSW<cellType> localECSW(true);

    PCHIP pchipInterp;

    pchipInterp.fit(muTrain, elementsAndAdaptiveWeights.second);

    PiecewiseLinearInterp piecewiseInterp;

    piecewiseInterp.fit(muTrain, std::move(elementsAndAdaptiveWeights.second));

    std::vector<double> muTest = {1.0, 1.02, 1.04, 1.06, 1.08, 1.1, 1.2, 1.3, 1.4, 1.5};

    cout << "-------------------------------------------------------------------------" << endl;

    std::size_t col(0);
    for (double mu : muTest)
    {
        std::ostringstream filename;
        filename << "results_hyperRed_mu_" << std::fixed << std::setprecision(3) << mu
                << "_d_" << d << ".h5";

        const std::string fileName = outputDir / filename.str();

        HDF5Reader reader(fileName);

        const ReducedBasis redBasis = readBasis(reader);

        ReducedAssembler<cellType> redAssembler(FESpace, bcs, redBasis);

        auto FOM_snapshots = readSolutionEvolution(reader, "fom");

        FOM_snapshots.snapshots = bcs.extractIndependent(FOM_snapshots.snapshots);

        auto nonlinearReactionForm = [&](
            std::size_t testField,
            const auto& phi_i,
            const auto& u_elem,
            const Vector<ReferenceCell<cellType>::spatialDim>& x)
        {
            const double u = u_elem.values[0];
            const double v = u_elem.values[1];
            const double norm_ = u * u + v * v;
            if (testField == 0)
            {    
                return ((1 - norm_) * u + mu * norm_ * v) * phi_i.value;
            }else
            {
                return (-mu * norm_ * u + (1 - norm_) * v) * phi_i.value;
            }
        };

        localECSW.constructTrainingData(redBasis, FESpace, bcs, redAssembler, FOM_snapshots, nonlinearOperator, nonlinearReactionForm);

        localECSW.loadECSWInstance({idsEigen, piecewiseInterp.evaluate(mu)});
        //localECSW.loadECSWInstance({idsEigen, elementsAndAdaptiveWeights.second[col]});

        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2) << mu;

        std::string s = oss.str();

        cout << "SAW-ECSW (piecewise linear) relative residual error for mu = " << mu << " : " << localECSW.computeRelativeResidualError() << endl;

        localECSW.loadECSWInstance({idsEigen, pchipInterp.evaluate(mu)});

        writeECSW(writer, localECSW.getElementWeightsForHDF5(), "mu_" + s);

        cout << "SAW-ECSW (PCHIP) relative residual error for mu = " << mu << " : " << localECSW.computeRelativeResidualError() << endl;

        localECSW.loadECSWInstance(globalECSW.getElementWeightsForHDF5());

        cout << "Global-ECSW relative residual error for mu = " << mu << " : " << localECSW.computeRelativeResidualError() << endl;

        /*
        double muNearest;
        if (t > 0.5)
        {
            muNearest = muTarget;
        }
        else
        {
            muNearest = muRef;
        }

        std::ostringstream filenameNearest;
        filenameNearest << "results_hyperRed_mu_" << std::fixed << std::setprecision(3) << muNearest
                << "_d_" << d << ".h5";

        const std::string fileNameNearest = outputDir / filenameNearest.str();

        HDF5Reader readerNearest(fileNameNearest);

        localECSW.loadECSWInstance(readECSW(readerNearest));
        */

        const double nearestMu = *std::min_element(
            muTrain.begin(), muTrain.end(),
            [mu](double a, double b) {
                return std::abs(a - mu) < std::abs(b - mu);
            });

        localECSW.loadECSWInstance({idsEigen, piecewiseInterp.evaluate(nearestMu)});

        cout << "Nearest-ECSW relative residual error for mu = " << mu << " : " << localECSW.computeRelativeResidualError() << endl;

        cout << "-------------------------------------------------------------------------" << endl;

        ++col;
    }

    writeECSW(writer, globalECSW.getElementWeightsForHDF5(), "global");
}

int main()
{
    try{
        /*
        unsigned int nx = 60;
        unsigned int ny = 60;
        double Lx = 20.0;
        double Ly = 20.0;
        double bottomLeftx = -10.0;
        double bottomLefty = -10.0;
        double d = 0.05;
        double mus[2] = {1.0, 1.1};

        for (double mu : mus)
            simulateReactionDiffusionSystem2DHyperReducedWithFOM<CellType::QUADRILATERAL>(nx, ny, d, mu, Lx, Ly, bottomLeftx, bottomLefty);
        */

        testSAWECSW();

    }catch (const exception& e)
    {
        cerr << e.what() << std::endl;
        return 1;
    }

    return 0;
}