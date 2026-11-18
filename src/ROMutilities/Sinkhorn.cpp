#include <cmath>
#include <iostream>
#include <cassert>

#include <ROMutilities/Sinkhorn.hpp>
#include <Common/CustomErrors.hpp>

LinearProgramSolver::LinearProgramSolver(bool verbose)
:verbose(verbose)
{
    highs.setOptionValue("output_flag", verbose);
}

void LinearProgramSolver::setup(const Eigen::MatrixXd& costMat, const Eigen::VectorXd& distrib_a, const Eigen::VectorXd& distrib_b)
{
    if (costMat.rows() <= 0 || costMat.cols() <= 0 ||
        costMat.rows() != distrib_a.size() ||
        costMat.cols() != distrib_b.size())
    {
        throw VerboseError(
            "Cost matrix must be non-empty and its dimensions must match the distributions",
            __FILE__, __LINE__);
    }

    if (!costMat.allFinite())
        throw VerboseError("Provided cost matrix contains non-finite values", __FILE__, __LINE__);

    if (!distrib_a.allFinite() || !distrib_b.allFinite())
        throw VerboseError("Provided distributions contain non-finite values", __FILE__, __LINE__);

    if (distrib_a.minCoeff() < 0.0 || distrib_b.minCoeff() < 0.0)
        throw VerboseError(
            "Provided distributions must have positive entries",
            __FILE__, __LINE__);

    const double mass_a = distrib_a.sum();
    const double mass_b = distrib_b.sum();

    if (!std::isfinite(mass_a) || !std::isfinite(mass_b))
        throw VerboseError("Distribution masses must be finite", __FILE__, __LINE__);

    const double massScale = std::max(std::abs(mass_a), std::abs(mass_b));
    const double massTol = 1e-12 * massScale;

    if (std::abs(mass_a - mass_b) > massTol)
        throw VerboseError("Distributions' masses are unbalanced", __FILE__, __LINE__);

    n = static_cast<std::size_t>(distrib_a.size());
    m = static_cast<std::size_t>(distrib_b.size());

    model.lp_.num_col_ = m * n; // Number of variables (i.e.{P_ij <=> pi_ij} coupling variables)
    model.lp_.num_row_ = m + n - 1; // Number of constraints on the variables
    model.lp_.sense_ = ObjSense::kMinimize; // Goal is to minimize the cost of the transport plan
    model.lp_.offset_ = 0.0; // No offset in the total cost of the plan (does not impact the plan anyway)

    model.lp_.col_cost_.resize(m * n); // Vector of cost coefficients (vertical stack of the columns of the cost matrix)
    model.lp_.col_lower_.assign(m * n, 0.0); // Lower bound on the variables (vector p)
    model.lp_.col_upper_.assign(m * n, kHighsInf); // Upper bound on the variables (vector p)

    // Populating the cost vector (col_cost_)
    const double minCost = costMat.minCoeff();
    for (Eigen::Index col(0); col < m; ++col)
    {
        for (Eigen::Index row(0); row < n; ++row)
        {
            std::size_t i = static_cast<std::size_t>(col * n + row);
            model.lp_.col_cost_[i] = costMat(row, col) - minCost;
        }
    }

    auto& constraintMat = model.lp_.a_matrix_;
    
    constraintMat.format_ = MatrixFormat::kColwise;

    // Populating the constraint matrix A of shape (n+m-1) x (n*m)
    constraintMat.start_.clear();
    constraintMat.index_.clear();
    constraintMat.value_.clear();

    constraintMat.start_.reserve(n * m + 1);
    constraintMat.index_.reserve(2 * n * m - n);
    constraintMat.value_.reserve(2 * n * m - n);

    constraintMat.start_.push_back(0);
    for (std::size_t i(0); i < n * m; ++i)
    {
        std::size_t row1 = i % n;
        std::size_t row2 = n + i / n;

        constraintMat.index_.push_back(row1);
        constraintMat.value_.push_back(1.0);

        if (row2 < n + m - 1)
        {
            constraintMat.index_.push_back(row2);
            constraintMat.value_.push_back(1.0);
        }
        constraintMat.start_.push_back(constraintMat.index_.size());
    }

    model.lp_.row_lower_.resize(n + m - 1);
    model.lp_.row_upper_.resize(n + m - 1);

    // Populating the upper and lower bounds on Ap
    for (std::size_t i(0); i < n + m - 1; ++i)
    {
        if (i < n)
        {
            model.lp_.row_lower_[i] = distrib_a(static_cast<Eigen::Index>(i));
            model.lp_.row_upper_[i] = model.lp_.row_lower_[i];
        }
        else
        {
            model.lp_.row_lower_[i] = distrib_b(static_cast<Eigen::Index>(i - n));
            model.lp_.row_upper_[i] = model.lp_.row_lower_[i];
        }
    }

    HighsStatus return_status = highs.passModel(model);
    if (return_status != HighsStatus::kOk)
        throw VerboseError("HiGHS failed to load the model during setup", __FILE__, __LINE__);
}

Eigen::MatrixXd LinearProgramSolver::solve() const
{
    HighsStatus returnStatus = highs.run();
    if (returnStatus != HighsStatus::kOk)
        throw VerboseError("HiGHS failed to solve the model", __FILE__, __LINE__);

    const HighsModelStatus& modelStatus = highs.getModelStatus();
    if (modelStatus != HighsModelStatus::kOptimal)
        throw VerboseError("HiGHS did not find an optimal solution", __FILE__, __LINE__);

    const HighsSolution& solution = highs.getSolution();
    const std::vector<double>& p = solution.col_value;

    Eigen::MatrixXd coupling(n, m);

    for (std::size_t i(0); i < n * m; ++i)
    {
        const Eigen::Index row = static_cast<Eigen::Index>(i % n);
        const Eigen::Index col = static_cast<Eigen::Index>(i / n);
        coupling(row, col) = p[i];
    }

    if (verbose)
    {
        double totalCost = highs.getInfo().objective_function_value;
        std::cout << "[LinearProgram] Total transport cost of the computed solution : " << totalCost << std::endl;
    }

    return coupling;
}

void updateCost(Eigen::MatrixXd& mat, const Eigen::MatrixXd& costMat, const Eigen::VectorXd& f, const Eigen::VectorXd& g)
{
    for (Eigen::Index j(0); j < mat.cols(); ++j)
    {
        for (Eigen::Index i(0); i < mat.rows(); ++i)
        {
            mat(i, j) = costMat(i, j) - f(i) - g(j);
        }
    }
}

Eigen::MatrixXd gibbsKernel(const Eigen::MatrixXd& costMat, double oneOverEpsilon)
{
    Eigen::MatrixXd output(costMat.rows(), costMat.cols());

    for (Eigen::Index j(0); j < output.cols(); ++j)
    {
        for (Eigen::Index i(0); i < output.rows(); ++i)
        {
            output(i, j) = std::exp(-oneOverEpsilon * costMat(i,j));
        }
    }

    return output;
}

Eigen::VectorXd computeUKV(
    const Eigen::MatrixXd& K,
    const Eigen::VectorXd& u,
    const Eigen::VectorXd& v)
{
    return u.array() * (K * v).array();
}

double softMin(
    const Eigen::VectorXd& x,
    double epsilon,
    double oneOverEpsilon)
{
    const double xmin = x.minCoeff();

    return xmin - epsilon * std::log(
        (-(x.array() - xmin) * oneOverEpsilon).exp().sum()
    );
}

void rowSoftMinimum(const Eigen::MatrixXd& S, Eigen::VectorXd& soft_a, double epsilon, double oneOverEpsilon)
{
    for (Eigen::Index i(0); i < S.rows(); ++i)
    {
        soft_a(i) = softMin(S.row(i).transpose(), epsilon, oneOverEpsilon);
    }
}

void colSoftMinimum(const Eigen::MatrixXd& S, Eigen::VectorXd& soft_b, double epsilon, double oneOverEpsilon)
{
    for (Eigen::Index i(0); i < S.cols(); ++i)
    {
        soft_b(i) = softMin(S.col(i), epsilon, oneOverEpsilon);
    }
}

Eigen::MatrixXd SinkhornSolver::applyAltschulerRoundingScheme(
    Eigen::MatrixXd& S,
    Eigen::VectorXd& f,
    Eigen::VectorXd& g) const
{

    Eigen::MatrixXd P = gibbsKernel(S, oneOverEpsilon);

    f.array() += (espiLog_a.array() - epsilon * (P * Eigen::VectorXd::Ones(P.cols())).array().log()).min(0.0);

    updateCost(S, costMatrix, f, g);

    P = gibbsKernel(S, oneOverEpsilon);

    g.array() += (espiLog_b.array() - epsilon * (P.transpose() * Eigen::VectorXd::Ones(P.rows())).array().log()).min(0.0);

    updateCost(S, costMatrix, f, g);

    P = gibbsKernel(S, oneOverEpsilon);

    Eigen::VectorXd delta_a = a - P * Eigen::VectorXd::Ones(P.cols());
    Eigen::VectorXd delta_b = b - P.transpose() * Eigen::VectorXd::Ones(P.rows());

    const double deltaNorm = delta_a.lpNorm<1>();

    if (deltaNorm > 0.0)
    {
        delta_b /= deltaNorm;
    }
    else
    {
        delta_b.setZero();
    }

    P += delta_a * delta_b.transpose();

    P.array() = P.array().max(0.0);

    if (verbose)
    {
        double totalCost = (P.array() * costMatrix.array()).sum();
        std::cout << "[Sinkhorn] Total transport cost of the computed solution : " << totalCost << std::endl;
    }

    return P;
}

SinkhornSolver::SinkhornSolver(unsigned int maxIter, double tolerance, bool verbose)
:maxIter(maxIter),
userTol(tolerance),
convCheckInterval((maxIter / 100U) > 0U ? maxIter / 100U : 1U),
verbose(verbose)
{}

void SinkhornSolver::setTolerance(double tol)
{
    if (!isSetup)
        throw VerboseError("A subsequent call to SinkhornSolver::setup must be made before setting a new tolerance", __FILE__, __LINE__);

    if (tol <= 0.0 || tol > 1.0)
        throw VerboseError("Requested relative tolerance error must be between (0,1)", __FILE__, __LINE__);

    userTol = tol;

    double L = costMatrix.maxCoeff();

    double upperBoundCost = 0.0;

    for (Eigen::Index j(0); j < b.size(); ++j)
    {
        for (Eigen::Index i(0); i < a.size(); ++i)
        {
            upperBoundCost += costMatrix(i, j) * a[i] * b[j] / sum_a;
        }
    }

    tolerance = userTol * upperBoundCost;

    // Using Altschuler convegence results to compute the adequate tolerance and epsilon
    effectiveTolerance = tolerance / (8.0 * sum_a * L);

    epsilon = tolerance / (2.0 * sum_a * (std::log(a.size()) + std::log(b.size())));
    oneOverEpsilon = 1.0 / epsilon;

    espiLog_a = epsilon * a.array().log();
    espiLog_b = epsilon * b.array().log();

    if (verbose)
        std::cout << "[Sinkhorn] Computed regularization parameter based on tolerance : " << epsilon << std::endl;

    if (epsilon < 1e-3)
    {
        std::cerr << "[WARNING] [Sinkhorn] Requested tolerance requires weak regularization (" << epsilon 
                  << "). Convergence might be extremely slow." << std::endl;
    }
}

void SinkhornSolver::setup(const Eigen::MatrixXd& costMat, const Eigen::VectorXd& distrib_a, const Eigen::VectorXd& distrib_b)
{
    if (costMat.rows() <= 0 || costMat.cols() <= 0 ||
        costMat.rows() != distrib_a.size() ||
        costMat.cols() != distrib_b.size())
    {
        throw VerboseError(
            "Cost matrix must be non-empty and its dimensions must match the distributions",
            __FILE__, __LINE__);
    }

    if (!costMat.allFinite())
        throw VerboseError("Provided cost matrix contains non-finite values", __FILE__, __LINE__);

    if (!distrib_a.allFinite() || !distrib_b.allFinite())
        throw VerboseError("Provided distributions contain non-finite values", __FILE__, __LINE__);

    if (distrib_a.minCoeff() <= 0.0 || distrib_b.minCoeff() <= 0.0)
        throw VerboseError(
            "Provided distributions must have strictly positive entries",
            __FILE__, __LINE__);

    const double mass_a = distrib_a.sum();
    const double mass_b = distrib_b.sum();

    if (!std::isfinite(mass_a) || !std::isfinite(mass_b))
        throw VerboseError("Distribution masses must be finite", __FILE__, __LINE__);

    const double massScale = std::max(std::abs(mass_a), std::abs(mass_b));
    const double massTol = 1e-12 * massScale;

    if (std::abs(mass_a - mass_b) > massTol)
        throw VerboseError("Distributions' masses are unbalanced", __FILE__, __LINE__);

    costMatrix = (costMat.array() - costMat.minCoeff()).matrix();

    a = distrib_a;
    b = distrib_b;

    sum_a = mass_a;
    sum_b = mass_b;

    S.resize(a.size(), b.size());

    f.resize(a.size());
    g.resize(b.size());

    isSetup = true;

    setTolerance(userTol);
}

Eigen::MatrixXd SinkhornSolver::solve(const Eigen::VectorXd& initialGuess_u, const Eigen::VectorXd& initialGuess_v) const
{
    if (!isSetup)
        throw VerboseError("Can not solve before a subsequent call to SinkhornSolver::setup", __FILE__, __LINE__);

    if (initialGuess_u.size() != a.size() || initialGuess_v.size() != b.size())
        throw VerboseError("Initial guesses for Sinkhorn have invalid dimension", __FILE__, __LINE__);

    if (!initialGuess_u.allFinite() || !initialGuess_v.allFinite())
    {
        throw VerboseError(
            "Initial guesses for Sinkhorn must contain only finite values",
            __FILE__, __LINE__);
    }

    if (initialGuess_u.minCoeff() <= 0.0 ||
        initialGuess_v.minCoeff() <= 0.0)
    {
        throw VerboseError(
            "Initial guesses for Sinkhorn must contain strictly positive values",
            __FILE__, __LINE__);
    }

    // Sinkhorn iterations in the log-domain (i.e. on the dual potentials)
    f = epsilon * initialGuess_u.array().log();
    g = epsilon * initialGuess_v.array().log();

    Eigen::VectorXd soft_a(a.size());
    Eigen::VectorXd soft_b(b.size());

    bool converged = false;
    
    for (Eigen::Index i(0); i < static_cast<Eigen::Index>(maxIter); ++i)
    {
        updateCost(S, costMatrix, f, g);

        rowSoftMinimum(S, soft_a, epsilon, oneOverEpsilon);

        if (i % static_cast<Eigen::Index>(convCheckInterval) == 0)
        {            
            colSoftMinimum(S, soft_b, epsilon, oneOverEpsilon);

            const double r_a = (
                a.array() *
                ((-oneOverEpsilon * (soft_a + espiLog_a)).array()
                    .unaryExpr([](double x) {
                        return std::abs(std::expm1(x));
                    }))
            ).sum() / sum_a;

            const double r_b = (
                b.array() *
                ((-oneOverEpsilon * (soft_b + espiLog_b)).array()
                    .unaryExpr([](double x) {
                        return std::abs(std::expm1(x));
                    }))
            ).sum() / sum_b;

            if (verbose)
            {
                std::cout << "\r[Sinkhorn] Residual at iteration " << i << ": " << r_a + r_b << ". Target: " << effectiveTolerance 
                          <<  "       " << std::flush;
            }
            if (r_a + r_b <= effectiveTolerance)
            {   
                converged = true;
                break;
            }
        }

        f += soft_a + espiLog_a;

        updateCost(S, costMatrix, f, g);

        colSoftMinimum(S, soft_b, epsilon, oneOverEpsilon);

        g += soft_b + espiLog_b;
    }
    std::cout << '\n';

    if (!converged)
    {
        std::cerr << "[WARNING] [Sinkhorn] " << maxIter << " Sinkhorn's iterations reached before convergence" << std::endl;
    }

    // Enforce validity of the coupling using Altschuler's rounding scheme
    return applyAltschulerRoundingScheme(S, f, g);
}

Eigen::MatrixXd SinkhornSolver::solve() const
{
    return this->solve(Eigen::VectorXd::Ones(a.size()), Eigen::VectorXd::Ones(b.size()));
}

void SinkhornSolver::sparsifyCoupling(Eigen::MatrixXd& coupling, double massConservationTolerance) const
{
    if (massConservationTolerance <= 0.0 || massConservationTolerance > 1.0)
        throw VerboseError("Invalid mass conservation tolerance provided to SinkhornSolver::sparsifyCoupling", __FILE__, __LINE__);

    int upperBound = 16;
    int lowerBound = 0;

    while (upperBound - lowerBound > 1)
    {
        int mid = lowerBound + (upperBound - lowerBound) / 2;
        double testThreshold = std::pow(10, -mid);

        double discardedMass = coupling.array().unaryExpr([testThreshold](double x){return x > testThreshold ? 0.0 : x;}).sum();
        if (discardedMass <= massConservationTolerance)
        {
            upperBound = mid;
        }
        else
        {
            lowerBound = mid;
        }
    }

    const double threshold = std::pow(10, -upperBound);

    if (verbose)
    {
        std::cout << "Selected threshold on the values of Pij : " << threshold 
                  << ". Mass discarded : " << coupling.array().unaryExpr([threshold](double x){return x > threshold ? 0.0 : x;}).sum()
                  << ". Resulting number of non-zero entries : " << (coupling.array() > threshold).count() << std::endl;
    }

    coupling.array() = (coupling.array() > threshold).select(coupling.array(), 0.0);
}

void SinkhornSolver::sparsifyCoupling(Eigen::MatrixXd& coupling, unsigned int numElem) const
{
    if (numElem == 0U || static_cast<Eigen::Index>(numElem) > coupling.rows() * coupling.cols())
        throw VerboseError("Invalid maximum number of elements provided to SinkhornSolver::sparsifyCoupling", __FILE__, __LINE__);

    int upperBound = 16;
    int lowerBound = 0;

    while (upperBound - lowerBound > 1)
    {
        int mid = lowerBound + (upperBound - lowerBound) / 2;
        double testThreshold = std::pow(10, -mid);

        int numberOfEdgesIncoupling = (coupling.array() > testThreshold).count();
        if (numberOfEdgesIncoupling <= numElem)
        {
            lowerBound = mid;
        }
        else
        {
            upperBound = mid;
        }
    }

    const double threshold = std::pow(10, -lowerBound);

    if (verbose)
    {
        std::cout << "Selected threshold on the values of Pij : " << threshold 
                  << ". Mass discarded : " << coupling.array().unaryExpr([threshold](double x){return x > threshold ? 0.0 : x;}).sum()
                  << ". Resulting number of non-zero entries : " << (coupling.array() > threshold).count() << std::endl;
    }

    coupling.array() = (coupling.array() > threshold).select(coupling.array(), 0.0);
}
