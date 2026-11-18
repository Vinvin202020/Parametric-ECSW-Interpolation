#pragma once

#include <cmath>
#include <iostream>
#include <concepts>

#include <Solvers/LinearSolvers.hpp>
#include <Problems/TimeDependentSystem.hpp>
#include <Common/Types.hpp>

#include <Eigen/Dense>
#include <Eigen/Sparse>

template <typename Solver, typename Matrix>
concept LinSolver =
    requires(Solver& solver,
             const Matrix& A,
             const Eigen::VectorXd& b)
{
    solver.setup(A);
    { solver.solve(b) } -> std::same_as<Eigen::VectorXd>;
};

template <typename System>
concept ValidSystem =
    requires(const System& system, const Eigen::VectorXd& u, double t)
{
    { system.massMatrix() } -> std::convertible_to<const typename System::MatrixType&>;

    { system.spatialResidual(u, t) } -> std::same_as<Eigen::VectorXd>;

    { system.spatialJacobian(u, t) } -> std::convertible_to<const typename System::MatrixType&>;
};

template <typename System, typename Solver>
requires LinSolver<Solver, typename System::MatrixType> && ValidSystem<System>
class TimeIntegrator
{
    private:
        static constexpr std::size_t maxSnapshotMemory = 1ULL << 30; // 1 GiB

    protected:
        Solver& linSolver;
        double time;

    public:
        virtual ~TimeIntegrator() = default;
        
        TimeIntegrator(Solver& linSolver)
        :linSolver(linSolver)
        {}

        virtual void setup(const System& system, double dt) = 0;

        virtual Eigen::VectorXd step(const System& system, const Eigen::VectorXd& u_prev, double dt) = 0;

        double getTime() const
        {
            return time;
        }

        SimulationResult solve(
            const System& system,
            const Eigen::VectorXd& u0,
            double dt,
            std::size_t nSteps,
            std::size_t snapshotFrequency,
            bool verbose = true)
        {
            if (snapshotFrequency == 0)
                throw VerboseError(
                    "snapshotFrequency must be greater than zero", __FILE__, __LINE__);

            const std::size_t nSnapshots = nSteps / snapshotFrequency + 1;

            const std::size_t maxSnapshots = maxSnapshotMemory / (u0.size() * sizeof(double));

            if (nSnapshots >= maxSnapshots)
            {
                throw VerboseError(
                    "Maximum snapshot memory budget exceeded",
                    __FILE__, __LINE__);
            }

            Eigen::MatrixXd snapshots(u0.size(), nSnapshots);
            Eigen::VectorXd times(nSnapshots);

            Eigen::VectorXd u = u0;

            this->setup(system, dt);

            std::size_t snapshotID = 0;
            snapshots.col(snapshotID) = u;
            times(snapshotID++) = 0.0;


            for (std::size_t step = 1; step <= nSteps; ++step)
            {
                u = this->step(system, u, dt);

                if (step % snapshotFrequency == 0)
                {
                    snapshots.col(snapshotID) = u;
                    times(snapshotID++) = this->getTime();
                }

                if(verbose && step % 100 == 0)
                    std::cout << "\rCurrent simulation time: " << this->getTime() << "                 " << std::flush;
            }
            std::cout << '\n';

            return {snapshots, times};
        }
};

template <typename System, typename Solver>
class ForwardEuler : public TimeIntegrator<System, Solver>
{
    public:
        ForwardEuler(Solver& linSolver)
        :TimeIntegrator<System,Solver>(linSolver)
        {}

        void setup(const System& system, double dt) override
        {
            this->time = 0.0;
            this->linSolver.setup(system.massMatrix());
        }

        Eigen::VectorXd step(const System& system, const Eigen::VectorXd& u_prev, double dt) override
        {
            Eigen::VectorXd rhsVec = system.massMatrix() * u_prev - dt * system.spatialResidual(u_prev, this->time);
            this->time+= dt;
            return this->linSolver.solve(rhsVec);
        }
};

template <typename System>
concept LinSystem =
    requires(const System& system, double t)
{
    { system.spatialMatrix() } -> std::convertible_to<const typename System::MatrixType&>;

    { system.forcing(t) } -> std::same_as<Eigen::VectorXd>;
};

template <typename System, typename Solver>
requires LinSystem<System>
class LinearBackwardEuler : public TimeIntegrator<System, Solver>
{
    private:
        double current_dt = -1.0;

        void rebuildSolver(
            const System& system,
            double dt)
        {
            current_dt = dt;

            this->linSolver.setup(system.massMatrix() + dt * system.spatialMatrix());
        }

    public:
        LinearBackwardEuler(Solver& linSolver)
        :TimeIntegrator<System,Solver>(linSolver)
        {}

        void setup(const System& system, double dt) override
        {
            this->time = 0.0;
            rebuildSolver(system, dt);
        }

        Eigen::VectorXd step(const System& system, const Eigen::VectorXd& u_prev, double dt) override
        {
            if (dt != current_dt)
            {
                rebuildSolver(system, dt);
            }
            const double nextTime = this->time + dt;
            Eigen::VectorXd rhsVec = system.massMatrix() * u_prev + dt * system.forcing(nextTime);

            this->time = nextTime;
            return this->linSolver.solve(rhsVec);
        }
};

template <typename System, typename Solver>
class BackwardEuler : public TimeIntegrator<System, Solver>
{
    private:
        unsigned int maxIterNewton;
        double residualTolerance;
        double updateTolerance;

        void setupSolverWithJacobian(
            const System& system,
            const Eigen::VectorXd& u,
            double t,
            double dt)
        {
            this->linSolver.setup(system.massMatrix() + dt * system.spatialJacobian(u, t));
        }

    public:
        BackwardEuler(Solver& linSolver, unsigned int maxIterNewton = 20, double residualTol = 1e-8, double updateTol = 1e-10)
        :TimeIntegrator<System,Solver>(linSolver),
        maxIterNewton(maxIterNewton),
        residualTolerance(residualTol),
        updateTolerance(updateTol)
        {}

        void setup(const System& system, double dt) override
        {
            this->time = 0.0;
        }

        Eigen::VectorXd step(const System& system, const Eigen::VectorXd& u_prev, double dt) override
        {
            Eigen::VectorXd output = u_prev;

            bool converged = false;

            const double nextTime = this->time + dt;

            double residualNorm0;

            for (unsigned int i(0); i < maxIterNewton; ++i)
            {
                Eigen::VectorXd residualVector = system.massMatrix() * (output - u_prev) + dt * system.spatialResidual(output, nextTime);

                const double residualNorm = residualVector.norm();

                if (i == 0)
                {
                    residualNorm0 = residualNorm;
                }

                if (residualNorm / std::max(1.0, residualNorm0) <= residualTolerance)
                {
                    converged = true;
                    break;
                }

                setupSolverWithJacobian(system, output, nextTime, dt);

                Eigen::VectorXd delta = this->linSolver.solve(residualVector);

                output-= delta;

                if (delta.norm() / std::max(1.0, output.norm()) <= updateTolerance)
                {
                    residualVector = system.massMatrix() * (output - u_prev) + dt * system.spatialResidual(output, nextTime);
                    
                    if (residualVector.norm() / std::max(1.0, residualNorm0) <= residualTolerance)
                    {
                        converged = true;
                    }
                    break;
                }
            }

            if (!converged)
            {
                throw VerboseError("BackwardEuler's Newton solve did not converge", __FILE__, __LINE__);
            }

            this->time = nextTime;
            return output;
        }
};