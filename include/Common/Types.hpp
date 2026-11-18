#pragma once

#include <Eigen/Dense>

// Alias for Points in R^dim and for Vectors in R^dim e.g. gradients
template <unsigned int dim>
using Vector = Eigen::Matrix<double, dim, 1>;

template <unsigned int rows, unsigned int cols>
using DenseMatrix = Eigen::Matrix<double, rows, cols>;

struct SimulationResult
{
    Eigen::MatrixXd snapshots;
    Eigen::VectorXd times;
};

struct AssemblyElement
{
    std::size_t element;
    double weight = 1.0;
};