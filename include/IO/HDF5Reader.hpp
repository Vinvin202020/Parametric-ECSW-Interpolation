#pragma once

#include <Eigen/Dense>

#include <H5Cpp.h>

#include <cstddef>
#include <string>
#include <vector>


class HDF5Reader
{
private:
    H5::H5File file;

    H5::DataSet openDataset(const std::string& path) const;

    H5::Attribute openAttribute(
        const std::string& objectPath,
        const std::string& name) const;

public:
    explicit HDF5Reader(const std::string& filename);

    bool exists(const std::string& path) const;

    Eigen::MatrixXd readDataset(
        const std::string& path) const;

    Eigen::VectorXd readVector(
        const std::string& path) const;

    std::vector<double> readStdVector(
        const std::string& path) const;

    std::string readStringAttribute(
        const std::string& objectPath,
        const std::string& name) const;

    double readDoubleAttribute(
        const std::string& objectPath,
        const std::string& name) const;

    std::size_t readSizeTAttribute(
        const std::string& objectPath,
        const std::string& name) const;
};