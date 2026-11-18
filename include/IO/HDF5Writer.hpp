#pragma once

#include <Eigen/Dense>
#include <H5Cpp.h>

#include <string>
#include <vector>

class HDF5Writer
{
private:
    H5::H5File file;

    void handleExistingAttribute(
        const H5::H5Object& object,
        const std::string& objectPath,
        const std::string& name);

public:
    explicit HDF5Writer(const std::string& filename);

    void writeDataset(
        const std::string& path,
        const Eigen::MatrixXd& data);

    void writeDataset(
        const std::string& path,
        const Eigen::VectorXd& data);

    void writeDataset(
        const std::string& path,
        const std::vector<double>& data);

    void writeAttribute(
        const std::string& objectPath,
        const std::string& name,
        const std::string& value);

    void writeAttribute(
        const std::string& objectPath,
        const std::string& name,
        double value);

    void writeAttribute(
        const std::string& objectPath,
        const std::string& name,
        std::size_t value);
};