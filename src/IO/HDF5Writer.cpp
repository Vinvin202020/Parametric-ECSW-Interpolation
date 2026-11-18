#include "IO/HDF5Writer.hpp"

#include <H5Cpp.h>
#include <hdf5.h>

#include <stdexcept>
#include <string>
#include <iostream>

namespace
{

void ensureGroupsExist(H5::H5File& file, const std::string& path)
{
    if (path.empty() || path == "/")
        return;

    std::size_t start = (path.front() == '/') ? 1 : 0;

    while (start < path.size())
    {
        const std::size_t slash = path.find('/', start);
        const std::size_t end =
            (slash == std::string::npos) ? path.size() : slash;

        const std::string groupPath = path.substr(0, end);

        const htri_t exists =
            H5Lexists(file.getId(), groupPath.c_str(), H5P_DEFAULT);

        if (exists < 0)
        {
            throw std::runtime_error(
                "Failed to check existence of HDF5 path: " + groupPath);
        }

        if (exists == 0)
        {
            file.createGroup(groupPath);
        }

        start = (slash == std::string::npos)
            ? path.size()
            : slash + 1;
    }
}

std::string parentPath(const std::string& path)
{
    const std::size_t slash = path.find_last_of('/');

    if (slash == std::string::npos || slash == 0)
        return "/";

    return path.substr(0, slash);
}

template <typename T>
void writeVector(
    H5::H5File& file,
    const std::string& path,
    const std::vector<T>& data,
    const H5::DataType& dataType)
{
    ensureGroupsExist(file, parentPath(path));

    const hsize_t dimensions[] = {data.size()};
    H5::DataSpace dataspace(1, dimensions);

    H5::DataSet dataset =
        file.createDataSet(path, dataType, dataspace);

    if (!data.empty())
        dataset.write(data.data(), dataType);
}

H5O_type_t getObjectType(
    H5::H5File& file,
    const std::string& path)
{
    H5O_info_t info;

    if (H5Oget_info_by_name(
            file.getId(),
            path.c_str(),
            &info,
            H5P_DEFAULT) < 0)
    {
        throw std::runtime_error(
            "Failed to get HDF5 object information for: " + path);
    }

    return info.type;
}

} // namespace


HDF5Writer::HDF5Writer(const std::string& filename)
    : file(filename, H5F_ACC_TRUNC)
{
}

void HDF5Writer::handleExistingAttribute(
    const H5::H5Object& object,
    const std::string& objectPath,
    const std::string& name)
{
    const htri_t exists =
        H5Aexists(object.getId(), name.c_str());

    if (exists < 0)
    {
        throw std::runtime_error(
            "Failed to check HDF5 attribute: " +
            objectPath + "/" + name);
    }

    if (exists > 0)
    {
        std::cerr
            << "Warning: HDF5 attribute already exists, "
            << "rewriting: "
            << objectPath << "/" << name << '\n';

        if (H5Adelete(object.getId(), name.c_str()) < 0)
        {
            throw std::runtime_error(
                "Failed to delete existing HDF5 attribute: " +
                objectPath + "/" + name);
        }
    }
}


void HDF5Writer::writeDataset(
    const std::string& path,
    const Eigen::MatrixXd& data)
{
    ensureGroupsExist(file, parentPath(path));

    const hsize_t dimensions[] = {
        static_cast<hsize_t>(data.rows()),
        static_cast<hsize_t>(data.cols())
    };

    H5::DataSpace dataspace(2, dimensions);

    H5::DataSet dataset =
        file.createDataSet(
            path,
            H5::PredType::NATIVE_DOUBLE,
            dataspace);

    if (data.size() > 0)
    {
        Eigen::Matrix<double,
              Eigen::Dynamic,
              Eigen::Dynamic,
              Eigen::RowMajor> rowMajorMatrix = data;

        dataset.write(
            rowMajorMatrix.data(),
            H5::PredType::NATIVE_DOUBLE);
    }
}


void HDF5Writer::writeDataset(
    const std::string& path,
    const Eigen::VectorXd& data)
{
    ensureGroupsExist(file, parentPath(path));

    const hsize_t dimensions[] = {
        static_cast<hsize_t>(data.size())
    };

    H5::DataSpace dataspace(1, dimensions);

    H5::DataSet dataset =
        file.createDataSet(
            path,
            H5::PredType::NATIVE_DOUBLE,
            dataspace);

    if (data.size() > 0)
    {
        dataset.write(
            data.data(),
            H5::PredType::NATIVE_DOUBLE);
    }
}


void HDF5Writer::writeDataset(
    const std::string& path,
    const std::vector<double>& data)
{
    writeVector(
        file,
        path,
        data,
        H5::PredType::NATIVE_DOUBLE);
}


void HDF5Writer::writeAttribute(
    const std::string& objectPath,
    const std::string& name,
    const std::string& value)
{
    const htri_t exists =
        H5Lexists(file.getId(), objectPath.c_str(), H5P_DEFAULT);

    if (exists < 0)
    {
        throw std::runtime_error(
            "Failed to check HDF5 object: " + objectPath);
    }

    if (exists == 0)
    {
        ensureGroupsExist(file, objectPath);
    }

    const H5O_type_t objectType =
        getObjectType(file, objectPath);

    H5::DataSpace dataspace(H5S_SCALAR);
    H5::StrType stringType(H5::PredType::C_S1, H5T_VARIABLE);

    if (objectType == H5O_TYPE_GROUP)
    {
        H5::Group group = file.openGroup(objectPath);

        handleExistingAttribute(group, objectPath, name);

        H5::Attribute attribute =
            group.createAttribute(
                name,
                stringType,
                dataspace);

        const char* str = value.c_str();

        attribute.write(
            stringType,
            &str);
    }
    else if (objectType == H5O_TYPE_DATASET)
    {
        H5::DataSet dataset = file.openDataSet(objectPath);

        handleExistingAttribute(dataset, objectPath, name);

        H5::Attribute attribute =
            dataset.createAttribute(
                name,
                stringType,
                dataspace);

        const char* str = value.c_str();

        attribute.write(
            stringType,
            &str);
    }
    else
    {
        throw std::runtime_error(
            "HDF5 object is neither a group nor a dataset: " +
            objectPath);
    }
}


void HDF5Writer::writeAttribute(
    const std::string& objectPath,
    const std::string& name,
    double value)
{
    const htri_t exists =
        H5Lexists(file.getId(), objectPath.c_str(), H5P_DEFAULT);

    if (exists < 0)
    {
        throw std::runtime_error(
            "Failed to check HDF5 object: " + objectPath);
    }

    if (exists == 0)
    {
        ensureGroupsExist(file, objectPath);
    }

    const H5O_type_t objectType =
        getObjectType(file, objectPath);

    H5::DataSpace dataspace(H5S_SCALAR);

    if (objectType == H5O_TYPE_GROUP)
    {
        H5::Group group = file.openGroup(objectPath);

        handleExistingAttribute(group, objectPath, name);

        H5::Attribute attribute =
            group.createAttribute(
                name,
                H5::PredType::NATIVE_DOUBLE,
                dataspace);

        attribute.write(
            H5::PredType::NATIVE_DOUBLE,
            &value);
    }
    else if (objectType == H5O_TYPE_DATASET)
    {
        H5::DataSet dataset = file.openDataSet(objectPath);

        handleExistingAttribute(dataset, objectPath, name);

        H5::Attribute attribute =
            dataset.createAttribute(
                name,
                H5::PredType::NATIVE_DOUBLE,
                dataspace);

        attribute.write(
            H5::PredType::NATIVE_DOUBLE,
            &value);
    }
    else
    {
        throw std::runtime_error(
            "HDF5 object is neither a group nor a dataset: " +
            objectPath);
    }
}


void HDF5Writer::writeAttribute(
    const std::string& objectPath,
    const std::string& name,
    std::size_t value)
{
    const htri_t exists =
        H5Lexists(file.getId(), objectPath.c_str(), H5P_DEFAULT);

    if (exists < 0)
    {
        throw std::runtime_error(
            "Failed to check HDF5 object: " + objectPath);
    }

    if (exists == 0)
    {
        ensureGroupsExist(file, objectPath);
    }

    const H5O_type_t objectType =
        getObjectType(file, objectPath);

    H5::DataSpace dataspace(H5S_SCALAR);

    const unsigned long long convertedValue =
        static_cast<unsigned long long>(value);

    if (objectType == H5O_TYPE_GROUP)
    {
        H5::Group group = file.openGroup(objectPath);

        handleExistingAttribute(group, objectPath, name);   

        H5::Attribute attribute =
            group.createAttribute(
                name,
                H5::PredType::NATIVE_ULLONG,
                dataspace);

        attribute.write(
            H5::PredType::NATIVE_ULLONG,
            &convertedValue);
    }
    else if (objectType == H5O_TYPE_DATASET)
    {
        H5::DataSet dataset = file.openDataSet(objectPath);

        handleExistingAttribute(dataset, objectPath, name);

        H5::Attribute attribute =
            dataset.createAttribute(
                name,
                H5::PredType::NATIVE_ULLONG,
                dataspace);

        attribute.write(
            H5::PredType::NATIVE_ULLONG,
            &convertedValue);
    }
    else
    {
        throw std::runtime_error(
            "HDF5 object is neither a group nor a dataset: " +
            objectPath);
    }
}