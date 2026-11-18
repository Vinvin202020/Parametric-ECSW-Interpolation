#include "IO/HDF5Reader.hpp"

#include <H5Cpp.h>
#include <hdf5.h>

#include <limits>
#include <stdexcept>
#include <string>


namespace
{

H5O_type_t getObjectType(
    const H5::H5File& file,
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


bool objectExists(
    const H5::H5File& file,
    const std::string& path)
{
    const htri_t exists =
        H5Lexists(file.getId(), path.c_str(), H5P_DEFAULT);

    if (exists < 0)
    {
        throw std::runtime_error(
            "Failed to check existence of HDF5 object: " + path);
    }

    return exists > 0;
}


void ensureDataset(
    const H5::H5File& file,
    const std::string& path)
{
    if (!objectExists(file, path))
    {
        throw std::runtime_error(
            "HDF5 dataset does not exist: " + path);
    }

    if (getObjectType(file, path) != H5O_TYPE_DATASET)
    {
        throw std::runtime_error(
            "HDF5 object is not a dataset: " + path);
    }
}


void ensureAttribute(
    const H5::H5File& file,
    const std::string& objectPath,
    const std::string& name)
{
    if (!objectExists(file, objectPath))
    {
        throw std::runtime_error(
            "HDF5 object does not exist: " + objectPath);
    }

    const H5O_type_t objectType =
        getObjectType(file, objectPath);

    if (objectType != H5O_TYPE_GROUP &&
        objectType != H5O_TYPE_DATASET)
    {
        throw std::runtime_error(
            "HDF5 object is neither a group nor a dataset: " +
            objectPath);
    }

    hid_t objectID;

    if (objectType == H5O_TYPE_GROUP)
    {
        H5::Group group = file.openGroup(objectPath);
        objectID = group.getId();

        const htri_t exists =
            H5Aexists(objectID, name.c_str());

        if (exists < 0)
        {
            throw std::runtime_error(
                "Failed to check HDF5 attribute: " +
                objectPath + "/" + name);
        }

        if (exists == 0)
        {
            throw std::runtime_error(
                "HDF5 attribute does not exist: " +
                objectPath + "/" + name);
        }
    }
    else
    {
        H5::DataSet dataset = file.openDataSet(objectPath);
        objectID = dataset.getId();

        const htri_t exists =
            H5Aexists(objectID, name.c_str());

        if (exists < 0)
        {
            throw std::runtime_error(
                "Failed to check HDF5 attribute: " +
                objectPath + "/" + name);
        }

        if (exists == 0)
        {
            throw std::runtime_error(
                "HDF5 attribute does not exist: " +
                objectPath + "/" + name);
        }
    }
}

} // namespace


HDF5Reader::HDF5Reader(const std::string& filename)
    : file(filename, H5F_ACC_RDONLY)
{
}


H5::DataSet HDF5Reader::openDataset(
    const std::string& path) const
{
    ensureDataset(file, path);

    return file.openDataSet(path);
}


H5::Attribute HDF5Reader::openAttribute(
    const std::string& objectPath,
    const std::string& name) const
{
    if (!objectExists(file, objectPath))
    {
        throw std::runtime_error(
            "HDF5 object does not exist: " + objectPath);
    }

    const H5O_type_t objectType =
        getObjectType(file, objectPath);

    if (objectType == H5O_TYPE_GROUP)
    {
        H5::Group group = file.openGroup(objectPath);

        const htri_t exists =
            H5Aexists(group.getId(), name.c_str());

        if (exists < 0)
        {
            throw std::runtime_error(
                "Failed to check HDF5 attribute: " +
                objectPath + "/" + name);
        }

        if (exists == 0)
        {
            throw std::runtime_error(
                "HDF5 attribute does not exist: " +
                objectPath + "/" + name);
        }

        return group.openAttribute(name);
    }

    if (objectType == H5O_TYPE_DATASET)
    {
        H5::DataSet dataset = file.openDataSet(objectPath);

        const htri_t exists =
            H5Aexists(dataset.getId(), name.c_str());

        if (exists < 0)
        {
            throw std::runtime_error(
                "Failed to check HDF5 attribute: " +
                objectPath + "/" + name);
        }

        if (exists == 0)
        {
            throw std::runtime_error(
                "HDF5 attribute does not exist: " +
                objectPath + "/" + name);
        }

        return dataset.openAttribute(name);
    }

    throw std::runtime_error(
        "HDF5 object is neither a group nor a dataset: " +
        objectPath);
}


bool HDF5Reader::exists(const std::string& path) const
{
    const htri_t result = H5Lexists(file.getId(), path.c_str(), H5P_DEFAULT);

    if (result < 0)
        throw std::runtime_error(
            "Failed to check whether HDF5 path exists: " + path);

    return result > 0;
}


Eigen::MatrixXd HDF5Reader::readDataset(
    const std::string& path) const
{
    H5::DataSet dataset = openDataset(path);
    H5::DataSpace dataspace = dataset.getSpace();

    const int rank = dataspace.getSimpleExtentNdims();

    if (rank != 2)
    {
        throw std::runtime_error(
            "Expected a 2D HDF5 dataset at: " + path);
    }

    hsize_t dimensions[2];
    dataspace.getSimpleExtentDims(dimensions);

    const Eigen::Index rows =
        static_cast<Eigen::Index>(dimensions[0]);

    const Eigen::Index cols =
        static_cast<Eigen::Index>(dimensions[1]);

    Eigen::Matrix<
        double,
        Eigen::Dynamic,
        Eigen::Dynamic,
        Eigen::RowMajor
    > rowMajorMatrix(rows, cols);

    if (rowMajorMatrix.size() > 0)
    {
        dataset.read(
            rowMajorMatrix.data(),
            H5::PredType::NATIVE_DOUBLE);
    }

    return Eigen::MatrixXd(rowMajorMatrix);
}


Eigen::VectorXd HDF5Reader::readVector(
    const std::string& path) const
{
    H5::DataSet dataset = openDataset(path);
    H5::DataSpace dataspace = dataset.getSpace();

    const int rank = dataspace.getSimpleExtentNdims();

    if (rank != 1)
    {
        throw std::runtime_error(
            "Expected a 1D HDF5 dataset at: " + path);
    }

    hsize_t dimension;
    dataspace.getSimpleExtentDims(&dimension);

    const Eigen::Index size =
        static_cast<Eigen::Index>(dimension);

    Eigen::VectorXd result(size);

    if (size > 0)
    {
        dataset.read(
            result.data(),
            H5::PredType::NATIVE_DOUBLE);
    }

    return result;
}


std::vector<double> HDF5Reader::readStdVector(
    const std::string& path) const
{
    H5::DataSet dataset = openDataset(path);
    H5::DataSpace dataspace = dataset.getSpace();

    const int rank = dataspace.getSimpleExtentNdims();

    if (rank != 1)
    {
        throw std::runtime_error(
            "Expected a 1D HDF5 dataset at: " + path);
    }

    hsize_t dimension;
    dataspace.getSimpleExtentDims(&dimension);

    std::vector<double> result(
        static_cast<std::size_t>(dimension));

    if (!result.empty())
    {
        dataset.read(
            result.data(),
            H5::PredType::NATIVE_DOUBLE);
    }

    return result;
}


std::string HDF5Reader::readStringAttribute(
    const std::string& objectPath,
    const std::string& name) const
{
    H5::Attribute attribute =
        openAttribute(objectPath, name);

    H5::StrType stringType =
        attribute.getStrType();

    std::string value;

    attribute.read(stringType, value);

    return value;
}


double HDF5Reader::readDoubleAttribute(
    const std::string& objectPath,
    const std::string& name) const
{
    H5::Attribute attribute =
        openAttribute(objectPath, name);

    double value;

    attribute.read(
        H5::PredType::NATIVE_DOUBLE,
        &value);

    return value;
}


std::size_t HDF5Reader::readSizeTAttribute(
    const std::string& objectPath,
    const std::string& name) const
{
    H5::Attribute attribute =
        openAttribute(objectPath, name);

    unsigned long long value;

    attribute.read(
        H5::PredType::NATIVE_ULLONG,
        &value);

    if (value >
        static_cast<unsigned long long>(
            std::numeric_limits<std::size_t>::max()))
    {
        throw std::runtime_error(
            "HDF5 attribute value does not fit into std::size_t: " +
            objectPath + "/" + name);
    }

    return static_cast<std::size_t>(value);
}