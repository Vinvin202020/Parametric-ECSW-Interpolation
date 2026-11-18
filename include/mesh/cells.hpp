#pragma once

#include <array>

#include <Common/Types.hpp>
#include <Common/CustomErrors.hpp>

enum class CellType {
    LINE,
    TRIANGLE,
    QUADRILATERAL
};

template <CellType cellType>
class ReferenceCell;

template <>
class ReferenceCell<CellType::LINE>
{
    public:
        static constexpr unsigned int spatialDim = 1;

        static constexpr unsigned int numVertices = 2;
        
        static std::array<Vector<spatialDim>, numVertices> vertices()
        {
            return {{Vector<spatialDim>(0.0), Vector<spatialDim>(1.0)}};
        }

        static bool contains(const Vector<spatialDim>& p)
        {
            return p[0] >= 0.0
                && p[0] <= 1.0;
        }

        Vector<spatialDim> barycenter() const
        {
            return Vector<spatialDim>(0.5);
        }

        std::array<double, numVertices> geometryBasisFunctions(const Vector<spatialDim>& position) const
        {
            if (!(contains(position)))
                throw VerboseError("Invalid position provided to geometryBasisFunctions", __FILE__, __LINE__);

            const double pos = position[0];
            return {1.0 - pos, pos};
        }
        
        std::array<Vector<spatialDim>, numVertices> geometryBasisGradients(const Vector<spatialDim>& position) const
        {
            if (!(contains(position)))
                throw VerboseError("Invalid position provided to geometryBasisGradients", __FILE__, __LINE__);

            return {{Vector<spatialDim>(-1.0), Vector<spatialDim>(1.0)}};
        }
};

template <>
class ReferenceCell<CellType::TRIANGLE>
{
    public:
        static constexpr unsigned int spatialDim = 2;

        static constexpr unsigned int numVertices = 3;
        
        static std::array<Vector<spatialDim>, numVertices> vertices()
        {
            return {{Vector<spatialDim>(0.0,0.0), Vector<spatialDim>(1.0,0.0), Vector<spatialDim>(0.0,1.0)}};
        }

        static bool contains(const Vector<spatialDim>& p)
        {
            return p[0] >= 0.0
                && p[1] >= 0.0
                && p[0] + p[1] <= 1.0;
        }

        Vector<spatialDim> barycenter() const
        {
            return Vector<spatialDim>(1.0/3.0, 1.0/3.0);
        }

        std::array<double, numVertices> geometryBasisFunctions(const Vector<spatialDim>& position) const
        {
            if (!(contains(position)))
                throw VerboseError("Invalid position provided to geometryBasisFunctions", __FILE__, __LINE__);

            const double posX = position[0];
            const double posY = position[1];

            return {1.0 - posX - posY, posX, posY};
        }

        std::array<Vector<spatialDim>, numVertices> geometryBasisGradients(const Vector<spatialDim>& position) const
        {
            if (!(contains(position)))
                throw VerboseError("Invalid position provided to geometryBasisGradients", __FILE__, __LINE__);

            return {{Vector<spatialDim>(-1.0,-1.0), Vector<spatialDim>(1.0,0.0), Vector<spatialDim>(0.0,1.0)}};
        }
};

template <>
class ReferenceCell<CellType::QUADRILATERAL>
{
    public:
        static constexpr unsigned int spatialDim = 2;

        static constexpr unsigned int numVertices = 4;
        
        static std::array<Vector<spatialDim>, numVertices> vertices()
        {
            return {{Vector<spatialDim>(-1.0,-1.0), Vector<spatialDim>(1.0,-1.0),
                     Vector<spatialDim>(1.0,1.0), Vector<spatialDim>(-1.0,1.0)}};
        }

        static bool contains(const Vector<spatialDim>& p)
        {
            return p[0] >= -1.0
                && p[1] >= -1.0
                && p[0] <= 1.0
                && p[1] <= 1.0;
        }

        Vector<spatialDim> barycenter() const
        {
            return Vector<spatialDim>(0.5, 0.5);
        }

        std::array<double, numVertices> geometryBasisFunctions(const Vector<spatialDim>& position) const
        {
            if (!(contains(position)))
                throw VerboseError("Invalid position provided to geometryBasisFunctions", __FILE__, __LINE__);

            const double posX = position[0];
            const double posY = position[1];

            return {0.25 * (1.0 - posX) * (1.0 - posY), 0.25 * (1.0 + posX) * (1.0 - posY),
                    0.25 * (1.0 + posX) * (1.0 + posY), 0.25 * (1.0 - posX) * (1.0 + posY)};
        }

        std::array<Vector<spatialDim>, numVertices> geometryBasisGradients(const Vector<spatialDim>& position) const
        {
            if (!(contains(position)))
                throw VerboseError("Invalid position provided to geometryBasisGradients", __FILE__, __LINE__);

            const double posX = position[0];
            const double posY = position[1];

            return {{Vector<spatialDim>(0.25 * (posY - 1.0), 0.25 * (posX - 1.0)),
                     Vector<spatialDim>(0.25 * (1.0 - posY), -0.25 * (posX + 1.0)),
                     Vector<spatialDim>(0.25 * (posY + 1.0), 0.25 * (posX + 1.0)),
                     Vector<spatialDim>(-0.25 * (posY + 1.0), 0.25 * (1.0 - posX))}};
        }
};
